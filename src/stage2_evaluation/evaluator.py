import os
import json
import logging
from datetime import datetime
from src.stage2_evaluation.grounder import SpatialGrounder
from src.stage2_evaluation.label_metrics import is_abstention, score_label_answer
from src.stage2_evaluation.evaluation_metrics import (
    run_track_1_em,
    run_track_2_token_f1,
    run_track_3_semantic_f1,
    compute_neural_similarity,
    compute_reference_free_grounding,
    compute_nli_faithfulness,
    compute_citation_quality,
    compute_cross_modal_conflict_index,
    compute_cmci_v2,
    exact_match_score,
    answer_containment_score,
    token_f1_score,
    compute_bertscore_pairs,
    normalize_text
)
from src.models.pipeline_trace import (
    CitationTrace,
    ResourceMatchTrace,
    QueryPipelineTrace,
    DocumentPipelineTrace
)
from src.utils.report_renderer import ReportRenderer
from src.utils.cost_tracker import tracker

logger = logging.getLogger(__name__)

class Stage2Evaluator:
    """
    Stage 2: Spatial Grounding, Modality Verification, and Dual-Track Evaluation.
    Generates structured per-query pipeline traces, reference-based/reference-free metrics,
    and visual HTML reports with full citation spans and asset paths.
    """

    def __init__(self, base_report_dir: str = "reports/Stage_2_Reports", output_dir: str = None,
                 cmci_adjudicator=None, cmci_adjudication: bool = None, visual_checker=None,
                 answer_judge_model: str = None, visual_support_model: str = None, cmci_model: str = None):
        """The three evaluation models can be set per run (None = configuration / .env default)."""
        self._answer_judge_model = answer_judge_model
        self.base_report_dir = output_dir or base_report_dir
        os.makedirs(self.base_report_dir, exist_ok=True)
        # CMCI v2.1 judge: explicit object, else created from config when adjudication is enabled
        if cmci_adjudicator is None:
            from config import config
            enabled = config.evaluation.cmci_adjudication if cmci_adjudication is None else cmci_adjudication
            if enabled:
                try:
                    from src.stage2_evaluation.conflict_adjudicator import ConflictAdjudicator
                    cmci_adjudicator = ConflictAdjudicator(model_name=cmci_model)
                except Exception as e:
                    logger.warning("CMCI adjudicator unavailable (%s); using NLI-only CMCI v2", e)
        self.cmci_adjudicator = cmci_adjudicator
        # Faithfulness checks figure/table claims against the original image (F64)
        if visual_checker is None:
            from config import config
            if config.evaluation.visual_support:
                from src.stage2_evaluation.visual_support import VisualSupportChecker
                visual_checker = VisualSupportChecker(model_name=visual_support_model)
        self.visual_checker = visual_checker
        self._answer_judge = None   # created on first question that asks for it (DocBench)

    @property
    def answer_judge(self):
        if self._answer_judge is None:
            from src.stage2_evaluation.answer_judge import AnswerCorrectnessJudge
            self._answer_judge = AnswerCorrectnessJudge(model_name=self._answer_judge_model)
        return self._answer_judge

    def evaluate_document(
        self,
        doc_id: str,
        batch_responses: list[dict],
        query_metadata: list[dict],
        manifest_path: str,
        audit_results: dict = None,
        progress_callback = None,
        should_stop_callback = None,
        **kwargs
    ) -> dict:
        grounder = SpatialGrounder(manifest_path)

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        extracted_texts = []
        reference_texts = []
        modality_checks = []
        spatial_groundings = []
        ref_free_scores = []
        all_resolved_citations = []
        query_traces: list[QueryPipelineTrace] = []
        faithfulness_scores = []
        faithfulness_lenient_scores = []
        faithfulness_nli_only_scores = []   # NLI entailment only (before numeric support)
        faithfulness_text_scores = []       # text only (before the image check, F64)
        citation_f1_scores = []
        cmci_scores = []      # CMCI v2; only queries where it applies (N/A excluded)
        cmci_v1_scores = []   # CMCI v1 baseline (embedding cosine), multi-modality queries only
        # Reference-based scores per query with a gold answer (aggregated as means)
        ref_rows = []         # dicts: em, containment, token_f1, semantic_f1, cosine (all 0-1)
        ref_pairs = []        # (prediction, gold) aligned, for BERTScore
        ref_trace_idx = []    # index into query_traces, to attach per-query BERTScore
        # Label-type questions (e.g. ORKG): label scores per query; abstentions ("Not found in the
        # paper.") are excluded from reference-free averages (nothing to ground)
        label_rows = []
        judge_rows = []       # LLM correctness vs the gold answer (questions with judge_correctness)

        meta_map = {q["query_id"]: q for q in query_metadata}
        audit_by_query = {}
        if audit_results and "per_query_audit" in audit_results:
            audit_by_query = {pqa["query_id"]: pqa for pqa in audit_results["per_query_audit"]}

        cost_breakdown = tracker.get_detailed_breakdown()

        for idx, item in enumerate(batch_responses):
            if should_stop_callback and should_stop_callback():
                logger.info(f"Stop signal received during evaluation of {doc_id} at query {idx+1}/{len(batch_responses)}")
                break
            if progress_callback:
                try:
                    progress_callback(idx + 1, len(batch_responses), item.get("query_id", ""))
                except Exception:
                    pass

            raw_qid = item.get("query_id")
            if not raw_qid or not str(raw_qid).strip():
                if idx < len(query_metadata) and query_metadata[idx].get("query_id"):
                    q_id = str(query_metadata[idx]["query_id"])
                else:
                    q_id = f"query_{idx+1}"
            else:
                q_id = str(raw_qid).strip()

            pred_answer = item.get("answer", "") or ""
            reasoning_traj = item.get("reasoning_trajectory", "") or ""
            q_meta = meta_map.get(q_id, {})
            if not q_meta and idx < len(query_metadata):
                q_meta = query_metadata[idx]
            q_text = q_meta.get("question", "")
            gold_ans = q_meta.get("ground_truth")

            extracted_texts.append(pred_answer)

            # 1. Spatial Resolution & Provenance Citation Tracking
            citations = grounder.resolve_citations(pred_answer)
            all_resolved_citations.extend(citations)
            spatial_groundings.append({
                "query_id": q_id,
                "citations": citations
            })

            # Build CitationTrace items for detailed output representation
            citation_traces = []
            for c in citations:
                raw_snippet = str(c.get("raw_content", ""))[:400]
                citation_traces.append(CitationTrace(
                    asset_id=c["asset_id"],
                    modality=c["modality"],
                    page=c.get("page"),
                    bbox=c.get("bbox", []),
                    text_span=raw_snippet,
                    file_path=c.get("file_path"),
                    status=c.get("status", "GROUNDED")
                ))

            # 2. Resource Matching (Expected vs Cited Modality & Asset)
            expected_src = q_meta.get("expected_modality", "text")
            expected_assets = q_meta.get("expected_assets", [])
            mod_check = grounder.verify_modality_alignment(
                query_id=q_id,
                expected_source=expected_src,
                resolved_tags=citations,
                expected_assets=expected_assets
            )
            modality_checks.append(mod_check)

            rm_trace = ResourceMatchTrace(
                expected_modality=mod_check["expected_source"],
                cited_modalities=mod_check["cited_modalities"],
                expected_assets=mod_check["expected_assets"],
                cited_assets=mod_check["cited_assets"],
                modality_match=mod_check["modality_match"],
                status=mod_check["status"]
            )

            # The reasoner's own "answerable" decision when it gives one (roadmap 3.6), else wording
            declared = item.get("answerable")
            declared_abstention = (not declared) if isinstance(declared, bool) else None
            label_score = (score_label_answer(pred_answer, q_meta, abstained=declared_abstention)
                           if q_meta.get("answer_type") else None)
            abstained = bool(label_score and label_score["abstained"])
            if not label_score:
                # the reasoner's own declaration counts for every question (general, custom, Vectara);
                # the wording rule only where a dataset has unanswerable questions (as before)
                if declared_abstention is not None:
                    abstained = declared_abstention
                elif "none_gold" in q_meta:
                    abstained = is_abstention(pred_answer)

            # 3. Reference-Free Faithfulness against cited evidence
            rf_score = compute_reference_free_grounding(pred_answer, citations)
            ref_free_scores.append({"query_id": q_id, **rf_score, **({"abstention": True} if abstained else {})})

            # 3b. NLI Faithfulness (new metric)
            grounded = [c for c in citations if c.get("status") == "GROUNDED" and c.get("raw_content")]
            evidence_chunks = [normalize_text(c.get("raw_content", "")) for c in grounded]
            evidence_modalities = [c.get("modality", "text") for c in grounded]
            visual_records = []
            visual_check = check_image = None
            if self.visual_checker is not None and not abstained:
                _memo = {}

                def check_image(claim, eid, _q=q_id, _rec=visual_records, _memo=_memo):
                    """One image check per (claim, evidence) - shared by faithfulness and citation quality."""
                    key = (normalize_text(claim), eid)
                    if key in _memo:
                        return _memo[key]
                    from src.utils.vision import evidence_image
                    png = evidence_image(manifest, manifest_path, eid)
                    if png is None:
                        _memo[key] = None
                        return None
                    v = self.visual_checker.check(claim, png, query_id=_q)
                    _rec.append({"claim": claim[:300], "evidence_id": eid, "verdict": v.get("verdict"),
                                 "seen": v.get("seen", v.get("error", ""))})
                    _memo[key] = v.get("verdict")
                    return _memo[key]

                def visual_check(claim, idx, _g=grounded):
                    return check_image(claim, _g[idx].get("asset_id"))
            nli_result = compute_nli_faithfulness(pred_answer, evidence_chunks, chunk_modalities=evidence_modalities,
                                                  visual_check=visual_check)
            if not abstained:
                faithfulness_text_scores.append(nli_result.get("faithfulness_text", nli_result["faithfulness_score"]))
                faithfulness_scores.append(nli_result["faithfulness_score"])
                faithfulness_nli_only_scores.append(nli_result.get("faithfulness_nli_only", nli_result["faithfulness_score"]))
                faithfulness_lenient_scores.append(nli_result.get("faithfulness_lenient", 0.0))

            # 3c. Citation Quality (ALCE-style)
            citation_quality = compute_citation_quality(pred_answer, citations, visual_check=check_image)
            if not abstained:
                citation_f1_scores.append(citation_quality["citation_f1"])

            # 3d. Cross-Modal Conflict Index (CMCI v2; v1 kept as baseline)
            cmci_result = compute_cmci_v2(pred_answer, citations, adjudicator=self.cmci_adjudicator)
            if cmci_result["cmci_score"] is not None:
                cmci_scores.append(cmci_result["cmci_score"])
            cmci_v1_result = compute_cross_modal_conflict_index(pred_answer, citations)
            if cmci_v1_result["status"] not in ("NO_DATA", "SINGLE_MODALITY"):
                cmci_v1_scores.append(cmci_v1_result["cmci_score"])

            # 4. Per-Query Metrics
            per_query_metrics = {
                "grounding_rate": f"{rf_score['grounding_rate']}%",
                "evidence_alignment": f"{rf_score['evidence_alignment_score']}%",
                "grounding_status": rf_score["status"],
                "faithfulness_score": f"{nli_result['faithfulness_score']}%",
                "faithfulness_nli_only": f"{nli_result.get('faithfulness_nli_only', nli_result['faithfulness_score'])}%",
                "faithfulness_text": f"{nli_result.get('faithfulness_text', nli_result['faithfulness_score'])}%",
                "visual_support": visual_records,
                "faithfulness_lenient": f"{nli_result.get('faithfulness_lenient', 0.0)}%",
                "faithfulness_status": nli_result["status"],
                # claims, claims with a reporting frame, and claims entailed only without it (F77)
                "claims": nli_result.get("total_claims", 0),
                "framed_claims": nli_result.get("framed_claims", 0),
                "frame_supported_claims": nli_result.get("frame_supported_claims", 0),
                "contradiction_rate": f"{nli_result['contradiction_rate']}%",
                "citation_precision": f"{citation_quality['citation_precision']}%",
                "citation_recall": f"{citation_quality['citation_recall']}%",
                "citation_f1": f"{citation_quality['citation_f1']}%",
                "cmci_score": "N/A" if cmci_result["cmci_score"] is None else f"{cmci_result['cmci_score']}%",
                "cmci_status": cmci_result["status"],
                "cmci_v1_score": f"{cmci_v1_result['cmci_score']}%" if cmci_v1_result["status"] not in ("NO_DATA", "SINGLE_MODALITY") else "N/A"
            }

            if abstained:
                for k in ("grounding_rate", "evidence_alignment", "grounding_status", "faithfulness_score",
                          "faithfulness_nli_only", "faithfulness_text", "faithfulness_lenient", "faithfulness_status",
                          "claims", "framed_claims", "frame_supported_claims",
                          "contradiction_rate", "citation_precision", "citation_recall", "citation_f1"):
                    per_query_metrics[k] = "N/A (abstention)"
            if label_score:
                per_query_metrics.update({
                    "abstention": "YES" if abstained else "NO",
                    "gold_is_none": "YES" if label_score["none_gold"] else "NO",
                    "label_correct": "YES" if label_score["label_correct"] else "NO",
                    "label_f1": f"{label_score['label_f1'] * 100:.2f}%",
                    "label_precision": f"{label_score['label_precision'] * 100:.2f}%",
                    "label_recall": f"{label_score['label_recall'] * 100:.2f}%",
                    "predicted_labels": ", ".join(label_score["predicted_labels"]) or "-",
                })
                label_rows.append({**label_score, "question_key": q_meta.get("question_key", q_meta.get("answer_type"))})
            if q_meta.get("judge_correctness") and gold_ans:
                verdict = self.answer_judge.judge(q_text, gold_ans, pred_answer)
                per_query_metrics.update({
                    "answer_correct": {True: "YES", False: "NO"}.get(verdict.get("correct"), "JUDGE_ERROR"),
                    "answer_judge_reasoning": verdict.get("reasoning") or verdict.get("error", ""),
                    "abstention": "YES" if abstained else "NO",
                    "gold_is_none": "YES" if q_meta.get("none_gold") else "NO",
                })
                if q_meta.get("out_of_scope"):
                    per_query_metrics["out_of_scope"] = q_meta["out_of_scope"]
                judge_rows.append({"type": (q_meta.get("question_type") or q_meta.get("docbench_type")
                                            or q_meta.get("raw_source_type") or "all"),
                                   "correct": verdict.get("correct"),
                                   "abstained": abstained, "none_gold": bool(q_meta.get("none_gold")),
                                   "out_of_scope": bool(q_meta.get("out_of_scope"))})

            q_cost_info = cost_breakdown.get("by_query", {}).get(q_id, {})
            if q_cost_info:
                per_query_metrics["query_cost"] = f"${q_cost_info.get('cost_usd', 0.0):.5f}"
                per_query_metrics["query_tokens"] = f"{q_cost_info.get('total_tokens', 0):,}"

            if gold_ans:
                reference_texts.append(gold_ans)
                em = exact_match_score(pred_answer, gold_ans)
                contain = answer_containment_score(pred_answer, gold_ans)
                tok_f1 = token_f1_score(pred_answer, gold_ans)
                sem_f1 = run_track_3_semantic_f1([pred_answer], [gold_ans])["f1_float"]
                cosine = compute_neural_similarity([pred_answer], [gold_ans], compute_bertscore=False)["cosine_similarity"] / 100.0
                # Exact match only says something when the gold answer is short ("41%", "AtLocation");
                # against a gold sentence it is 0 by construction, so it is also reported on short golds
                short_gold = len(str(gold_ans).split()) <= 5
                ref_rows.append({"em": em, "containment": contain, "token_f1": tok_f1, "semantic_f1": sem_f1,
                                 "cosine": cosine, "short_gold": short_gold})
                ref_pairs.append((pred_answer, gold_ans))
                ref_trace_idx.append(len(query_traces))

                per_query_metrics.update({
                    "exact_match": "PASS" if em else "FAIL",
                    "answer_containment": "YES" if contain else "NO",
                    "token_f1": f"{tok_f1 * 100:.2f}%",
                    "semantic_f1": f"{sem_f1 * 100:.2f}%",
                    "neural_similarity": f"{cosine * 100:.2f}%"
                })

            # Audit status for this query
            q_audit = audit_by_query.get(q_id, {})
            q_audit_status = q_audit.get("status", audit_results.get("overall_status", "PASS") if audit_results else "PASS")
            q_audit_feedback = "; ".join(q_audit.get("issues", [])) if q_audit.get("issues") else None

            # Construct full query trace
            query_traces.append(QueryPipelineTrace(
                query_id=q_id,
                question=q_text,
                reasoning_trajectory=reasoning_traj,
                answer=pred_answer,
                ground_truth=gold_ans,
                cited_evidence=citation_traces,
                resource_matching=rm_trace,
                audit_status=q_audit_status,
                audit_feedback=q_audit_feedback,
                metrics=per_query_metrics,
                cmci_details=cmci_result.get("conflict_details", []),
                answerable=item.get("answerable") if isinstance(item.get("answerable"), bool) else None,
                reasoner_tool_calls=item.get("tool_calls") or [],
                reasoner_route=item.get("route"),
            ))

        # ----------------------------------------------------------------------
        # Aggregated Metrics Calculation
        # ----------------------------------------------------------------------
        spatial_metrics = grounder.compute_spatial_precision(all_resolved_citations)
        correct_mods = sum(1 for m in modality_checks if m["status"] == "CORRECT")
        mod_acc = (correct_mods / len(modality_checks) * 100.0) if modality_checks else 0.0
        covered_mods = sum(1 for m in modality_checks if m["status"] == "CORRECT" and m.get("modality_coverage"))
        mod_cov = (covered_mods / len(modality_checks) * 100.0) if modality_checks else 0.0

        grounded_scores = [r for r in ref_free_scores if not r.get("abstention")]  # abstentions have nothing to ground
        avg_ground_rate = sum(r["grounding_rate"] for r in grounded_scores) / len(grounded_scores) if grounded_scores else 0.0
        avg_evi_alignment = sum(r["evidence_alignment_score"] for r in grounded_scores) / len(grounded_scores) if grounded_scores else 0.0

        # CMCI averages only over queries where it applies; None when it applies nowhere
        n_queries = len(grounded_scores)
        avg_cmci = round(sum(cmci_scores) / len(cmci_scores), 2) if cmci_scores else None
        avg_cmci_v1 = round(sum(cmci_v1_scores) / len(cmci_v1_scores), 2) if cmci_v1_scores else None
        cmci_coverage = round(len(cmci_scores) / n_queries * 100.0, 2) if n_queries else 0.0

        # Reference-based: computed per query against that query's own gold answer, then averaged
        has_refs = len(ref_rows) > 0
        if has_refs:
            def _mean_pct(key):
                return round(sum(r[key] for r in ref_rows) / len(ref_rows) * 100.0, 2)
            short_rows = [r for r in ref_rows if r.get("short_gold")]

            bert = compute_bertscore_pairs([p for p, _ in ref_pairs], [g for _, g in ref_pairs])
            if bert:
                for trace_idx, score in zip(ref_trace_idx, bert):
                    query_traces[trace_idx].metrics["bertscore_f1"] = f"{score:.2f}%"
            ref_based = {
                "n_reference_queries": len(ref_rows),
                "track_1_exact_match": f"{_mean_pct('em')}%",
                "exact_match_short_gold": ({"n": len(short_rows),
                                            "exact_match": f"{round(sum(r['em'] for r in short_rows) / len(short_rows) * 100.0, 2)}%"}
                                           if short_rows else "N/A (no gold answer of <= 5 words)"),
                "answer_containment": f"{_mean_pct('containment')}%",
                "track_2_token_f1": {"f1_score": f"{_mean_pct('token_f1')}%"},
                "track_3_semantic_f1": {"f1_score": f"{_mean_pct('semantic_f1')}%"},
                "track_4_neural": {
                    "cosine_similarity": _mean_pct("cosine"),
                    "bertscore_f1": round(sum(bert) / len(bert), 2) if bert else "N/A"
                },
                "aggregation": "mean over queries of per-query scores (SQuAD-normalised EM / token F1)"
            }
        else:
            ref_based = {
                "n_reference_queries": 0,
                "track_1_exact_match": "N/A (Reference-Free)",
                "answer_containment": "N/A",
                "track_2_token_f1": {"f1_score": "N/A"},
                "track_3_semantic_f1": {"f1_score": "N/A", "quality": "N/A"},
                "track_4_neural": {"cosine_similarity": "N/A", "bertscore_f1": "N/A"}
            }

        label_eval = None
        if label_rows:
            def _summ(rows):
                return {"n": len(rows),
                        "label_f1": round(sum(r["label_f1"] for r in rows) / len(rows) * 100, 2),
                        "label_accuracy": round(sum(r["label_correct"] for r in rows) / len(rows) * 100, 2)}
            by_key = {}
            for r in label_rows:
                by_key.setdefault(r["question_key"], []).append(r)
            none_gold = [r for r in label_rows if r["none_gold"]]
            abst = [r for r in label_rows if r["abstained"]]
            label_eval = {
                **_summ(label_rows),
                "by_question": {k: _summ(v) for k, v in sorted(by_key.items())},
                "abstentions": len(abst),
                "gold_none": len(none_gold),
                # abstention as a classifier of "the paper does not contain it"
                "abstention_precision": round(sum(1 for r in abst if r["none_gold"]) / len(abst) * 100, 2) if abst else None,
                "abstention_recall": round(sum(1 for r in none_gold if r["abstained"]) / len(none_gold) * 100, 2) if none_gold else None,
                "note": ("Reference-free averages exclude abstentions; label_f1 is set F1 (label sets), "
                         "semantic F1 (text lists), 1/0 for abstentions vs a 'not in the paper' gold."),
            }

        answer_eval = None
        if judge_rows:
            judged = [r for r in judge_rows if r["correct"] is not None]

            def _acc(rows):
                return {"n": len(rows), "accuracy": round(sum(r["correct"] for r in rows) / len(rows) * 100, 2) if rows else None}
            by_type = {}
            for r in judged:
                by_type.setdefault(r["type"], []).append(r)
            none_gold = [r for r in judge_rows if r["none_gold"]]
            abst = [r for r in judge_rows if r["abstained"]]
            answer_eval = {
                **_acc(judged),
                "judge_errors": len(judge_rows) - len(judged),
                # without questions the pipeline cannot answer by design (e.g. about the bibliography, F58)
                "in_scope": _acc([r for r in judged if not r["out_of_scope"]]),
                "by_type": {k: _acc(v) for k, v in sorted(by_type.items())},
                "abstentions": len(abst),
                "gold_none": len(none_gold),
                "abstention_precision": round(sum(1 for r in abst if r["none_gold"]) / len(abst) * 100, 2) if abst else None,
                "abstention_recall": round(sum(1 for r in none_gold if r["abstained"]) / len(none_gold) * 100, 2) if none_gold else None,
                "judge_model": self.answer_judge.model_name,
                "note": "LLM judge vs the gold answer (Doc-Agent DocBench prompt); citations removed before judging.",
            }

        eval_summary = {
            "doc_id": doc_id,
            # the dataset named by the paper's questions (field "dataset"), for grouping in reports; None for
            # questions without it (reports then fall back to the paper ID). Never part of a prompt.
            "dataset": next((q.get("dataset") for q in (query_metadata or []) if isinstance(q, dict) and q.get("dataset")), None),
            "mode": "REFERENCE_BASED" if has_refs else "REFERENCE_FREE_EXPLORATION",
            "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "spatial_localization": spatial_metrics,
            "reference_free_evaluation": {
                "avg_grounding_rate": round(avg_ground_rate, 2),
                "avg_evidence_alignment": round(avg_evi_alignment, 2),
                "avg_faithfulness": round(sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0, 2),
                "avg_faithfulness_lenient": round(sum(faithfulness_lenient_scores) / len(faithfulness_lenient_scores) if faithfulness_lenient_scores else 0, 2),
                "avg_faithfulness_nli_only": round(sum(faithfulness_nli_only_scores) / len(faithfulness_nli_only_scores) if faithfulness_nli_only_scores else 0, 2),
                "avg_faithfulness_text": round(sum(faithfulness_text_scores) / len(faithfulness_text_scores) if faithfulness_text_scores else 0, 2),
                "avg_citation_f1": round(sum(citation_f1_scores) / len(citation_f1_scores) if citation_f1_scores else 0, 2),
                "avg_cmci": avg_cmci,
                "avg_cmci_v1": avg_cmci_v1,
                "cmci_coverage": cmci_coverage,
                "cmci_applicable_queries": len(cmci_scores),
                "query_scores": ref_free_scores
            },
            "reference_based_evaluation": ref_based,
            **({"label_evaluation": label_eval} if label_eval else {}),
            **({"answer_correctness": answer_eval} if answer_eval else {}),
            "modality_verification": {
                "accuracy_rate": round(mod_acc, 2),          # lenient: any expected modality cited
                "strict_coverage_rate": round(mod_cov, 2),   # strict: all expected modalities cited
                "no_citation_queries": sum(1 for m in modality_checks if m["status"] == "NO_CITATIONS"),
                "checks": modality_checks
            },
            "spatial_grounding_details": spatial_groundings,
            "models_used": kwargs.get("models_used", {}),
            "run_info": kwargs.get("run_info", {})
        }

        # ----------------------------------------------------------------------
        # Document Pipeline Trace Assembly
        # ----------------------------------------------------------------------
        modalities = manifest.get("modalities", {})
        extraction_summary = {
            "text": len(modalities.get("text", [])),
            "tables": len(modalities.get("tables", [])),
            "images": len(modalities.get("images", []))
        }

        cost_summary = tracker.get_summary()

        doc_trace = DocumentPipelineTrace(
            doc_id=doc_id,
            source_file=manifest.get("source_file", ""),
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            extraction_summary=extraction_summary,
            queries=query_traces,
            aggregate_metrics={
                "spatial_precision": spatial_metrics["retrieval_precision"],
                "modality_accuracy": round(mod_acc, 2),
                "evidence_alignment": round(avg_evi_alignment, 2),
                "avg_faithfulness": round(sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0, 2),
                "avg_faithfulness_lenient": round(sum(faithfulness_lenient_scores) / len(faithfulness_lenient_scores) if faithfulness_lenient_scores else 0, 2),
                "avg_faithfulness_nli_only": round(sum(faithfulness_nli_only_scores) / len(faithfulness_nli_only_scores) if faithfulness_nli_only_scores else 0, 2),
                "avg_faithfulness_text": round(sum(faithfulness_text_scores) / len(faithfulness_text_scores) if faithfulness_text_scores else 0, 2),
                "avg_citation_f1": round(sum(citation_f1_scores) / len(citation_f1_scores) if citation_f1_scores else 0, 2),
                "avg_cmci": avg_cmci,
                "avg_cmci_v1": avg_cmci_v1,
                "cmci_coverage": cmci_coverage
            },
            cost_summary={
                "total_cost_usd": cost_summary.get("total_cost_usd", 0.0),      # nominal (incl. cache hits)
                "billed_cost_usd": cost_summary.get("billed_cost_usd", 0.0),    # actually sent this run
                "cached_api_calls": cost_summary.get("cached_api_calls", 0),
                "total_tokens": cost_summary.get("total_tokens", 0),
                "total_api_calls": cost_summary.get("total_api_calls", 0),
                "prompt_tokens": cost_summary.get("prompt_tokens", 0),
                "completion_tokens": cost_summary.get("completion_tokens", 0),
                "by_stage": cost_summary.get("by_stage", {}),
                "by_model": cost_summary.get("by_model", {})
            }
        )

        eval_summary["cost_summary"] = doc_trace.cost_summary

        self._save_reports(doc_id, eval_summary, doc_trace, manifest_path=manifest_path)
        return eval_summary

    def _save_reports(self, doc_id: str, summary: dict, trace: DocumentPipelineTrace, manifest_path: str = None):
        folder = os.path.join(self.base_report_dir, f"eval_{doc_id}")
        os.makedirs(folder, exist_ok=True)

        # 0. The extraction this run was scored against. Evidence IDs are not stable across
        #    re-extractions (finding F54), so re-scoring or judging a run later must use this copy.
        if manifest_path and os.path.exists(manifest_path):
            import shutil
            shutil.copyfile(manifest_path, os.path.join(folder, "extracted_manifest.json"))

        # 1. Save standard JSON summary for master dashboard
        with open(os.path.join(folder, "eval_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # 2. Save complete granular pipeline trace JSON
        ReportRenderer.save_pipeline_trace(trace, folder)

        # 3. Render comprehensive visual HTML report
        ReportRenderer.render_html_report(trace, os.path.join(folder, "report.html"))