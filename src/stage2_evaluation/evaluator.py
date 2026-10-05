import os
import json
import logging
from datetime import datetime
from src.stage2_evaluation.grounder import SpatialGrounder
from src.stage2_evaluation.evaluation_metrics import (
    run_track_1_em,
    run_track_2_token_f1,
    run_track_3_semantic_f1,
    compute_neural_similarity,
    compute_reference_free_grounding,
    compute_nli_faithfulness,
    compute_citation_quality,
    compute_cross_modal_conflict_index,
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

    def __init__(self, base_report_dir: str = "reports/Stage_2_Reports", output_dir: str = None):
        self.base_report_dir = output_dir or base_report_dir
        os.makedirs(self.base_report_dir, exist_ok=True)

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
        citation_f1_scores = []
        cmci_scores = []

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

            # 3. Reference-Free Faithfulness against cited evidence
            rf_score = compute_reference_free_grounding(pred_answer, citations)
            ref_free_scores.append({"query_id": q_id, **rf_score})

            # 3b. NLI Faithfulness (new metric)
            evidence_chunks = [normalize_text(c.get("raw_content", "")) for c in citations if c.get("status") == "GROUNDED" and c.get("raw_content")]
            nli_result = compute_nli_faithfulness(pred_answer, evidence_chunks)
            faithfulness_scores.append(nli_result["faithfulness_score"])
            
            # 3c. Citation Quality (ALCE-style)
            citation_quality = compute_citation_quality(pred_answer, citations)
            citation_f1_scores.append(citation_quality["citation_f1"])
            
            # 3d. Cross-Modal Conflict Index (CMCI)
            cmci_result = compute_cross_modal_conflict_index(pred_answer, citations)
            cmci_scores.append(cmci_result["cmci_score"])

            # 4. Per-Query Metrics
            per_query_metrics = {
                "grounding_rate": f"{rf_score['grounding_rate']}%",
                "evidence_alignment": f"{rf_score['evidence_alignment_score']}%",
                "grounding_status": rf_score["status"],
                "faithfulness_score": f"{nli_result['faithfulness_score']}%",
                "faithfulness_status": nli_result["status"],
                "contradiction_rate": f"{nli_result['contradiction_rate']}%",
                "citation_precision": f"{citation_quality['citation_precision']}%",
                "citation_recall": f"{citation_quality['citation_recall']}%",
                "citation_f1": f"{citation_quality['citation_f1']}%",
                "cmci_score": f"{cmci_result['cmci_score']}%",
                "cmci_status": cmci_result["status"]
            }

            q_cost_info = cost_breakdown.get("by_query", {}).get(q_id, {})
            if q_cost_info:
                per_query_metrics["query_cost"] = f"${q_cost_info.get('cost_usd', 0.0):.5f}"
                per_query_metrics["query_tokens"] = f"{q_cost_info.get('total_tokens', 0):,}"

            if gold_ans:
                reference_texts.append(gold_ans)
                em_result = run_track_1_em([pred_answer], [gold_ans])
                tok_f1 = run_track_2_token_f1([pred_answer], [gold_ans])
                sem_f1 = run_track_3_semantic_f1([pred_answer], [gold_ans])
                neural_sim = compute_neural_similarity([pred_answer], [gold_ans], compute_bertscore=False)

                per_query_metrics.update({
                    "exact_match": em_result,
                    "token_f1": tok_f1["f1_score"],
                    "semantic_f1": sem_f1["f1_score"],
                    "neural_similarity": f"{neural_sim['cosine_similarity']}%"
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
                metrics=per_query_metrics
            ))

        # ----------------------------------------------------------------------
        # Aggregated Metrics Calculation
        # ----------------------------------------------------------------------
        spatial_metrics = grounder.compute_spatial_precision(all_resolved_citations)
        correct_mods = sum(1 for m in modality_checks if m["status"] == "CORRECT")
        mod_acc = (correct_mods / len(modality_checks) * 100.0) if modality_checks else 100.0

        avg_ground_rate = sum(r["grounding_rate"] for r in ref_free_scores) / len(ref_free_scores) if ref_free_scores else 0.0
        avg_evi_alignment = sum(r["evidence_alignment_score"] for r in ref_free_scores) / len(ref_free_scores) if ref_free_scores else 0.0

        has_refs = len(reference_texts) > 0
        ref_based = {
            "track_1_exact_match": run_track_1_em(extracted_texts, reference_texts) if has_refs else "N/A (Reference-Free)",
            "track_2_token_f1": run_track_2_token_f1(extracted_texts, reference_texts) if has_refs else {"f1_score": "N/A"},
            "track_3_semantic_f1": run_track_3_semantic_f1(extracted_texts, reference_texts) if has_refs else {"f1_score": "N/A", "quality": "N/A"},
            "track_4_neural": compute_neural_similarity(extracted_texts, reference_texts) if has_refs else {"cosine_similarity": "N/A", "bertscore_f1": "N/A"}
        }

        eval_summary = {
            "doc_id": doc_id,
            "mode": "REFERENCE_BASED" if has_refs else "REFERENCE_FREE_EXPLORATION",
            "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "spatial_localization": spatial_metrics,
            "reference_free_evaluation": {
                "avg_grounding_rate": round(avg_ground_rate, 2),
                "avg_evidence_alignment": round(avg_evi_alignment, 2),
                "avg_faithfulness": round(sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0, 2),
                "avg_citation_f1": round(sum(citation_f1_scores) / len(citation_f1_scores) if citation_f1_scores else 0, 2),
                "avg_cmci": round(sum(cmci_scores) / len(cmci_scores) if cmci_scores else 0, 2),
                "query_scores": ref_free_scores
            },
            "reference_based_evaluation": ref_based,
            "modality_verification": {
                "accuracy_rate": round(mod_acc, 2),
                "checks": modality_checks
            },
            "spatial_grounding_details": spatial_groundings,
            "models_used": kwargs.get("models_used", {})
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
                "avg_citation_f1": round(sum(citation_f1_scores) / len(citation_f1_scores) if citation_f1_scores else 0, 2),
                "avg_cmci": round(sum(cmci_scores) / len(cmci_scores) if cmci_scores else 0, 2)
            },
            cost_summary={
                "total_cost_usd": cost_summary.get("total_cost_usd", 0.0),
                "total_tokens": cost_summary.get("total_tokens", 0),
                "total_api_calls": cost_summary.get("total_api_calls", 0),
                "prompt_tokens": cost_summary.get("prompt_tokens", 0),
                "completion_tokens": cost_summary.get("completion_tokens", 0),
                "by_stage": cost_summary.get("by_stage", {}),
                "by_model": cost_summary.get("by_model", {})
            }
        )

        eval_summary["cost_summary"] = doc_trace.cost_summary

        self._save_reports(doc_id, eval_summary, doc_trace)
        return eval_summary

    def _save_reports(self, doc_id: str, summary: dict, trace: DocumentPipelineTrace):
        folder = os.path.join(self.base_report_dir, f"eval_{doc_id}")
        os.makedirs(folder, exist_ok=True)

        # 1. Save standard JSON summary for master dashboard
        with open(os.path.join(folder, "eval_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # 2. Save complete granular pipeline trace JSON
        ReportRenderer.save_pipeline_trace(trace, folder)

        # 3. Render comprehensive visual HTML report
        ReportRenderer.render_html_report(trace, os.path.join(folder, "report.html"))