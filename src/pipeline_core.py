"""
Pipeline core: the single implementation of the per-document verification loop.

    Stage 1 (extract, optional figure verbalization) -> Stage 3 (reason)
    -> Stage 4 (audit, retry with feedback) -> Stage 2 (ground & evaluate)

Used by the CLI (evaluate_multi_papers.py), the Streamlit runner (pipeline_runner.py)
and the MCP pipeline server, so every entry point produces comparable results.
"""
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

AUDIT_MODES = ("llm", "agentic", "none")
REASONER_MODES = ("batch", "agentic", "hybrid", "routed")
DEFAULT_REASONING_MODEL = "z-ai/glm-5.3-flash"
DEFAULT_AUDITOR_MODEL = "google/gemini-3.8-flash"
# Default configuration, shared by the CLI and the UI (UI = CLI). Chosen on the dev set (THESIS_NOTEBOOK
# C0-C2, 2026-10-12/13): routed answering + per-answer judge deciding in one call was the most accurate
# on DocBench, best or near-best on verifiability, and the cheapest on all three datasets.
DEFAULT_REASONER_MODE = "routed"
DEFAULT_REASONER_TOOL_BUDGET = 4
DEFAULT_AUDIT_MODE = "agentic"
DEFAULT_JUDGE_TOOL_BUDGET = 0
DEFAULT_VERBALIZE_FIGURES = True
DEFAULT_SEE_EVIDENCE = True          # agents SEE figure/table images (reasoner: view tools; judge: cited images)
DEFAULT_MAX_RETRIES = 2


# The six model roles. Defaults are evidence-based (accuracy against human labels, cost, speed);
# every role can be changed in every mode of execution: CLI flag, UI selection, MCP option, .env.
# Precedence: explicit choice > environment (.env) > default.
MODEL_ROLES = {
    "vision_model": {"label": "Figure descriptions (Stage 1)", "env": "VISION_LLM_MODEL",
                     "flag": "--vision-model"},
    "reasoning_model": {"label": "Answering (Stage 3), incl. the agent's looks at images", "env": "REASONING_LLM_MODEL",
                        "flag": "--reasoning-model"},
    "auditor_model": {"label": "Judge (Stage 4), incl. seeing cited images", "env": "AUDITOR_LLM_MODEL",
                      "flag": "--auditor-model"},
    "answer_judge_model": {"label": "Correctness judge (evaluation, free-text gold answers)", "env": "ANSWER_JUDGE_MODEL",
                           "flag": "--answer-judge-model"},
    "visual_support_model": {"label": "Image check of faithfulness (evaluation)", "env": "VISUAL_SUPPORT_MODEL",
                             "flag": "--visual-support-model"},
    "cmci_model": {"label": "CMCI conflict check (evaluation)", "env": "CMCI_JUDGE_MODEL", "flag": "--cmci-model"},
}


def default_models() -> dict:
    """Each role's model from the environment (.env) or the evidence-based default."""
    from config import config
    return {"vision_model": config.llm.vision_model,
            "reasoning_model": os.getenv("REASONING_LLM_MODEL") or DEFAULT_REASONING_MODEL,
            "auditor_model": os.getenv("AUDITOR_LLM_MODEL") or DEFAULT_AUDITOR_MODEL,
            "answer_judge_model": config.evaluation.answer_judge_model,
            "visual_support_model": config.evaluation.visual_support_model,
            "cmci_model": config.evaluation.cmci_judge_model}


def resolve_models(overrides: Optional[dict] = None) -> dict:
    """The model of every role for one run: explicit choices (CLI / UI / MCP) override the environment,
    which overrides the defaults. Empty choices are ignored. Recorded in every run's configuration."""
    from src.utils.cost_tracker import normalize_model_name
    models = default_models()
    for role, value in (overrides or {}).items():
        if role in models and value and str(value).strip():
            models[role] = str(value).strip()
    return {role: normalize_model_name(m) for role, m in models.items()}


def build_evaluator(base_report_dir: str, models: Optional[dict] = None, **kwargs):
    """Stage 2 evaluator with the evaluation models of `models` (resolve_models)."""
    from src.stage2_evaluation.evaluator import Stage2Evaluator
    m = models or resolve_models()
    return Stage2Evaluator(base_report_dir=base_report_dir, answer_judge_model=m["answer_judge_model"],
                           visual_support_model=m["visual_support_model"], cmci_model=m["cmci_model"], **kwargs)


def build_reasoner(mode: str = "batch", model_name: str = None, tool_budget: int = 4,
                   see_evidence: bool = DEFAULT_SEE_EVIDENCE):
    """Stage 3 answerer: 'batch' (one prompt for all questions), 'agentic' (one question at a time with
    tools), 'hybrid' (batch, agent for 'not found'), 'routed' (document-level and figure questions to
    the agent, the rest batch). Shared by the CLI and the UI runner, so both build the same pipeline."""
    if mode not in REASONER_MODES:
        raise ValueError(f"reasoner mode must be one of {REASONER_MODES}")
    if mode == "agentic":
        from src.stage3_reasoning.agentic_reasoner import AgenticReasoner
        return AgenticReasoner(model_name=model_name, max_tool_calls=tool_budget, see_evidence=see_evidence)
    if mode in ("hybrid", "routed"):
        from src.stage3_reasoning.hybrid_reasoner import HybridReasoner
        return HybridReasoner(model_name=model_name, max_tool_calls=tool_budget, route_by_question=mode == "routed",
                              see_evidence=see_evidence)
    from src.stage3_reasoning.reasoning_agent import ReasoningAgent
    return ReasoningAgent(model_name=model_name)


def build_auditor(audit_mode: str = "llm", model_name: str = None, tool_budget: int = 4,
                  see_evidence: bool = DEFAULT_SEE_EVIDENCE):
    """Stage 4 judge: 'llm' one-shot batch judge, 'agentic' per-answer judge (tool_budget search/get
    calls; 0 = one call per answer), 'none' -> None."""
    if audit_mode == "none":
        return None
    if audit_mode == "agentic":
        from src.stage4_consistency.agentic_judge import AgenticJudge
        return AgenticJudge(model_name=model_name, max_tool_calls=tool_budget, see_evidence=see_evidence)
    from src.stage4_consistency.consistency_agent import ConsistencyAuditor
    return ConsistencyAuditor(model_name=model_name) if model_name else ConsistencyAuditor()

# v1 (until Oct 16): written for empirical ML papers; kept so earlier runs can be re-scored
UNIVERSAL_QUERIES_V1 = [
    {"query_id": "q1_methodology_models", "question": "What primary methodology, model architecture, or baseline systems are evaluated in the document, and what empirical advantages are claimed?"},
    {"query_id": "q2_quantitative_metrics", "question": "What key empirical metrics, numerical values, and standard deviations are reported across the tables or text? Retain exact numerical values."},
    {"query_id": "q3_visual_trends", "question": "What workflows, visual trends, or pipeline architectures are depicted across the figures?"},
    {"query_id": "q4_multimodal_crosscheck", "question": "Identify any numbers, metrics, or claims that are stated in the narrative text and also appear in the tables or figures. Do they match exactly, or are there scoping differences?"},
    {"query_id": "q5_experimental_setup", "question": "What specific datasets, sample sizes, benchmark splits, or hardware configurations are used to generate the reported results?"},
    {"query_id": "q6_limitations_ablations", "question": "What failure cases, ablation studies, or structural limitations are acknowledged regarding the presented approach or data?"},
]

# General questions for documents without benchmark questions (and with --include-universal).
# v2 (Oct 16; brevity and G2 verbatim quote added after the pilot): domain-neutral (papers, reports, laws, news), one kind of evidence per question, "if present"
# with "Not found in the document" otherwise, narrow answers; the answering model answers, the judge and
# CMCI check. "route": "agent" sends a question to the tool-using agent regardless of its wording.
DEFAULT_UNIVERSAL_QUERIES = [
    {"query_id": "g1_main_claim", "expected_modality": "text",
     "question": "What is the main purpose or main claim of this document? Answer briefly, in two or three short sentences."},
    {"query_id": "g2_source_date", "expected_modality": "text", "route": "agent",
     "question": "Who wrote or issued the document, and when? Quote the exact words of the document that state this."},
    {"query_id": "g3_basis", "expected_modality": "text",
     "question": "On what data, sources or methods does the document base its claims (for example experiments, "
                 "datasets, surveys, interviews, legal provisions or financial statements)? Answer briefly, in at most three sentences."},
    {"query_id": "g4_key_table_values", "expected_modality": "table",
     "question": "If the document contains tables, what are the two or three most important values they report? "
                 "Copy each value exactly, with what it refers to. Otherwise answer \"Not found in the document.\""},
    {"query_id": "g5_key_figure", "expected_modality": "image", "route": "agent",
     "question": "If the document contains figures or charts, what does the most important one show? Name its labels, "
                 "values or trend as shown. Otherwise answer \"Not found in the document.\""},
    {"query_id": "g6_crossmodal_result", "expected_modality": "multi",
     "question": "Name at least one quantitative result that the document states both in its text and in a table or "
                 "figure, and cite both places. Otherwise answer \"Not found in the document.\""},
    {"query_id": "g7_limitations", "expected_modality": "text",
     "question": "What limitations, conditions, exceptions or uncertainties does the document state about its claims? "
                 "Answer briefly, in at most three sentences."},
    {"query_id": "g8_comparison", "expected_modality": "text",
     "question": "What does the document compare (for example methods, groups, years or options), and what is the result "
                 "of the comparison? Answer briefly, in at most three sentences, and copy any numbers exactly. "
                 "Otherwise answer \"Not found in the document.\""},
]


@dataclass
class DocumentRunResult:
    doc_id: str
    manifest_path: str
    status: str                      # PASS | FAIL (audit never passed) | AUDIT_ERROR | NO_AUDIT | ERROR | STOPPED
    attempts: int = 0
    candidate: Optional[dict] = None
    audit: Optional[dict] = None
    audit_history: list = field(default_factory=list)   # per attempt: {"attempt", "status", "n_contradictions"}
    summary: Optional[dict] = None   # Stage 2 evaluation summary
    error: Optional[str] = None


def ensure_manifest(file_path: str, extractor=None, verbalize_figures: bool = False,
                    log: Callable[[str], None] = print, base_dir: str = "data/extracted_modalities",
                    vision_model: Optional[str] = None) -> tuple[str, str]:
    """Returns (doc_id, manifest_path), extracting the file only if no manifest exists yet.
    With `verbalize_figures`, figures without a vision description get one (cached)."""
    doc_id = os.path.splitext(os.path.basename(file_path))[0]
    manifest_path = os.path.join(base_dir, doc_id, "extracted_manifest.json")
    if os.path.exists(manifest_path):
        log(f"  Stage 1: reusing extraction manifest {manifest_path}")
    else:
        log(f"  Stage 1: extracting text, tables, figures from {os.path.basename(file_path)}")
        if extractor is None:
            from src.stage1_extraction.extractor import ModalityExtractorEngine
            extractor = ModalityExtractorEngine(base_output_dir=base_dir)
        manifest = extractor.process_file(file_path)
        manifest["doc_id"] = doc_id
        os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
    # A file without any readable content (empty, damaged, or a scan without a text layer) fails here,
    # before any API call: otherwise every question would be "answered" about nothing (found Oct 18)
    with open(manifest_path, encoding="utf-8") as f:
        mods = json.load(f).get("modalities", {})
    if not any(mods.get(k) for k in ("text", "tables", "images")):
        raise ValueError("no readable content: no text, tables or figures could be extracted (empty or damaged "
                         "file, or a scanned PDF without a text layer)")
    if verbalize_figures:
        from src.stage1_extraction.figure_verbalizer import enrich_manifest_figures
        parser = None
        if vision_model:
            from src.stage2_evaluation.vision_llm_sidecar import VisionSidecarParser
            parser = VisionSidecarParser(model_name=vision_model)
        counts = enrich_manifest_figures(manifest_path, parser=parser)
        log(f"  Stage 1: figure verbalization {counts}")
    return doc_id, manifest_path


def resolve_doc_queries(doc_id: str, query_bank: dict, universal_queries: Optional[list] = None,
                        include_universal_with_benchmark: bool = False) -> list[dict]:
    """Query set for a document: its benchmark queries if any, else the universal queries.
    With `include_universal_with_benchmark`, universal queries are added in front of the
    benchmark queries (IDs de-duplicated)."""
    universal = list(universal_queries or query_bank.get("_universal_queries") or DEFAULT_UNIVERSAL_QUERIES)
    benchmark = [q for q in query_bank.get(doc_id, []) if q not in universal]
    if not benchmark:
        return universal
    if not include_universal_with_benchmark:
        return list(benchmark)
    queries, seen = list(universal), {q.get("query_id") for q in universal}
    for q in benchmark:
        qid = q.get("query_id") or f"doc_q{len(seen) + 1}"
        if qid in seen:
            qid = f"{doc_id}::{qid}"
        queries.append({**q, "query_id": qid})
        seen.add(qid)
    return queries


CUSTOM_ONLY = "Custom Queries Only (Override Benchmark)"
CUSTOM_ADD = "Add Custom Queries (Combine with Benchmark)"


def question_key(text: str) -> str:
    """Wording key of a question for spotting repeats: lower case, single spaces, no final punctuation."""
    import re
    return re.sub(r"\s+", " ", str(text or "")).strip().lower().rstrip(" ?.!:;")


SOURCE_LABEL = {"standard": "the dataset/general questions", "all": "your questions for all papers",
                "paper": "this paper's own questions"}


def compose_doc_queries(doc_id, doc_benchmark, query_source, user_custom_queries, paper_specific_queries,
                        paper_only=(), skipped=None):
    """The questions one paper gets in a UI run, as [(query, source)] with source in
    'standard' (dataset or general questions), 'all' (your questions for all papers), 'paper' (for this
    paper). Shared by the UI runner, the CLI (--question-plan) and the New run page's preview, so the
    preview is what runs and UI and CLI ask the same questions.
    1. standard questions (dataset questions if any, else the general questions; resolved by the caller)
    2. your questions for all papers: added, or instead of the standard questions
    3. questions for this paper: added; for papers marked 'only these questions' they replace 1 and 2
    Your own questions (2, 3) that repeat a question already in the list (same wording, ignoring case,
    spaces and final punctuation) are skipped and reported in `skipped` as (question, source, where it
    already is). The standard questions are never changed."""
    out = [(q, "standard") for q in doc_benchmark]
    existing_ids = {q.get("query_id") for q in doc_benchmark}
    seen = {question_key(q.get("question")): "standard" for q in doc_benchmark}

    def repeat(q, src):
        key = question_key(q.get("question"))
        if key in seen:
            if skipped is not None:
                skipped.append((q, src, seen[key]))
            return True
        seen[key] = src
        return False

    if query_source == CUSTOM_ONLY and user_custom_queries:
        out, existing_ids, seen = [], set(), {}
        for cq in user_custom_queries:
            if not repeat(cq, "all"):
                out.append((cq, "all"))
                existing_ids.add(cq.get("query_id"))
    elif query_source == CUSTOM_ADD and user_custom_queries:
        for cq in user_custom_queries:
            if repeat(cq, "all"):
                continue
            raw_id = cq.get("query_id")
            if raw_id not in existing_ids:
                out.append((cq, "all"))
                existing_ids.add(raw_id)
            else:
                unique_id = f"{doc_id}::{raw_id}"
                out.append(({**cq, "query_id": unique_id}, "all"))
                existing_ids.add(unique_id)
    targeted = paper_specific_queries.get(doc_id, [])
    if doc_id in set(paper_only) and targeted:
        out, existing_ids, seen = [], set(), {}
    for tq in targeted:
        if repeat(tq, "paper"):
            continue
        raw_id = tq.get("query_id", f"target_q{len(existing_ids)+1}")
        namespaced_id = f"{doc_id}::{raw_id}"
        if namespaced_id not in existing_ids and raw_id not in existing_ids:
            out.append(({**tq, "query_id": namespaced_id}, "paper"))
            existing_ids.add(namespaced_id)
        else:
            suffixed_id = f"{doc_id}::{raw_id}_{len(existing_ids)+1}"
            out.append(({**tq, "query_id": suffixed_id}, "paper"))
            existing_ids.add(suffixed_id)
    return out


def _merge_candidates(previous: Optional[dict], new: dict, queries: list[dict]) -> dict:
    """Answers of a retry replace only the answers of the questions that were asked again."""
    if not previous:
        return new
    by_id = {r.get("query_id"): r for r in previous.get("batch_responses", []) or []}
    for r in new.get("batch_responses", []) or []:
        by_id[r.get("query_id")] = r
    order = [q.get("query_id") for q in queries]
    merged = [by_id[q] for q in order if q in by_id] + [r for qid, r in by_id.items() if qid not in order]
    return {**previous, **{k: v for k, v in new.items() if k != "batch_responses"}, "batch_responses": merged}


def run_document(
    doc_id: str,
    manifest_path: str,
    queries: list[dict],
    reasoning_agent,
    evaluator,
    auditor=None,
    audit_mode: str = "llm",
    max_retries: int = 2,
    log: Callable[[str], None] = print,
    should_stop: Optional[Callable[[], bool]] = None,
    progress_callback: Optional[Callable] = None,
    models_used: Optional[dict] = None,
) -> DocumentRunResult:
    """Reason -> (audit -> retry with feedback)* -> evaluate, for one document.

    audit_mode='llm' (one-shot judge, ConsistencyAuditor) or 'agentic' (AgenticJudge): up to
    `max_retries` reasoning attempts; each is audited, and on FAIL only the failed questions are
    asked again with the judge's feedback (answers that passed are kept). The last candidate is
    always evaluated.
    audit_mode='none': one reasoning attempt, no audit (ablation baseline). Because
    reasoning is deterministic and cached, this equals attempt 1 of the judged modes.
    """
    if audit_mode not in AUDIT_MODES:
        raise ValueError(f"audit_mode must be one of {AUDIT_MODES}")
    if audit_mode != "none" and auditor is None:
        raise ValueError(f"audit_mode='{audit_mode}' requires an auditor")

    result = DocumentRunResult(doc_id=doc_id, manifest_path=manifest_path, status="ERROR")
    stopped = lambda: bool(should_stop and should_stop())
    attempts_allowed = 1 if audit_mode == "none" else max(1, max_retries)
    feedback = None
    to_ask = list(queries)

    for attempt in range(1, attempts_allowed + 1):
        if stopped():
            result.status = "STOPPED"
            break
        result.attempts = attempt
        try:
            log(f"  Attempt {attempt}/{attempts_allowed}: Stage 3 reasoning ({len(to_ask)} queries)")
            new_candidate = reasoning_agent.run_multi_query(to_ask, manifest_path, feedback=feedback)
            result.candidate = _merge_candidates(result.candidate, new_candidate, queries)
            if audit_mode == "none":
                result.status = "NO_AUDIT"
                break
            log(f"  Attempt {attempt}/{attempts_allowed}: Stage 4 consistency audit ({audit_mode})")
            result.audit = auditor.audit_batch(result.candidate, manifest_path, queries=queries)
            status = result.audit.get("overall_status", "FAIL")
            result.audit_history.append({
                "attempt": attempt,
                "status": status,
                "n_contradictions": len(result.audit.get("contradictions_found", []) or []),
                # Full judge output of this attempt (verdicts, issues, conflicts, feedback), so the
                # auditor's decisions are as inspectable in the report as the reasoner's answers
                "audit": {k: v for k, v in result.audit.items() if k != "usage"},
            })
            if status == "PASS":
                result.status = "PASS"
                log(f"  Attempt {attempt}: audit PASSED")
                break
            if status == "AUDIT_ERROR":
                # The auditor failed, not the answers: no critique to feed back, no retry
                result.status = "AUDIT_ERROR"
                log(f"  Attempt {attempt}: audit could not be completed ({result.audit.get('error')})")
                break
            result.status = "FAIL"
            feedback = result.audit
            # Ask again only the questions whose answers failed (all, if the judge gives no
            # per-question verdicts); answers that passed are kept unchanged
            failed_ids = {p.get("query_id") for p in result.audit.get("per_query_audit") or []
                          if p.get("status") == "FAIL"}
            to_ask = [q for q in queries if q.get("query_id") in failed_ids] or list(queries)
            log(f"  Attempt {attempt}: audit FAILED ({len(failed_ids) or 'all'} answer(s)), "
                f"feeding critique back to the reasoner")
        except Exception as e:
            from src.utils.llm_client import raise_if_fatal
            raise_if_fatal(e)   # key/credit problems stop the run (F60)
            result.error = str(e)
            log(f"  Attempt {attempt} error: {e}")
            if attempt < attempts_allowed:
                time.sleep(2)

    if result.candidate and result.candidate.get("batch_responses") and result.status != "STOPPED":
        log("  Stage 2: grounding and evaluation")
        try:
            result.summary = evaluator.evaluate_document(
                doc_id=doc_id,
                batch_responses=result.candidate.get("batch_responses", []),
                query_metadata=queries,
                manifest_path=manifest_path,
                audit_results=result.audit,
                progress_callback=progress_callback,
                should_stop_callback=should_stop,
                models_used=models_used or {},
                run_info={
                    "audit_mode": audit_mode,
                    "final_status": result.status,
                    "attempts": result.attempts,
                    "audit_history": result.audit_history,
                },
            )
        except Exception as e:
            from src.utils.llm_client import raise_if_fatal
            raise_if_fatal(e)
            result.error = f"Stage 2 evaluation failed: {e}"
            log(f"  {result.error}")
    elif result.status != "STOPPED" and result.error is None:
        result.error = "Reasoning produced no responses"

    if result.summary is None and result.status not in ("STOPPED",):
        result.status = "ERROR" if result.error else result.status
    return result
