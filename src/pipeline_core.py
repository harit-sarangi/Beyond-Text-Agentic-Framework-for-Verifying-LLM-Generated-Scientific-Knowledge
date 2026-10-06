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

AUDIT_MODES = ("llm", "none")

DEFAULT_UNIVERSAL_QUERIES = [
    {"query_id": "q1_methodology_models", "question": "What primary methodology, model architecture, or baseline systems are evaluated in the document, and what empirical advantages are claimed?"},
    {"query_id": "q2_quantitative_metrics", "question": "What key empirical metrics, numerical values, and standard deviations are reported across the tables or text? Retain exact numerical values."},
    {"query_id": "q3_visual_trends", "question": "What workflows, visual trends, or pipeline architectures are depicted across the figures?"},
    {"query_id": "q4_multimodal_crosscheck", "question": "Identify any numbers, metrics, or claims that are stated in the narrative text and also appear in the tables or figures. Do they match exactly, or are there scoping differences?"},
    {"query_id": "q5_experimental_setup", "question": "What specific datasets, sample sizes, benchmark splits, or hardware configurations are used to generate the reported results?"},
    {"query_id": "q6_limitations_ablations", "question": "What failure cases, ablation studies, or structural limitations are acknowledged regarding the presented approach or data?"},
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
                    log: Callable[[str], None] = print, base_dir: str = "data/extracted_modalities") -> tuple[str, str]:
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
    if verbalize_figures:
        from src.stage1_extraction.figure_verbalizer import enrich_manifest_figures
        counts = enrich_manifest_figures(manifest_path)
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

    audit_mode='llm': up to `max_retries` reasoning attempts; each is audited and a FAIL
    feeds the audit back to the reasoner. The last candidate is always evaluated.
    audit_mode='none': one reasoning attempt, no audit (ablation baseline). Because
    reasoning is deterministic and cached, this equals attempt 1 of the 'llm' mode.
    """
    if audit_mode not in AUDIT_MODES:
        raise ValueError(f"audit_mode must be one of {AUDIT_MODES}")
    if audit_mode == "llm" and auditor is None:
        raise ValueError("audit_mode='llm' requires an auditor")

    result = DocumentRunResult(doc_id=doc_id, manifest_path=manifest_path, status="ERROR")
    stopped = lambda: bool(should_stop and should_stop())
    attempts_allowed = 1 if audit_mode == "none" else max(1, max_retries)
    feedback = None

    for attempt in range(1, attempts_allowed + 1):
        if stopped():
            result.status = "STOPPED"
            break
        result.attempts = attempt
        try:
            log(f"  Attempt {attempt}/{attempts_allowed}: Stage 3 reasoning ({len(queries)} queries)")
            result.candidate = reasoning_agent.run_multi_query(queries, manifest_path, feedback=feedback)
            if audit_mode == "none":
                result.status = "NO_AUDIT"
                break
            log(f"  Attempt {attempt}/{attempts_allowed}: Stage 4 consistency audit")
            result.audit = auditor.audit_batch(result.candidate, manifest_path)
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
            log(f"  Attempt {attempt}: audit FAILED, feeding critique back to the reasoner")
        except Exception as e:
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
            result.error = f"Stage 2 evaluation failed: {e}"
            log(f"  {result.error}")
    elif result.status != "STOPPED" and result.error is None:
        result.error = "Reasoning produced no responses"

    if result.summary is None and result.status not in ("STOPPED",):
        result.status = "ERROR" if result.error else result.status
    return result
