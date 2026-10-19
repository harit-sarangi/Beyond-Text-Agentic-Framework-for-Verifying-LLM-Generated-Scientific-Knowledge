"""
MCP pipeline server ("thesis-pipeline"): the verification pipeline as tools for external agents.

Same engine and defaults as the CLI and the UI (src/pipeline_core.py): routed answering, per-answer
judge deciding in one call, figures described by the vision model. Tools that call LLMs cost API
money; each result reports its cost, and full runs are recorded in the cost ledger.

  extract_document   Stage 1: PDF/DOCX -> text blocks, tables, figures with evidence IDs
  answer_questions   Stage 3: answers with cited evidence IDs (routed / batch / agentic / hybrid)
  verify_answer      Stage 4: judge ONE answer (any author, e.g. the calling agent) against the paper
  evaluate_answers   Stage 2: metrics (faithfulness, citations, CMCI; reference-based if gold given)
  run_full_pipeline  all stages with judge feedback retries, report folder, cost ledger entry

Typed arguments, structured results. The pipeline's progress output goes to stderr, because stdout
carries the MCP protocol (stdio transport).

    python -m mcp_servers.pipeline_server        (stdio transport)
"""
import contextlib
import functools
import os
import sys
import time
from datetime import datetime
from typing import Optional

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from fastmcp import FastMCP  # noqa: E402

from src import pipeline_core as core  # noqa: E402

mcp = FastMCP(
    "PipelineServer",
    instructions=(
        "Verification pipeline for scientific papers. extract_document once per file, then answer_questions "
        "and/or verify_answer (judge an answer you wrote yourself against the paper, with its cited evidence IDs). "
        "These tools call LLMs and cost money; results include their cost. run_full_pipeline runs everything."),
)
EXTRACTED = "data/extracted_modalities"


def _quiet(fn):
    """Runs a tool with print output redirected to stderr (stdout is the MCP channel) and adds its cost."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        from src.utils.cost_tracker import tracker
        from src.utils.llm_client import FatalAPIError
        tracker.reset()
        t0 = time.time()
        with contextlib.redirect_stdout(sys.stderr):
            try:
                out = fn(*args, **kwargs)
            except FatalAPIError as e:
                out = {"error": f"API refused the call (key limit or credits): {e}", "status": "STOPPED"}
            except Exception as e:
                out = {"error": f"{type(e).__name__}: {e}", "status": "FAILED"}
        if isinstance(out, dict):
            out.setdefault("cost", {"billed_usd": round(tracker.billed_cost_usd, 6),
                                    "nominal_usd": round(tracker.total_cost_usd, 6),
                                    "seconds": round(time.time() - t0, 1)})
        return out
    return wrapper


def _manifest_path(doc_id: str) -> Optional[str]:
    p = os.path.join(EXTRACTED, doc_id, "extracted_manifest.json")
    return p if os.path.exists(p) else None


def _queries(questions: list[str], prefix: str = "mcp_q") -> list[dict]:
    return [{"query_id": f"{prefix}{i}", "question": q.strip(), "expected_modality": "multi"}
            for i, q in enumerate(questions, 1) if q and q.strip()]


# ------------------------------------------------------------------ Stage 1
@mcp.tool()
@_quiet
def extract_document(file_path: str, describe_figures: bool = core.DEFAULT_VERBALIZE_FIGURES,
                     vision_model: Optional[str] = None) -> dict:
    """Stage 1: extract text blocks, tables and figures (with evidence IDs and page positions) from a
    PDF or DOCX file; reuses an existing extraction. describe_figures adds a vision-model description
    per figure (one cached call each). vision_model: any OpenRouter model ID (default: configured)."""
    if not os.path.exists(file_path):
        return {"error": f"File not found: {file_path}", "status": "FAILED"}
    doc_id, manifest_path = core.ensure_manifest(file_path, verbalize_figures=describe_figures,
                                                 vision_model=core.resolve_models({"vision_model": vision_model})["vision_model"],
                                                 log=lambda m: print(m, file=sys.stderr))
    import json
    mods = json.load(open(manifest_path, encoding="utf-8")).get("modalities", {})
    return {"status": "SUCCESS", "doc_id": doc_id, "manifest_path": manifest_path,
            "text_blocks": len(mods.get("text", [])), "tables": len(mods.get("tables", [])),
            "figures": len(mods.get("images", []))}


# ------------------------------------------------------------------ Stage 3
@mcp.tool()
@_quiet
def answer_questions(doc_id: str, questions: list[str], reasoner_mode: str = core.DEFAULT_REASONER_MODE,
                     reasoning_model: Optional[str] = None) -> dict:
    """Stage 3: answer questions about an extracted document. Answers cite evidence IDs in brackets
    and say "Not found in the document." when the paper does not contain the answer.
    reasoner_mode: routed (default) | batch | agentic | hybrid."""
    mp = _manifest_path(doc_id)
    if not mp:
        return {"error": f"No extracted document '{doc_id}' (call extract_document first)", "status": "FAILED"}
    reasoner = core.build_reasoner(reasoner_mode, model_name=core.resolve_models({"reasoning_model": reasoning_model})["reasoning_model"],
                                   tool_budget=core.DEFAULT_REASONER_TOOL_BUDGET)
    res = reasoner.run_multi_query(_queries(questions), mp)
    return {"status": "SUCCESS", "doc_id": doc_id, "reasoner_mode": reasoner_mode, "model": reasoner.model_name,
            "answers": [{"question_id": r.get("query_id"), "answer": r.get("answer", ""),
                         "answerable": r.get("answerable"), "route": r.get("route"),
                         "tool_calls": r.get("tool_calls", []), "reasoning": r.get("reasoning_trajectory", "")}
                        for r in res.get("batch_responses", [])]}


# ------------------------------------------------------------------ Stage 4
@mcp.tool()
@_quiet
def verify_answer(doc_id: str, question: str, answer: str,
                  judge_tool_budget: int = core.DEFAULT_JUDGE_TOOL_BUDGET, auditor_model: Optional[str] = None) -> dict:
    """Stage 4: judge ONE answer against the paper. The answer should cite evidence IDs in brackets
    (e.g. [tbl_p5_1_table_2]). Returns PASS/FAIL with issues per claim (invalid citation, wrong value,
    contradicted, unsupported, uncited) and the exact tool checks. judge_tool_budget: searches the judge
    may make (0 = decide in one call)."""
    mp = _manifest_path(doc_id)
    if not mp:
        return {"error": f"No extracted document '{doc_id}' (call extract_document first)", "status": "FAILED"}
    from src.stage4_consistency.judge_tools import EvidenceTools
    judge = core.build_auditor("agentic", model_name=core.resolve_models({"auditor_model": auditor_model})["auditor_model"],
                               tool_budget=judge_tool_budget)
    v = judge.judge_answer("mcp_answer", question, answer, EvidenceTools(mp))
    return {"status": v.get("status"), "judge_model": judge.model_name, "issues": v.get("issue_details", []),
            "dismissed_flags": v.get("dismissed_flags", []), "tool_report": v.get("tool_report", []),
            "judge_tool_calls": v.get("tool_calls", [])}


# ------------------------------------------------------------------ Stage 2
@mcp.tool()
@_quiet
def evaluate_answers(doc_id: str, items: list[dict], answer_judge_model: Optional[str] = None,
                     visual_support_model: Optional[str] = None, cmci_model: Optional[str] = None) -> dict:
    """Stage 2: metrics for answers about a document. items: [{"question", "answer", "ground_truth"?}].
    Reference-free metrics always (citation validity, faithfulness, citation F1, CMCI); reference-based
    metrics when ground_truth is given. Writes a report folder."""
    mp = _manifest_path(doc_id)
    if not mp:
        return {"error": f"No extracted document '{doc_id}' (call extract_document first)", "status": "FAILED"}
    from src.stage2_evaluation.evaluator import Stage2Evaluator
    out_dir = os.path.join("reports", "Stage_2_Reports", f"Stage_2_Report_{datetime.now():%Y-%m-%d_%H-%M-%S}_mcp")
    qmeta, responses = [], []
    for i, it in enumerate(items, 1):
        qid = f"mcp_q{i}"
        qmeta.append({"query_id": qid, "question": it.get("question", ""), "expected_modality": "multi",
                      **({"ground_truth": it["ground_truth"]} if it.get("ground_truth") else {})})
        responses.append({"query_id": qid, "answer": it.get("answer", ""), "reasoning_trajectory": ""})
    models = core.resolve_models({"answer_judge_model": answer_judge_model, "visual_support_model": visual_support_model,
                                  "cmci_model": cmci_model})
    summary = core.build_evaluator(out_dir, models).evaluate_document(
        doc_id=doc_id, batch_responses=responses, query_metadata=qmeta, manifest_path=mp)
    rf = summary.get("reference_free_evaluation", {})
    return {"status": "SUCCESS", "report_path": out_dir,
            "reference_free": {k: rf.get(k) for k in ("avg_grounding_rate", "avg_faithfulness", "avg_faithfulness_nli_only",
                                                      "avg_citation_f1", "avg_cmci", "cmci_coverage")},
            "reference_based": summary.get("reference_based_evaluation"),
            "per_answer": rf.get("query_scores")}


# ------------------------------------------------------------------ full pipeline
@mcp.tool()
@_quiet
def run_full_pipeline(file_path: str, questions: Optional[list[str]] = None,
                      reasoner_mode: str = core.DEFAULT_REASONER_MODE, audit_mode: str = core.DEFAULT_AUDIT_MODE,
                      judge_tool_budget: int = core.DEFAULT_JUDGE_TOOL_BUDGET,
                      max_retries: int = core.DEFAULT_MAX_RETRIES,
                      describe_figures: bool = core.DEFAULT_VERBALIZE_FIGURES,
                      see_evidence: bool = core.DEFAULT_SEE_EVIDENCE,
                      vision_model: Optional[str] = None, reasoning_model: Optional[str] = None,
                      auditor_model: Optional[str] = None, answer_judge_model: Optional[str] = None,
                      visual_support_model: Optional[str] = None, cmci_model: Optional[str] = None) -> dict:
    """All stages for one file: extract -> answer -> judge (failed answers re-answered with the judge's
    feedback) -> evaluate. questions: your own questions; if omitted, the document's benchmark questions
    (or the 6 general questions). see_evidence: agents see figure/table images. Defaults = CLI/UI
    defaults. Models: any OpenRouter model ID per role (default: configured / evaluation-based).
    Recorded in the cost ledger."""
    if not os.path.exists(file_path):
        return {"error": f"File not found: {file_path}", "status": "FAILED"}
    from src.stage2_evaluation.evaluator import Stage2Evaluator
    from src.utils import cost_ledger
    before = cost_ledger.openrouter_usage()
    t0 = time.time()
    models = core.resolve_models({"vision_model": vision_model, "reasoning_model": reasoning_model,
                                  "auditor_model": auditor_model, "answer_judge_model": answer_judge_model,
                                  "visual_support_model": visual_support_model, "cmci_model": cmci_model})
    doc_id, mp = core.ensure_manifest(file_path, verbalize_figures=describe_figures, log=lambda m: print(m, file=sys.stderr),
                                      vision_model=models["vision_model"])
    if questions:
        queries = _queries(questions)
    else:
        from evaluate_multi_papers import load_queries
        queries = core.resolve_doc_queries(doc_id, load_queries())
    reasoner = core.build_reasoner(reasoner_mode, model_name=models["reasoning_model"],
                                   tool_budget=core.DEFAULT_REASONER_TOOL_BUDGET, see_evidence=see_evidence)
    auditor = core.build_auditor(audit_mode, model_name=models["auditor_model"], tool_budget=judge_tool_budget,
                                 see_evidence=see_evidence)
    run_dir = os.path.join("reports", "Stage_2_Reports", f"Stage_2_Report_{datetime.now():%Y-%m-%d_%H-%M-%S}_mcp")
    run = core.run_document(
        doc_id=doc_id, manifest_path=mp, queries=queries, reasoning_agent=reasoner,
        evaluator=core.build_evaluator(run_dir, models), auditor=auditor, audit_mode=audit_mode,
        max_retries=max_retries, log=lambda m: print(m, file=sys.stderr),
        models_used={**models, "auditor_model": auditor.model_name if auditor else None})
    config = {"reasoner_mode": reasoner_mode, "audit_mode": audit_mode, "judge_tool_budget": judge_tool_budget,
              "reasoning_model": reasoner.model_name, "auditor_model": auditor.model_name if auditor else None,
              "verbalize_figures": describe_figures, "see_evidence": see_evidence, "max_retries": max_retries,
              "models": models}
    cost_ledger.record_run(run_dir, "pipeline_mcp", config, time.time() - t0, before)
    s = run.summary or {}
    rf = s.get("reference_free_evaluation", {})
    return {"status": "COMPLETE" if run.summary else "PIPELINE_FAILED", "doc_id": doc_id, "report_path": run_dir,
            "config": config, "judge_status": run.status, "attempts": run.attempts, "error": run.error,
            "reference_free": {k: rf.get(k) for k in ("avg_grounding_rate", "avg_faithfulness", "avg_citation_f1",
                                                      "avg_cmci", "cmci_coverage")},
            "reference_based": s.get("reference_based_evaluation"),
            "answer_correctness": s.get("answer_correctness"), "label_evaluation": s.get("label_evaluation")}


@mcp.tool()
@_quiet
def download_vectara_papers(sample_count: int = 5) -> dict:
    """Download the top multimodal papers of the Vectara open_ragbench dataset and export their questions."""
    from src.datasets.vectara_adapter import VectaraAdapter
    adapter = VectaraAdapter()
    adapter.load_metadata()
    selected = [d["doc_id"] for d in adapter.get_multimodal_documents(min_queries=5)[:sample_count]]
    papers = [{"doc_id": d, "pdf_path": adapter.download_paper_pdf(d)} for d in selected]
    adapter.export_benchmark_queries(doc_ids=selected)
    return {"status": "SUCCESS", "papers": papers}


if __name__ == "__main__":
    mcp.run(transport="stdio", show_banner=False)
