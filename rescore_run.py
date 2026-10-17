"""
Re-score a finished run with the current Stage 2 metric code, without any new reasoning or
audit calls: answers and audit verdicts are read from the run's reports. CMCI judge calls
are served from the LLM cache when their inputs are unchanged.

Use this when only metric definitions change, so that the answers stay fixed and runs remain
comparable.

Usage:
    python rescore_run.py --run reports/Stage_2_Reports/Stage_2_Report_<ts> [--label B0]
"""
import argparse
import glob
import json
import os
import time
from datetime import datetime

from evaluate_multi_papers import load_queries
from src.pipeline_core import DEFAULT_UNIVERSAL_QUERIES, UNIVERSAL_QUERIES_V1, resolve_doc_queries
from src.stage2_evaluation.evaluator import Stage2Evaluator


def _audit_from_trace(trace: dict, summary: dict) -> dict:
    """Audit result as the evaluator expects it: final per-query verdicts from the source run."""
    run_info = summary.get("run_info", {}) or {}
    history = run_info.get("audit_history") or []
    if history and isinstance(history[-1], dict) and history[-1].get("audit"):
        return history[-1]["audit"]
    return {
        "overall_status": run_info.get("final_status", "PASS"),
        "per_query_audit": [
            {"query_id": q["query_id"], "status": q.get("audit_status", "PASS"),
             "issues": [q["audit_feedback"]] if q.get("audit_feedback") else []}
            for q in trace.get("queries", [])
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Source Stage 2 run folder")
    parser.add_argument("--label", default="rescored", help="Suffix for the new run folder, e.g. B0")
    parser.add_argument("--extracted-dir", default="data/extracted_modalities")
    for role in ("answer_judge_model", "visual_support_model", "cmci_model"):
        from src.pipeline_core import MODEL_ROLES
        parser.add_argument(MODEL_ROLES[role]["flag"], dest=role, default=None,
                            help=f"{MODEL_ROLES[role]['label']} (default: .env or evaluation-based default)")
    args = parser.parse_args()

    src_run = args.run.rstrip("/\\")
    with open(os.path.join(src_run, "run_config.json"), encoding="utf-8") as f:
        src_config = json.load(f)

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = os.path.join("reports", "Stage_2_Reports", f"Stage_2_Report_{ts}_{args.label}")
    master_dir = os.path.join("reports", "Master_Reports", f"Master_Report_{ts}_{args.label}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(master_dir, exist_ok=True)

    config = {**src_config, "run_timestamp": ts, "label": args.label,
              "rescored_from": os.path.basename(src_run),
              "query_source": f"Re-score of {os.path.basename(src_run)} (answers and audits unchanged)",
              "evaluation_models": {r: v for r, v in __import__("src.pipeline_core", fromlist=["x"]).resolve_models(
                  {r: getattr(args, r) for r in ("answer_judge_model", "visual_support_model", "cmci_model")}).items()
                  if r in ("answer_judge_model", "visual_support_model", "cmci_model")}}
    for d in (out_dir, master_dir):
        with open(os.path.join(d, "run_config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    query_bank = load_queries()
    universal = list(query_bank.get("_universal_queries") or DEFAULT_UNIVERSAL_QUERIES)
    # runs before Oct 16 answered the v1 general questions; only questions a run answered are used
    universal += [q for q in UNIVERSAL_QUERIES_V1 if q["query_id"] not in {u["query_id"] for u in universal}]
    from src.pipeline_core import build_evaluator, resolve_models
    models = resolve_models({r: getattr(args, r) for r in ("answer_judge_model", "visual_support_model", "cmci_model")})
    evaluator = build_evaluator(out_dir, models)

    t0 = time.time()
    for trace_path in sorted(glob.glob(os.path.join(src_run, "eval_*", "pipeline_trace.json"))):
        doc_id = os.path.basename(os.path.dirname(trace_path))[len("eval_"):]
        with open(trace_path, encoding="utf-8") as f:
            trace = json.load(f)
        with open(os.path.join(os.path.dirname(trace_path), "eval_summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
        # The run's own extraction if saved with it (evidence IDs can change on re-extraction, F54)
        manifest_path = os.path.join(os.path.dirname(trace_path), "extracted_manifest.json")
        if not os.path.exists(manifest_path):
            manifest_path = os.path.join(args.extracted_dir, doc_id, "extracted_manifest.json")
            print(f"[rescore] {doc_id}: no manifest saved with the run, using {manifest_path}", flush=True)

        queries = resolve_doc_queries(doc_id, query_bank, universal,
                                      include_universal_with_benchmark=src_config.get("include_universal_with_benchmark", False))
        answered = {q["query_id"] for q in trace["queries"]}
        queries = [q for q in queries if q["query_id"] in answered]
        batch = [{"query_id": q["query_id"], "answer": q.get("answer", ""),
                  "reasoning_trajectory": q.get("reasoning_trajectory", "")} for q in trace["queries"]]

        run_info = {**(summary.get("run_info") or {}), "rescored_from": os.path.basename(src_run)}
        print(f"[rescore] {doc_id}: {len(batch)} answers", flush=True)
        evaluator.evaluate_document(doc_id=doc_id, batch_responses=batch, query_metadata=queries,
                                    manifest_path=manifest_path, audit_results=_audit_from_trace(trace, summary),
                                    run_info=run_info, models_used=summary.get("models_used", {}))

    from generate_master_report import generate_master_dashboard
    generate_master_dashboard(reports_dir=out_dir,
                              output_html=os.path.join(master_dir, "master_evaluation_dashboard.html"),
                              output_log=os.path.join(master_dir, "master_benchmark_report.log"))
    print(f"[rescore] done in {time.time() - t0:.0f}s -> {out_dir}")
    from src.utils import cost_ledger
    cost_ledger.record_run(out_dir, "rescore", wall_seconds=time.time() - t0, note=f"re-scored from {args.run}")


if __name__ == "__main__":
    main()
