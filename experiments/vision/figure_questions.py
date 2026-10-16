"""
Does SEEING figures help? DocBench's figure questions (type multimodal-f: 42 questions in 25 papers)
answered by the default pipeline in three variants, everything else equal:

  text      agents read only (figure descriptions, extracted tables)   --no-see-evidence
  see       answering agent may look; judge sees images only for flagged claims ("needed")
  see_all   answering agent may look; judge sees every cited figure/table (C3)
  see_auto  answering agent may look; judge sees cited figures always, tables when flagged (default)

The evaluation is the same for all variants (incl. the image check of faithfulness, F64), so the
differences come from the pipeline. Variants run one after the other (one GPU process, F65).
Each variant is a normal run folder (reports/Stage_2_Reports/Stage_2_Report_<run>_figq_<variant>),
so analyze_runs.py compares them; each is recorded in the cost ledger.

    python experiments/vision/figure_questions.py [--variants text see see_all] [--max-papers N]
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from evaluate_multi_papers import load_queries  # noqa: E402
from src import pipeline_core as core  # noqa: E402
from src.stage2_evaluation.evaluator import Stage2Evaluator  # noqa: E402
from src.utils import cost_ledger  # noqa: E402
from src.utils.cost_tracker import tracker  # noqa: E402

VARIANTS = {"text": {"see": False}, "see": {"see": True, "policy": "needed"},
            "see_all": {"see": True, "policy": "all"}, "see_auto": {"see": True, "policy": "auto"}}


def figure_questions() -> dict:
    bank = load_queries()
    out = {d: [q for q in qs if q.get("docbench_type") == "multimodal-f"]
           for d, qs in bank.items() if d.startswith("docbench_")}
    return {d: qs for d, qs in sorted(out.items()) if qs and
            os.path.exists(os.path.join("data", "extracted_modalities", d, "extracted_manifest.json"))}


def run_variant(name: str, docs: dict, run_id: str) -> str:
    v = VARIANTS[name]
    run_dir = os.path.join("reports", "Stage_2_Reports", f"Stage_2_Report_{run_id}_figq_{name}")
    os.makedirs(run_dir, exist_ok=True)
    reasoner = core.build_reasoner(core.DEFAULT_REASONER_MODE, tool_budget=core.DEFAULT_REASONER_TOOL_BUDGET,
                                   see_evidence=v["see"])
    judge = core.build_auditor(core.DEFAULT_AUDIT_MODE, tool_budget=core.DEFAULT_JUDGE_TOOL_BUDGET,
                               see_evidence=v["see"])
    if v["see"]:
        judge.image_policy = v["policy"]
    config = {"run_timestamp": f"{run_id}_figq_{name}", "experiment": "figure_questions", "variant": name,
              "reasoner_mode": core.DEFAULT_REASONER_MODE, "audit_mode": core.DEFAULT_AUDIT_MODE,
              "judge_tool_budget": core.DEFAULT_JUDGE_TOOL_BUDGET, "see_evidence": v["see"],
              "judge_image_policy": v.get("policy"), "reasoning_model": reasoner.model_name,
              "auditor_model": judge.model_name, "max_retries": core.DEFAULT_MAX_RETRIES,
              "papers": len(docs), "questions": sum(map(len, docs.values()))}
    json.dump(config, open(os.path.join(run_dir, "run_config.json"), "w", encoding="utf-8"), indent=2)
    evaluator = Stage2Evaluator(base_report_dir=run_dir)
    before, t0 = cost_ledger.openrouter_usage(), time.time()
    for i, (doc_id, qs) in enumerate(docs.items(), 1):
        print(f"[{name} {i}/{len(docs)}] {doc_id}: {len(qs)} figure question(s)", flush=True)
        tracker.reset()
        mp = os.path.join("data", "extracted_modalities", doc_id, "extracted_manifest.json")
        core.run_document(doc_id=doc_id, manifest_path=mp, queries=qs, reasoning_agent=reasoner, evaluator=evaluator,
                          auditor=judge, audit_mode=core.DEFAULT_AUDIT_MODE, max_retries=core.DEFAULT_MAX_RETRIES,
                          log=lambda m: None,
                          models_used={"reasoning_model": reasoner.model_name, "auditor_model": judge.model_name})
    cost_ledger.record_run(run_dir, "experiment_figure_questions", config, time.time() - t0, before)
    return run_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--max-papers", type=int, default=None)
    ap.add_argument("--run-id", default=datetime.now().strftime("%Y-%m-%d"))
    args = ap.parse_args()
    docs = figure_questions()
    if args.max_papers:
        docs = dict(list(docs.items())[:args.max_papers])
    print(f"{len(docs)} papers, {sum(map(len, docs.values()))} figure questions")
    for name in args.variants:
        print("run folder:", run_variant(name, docs, args.run_id), flush=True)


if __name__ == "__main__":
    main()
