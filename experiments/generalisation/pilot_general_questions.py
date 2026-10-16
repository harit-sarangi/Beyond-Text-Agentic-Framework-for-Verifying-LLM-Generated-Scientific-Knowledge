"""
Pilot of the general questions v2 (8 domain-neutral questions, Oct 16) on documents of every kind:
2 DocBench documents per domain (academia from the non-development papers; finance, government, law,
news) + 4 Vectara papers without questions. Only the general questions are asked; default pipeline;
reference-free scoring (no gold answers for these questions). One run folder; recorded in the cost ledger.

    python experiments/generalisation/pilot_general_questions.py [--per-domain 2] [--vectara 4]
"""
import argparse
import json
import os
import random
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src import pipeline_core as core  # noqa: E402
from src.stage2_evaluation.evaluator import Stage2Evaluator  # noqa: E402
from src.utils import cost_ledger  # noqa: E402
from src.utils.cost_tracker import tracker  # noqa: E402


def pick(per_domain: int, n_vectara: int, seed: int) -> list:
    from src.datasets.docbench_adapter import domain_of
    rnd = random.Random(seed)
    dev = set(json.load(open("data/final_pools/pools.json"))["datasets"]["docbench"]["order"])  # non-dev academia
    out = []
    for dom in ("academia", "finance", "government", "law", "news"):
        folder = "data/raw_inputs/docbench" if dom == "academia" else "data/raw_inputs/docbench_domains"
        ids = sorted(f[:-4] for f in os.listdir(folder) if f.endswith(".pdf") and domain_of(int(f.split("_")[1])) == dom
                     and (dom != "academia" or f[:-4] in dev))
        out += [os.path.join(folder, d + ".pdf") for d in rnd.sample(ids, per_domain)]
    vec = sorted(os.listdir("data/raw_inputs/vectara_noq"))
    out += [os.path.join("data/raw_inputs/vectara_noq", f) for f in rnd.sample(vec, n_vectara)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-domain", type=int, default=2)
    ap.add_argument("--vectara", type=int, default=4)
    ap.add_argument("--seed", type=int, default=16)
    args = ap.parse_args()
    files = pick(args.per_domain, args.vectara, args.seed)
    run_id = f"{datetime.now():%Y-%m-%d}_general_v2_pilot"
    run_dir = os.path.join("reports", "Stage_2_Reports", f"Stage_2_Report_{run_id}")
    os.makedirs(run_dir, exist_ok=True)
    reasoner = core.build_reasoner(core.DEFAULT_REASONER_MODE, tool_budget=core.DEFAULT_REASONER_TOOL_BUDGET)
    judge = core.build_auditor(core.DEFAULT_AUDIT_MODE, tool_budget=core.DEFAULT_JUDGE_TOOL_BUDGET)
    config = {"run_timestamp": run_id, "experiment": "general_questions_v2_pilot", "documents": [os.path.basename(f) for f in files],
              "reasoner_mode": core.DEFAULT_REASONER_MODE, "audit_mode": core.DEFAULT_AUDIT_MODE,
              "judge_tool_budget": core.DEFAULT_JUDGE_TOOL_BUDGET, "see_evidence": core.DEFAULT_SEE_EVIDENCE,
              "reasoning_model": reasoner.model_name, "auditor_model": judge.model_name,
              "questions": [q["query_id"] for q in core.DEFAULT_UNIVERSAL_QUERIES]}
    json.dump(config, open(os.path.join(run_dir, "run_config.json"), "w", encoding="utf-8"), indent=2)
    evaluator = Stage2Evaluator(base_report_dir=run_dir)
    before, t0 = cost_ledger.openrouter_usage(), time.time()
    for i, fp in enumerate(files, 1):
        tracker.reset()
        t = time.time()
        doc_id, mp = core.ensure_manifest(fp, verbalize_figures=core.DEFAULT_VERBALIZE_FIGURES, log=lambda m: None)
        core.run_document(doc_id=doc_id, manifest_path=mp, queries=core.DEFAULT_UNIVERSAL_QUERIES, reasoning_agent=reasoner,
                          evaluator=evaluator, auditor=judge, audit_mode=core.DEFAULT_AUDIT_MODE,
                          max_retries=core.DEFAULT_MAX_RETRIES, log=lambda m: None,
                          models_used={"reasoning_model": reasoner.model_name, "auditor_model": judge.model_name})
        s = tracker.get_summary()
        print(f"[{i}/{len(files)}] {doc_id}: {time.time() - t:.0f} s, billed ${s['billed_cost_usd']:.4f}", flush=True)
    cost_ledger.record_run(run_dir, "experiment_general_questions_pilot", config, time.time() - t0, before)
    print("run folder:", run_dir)


if __name__ == "__main__":
    main()
