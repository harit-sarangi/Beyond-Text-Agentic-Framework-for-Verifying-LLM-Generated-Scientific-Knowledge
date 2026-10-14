"""
Timing and cost test of the default configuration, to choose the sizes of the final runs.

Five papers per dataset, run one after the other (one GPU process, F65), with real API calls:
  ORKG      5 NEW matched papers (not in the 66-paper sample): extraction + figure descriptions
            + answering + judging + evaluation, all fresh
  DocBench  5 papers outside the dev set, as repeat 1 (RUN_SEED=1): answering and judging fresh;
  Vectara   5 papers outside the dev set, as repeat 1   extraction is reused (already done)

Per paper: wall time (extraction, figure descriptions, pipeline incl. evaluation), cost per stage
(nominal = what an uncached run costs), questions. Then projections for the size options.

    python experiments/timing/timing_test.py [--papers 5]
"""
import argparse
import json
import os
import random
import shutil
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from evaluate_multi_papers import load_queries  # noqa: E402
from src import pipeline_core as core  # noqa: E402
from src.stage2_evaluation.evaluator import Stage2Evaluator  # noqa: E402
from src.utils import cost_ledger  # noqa: E402
from src.utils.cost_tracker import tracker  # noqa: E402

DEV = {"docbench": ["docbench_0_P19-1598", "docbench_10_N18-2084", "docbench_11_D18-1360", "docbench_15_P18-1125",
                    "docbench_16_2020.acl-main.423", "docbench_17_N19-1421", "docbench_18_D18-1003",
                    "docbench_19_D18-1034", "docbench_2_P19-1164", "docbench_32_N18-1187", "docbench_3_D19-1539",
                    "docbench_5_C18-1117"],
       "vectara": ["2402.07527v3", "2405.17070v2", "2408.07618v3", "2410.14077v2", "2412.18252v2"]}
# size options to project (papers); current = what is downloaded now
OPTIONS = {"docbench": [12, 49], "orkg": [66, 150, 300, 768], "vectara": [20, 50, 100]}
SYSTEM = ("Stage 1", "Stage 3", "Stage 4")


def new_orkg_papers(n: int, seed: int = 11) -> list:
    """n matched ORKG papers that are not in the current sample, copied to data/raw_inputs/orkg_timing/."""
    from src.datasets.orkg_adapter import OrkgEmpireAdapter, build_queries
    have = set(json.load(open("data/benchmark_queries_orkg.json", encoding="utf-8")))
    pool = [(r, p) for r, p in OrkgEmpireAdapter().match_pdfs() if f"orkg_{r['paperId']}" not in have]
    picked = random.Random(seed).sample(sorted(pool, key=lambda rp: rp[0]["paperId"]), n)
    os.makedirs("data/raw_inputs/orkg_timing", exist_ok=True)
    out = []
    for r, p in picked:
        dst = os.path.join("data/raw_inputs/orkg_timing", f"orkg_{r['paperId']}.pdf")
        shutil.copyfile(p, dst)
        out.append((dst, build_queries(r)))
    return out


def existing(dataset: str, n: int, bank: dict, seed: int = 11) -> list:
    folder = os.path.join("data", "raw_inputs", dataset)
    ids = sorted(os.path.splitext(f)[0] for f in os.listdir(folder) if f.lower().endswith(".pdf"))
    ids = [d for d in ids if d not in DEV[dataset] and core.resolve_doc_queries(d, bank)]
    pick = random.Random(seed).sample(ids, n)
    return [(os.path.join(folder, d + ".pdf"), core.resolve_doc_queries(d, bank)) for d in pick]


def run_paper(file_path, queries, reasoner, judge, evaluator) -> dict:
    tracker.reset()
    t0 = time.time()
    doc_id, mp = core.ensure_manifest(file_path, log=lambda m: None)
    t1 = time.time()
    from src.stage1_extraction.figure_verbalizer import enrich_manifest_figures
    enrich_manifest_figures(mp)
    t2 = time.time()
    core.run_document(doc_id=doc_id, manifest_path=mp, queries=queries, reasoning_agent=reasoner, evaluator=evaluator,
                      auditor=judge, audit_mode=core.DEFAULT_AUDIT_MODE, max_retries=core.DEFAULT_MAX_RETRIES,
                      log=lambda m: None,
                      models_used={"reasoning_model": reasoner.model_name, "auditor_model": judge.model_name})
    t3 = time.time()
    s = tracker.get_summary()
    by_stage = {k: round(v.get("cost_usd", 0), 6) for k, v in s["by_stage"].items()}
    return {"doc_id": doc_id, "questions": len(queries),
            "seconds": {"extraction": round(t1 - t0, 1), "figure_descriptions": round(t2 - t1, 1),
                        "pipeline_and_evaluation": round(t3 - t2, 1), "total": round(t3 - t0, 1)},
            "cost_nominal": {"system": round(sum(v for k, v in by_stage.items() if k.startswith(SYSTEM)), 6),
                             "evaluation": round(sum(v for k, v in by_stage.items() if not k.startswith(SYSTEM)), 6)},
            "cost_billed": s["billed_cost_usd"], "by_stage": by_stage}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--papers", type=int, default=5)
    ap.add_argument("--out", default=f"experiments/timing/results_{datetime.now():%Y-%m-%d}.json")
    args = ap.parse_args()
    bank = load_queries()
    plan = {"orkg": (0, new_orkg_papers(args.papers)),
            "docbench": (1, existing("docbench", args.papers, bank)),
            "vectara": (1, existing("vectara", args.papers, bank))}
    run_dir = os.path.join("reports", "Stage_2_Reports", f"Stage_2_Report_{datetime.now():%Y-%m-%d}_timing")
    evaluator = Stage2Evaluator(base_report_dir=run_dir)
    before, t_all = cost_ledger.openrouter_usage(), time.time()
    rows = {}
    for ds, (seed, papers) in plan.items():
        os.environ["RUN_SEED"] = str(seed)
        reasoner = core.build_reasoner(core.DEFAULT_REASONER_MODE, tool_budget=core.DEFAULT_REASONER_TOOL_BUDGET)
        judge = core.build_auditor(core.DEFAULT_AUDIT_MODE, tool_budget=core.DEFAULT_JUDGE_TOOL_BUDGET)
        rows[ds] = []
        for i, (fp, qs) in enumerate(papers, 1):
            r = run_paper(fp, qs, reasoner, judge, evaluator)
            rows[ds].append(r)
            print(f"[{ds} {i}/{len(papers)}] {r['doc_id']}: {r['questions']} q, {r['seconds']['total']} s, "
                  f"system ${r['cost_nominal']['system']:.4f}, evaluation ${r['cost_nominal']['evaluation']:.4f}", flush=True)
    os.environ["RUN_SEED"] = "0"

    summary = {}
    for ds, rs in rows.items():
        n = len(rs)
        per = {"questions": sum(r["questions"] for r in rs) / n,
               "seconds": sum(r["seconds"]["total"] for r in rs) / n,
               "extraction_seconds": sum(r["seconds"]["extraction"] + r["seconds"]["figure_descriptions"] for r in rs) / n,
               "system_usd": sum(r["cost_nominal"]["system"] for r in rs) / n,
               "evaluation_usd": sum(r["cost_nominal"]["evaluation"] for r in rs) / n}
        proj = {k: {"hours": round(k * per["seconds"] / 3600, 2), "usd": round(k * (per["system_usd"] + per["evaluation_usd"]), 2)}
                for k in OPTIONS[ds]}
        summary[ds] = {"per_paper": {k: round(v, 4) for k, v in per.items()}, "projection": proj}
    cfg = {"experiment": "timing_test", "papers_per_dataset": args.papers, "reasoner_mode": core.DEFAULT_REASONER_MODE,
           "audit_mode": core.DEFAULT_AUDIT_MODE, "judge_tool_budget": core.DEFAULT_JUDGE_TOOL_BUDGET,
           "see_evidence": core.DEFAULT_SEE_EVIDENCE}
    json.dump({"config": cfg, "summary": summary, "papers": rows}, open(args.out, "w", encoding="utf-8"), indent=1)
    cost_ledger.record_run(run_dir, "experiment_timing", cfg, time.time() - t_all, before)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
