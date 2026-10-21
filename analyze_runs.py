"""
Summaries and paired comparisons of evaluation runs, with uncertainty.

  python analyze_runs.py RUN [RUN ...]            per-run summary by dataset
  python analyze_runs.py RUN_A RUN_B --compare    paired comparison A vs B on the questions both answered

RUN is a folder under reports/Stage_2_Reports (name or path). Questions of one paper are not
independent, so confidence intervals come from a cluster bootstrap over papers (95%, 2,000 resamples).
Paired comparisons use the same questions in both runs; right/wrong answers get an exact McNemar test.

Correctness per dataset: DocBench = LLM judge verdict (answer_correct), ORKG = label_correct /
label_f1, Vectara and others = semantic F1 against the gold answer.
System cost per paper = Stage 1 figure descriptions + Stage 3 + Stage 4 (nominal, as if uncached);
evaluation-only calls (Stage 2 judges, CMCI adjudication) are reported separately.
"""
import argparse
import glob
import json
import math
import os
import random
from collections import defaultdict

REPORTS = os.path.join("reports", "Stage_2_Reports")
SYSTEM_STAGES = ("Stage 1", "Stage 3", "Stage 4")
METRICS = [  # (key, label)
    ("correct", "correct (judge/label)"), ("label_f1", "label F1"), ("semantic_f1", "semantic F1"),
    ("faithfulness", "faithfulness"), ("faithfulness_text", "faithfulness (text only)"),
    ("faithfulness_nli_only", "faithfulness (NLI only)"),
    ("citation_f1", "citation F1"), ("contradiction", "contradiction rate"),
]


def _pct(v):
    if isinstance(v, str) and v.endswith("%"):
        try:
            return float(v.rstrip("%")) / 100
        except ValueError:
            return None
    return None


def _dataset(doc_id: str, summary: dict = None) -> str:
    from src.datasets import dataset_of
    return dataset_of(doc_id, summary, other="vectara/other")


def load_run(run: str) -> dict:
    path = run if os.path.isdir(run) else os.path.join(REPORTS, run)
    papers = {}
    for f in sorted(glob.glob(os.path.join(path, "eval_*", "pipeline_trace.json"))):
        t = json.load(open(f, encoding="utf-8"))
        summ_path = os.path.join(os.path.dirname(f), "eval_summary.json")
        summ = json.load(open(summ_path, encoding="utf-8")) if os.path.exists(summ_path) else {}
        stages = (summ.get("cost_summary") or {}).get("by_stage") or {}
        qs = {}
        for q in t["queries"]:
            m = q["metrics"]
            correct = {"YES": 1.0, "NO": 0.0}.get(m.get("answer_correct"), {"YES": 1.0, "NO": 0.0}.get(m.get("label_correct")))
            qs[q["query_id"]] = {
                "correct": correct, "label_f1": _pct(m.get("label_f1")), "semantic_f1": _pct(m.get("semantic_f1")),
                "faithfulness": _pct(m.get("faithfulness_score")), "faithfulness_nli_only": _pct(m.get("faithfulness_nli_only")),
                "faithfulness_text": _pct(m.get("faithfulness_text", m.get("faithfulness_score"))),
                "citation_f1": _pct(m.get("citation_f1")), "contradiction": _pct(m.get("contradiction_rate")),
            }
        papers[t["doc_id"]] = {
            "dataset": _dataset(t["doc_id"], summ), "questions": qs,
            "system_cost": sum(v.get("cost_usd", 0) for k, v in stages.items() if k.startswith(SYSTEM_STAGES)),
            "eval_cost": sum(v.get("cost_usd", 0) for k, v in stages.items() if not k.startswith(SYSTEM_STAGES)),
        }
    cfg = {}
    for name in ("run_config.json",):
        p = os.path.join(path, name)
        if os.path.exists(p):
            cfg = json.load(open(p, encoding="utf-8"))
    return {"name": os.path.basename(path.rstrip("/\\")), "papers": papers, "config": cfg}


def _cluster_bootstrap(per_paper: list, stat, n_boot: int = 2000, seed: int = 7):
    """per_paper: list of per-paper value lists; stat: function(list of values) -> float."""
    rnd = random.Random(seed)
    flat = [v for vals in per_paper for v in vals]
    point = stat(flat) if flat else None
    if len(per_paper) < 2 or point is None:
        return point, None, None
    boots = []
    for _ in range(n_boot):
        sample = [v for i in (rnd.randrange(len(per_paper)) for _ in per_paper) for v in per_paper[i]]
        if sample:
            boots.append(stat(sample))
    boots.sort()
    return point, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def summarize(run: dict) -> dict:
    out = {}
    by_ds = defaultdict(list)
    for doc, p in run["papers"].items():
        by_ds[p["dataset"]].append(p)
    for ds, papers in sorted(by_ds.items()):
        res = {"papers": len(papers), "questions": sum(len(p["questions"]) for p in papers)}
        for key, _ in METRICS:
            per_paper = [[q[key] for q in p["questions"].values() if q[key] is not None] for p in papers]
            per_paper = [v for v in per_paper if v]
            if per_paper:
                res[key] = _cluster_bootstrap(per_paper, _mean) + (sum(len(v) for v in per_paper),)
        costs = [[p["system_cost"]] for p in papers]
        res["system_cost_per_paper"] = _cluster_bootstrap(costs, _mean) + (len(costs),)
        res["eval_cost_per_paper"] = _mean([p["eval_cost"] for p in papers])
        out[ds] = res
    return out


def compare(a: dict, b: dict) -> dict:
    out = {}
    common_docs = sorted(set(a["papers"]) & set(b["papers"]))
    by_ds = defaultdict(list)
    for d in common_docs:
        by_ds[a["papers"][d]["dataset"]].append(d)
    for ds, docs in sorted(by_ds.items()):
        res = {"papers": len(docs)}
        for key, _ in METRICS:
            per_paper = []
            for d in docs:
                qa, qb = a["papers"][d]["questions"], b["papers"][d]["questions"]
                diffs = [qb[q][key] - qa[q][key] for q in qa if q in qb and qa[q][key] is not None and qb[q][key] is not None]
                if diffs:
                    per_paper.append(diffs)
            if per_paper:
                res[key] = _cluster_bootstrap(per_paper, _mean) + (sum(len(v) for v in per_paper),)
        # McNemar (exact, two-sided) on right/wrong answers
        only_a = only_b = 0
        for d in docs:
            qa, qb = a["papers"][d]["questions"], b["papers"][d]["questions"]
            for q in qa:
                if q in qb and qa[q]["correct"] is not None and qb[q]["correct"] is not None:
                    only_a += qa[q]["correct"] == 1 and qb[q]["correct"] == 0
                    only_b += qa[q]["correct"] == 0 and qb[q]["correct"] == 1
        n = only_a + only_b
        if n:
            k = min(only_a, only_b)
            p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
            res["mcnemar"] = {"only_A_right": only_a, "only_B_right": only_b, "p": round(p, 4)}
        dc = [b["papers"][d]["system_cost"] - a["papers"][d]["system_cost"] for d in docs]
        res["system_cost_per_paper_diff"] = _cluster_bootstrap([[x] for x in dc], _mean) + (len(dc),)
        out[ds] = res
    return out


def _fmt(t, scale=100, unit=""):
    if not t or t[0] is None:
        return "-"
    point, lo, hi, n = t
    ci = f" [{lo * scale:.1f}, {hi * scale:.1f}]" if lo is not None else ""
    return f"{point * scale:.1f}{unit}{ci} (n={n})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--compare", action="store_true", help="paired comparison of the first two runs (B - A)")
    ap.add_argument("--json", default=None, help="also write the results to this JSON file")
    args = ap.parse_args()
    runs = [load_run(r) for r in args.runs]
    result = {}
    if args.compare:
        a, b = runs[0], runs[1]
        result = compare(a, b)
        print(f"Paired comparison  B - A   (A = {a['name']}, B = {b['name']})")
        for ds, r in result.items():
            print(f"\n[{ds}] {r['papers']} papers in both runs")
            for key, label in METRICS:
                if key in r:
                    print(f"  {label:28s} {_fmt(r[key], unit=' pts')}")
            if "mcnemar" in r:
                m = r["mcnemar"]
                print(f"  {'right only in A / only in B':28s} {m['only_A_right']} / {m['only_B_right']}  (McNemar p = {m['p']})")
            print(f"  {'system cost per paper':28s} {_fmt(r['system_cost_per_paper_diff'], scale=100, unit=' ct')}")
    else:
        for run in runs:
            s = summarize(run)
            result[run["name"]] = s
            cfg = run["config"]
            print(f"\n=== {run['name']}  (reasoner: {cfg.get('reasoner_mode', 'batch')}, judge: {cfg.get('audit_mode')}"
                  f"{', tools ' + str(cfg.get('judge_tool_budget')) if cfg.get('judge_tool_budget') is not None else ''})")
            for ds, r in s.items():
                print(f"[{ds}] {r['papers']} papers, {r['questions']} questions")
                for key, label in METRICS:
                    if key in r:
                        print(f"  {label:28s} {_fmt(r[key], unit='%')}")
                print(f"  {'system cost per paper':28s} {_fmt(r['system_cost_per_paper'], scale=100, unit=' ct')}"
                      f"   (evaluation only: {r['eval_cost_per_paper'] * 100:.2f} ct)")
    if args.json:
        json.dump(result, open(args.json, "w", encoding="utf-8"), indent=1, default=str)


if __name__ == "__main__":
    main()
