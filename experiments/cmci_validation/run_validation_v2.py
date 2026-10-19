"""
CMCI v1 / v2 / v2.1 on the validation set v2 (build_validation_set.py): precision, recall, F1 and
accuracy per source and overall, with Wilson 95% intervals for recall and precision.

A case counts as 'conflict' predicted when the metric's status is CONFLICT_DETECTED; N/A statuses
(SINGLE_MODALITY, NOT_COMPARABLE) count as 'no conflict'. v2.1 = v2 with LLM adjudication (cached;
costs a few cents for new candidates).

    python experiments/cmci_validation/run_validation_v2.py [--no-adjudicate]
Output: experiments/cmci_validation/results_v2.json
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

from src.stage2_evaluation.evaluation_metrics import compute_cmci_v2, compute_cross_modal_conflict_index  # noqa: E402
from src.utils.cost_tracker import tracker  # noqa: E402


def wilson(k: int, n: int):
    if not n:
        return None
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def scores(rows, key):
    tp = sum(1 for r in rows if r[key] and r["label"] == "conflict")
    fp = sum(1 for r in rows if r[key] and r["label"] != "conflict")
    fn = sum(1 for r in rows if not r[key] and r["label"] == "conflict")
    tn = sum(1 for r in rows if not r[key] and r["label"] != "conflict")
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * r / (p + r) if p and r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": p, "precision_ci": wilson(tp, tp + fp),
            "recall": r, "recall_ci": wilson(tp, tp + fn), "f1": f1,
            "false_alarm_rate": fp / (fp + tn) if fp + tn else None, "accuracy": (tp + tn) / len(rows) if rows else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="experiments/cmci_validation/validation_set_v2.json")
    ap.add_argument("--no-adjudicate", action="store_true")
    ap.add_argument("--out", default="experiments/cmci_validation/results_v2.json")
    args = ap.parse_args()
    cases = json.load(open(args.set, encoding="utf-8"))["cases"]
    adjudicator = None
    if not args.no_adjudicate:
        from src.stage2_evaluation.conflict_adjudicator import ConflictAdjudicator
        adjudicator = ConflictAdjudicator(derived_rule=False)          # v2.1 / v2.2 as validated
        adjudicator_derived = ConflictAdjudicator(derived_rule=True)   # v2.2 + derived-value rule (F68)
    tracker.reset()
    t0 = time.time()
    rows = []
    for c in cases:
        cits = [{"status": "GROUNDED", "modality": e["modality"], "raw_content": e["content"],
                 "asset_id": e.get("asset_id") or f"{e['modality']}_{i}"} for i, e in enumerate(c["evidence"])]
        v1 = compute_cross_modal_conflict_index(c["answer"], cits)
        v2 = compute_cmci_v2(c["answer"], cits)
        row = {"id": c["id"], "source": c["source"], "label": c["label"],
               "v1": v1["status"] == "CONFLICT_DETECTED", "v2": v2["status"] == "CONFLICT_DETECTED",
               "v1_status": v1["status"], "v2_status": v2["status"]}
        if adjudicator is not None:
            for key, mode, adj in (("v21", "v2.1", adjudicator), ("v22", "v2.2", adjudicator),
                                   ("v22d", "v2.2", adjudicator_derived)):
                res = compute_cmci_v2(c["answer"], cits, adjudicator=adj, candidate_mode=mode)
                row.update({key: res["status"] == "CONFLICT_DETECTED", f"{key}_status": res["status"],
                            f"{key}_candidates": [(d.get("candidate_source"), d.get("adjudication", {}).get("verdict"))
                                                  for d in (res.get("conflict_details") or []) if isinstance(d, dict)]})
        rows.append(row)
    keys = ["v1", "v2"] + ([] if adjudicator is None else ["v21", "v22", "v22d"])
    by_source = defaultdict(list)
    for r in rows:
        by_source[r["source"]].append(r)
    result = {"n_cases": len(rows), "overall": {k: scores(rows, k) for k in keys},
              "overall_without_written": {k: scores([r for r in rows if r["source"] != "written"], k) for k in keys},
              "by_source": {s: {k: scores(rs, k) for k in keys} for s, rs in sorted(by_source.items())},
              "cost": tracker.get_summary().get("billed_cost_usd"), "seconds": round(time.time() - t0, 1), "rows": rows}
    json.dump(result, open(args.out, "w", encoding="utf-8"), indent=1)
    fmt = lambda v: "  -  " if v is None else f"{v:.2f}"   # noqa: E731
    print(f"{len(rows)} cases, billed ${result['cost']}, {result['seconds']} s")
    for name, block in [("OVERALL", result["overall"]), ("WITHOUT WRITTEN", result["overall_without_written"])] + \
                       [(s, b) for s, b in result["by_source"].items()]:
        print(f"\n[{name}]")
        for k in keys:
            s = block[k]
            print(f"  {k:4s} P {fmt(s['precision'])} R {fmt(s['recall'])} {s['recall_ci'] or ''} F1 {s['f1']:.2f} "
                  f"false-alarm {fmt(s['false_alarm_rate'])}  (tp {s['tp']} fp {s['fp']} fn {s['fn']} tn {s['tn']})")


if __name__ == "__main__":
    main()
