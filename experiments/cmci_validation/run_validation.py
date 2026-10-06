"""
CMCI validation: compares CMCI v1 (embedding cosine) and v2 (claim-anchored NLI stance)
on the hand-labelled controlled set in cases.json.

Usage:
    python experiments/cmci_validation/run_validation.py [--out results.json]

A case is predicted 'conflict' when the metric's status is CONFLICT_DETECTED;
N/A statuses (SINGLE_MODALITY, NOT_COMPARABLE) count as 'no_conflict'.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)

from src.stage2_evaluation.evaluation_metrics import (  # noqa: E402
    compute_cross_modal_conflict_index,
    compute_cmci_v2,
)


def to_citations(evidence: list[dict]) -> list[dict]:
    return [{"status": "GROUNDED", "modality": e["modality"], "raw_content": e["content"]} for e in evidence]


def binary_scores(rows: list[dict], key: str) -> dict:
    tp = sum(1 for r in rows if r[key] and r["label"] == "conflict")
    fp = sum(1 for r in rows if r[key] and r["label"] != "conflict")
    fn = sum(1 for r in rows if not r[key] and r["label"] == "conflict")
    correct = sum(1 for r in rows if r[key] == (r["label"] == "conflict"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": correct / len(rows), "precision": precision, "recall": recall, "f1": f1}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default=os.path.join(os.path.dirname(__file__), "cases.json"))
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results.json"))
    args = parser.parse_args()

    with open(args.cases, encoding="utf-8") as f:
        cases = json.load(f)["cases"]

    rows = []
    for case in cases:
        cites = to_citations(case["evidence"])
        v1 = compute_cross_modal_conflict_index(case["answer"], cites)
        v2 = compute_cmci_v2(case["answer"], cites)
        rows.append({
            "id": case["id"],
            "category": case["category"],
            "label": case["label"],
            "v1_score": v1["cmci_score"],
            "v1_status": v1["status"],
            "v1_pred": v1["status"] == "CONFLICT_DETECTED",
            "v2_score": v2["cmci_score"],
            "v2_status": v2["status"],
            "v2_pred": v2["status"] == "CONFLICT_DETECTED",
            "v2_details": v2["conflict_details"],
        })

    print(f"{'case':<20} {'label':<12} {'v1':>6} {'v1 status':<18} {'v2':>6} {'v2 status':<18}")
    for r in rows:
        v2s = "N/A" if r["v2_score"] is None else f"{r['v2_score']:.1f}"
        mark1 = "✓" if r["v1_pred"] == (r["label"] == "conflict") else "✗"
        mark2 = "✓" if r["v2_pred"] == (r["label"] == "conflict") else "✗"
        print(f"{r['id']:<20} {r['label']:<12} {r['v1_score']:>6.1f} {r['v1_status']:<16}{mark1} {v2s:>6} {r['v2_status']:<16}{mark2}")

    summary = {"n_cases": len(rows), "v1": binary_scores(rows, "v1_pred"), "v2": binary_scores(rows, "v2_pred")}
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    summary["by_category"] = {
        cat: {
            "n": len(rs),
            "v1_accuracy": sum(1 for r in rs if r["v1_pred"] == (r["label"] == "conflict")) / len(rs),
            "v2_accuracy": sum(1 for r in rs if r["v2_pred"] == (r["label"] == "conflict")) / len(rs),
        }
        for cat, rs in sorted(by_cat.items())
    }

    print("\nOverall (conflict = positive class)")
    for v in ("v1", "v2"):
        s = summary[v]
        print(f"  {v}: accuracy {s['accuracy']:.2f} | precision {s['precision']:.2f} | recall {s['recall']:.2f} | F1 {s['f1']:.2f}")
    print("\nAccuracy by category")
    for cat, s in summary["by_category"].items():
        print(f"  {cat:<20} n={s['n']:<3} v1 {s['v1_accuracy']:.2f}  v2 {s['v2_accuracy']:.2f}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
