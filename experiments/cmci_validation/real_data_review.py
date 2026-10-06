"""
CMCI real-data review: re-scores saved pipeline answers with CMCI v1 and v2 and writes
a review file for manual labelling (thesis experiment E3, real-data part).

Usage:
    python experiments/cmci_validation/real_data_review.py --run reports/Stage_2_Reports/<run_folder>
           [--relevance 0.0] [--sample-consistent 40] [--out experiments/cmci_validation/review]

Outputs (in --out):
    summary.json        status counts, averages, coverage
    review_items.jsonl  one line per flagged conflict pair + a random sample of CONSISTENT
                        queries; fill in "human_label" with "conflict" / "no_conflict"
"""
import argparse
import glob
import json
import os
import random
import sys
from collections import Counter

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

from src.stage2_evaluation.grounder import SpatialGrounder  # noqa: E402
from src.stage2_evaluation.evaluation_metrics import (  # noqa: E402
    compute_cross_modal_conflict_index,
    compute_cmci_v2,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Stage 2 run folder containing eval_<doc>/pipeline_trace.json")
    parser.add_argument("--relevance", type=float, default=0.0, help="CMCI v2 relevance_threshold")
    parser.add_argument("--adjudicate", action="store_true", help="CMCI v2.1: confirm NLI candidates with the LLM judge (API calls, cached)")
    parser.add_argument("--sample-consistent", type=int, default=40)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--out", default="experiments/cmci_validation/review")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    adjudicator = None
    if args.adjudicate:
        from src.stage2_evaluation.conflict_adjudicator import ConflictAdjudicator
        adjudicator = ConflictAdjudicator()
        print(f"CMCI v2.1 adjudication with {adjudicator.model_name}", flush=True)

    status_v1, status_v2 = Counter(), Counter()
    v1_multi, v2_vals = [], []
    flagged, consistent = [], []
    n_queries = 0

    traces = sorted(glob.glob(os.path.join(args.run, "eval_*", "pipeline_trace.json")))
    for t_idx, trace_path in enumerate(traces, 1):
        doc = os.path.basename(os.path.dirname(trace_path))[len("eval_"):]
        manifest = f"data/extracted_modalities/{doc}/extracted_manifest.json"
        if not os.path.exists(manifest):
            print(f"[skip] no manifest for {doc}", flush=True)
            continue
        grounder = SpatialGrounder(manifest)
        with open(trace_path, encoding="utf-8") as f:
            queries = json.load(f)["queries"]
        for q in queries:
            n_queries += 1
            cites = grounder.resolve_citations(q["answer"])
            v1 = compute_cross_modal_conflict_index(q["answer"], cites)
            v2 = compute_cmci_v2(q["answer"], cites, relevance_threshold=args.relevance, adjudicator=adjudicator)
            status_v1[v1["status"]] += 1
            status_v2[v2["status"]] += 1
            if v1["status"] not in ("NO_DATA", "SINGLE_MODALITY"):
                v1_multi.append(v1["cmci_score"])
            if v2["cmci_score"] is not None:
                v2_vals.append(v2["cmci_score"])
            base = {"doc_id": doc, "query_id": q["query_id"], "question": q.get("question", ""),
                    "v1_score": v1["cmci_score"], "v1_status": v1["status"],
                    "v2_score": v2["cmci_score"], "v2_status": v2["status"]}
            for p_idx, d in enumerate(v2["conflict_details"]):
                flagged.append({**base, "item_id": f"{doc}::{q['query_id']}::pair{p_idx}",
                                "kind": "flagged_pair", "detail": d, "human_label": ""})
            if v2["status"] == "CONSISTENT":  # CMCI applied and found no (confirmed) conflict
                by_mod = {}
                for c in cites:
                    if c.get("status") == "GROUNDED":
                        by_mod.setdefault(c["modality"], []).append(
                            {"asset_id": c["asset_id"], "evidence": str(c.get("raw_content", ""))[:1200]})
                consistent.append({**base, "item_id": f"{doc}::{q['query_id']}::query",
                                   "kind": "consistent_query", "answer": q["answer"][:3000],
                                   "evidence_by_modality": by_mod, "human_label": ""})
        print(f"[{t_idx}/{len(traces)}] {doc}: {len(queries)} queries | flagged pairs so far {len(flagged)}", flush=True)

    random.Random(args.seed).shuffle(consistent)
    items = flagged + consistent[: args.sample_consistent]
    with open(os.path.join(args.out, "review_items.jsonl"), "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    summary = {
        "run": args.run,
        "relevance_threshold": args.relevance,
        "queries": n_queries,
        "v1_status": dict(status_v1),
        "v2_status": dict(status_v2),
        "v1_avg_multimodal": round(sum(v1_multi) / len(v1_multi), 2) if v1_multi else None,
        "v2_avg_applicable": round(sum(v2_vals) / len(v2_vals), 2) if v2_vals else None,
        "v2_coverage_pct": round(len(v2_vals) / n_queries * 100, 2) if n_queries else 0.0,
        "adjudicated": bool(adjudicator),
        "v2_flagged_pairs": len(flagged),
        "v2_confirmed_pairs": sum(1 for f in flagged if f["detail"].get("status") == "CONFLICT"),
        "v2_rejected_pairs": sum(1 for f in flagged if f["detail"].get("status") == "REJECTED_BY_ADJUDICATOR"),
        "v2_adjudication_errors": sum(1 for f in flagged if f["detail"].get("status") == "ADJUDICATION_ERROR"),
        "verdict_counts": dict(Counter(f["detail"].get("adjudication", {}).get("verdict", "-") for f in flagged)),
        "v2_flagged_queries": status_v2.get("CONFLICT_DETECTED", 0),
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
