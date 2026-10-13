"""
Builds a human review set of the agentic judge's rejections of UNCHANGED answers (the
"false alarm" side of the planted-error test), to estimate the judge's precision: is each
issue it raised a real problem in the answer, or a false alarm?

Each item is one issue raised by the agentic judge on an unchanged answer: the question, the
claim, the issue and suggested fix, and the evidence the claim cites (plus any evidence the fix
names), taken from the extraction saved with the run. Judgements are replayed from the LLM
cache (no new calls when the planted-error test has already run).

Usage:
    python experiments/judge_validation/judge_rejection_review.py \
        --results experiments/judge_validation/results_20papers_R3none.json \
        --out experiments/judge_validation/review_judge_R3none
Label the items on the UI page "Judge Labeling".
"""
import argparse
import json
import os
import re
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

from src.stage4_consistency.agentic_judge import AgenticJudge  # noqa: E402
from src.stage4_consistency.judge_tools import EvidenceTools  # noqa: E402
from src.utils.cost_tracker import tracker  # noqa: E402

ID_RE = re.compile(r"\b(?:tbl|img|txt|docx_txt)_[A-Za-z0-9_]+")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="planted_errors.py output")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extracted-dir", default="data/extracted_modalities")
    args = ap.parse_args()

    res = json.load(open(args.results, encoding="utf-8"))
    run = res["run"]
    rejected = {(r["doc_id"], r["query_id"]) for r in res["rows"]
                if r["judge"] == "agentic" and r.get("batch", r["kind"]) == "original" and r["verdict"] == "FAIL"}
    judge = AgenticJudge(workers=1, see_evidence=False)  # as validated (text-only)
    tracker.reset()
    items = []
    for doc_id in sorted({d for d, _ in rejected}):
        folder = os.path.join(run, f"eval_{doc_id}")
        manifest = os.path.join(folder, "extracted_manifest.json")
        if not os.path.exists(manifest):
            manifest = os.path.join(args.extracted_dir, doc_id, "extracted_manifest.json")
        tools = EvidenceTools(manifest)
        trace = json.load(open(os.path.join(folder, "pipeline_trace.json"), encoding="utf-8"))
        for q in trace["queries"]:
            if (doc_id, q["query_id"]) not in rejected:
                continue
            verdict = judge.judge_answer(q["query_id"], q["question"], q["answer"], tools)
            for n, issue in enumerate(verdict.get("issue_details", [])):
                claim = next((c for c in verdict["tool_report"] if c["index"] == issue.get("claim")), {})
                ids = list(dict.fromkeys((claim.get("cited_ids") or []) + ID_RE.findall(issue.get("fix", ""))))
                evidence = [tools.get_evidence(i) for i in ids]
                items.append({
                    "item_id": f"{doc_id}::{q['query_id']}::{n}",
                    "kind": "judge_issue",
                    "doc_id": doc_id, "query_id": q["query_id"], "question": q["question"],
                    "answer": q["answer"], "claim_index": issue.get("claim"),
                    "claim": issue.get("claim_text", ""), "issue_type": issue.get("type"),
                    "explanation": issue.get("explanation", ""), "fix": issue.get("fix", ""),
                    "source": issue.get("source", "llm"), "evidence": evidence,
                })
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "review_items.jsonl"), "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{len(items)} judge issues on {len(rejected)} rejected unchanged answers -> {args.out} "
          f"(billed ${tracker.billed_cost_usd:.4f})")


if __name__ == "__main__":
    main()
