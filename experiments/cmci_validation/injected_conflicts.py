"""
CMCI injected-conflict test (thesis experiment E3c): recall and false-alarm rate of CMCI on
REAL evidence with automatically known labels.

1. From saved pipeline answers, find agreeing cross-modal evidence: a claim whose numbers all
   appear both in a cited text block and in a cited table/figure.
2. ORIGINAL case: claim + the two real chunks           -> label no_conflict
   INJECTED case: claim + text chunk with ONE claim number changed + the other chunk unchanged
                  -> label conflict (text now disagrees with the table/figure about that value)
3. Run CMCI v2 (NLI only) and v2.1 (with --adjudicate) on both.

Usage:
    python experiments/cmci_validation/injected_conflicts.py --run reports/Stage_2_Reports/<run> [--max-cases 30] [--adjudicate]
"""
import argparse
import glob
import json
import os
import random
import re
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

from src.stage2_evaluation.grounder import SpatialGrounder  # noqa: E402
from src.stage2_evaluation.evaluation_metrics import (  # noqa: E402
    compute_cmci_v2, split_into_sentences, normalize_text, _extract_numbers,
)


META_CLAIM_RE = re.compile(r"\b(appear|appears|match|matches|identical|identically|caption|both|consistent|cross-?check)\b")


def is_distinctive(value: str) -> bool:
    """Values worth perturbing: decimals or numbers with >= 2 digits (not list markers like '2)')."""
    return "." in value or len(value.lstrip("-")) >= 2


def inject(text: str, target: str, new_value: str) -> str:
    """Replaces the value everywhere except in figure/table/equation/section references."""
    pattern = rf"(?<!fig\. )(?<!figure )(?<!table )(?<!eq\. )(?<!section )(?<![\w.]){re.escape(target)}(?![\w]|\.\d)"
    return re.sub(pattern, new_value, text)


def perturb_number(value: str) -> str:
    """A clearly different value of the same form (keeps decimals)."""
    if "." in value:
        decimals = len(value.split(".")[1])
        new = float(value) * 1.37 + (10 ** -decimals) * 3
        return f"{new:.{decimals}f}"
    return str(int(value) * 2 + 3)


def find_cases(run_dir: str, max_cases: int, seed: int):
    cases = []
    for trace_path in sorted(glob.glob(os.path.join(run_dir, "eval_*", "pipeline_trace.json"))):
        doc = os.path.basename(os.path.dirname(trace_path))[len("eval_"):]
        manifest = f"data/extracted_modalities/{doc}/extracted_manifest.json"
        if not os.path.exists(manifest):
            continue
        grounder = SpatialGrounder(manifest)
        with open(trace_path, encoding="utf-8") as f:
            queries = json.load(f)["queries"]
        for q in queries:
            cites = [c for c in grounder.resolve_citations(q["answer"]) if c.get("status") == "GROUNDED"]
            texts = [c for c in cites if c["modality"] == "text"]
            others = [c for c in cites if c["modality"] in ("table", "image")]
            if not texts or not others:
                continue
            for claim in split_into_sentences(normalize_text(q["answer"])):
                if len(claim.split()) < 5 or META_CLAIM_RE.search(claim):
                    continue  # meta-claims ("X appears in both ...") are about the document, not a fact
                nums = {n for n in _extract_numbers(claim)
                        if not (len(n) == 4 and n.isdigit() and 1900 <= int(n) <= 2100)}  # skip years
                if not nums or not any(is_distinctive(n) for n in nums):
                    continue
                t = next((c for c in texts if nums <= _extract_numbers(normalize_text(c["raw_content"]))), None)
                o = next((c for c in others if nums <= _extract_numbers(normalize_text(c["raw_content"]))), None)
                if t and o:
                    cases.append({"doc_id": doc, "query_id": q["query_id"], "claim": claim, "numbers": sorted(nums),
                                  "text": t, "other": o})
    random.Random(seed).shuffle(cases)
    # at most 2 cases per document so one paper doesn't dominate
    picked, per_doc = [], {}
    for c in cases:
        if per_doc.get(c["doc_id"], 0) < 2:
            picked.append(c)
            per_doc[c["doc_id"]] = per_doc.get(c["doc_id"], 0) + 1
        if len(picked) >= max_cases:
            break
    return picked, len(cases)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--max-cases", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--adjudicate", action="store_true")
    parser.add_argument("--out", default="experiments/cmci_validation/injected_results.json")
    args = parser.parse_args()

    adjudicator = None
    if args.adjudicate:
        from src.stage2_evaluation.conflict_adjudicator import ConflictAdjudicator
        adjudicator = ConflictAdjudicator()

    cases, available = find_cases(args.run, args.max_cases, args.seed)
    print(f"Agreeing text/table-or-figure claims found: {available}; using {len(cases)}", flush=True)

    rows = []
    for i, c in enumerate(cases, 1):
        target = random.Random(args.seed + i).choice([n for n in c["numbers"] if is_distinctive(n)])
        new_value = perturb_number(target)
        text_norm = normalize_text(c["text"]["raw_content"])
        injected_text = inject(text_norm, target, new_value)
        if injected_text == text_norm:
            continue
        variants = {
            "original": (c["text"]["raw_content"], "no_conflict"),
            "injected": (injected_text, "conflict"),
        }
        for variant, (text_content, label) in variants.items():
            cites = [
                {**c["text"], "raw_content": text_content},
                c["other"],
            ]
            row = {"case": i, "doc_id": c["doc_id"], "variant": variant, "label": label,
                   "claim": c["claim"][:300], "changed": f"{target} -> {new_value}" if variant == "injected" else ""}
            for name, adj in (("v2", None), ("v21", adjudicator)):
                if name == "v21" and adj is None:
                    continue
                r = compute_cmci_v2(c["claim"], cites, adjudicator=adj)
                row[f"{name}_status"] = r["status"]
                row[f"{name}_pred"] = r["status"] == "CONFLICT_DETECTED"
                if name == "v21":
                    row["judge"] = [d.get("adjudication", {}).get("verdict") for d in r["conflict_details"]]
            rows.append(row)
        print(f"[{i}/{len(cases)}] {c['doc_id']} {target}->{new_value}: "
              + " | ".join(f"{r['variant']}: v2={r.get('v2_status')} v21={r.get('v21_status', '-')}" for r in rows[-2:]), flush=True)

    def score(key):
        tp = sum(1 for r in rows if r.get(key) and r["label"] == "conflict")
        fp = sum(1 for r in rows if r.get(key) and r["label"] == "no_conflict")
        n_pos = sum(1 for r in rows if r["label"] == "conflict")
        n_neg = sum(1 for r in rows if r["label"] == "no_conflict")
        return {"recall_on_injected": tp / n_pos if n_pos else None,
                "false_alarm_rate_on_original": fp / n_neg if n_neg else None,
                "n_injected": n_pos, "n_original": n_neg}

    summary = {"available_cases": available, "used_cases": len(cases), "v2_nli_only": score("v2_pred")}
    if adjudicator:
        summary["v21_adjudicated"] = score("v21_pred")
    print(json.dumps(summary, indent=2))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
