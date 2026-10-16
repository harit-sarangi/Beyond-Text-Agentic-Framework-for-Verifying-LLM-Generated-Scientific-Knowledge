"""
Mines candidate REAL cross-modal conflicts for the CMCI validation set (E3, real part).

Sources (all from data we already have, no API calls):
  1. text vs table inside a paper: a text sentence that refers to "Table N" and states a number that is
     NOT in Table N, while Table N holds a near value of the same form (e.g. 91.2 vs 92.1, 0.83 vs 0.86).
     Most such cases are rounding, derived numbers or extraction errors; some are real inconsistencies.
  2. image checks of the faithfulness metric that found a claim CONTRADICTED by the cited figure/table.
  3. CMCI v2.1 conflicts confirmed in earlier runs.

Writes a review folder in the format of the CMCI labelling app, so the candidates are labelled blind:
    python experiments/cmci_validation/mine_real_conflicts.py
    streamlit run experiments/labeling/cmci_labeling.py      (choose review_mined_real)
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

NUM = re.compile(r"(?<![\w.])(\d{1,4}\.\d{1,3})(?![\w.]*\d)")       # decimals: the values worth checking
TABLE_REF = re.compile(r"\btab(?:le|\.)\s*(\d+)\b", re.IGNORECASE)
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def table_number(t: dict):
    m = re.search(r"table[_\s-]*(\d+)\b", (t.get("id", "") + " " + (t.get("caption") or "")[:30]).lower())
    return int(m.group(1)) if m else None


def numbers(text: str) -> set:
    return set(NUM.findall(text or ""))


def near(x: str, y: str) -> bool:
    """Same form (decimal places), different value, close (<= 6% apart) or digit-swapped."""
    if x == y or len(x.split(".")[1]) != len(y.split(".")[1]):
        return False
    fx, fy = float(x), float(y)
    if sorted(x) == sorted(y):
        return True
    return max(fx, fy) > 0 and abs(fx - fy) / max(fx, fy) <= 0.06


def table_rows_with(md: str, value: str, limit: int = 3) -> str:
    rows = [r for r in (md or "").splitlines() if value in r]
    head = (md or "").splitlines()[:2]
    return "\n".join(head + rows[:limit])


def mine_text_table(manifest_path: str) -> list:
    m = json.load(open(manifest_path, encoding="utf-8"))
    doc_id = os.path.basename(os.path.dirname(manifest_path))
    mods = m.get("modalities", {})
    tables = {}
    for t in mods.get("tables", []):
        n = table_number(t)
        if n is not None:
            tables.setdefault(n, t)
    all_table_numbers = set().union(*(numbers(t.get("markdown", "")) for t in mods.get("tables", []))) if mods.get("tables") else set()
    out = []
    for b in mods.get("text", []):
        # a paragraph that refers to exactly one table: its numbers are claims about that table
        refs = set(int(x) for x in TABLE_REF.findall(b.get("content", "")))
        for n in sorted(refs):
          t = tables.get(n)
          if not t or len(numbers(t.get("markdown", ""))) < 3:   # table missing or not really extracted
              continue
          tnums = numbers(t.get("markdown", ""))
          for sent in SENT.split(b.get("content", "")):
            for x in numbers(sent):
                if x in all_table_numbers:   # stated somewhere in a table: no conflict candidate
                    continue
                close = sorted((y for y in tnums if near(x, y)), key=lambda y: abs(float(y) - float(x)))
                if close:
                    y = close[0]
                    out.append({"doc_id": doc_id, "source": "text_vs_table", "claim": sent.strip()[:600],
                                "text": {"asset_id": b["id"], "evidence": b.get("content", "")[:1500]},
                                "table": {"asset_id": t["id"], "evidence": ((t.get("caption") or "")[:300] + "\n"
                                                                             + table_rows_with(t.get("markdown", ""), y))[:1500]},
                                "values": {"text": x, "table": y, "swapped_digits": sorted(x) == sorted(y)}})
    return out


def _block_text(doc_id: str, asset_id: str) -> str:
    mp = f"data/extracted_modalities/{doc_id}/extracted_manifest.json"
    if not os.path.exists(mp):
        return ""
    for b in json.load(open(mp, encoding="utf-8")).get("modalities", {}).get("text", []):
        if b.get("id") == asset_id:
            return b.get("content", "")
    return ""


def mine_runs(report_root: str) -> list:
    """Image-check CONTRADICTED records and confirmed CMCI conflicts from earlier runs (one per claim)."""
    out, seen = [], set()
    for trace in glob.glob(os.path.join(report_root, "Stage_2_Report_*", "eval_*", "pipeline_trace.json")):
        try:
            t = json.load(open(trace, encoding="utf-8"))
        except Exception:
            continue
        doc = t.get("doc_id")
        for q in t.get("queries", []):
            cited = {c.get("asset_id"): c for c in (q.get("cited_evidence") or []) if isinstance(c, dict)}
            for r in (q.get("metrics", {}).get("visual_support") or []):
                if r.get("verdict") != "CONTRADICTED" or (doc, r.get("claim")) in seen:
                    continue
                seen.add((doc, r.get("claim")))
                # the cited text block that shares most words with the claim, in full from the extraction
                claim_words = set(re.findall(r"\w+", (r.get("claim") or "").lower()))
                texts = sorted((c for c in cited.values() if str(c.get("asset_id", "")).startswith("txt_")),
                               key=lambda c: -len(claim_words & set(re.findall(r"\w+", (c.get("text_span") or "").lower()))))
                if not texts:
                    continue                      # nothing to compare the figure with
                t_id = texts[0]["asset_id"]
                out.append({"doc_id": doc, "source": "image_check_contradicted", "claim": r.get("claim", ""),
                            "question": q.get("question", ""),
                            "text": {"asset_id": t_id, "evidence": (_block_text(doc, t_id) or texts[0].get("text_span") or "")[:1500]},
                            "image": {"asset_id": r.get("evidence_id", ""),
                                      "evidence": "Image check (gpt-4o) saw: " + (r.get("seen") or "")}})
            det = q.get("cmci_details") or []
            for pair in (det if isinstance(det, list) else det.get("pairs") or []):
                if not isinstance(pair, dict) or pair.get("status") != "CONFLICT":
                    continue
                key = (doc, pair.get("claim"))
                if key in seen:
                    continue
                seen.add(key)
                sides = {k: v for k, v in pair.items() if isinstance(v, dict) and "evidence" in v}
                out.append({"doc_id": doc, "source": "cmci_confirmed", "claim": pair.get("claim", ""),
                            "question": q.get("question", ""), **sides})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-text-table", type=int, default=15)
    ap.add_argument("--out", default="experiments/cmci_validation/review_mined_real")
    args = ap.parse_args()
    tt = []
    for mp in sorted(glob.glob("data/extracted_modalities/*/extracted_manifest.json")):
        tt += mine_text_table(mp)
    # digit swaps first (typo-like), then smallest relative difference; at most 3 per paper
    tt.sort(key=lambda c: (not c["values"]["swapped_digits"],
                           abs(float(c["values"]["text"]) - float(c["values"]["table"])) / max(float(c["values"]["table"]), 1e-9)))
    per_doc, picked = {}, []
    for c in tt:
        if per_doc.get(c["doc_id"], 0) < 3 and len(picked) < args.max_text_table:
            per_doc[c["doc_id"]] = per_doc.get(c["doc_id"], 0) + 1
            picked.append(c)
    runs = mine_runs("reports/Stage_2_Reports")
    os.makedirs(args.out, exist_ok=True)
    items = []
    for i, c in enumerate(runs + picked):
        sides = {k: c[k] for k in ("text", "table", "image") if k in c}
        detail = {"claim": c["claim"], "modality_pair": " vs ".join(sides), "candidate_source": c["source"],
                  "status": "CANDIDATE", **sides}
        if "values" in c:
            detail["values"] = c["values"]
        items.append({"doc_id": c["doc_id"], "query_id": c["source"], "question": c.get("question", ""),
                      # content-based ID: stable when the list is regenerated (position-based IDs shifted, Oct 15)
                      "item_id": f"{c['doc_id']}::{c['source']}::" + hashlib.sha1(c["claim"].encode("utf-8")).hexdigest()[:8],
                      "kind": "mined_pair", "detail": detail})
    with open(os.path.join(args.out, "review_items.jsonl"), "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    summary = {"text_vs_table_candidates_found": len(tt), "text_vs_table_kept": len(picked),
               "from_runs": len(runs), "items": len(items)}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
