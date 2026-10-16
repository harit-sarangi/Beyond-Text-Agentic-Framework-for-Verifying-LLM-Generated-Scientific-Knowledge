"""
CMCI validation set v2 (thesis experiment E3): one file with every case and its known label.

Sources (each case records its source, so results are reported per source):
  written          the 22 hand-written controlled cases (cases.json; written by the metric's designer
                   -> optimistic, reported separately)
  paper_numeric    REAL evidence from the papers: a sentence whose number appears in the table its
                   paragraph refers to. original = text + table as printed (no_conflict); injected = the
                   number changed in the text only (conflict)
  paper_direction  as above, but a comparison word is flipped in the text ("higher" -> "lower") (conflict)
  hard_negative    real answers whose evidence pair NLI flagged as conflicting but the human labelled
                   "not a conflict" (review_v21b labels): the cases a naive metric gets wrong
  mined_real       real candidates from our runs, labelled by the user (review_mined_real/labels.jsonl);
                   only labelled items are used

    python experiments/cmci_validation/build_validation_set.py [--per-doc 1] [--max-docs 40]
Output: experiments/cmci_validation/validation_set_v2.json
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

from experiments.cmci_validation.mine_real_conflicts import NUM, SENT, TABLE_REF, numbers, table_number  # noqa: E402

DIRECTION = [("higher", "lower"), ("lower", "higher"), ("outperforms", "underperforms"), ("better", "worse"),
             ("worse", "better"), ("increases", "decreases"), ("decreases", "increases"), ("improves", "degrades"),
             ("best", "worst"), ("larger", "smaller"), ("smaller", "larger")]


def perturb(value: str) -> str:
    decimals = len(value.split(".")[1])
    return f"{float(value) * 1.37 + 3 * 10 ** -decimals:.{decimals}f}"


def replace_value(text: str, value: str, new: str) -> str:
    return re.sub(rf"(?<![\w.]){re.escape(value)}(?![\w]|\.\d)", new, text)


def paper_cases(max_docs: int, per_doc: int, seed: int) -> list:
    rnd = random.Random(seed)
    candidates = {}
    for mp in sorted(glob.glob("data/extracted_modalities/*/extracted_manifest.json")):
        doc = os.path.basename(os.path.dirname(mp))
        mods = json.load(open(mp, encoding="utf-8")).get("modalities", {})
        tables = {table_number(t): t for t in mods.get("tables", []) if table_number(t) is not None}
        for b in mods.get("text", []):
            content = b.get("content", "")
            refs = set(int(x) for x in TABLE_REF.findall(content))
            for n in refs:
                t = tables.get(n)
                if not t:
                    continue
                tnums = numbers(t.get("markdown", ""))
                for sent in SENT.split(content):
                    words = len(sent.split())
                    shared = [x for x in numbers(sent) if x in tnums]
                    if shared and 8 <= words <= 60:
                        candidates.setdefault(doc, []).append((b, t, sent.strip(), shared[0]))
    docs = sorted(candidates)
    rnd.shuffle(docs)
    out = []
    for doc in docs[:max_docs]:
        for b, t, sent, x in rnd.sample(candidates[doc], min(per_doc, len(candidates[doc]))):
            table_ev = ((t.get("caption") or "")[:300] + "\n" + (t.get("markdown") or ""))[:2500]
            base = {"doc_id": doc, "answer": sent,
                    "text_id": b["id"], "table_id": t["id"]}
            text = b.get("content", "")
            out.append({**base, "id": f"{doc}::{b['id']}::orig", "source": "paper_numeric", "label": "no_conflict",
                        "evidence": [{"modality": "text", "content": text}, {"modality": "table", "content": table_ev}]})
            new = perturb(x)
            out.append({**base, "id": f"{doc}::{b['id']}::num", "source": "paper_numeric", "label": "conflict",
                        "change": f"text: {x} -> {new}",
                        "evidence": [{"modality": "text", "content": replace_value(text, x, new)},
                                     {"modality": "table", "content": table_ev}]})
            low = sent.lower()
            for a, z in DIRECTION:
                if re.search(rf"\b{a}\b", low):
                    flipped = re.sub(rf"\b{a}\b", z, text, flags=re.IGNORECASE)
                    out.append({**base, "id": f"{doc}::{b['id']}::dir", "source": "paper_direction", "label": "conflict",
                                "change": f"text: {a} -> {z}",
                                "evidence": [{"modality": "text", "content": flipped}, {"modality": "table", "content": table_ev}]})
                    break
    return out


def written_cases() -> list:
    data = json.load(open("experiments/cmci_validation/cases.json", encoding="utf-8"))
    return [{"id": c["id"], "source": "written", "category": c.get("category"), "label": c["label"],
             "answer": c["answer"], "evidence": c["evidence"]} for c in data["cases"]]


def _labels(folder: str) -> dict:
    p = os.path.join(folder, "labels.jsonl")
    latest = {}
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                latest[r["item_id"]] = r
    return latest


def _pair_case(it: dict, source: str, label: str) -> dict:
    d = it["detail"]
    sides = [(k, v) for k, v in d.items() if isinstance(v, dict) and "evidence" in v]
    return {"id": it["item_id"], "source": source, "label": label, "doc_id": it["doc_id"], "answer": d.get("claim", ""),
            "evidence": [{"modality": k, "content": v.get("evidence", ""), "asset_id": v.get("asset_id")} for k, v in sides]}


def hard_negatives(n: int) -> list:
    folder = "experiments/cmci_validation/review_v21b"
    labels = _labels(folder)
    items = [json.loads(l) for l in open(os.path.join(folder, "review_items.jsonl"), encoding="utf-8") if l.strip()]
    pairs = [it for it in items if "pair" in it.get("kind", "") and labels.get(it["item_id"], {}).get("label") == "no_conflict"]
    pairs.sort(key=lambda it: -float(it["detail"].get("nli_conflict_probability") or 0))
    return [_pair_case(it, "hard_negative", "no_conflict") for it in pairs[:n]]


def mined_real() -> list:
    folder = "experiments/cmci_validation/review_mined_real"
    if not os.path.exists(os.path.join(folder, "review_items.jsonl")):
        return []
    labels = _labels(folder)
    out = []
    for l in open(os.path.join(folder, "review_items.jsonl"), encoding="utf-8"):
        it = json.loads(l)
        lab = labels.get(it["item_id"], {}).get("label")
        if lab in ("conflict", "no_conflict"):
            case = _pair_case(it, "mined_real", lab)
            # the image side's text is the image checker's reading; CMCI reads the figure's stored description
            for e in case["evidence"]:
                if e["modality"] == "image" and e["content"].startswith("Image check"):
                    e["content"] = _figure_text(it["doc_id"], e.get("asset_id"))
            out.append(case)
    return out


def _figure_text(doc_id: str, asset_id: str) -> str:
    mp = f"data/extracted_modalities/{doc_id}/extracted_manifest.json"
    if not os.path.exists(mp):
        return ""
    for f in json.load(open(mp, encoding="utf-8")).get("modalities", {}).get("images", []):
        if f.get("id") == asset_id:
            pv = f.get("parsed_vision")
            desc = pv.get("description", "") if isinstance(pv, dict) else (pv or "")
            return ((f.get("caption") or "") + "\n" + str(desc))[:2500]
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-docs", type=int, default=40)
    ap.add_argument("--per-doc", type=int, default=1)
    ap.add_argument("--hard-negatives", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="experiments/cmci_validation/validation_set_v2.json")
    args = ap.parse_args()
    cases = written_cases() + paper_cases(args.max_docs, args.per_doc, args.seed) + hard_negatives(args.hard_negatives) + mined_real()
    from collections import Counter
    counts = Counter((c["source"], c["label"]) for c in cases)
    json.dump({"description": __doc__.strip().splitlines()[0], "seed": args.seed,
               "counts": {f"{s}/{l}": n for (s, l), n in sorted(counts.items())}, "cases": cases},
              open(args.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(len(cases), "cases")
    for (s, l), n in sorted(counts.items()):
        print(f"  {s:16s} {l:12s} {n}")


if __name__ == "__main__":
    main()
