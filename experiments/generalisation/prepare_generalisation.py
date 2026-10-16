"""
Generalisation beyond academic papers (supervisor's request, Oct 16) - FREE preparation step.

Part A  DocBench's other domains (finance, government, law, news: 180 documents with gold answers)
        -> PDFs in data/raw_inputs/docbench_domains/, questions added to the DocBench question bank
           (the academic questions must stay identical - checked before writing).
Part B  Vectara papers WITHOUT questions (no gold answers; reference-free scoring only): a seeded
        sample, downloaded to data/raw_inputs/vectara_noq/.

Then every document is extracted (no API calls; figure descriptions are made during the runs) and
profiled: pages, text blocks, tables, figures, extraction seconds, errors.

    python experiments/generalisation/prepare_generalisation.py --docbench-source "D:/Thesis/Data/DocBench papers/data" [--vectara-sample 100]
Output: experiments/generalisation/profile.json (+ per-domain summary printed)
"""
import argparse
import json
import os
import random
import shutil
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

BANK = "data/benchmark_queries_docbench.json"
OTHER = ("finance", "government", "law", "news")


def part_a(source: str) -> list:
    from src.datasets import docbench_adapter as db
    old = json.load(open(BANK, encoding="utf-8"))
    tmp_bank = "data/final_pools/_docbench_all.json"
    tmp_dir = "data/raw_inputs/_docbench_all"
    bank = db.export(source, ("academia",) + OTHER, corpus_dir=tmp_dir, queries_path=tmp_bank)
    changed = [d for d in old if bank.get(d) != old[d]]
    if changed:
        sys.exit(f"academic questions would change for {len(changed)} documents, e.g. {changed[:3]} - stopped")
    out_dir = "data/raw_inputs/docbench_domains"
    os.makedirs(out_dir, exist_ok=True)
    new_ids = []
    for doc_id in bank:
        idx = int(doc_id.split("_")[1])
        if db.domain_of(idx) in OTHER:
            shutil.move(os.path.join(tmp_dir, doc_id + ".pdf"), os.path.join(out_dir, doc_id + ".pdf"))
            new_ids.append(doc_id)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    json.dump(bank, open(BANK, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    os.remove(tmp_bank)
    return [os.path.join(out_dir, d + ".pdf") for d in new_ids]


def part_b(n: int, seed: int) -> list:
    from src.datasets.vectara_adapter import VectaraAdapter
    va = VectaraAdapter()
    va.load_metadata()
    with_q = set(va.get_document_query_map())
    pool = sorted(d for d in va.pdf_urls if d not in with_q)
    picked = random.Random(seed).sample(pool, min(n, len(pool)))
    out_dir = "data/raw_inputs/vectara_noq"
    paths = []
    for d in picked:
        p = va.download_paper_pdf(d, output_dir=out_dir)
        if p:
            paths.append(p)
        time.sleep(1.0)            # polite to arXiv / Hugging Face
    json.dump({"seed": seed, "eligible_without_questions": len(pool), "picked": picked},
              open("experiments/generalisation/vectara_noq_sample.json", "w"), indent=1)
    return paths


def profile(paths: list, group_of) -> list:
    from src.pipeline_core import ensure_manifest
    import pymupdf
    rows = []
    for p in paths:
        doc_id = os.path.splitext(os.path.basename(p))[0]
        t0 = time.time()
        row = {"doc_id": doc_id, "group": group_of(doc_id)}
        try:
            with pymupdf.open(p) as d:
                row["pages"] = len(d)
            _, mp = ensure_manifest(p, log=lambda m: None)
            m = json.load(open(mp, encoding="utf-8"))
            mods = m.get("modalities", {})
            row.update({"text_blocks": len(mods.get("text", [])), "tables": len(mods.get("tables", [])),
                        "figures": len(mods.get("images", [])), "errors": len(m.get("extraction_errors") or [])})
        except Exception as e:
            row["failed"] = str(e)[:200]
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docbench-source", required=True)
    ap.add_argument("--vectara-sample", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    from src.datasets.docbench_adapter import domain_of
    a = part_a(args.docbench_source)
    print(f"Part A: {len(a)} DocBench documents (other domains)", flush=True)
    b = part_b(args.vectara_sample, args.seed)
    print(f"Part B: {len(b)} Vectara papers without questions", flush=True)

    def group_of(doc_id):
        return domain_of(int(doc_id.split("_")[1])) if doc_id.startswith("docbench_") else "vectara_noq"
    rows = profile(a + b, group_of)
    summary = {}
    for g in sorted({r["group"] for r in rows}):
        rs = [r for r in rows if r["group"] == g and "failed" not in r]
        summary[g] = {"documents": len([r for r in rows if r["group"] == g]), "failed": sum(1 for r in rows if r["group"] == g and "failed" in r),
                      **{f"{k}_median": statistics.median([r[k] for r in rs]) if rs else None
                         for k in ("pages", "text_blocks", "tables", "figures", "seconds")},
                      "figures_total": sum(r["figures"] for r in rs), "tables_total": sum(r["tables"] for r in rs),
                      "docs_with_zero_tables": sum(1 for r in rs if r["tables"] == 0)}
    json.dump({"summary": summary, "documents": rows}, open("experiments/generalisation/profile.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
