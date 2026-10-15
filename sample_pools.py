"""
Final-run document pools (two disjoint pools, A and B), fixed BEFORE any final result exists.

Rule (written down Oct 15, 2026, seed 2026):
  eligible   DocBench: the 49 academic papers minus the 12 development papers (37);
             ORKG EmpiRE: the 768 papers matched to the IEEE PDFs minus the 66 already used (702);
             Vectara: papers with >= 5 questions and >= 1 table/figure question (283) minus the 20 used (263)
  order      one seeded shuffle per dataset (sorted IDs, random.Random(seed))
  pools      A = positions 1, 3, 5, ...; B = positions 2, 4, 6, ...  -> for any size n, A and B are the
             first n of their sequences: disjoint, and fixed whatever sizes are chosen later
  DocBench   only 37 papers: --docbench split (A/B alternate, 18-19 each) or both (all 37 in A and B)

    python sample_pools.py                                   # write data/final_pools/pools.json
    python sample_pools.py --prepare --orkg 380 --vectara 100   # copy/download PDFs, merge questions, extract
    python sample_pools.py --list A --orkg 300 --vectara 50     # doc IDs of pool A at these sizes

Preparing copies ORKG PDFs and downloads Vectara PDFs into data/raw_inputs/pool_{A,B}/, merges their
questions into the existing question banks (existing entries unchanged) and extracts them (free; figure
descriptions are made during the runs).
"""
import argparse
import json
import os
import random
import shutil
import sys

POOLS_FILE = "data/final_pools/pools.json"
DEV = {"docbench": {"docbench_0_P19-1598", "docbench_10_N18-2084", "docbench_11_D18-1360", "docbench_15_P18-1125",
                    "docbench_16_2020.acl-main.423", "docbench_17_N19-1421", "docbench_18_D18-1003",
                    "docbench_19_D18-1034", "docbench_2_P19-1164", "docbench_32_N18-1187", "docbench_3_D19-1539",
                    "docbench_5_C18-1117"}}


def eligible() -> dict:
    from src.datasets.orkg_adapter import OrkgEmpireAdapter
    from src.datasets.vectara_adapter import VectaraAdapter
    docbench = sorted(json.load(open("data/benchmark_queries_docbench.json", encoding="utf-8")))
    orkg_used = set(json.load(open("data/benchmark_queries_orkg.json", encoding="utf-8")))
    orkg = sorted({f"orkg_{r['paperId']}" for r, _ in OrkgEmpireAdapter().match_pdfs()} - orkg_used)
    va = VectaraAdapter()
    va.load_metadata()
    used = {q["doc_id"] for q in json.load(open("data/benchmark_queries_vectara.json", encoding="utf-8"))}
    qmap = va.get_document_query_map()
    vectara = sorted(d for d, q in qmap.items() if len(q) >= 5 and d not in used
                     and any(va.queries.get(x, {}).get("source", "text") != "text" for x in q))
    return {"docbench": [d for d in docbench if d not in DEV["docbench"]], "orkg": orkg, "vectara": vectara}


def build(seed: int) -> dict:
    out = {"rule": __doc__.strip().split("\n\n")[1], "seed": seed, "datasets": {}}
    for ds, ids in eligible().items():
        order = list(ids)
        random.Random(seed).shuffle(order)
        out["datasets"][ds] = {"eligible": len(ids), "A": order[0::2], "B": order[1::2], "order": order}
    return out


def pool(pools: dict, name: str, sizes: dict, docbench_mode: str) -> dict:
    res = {}
    for ds, d in pools["datasets"].items():
        if ds == "docbench":
            res[ds] = d["order"] if docbench_mode == "both" else d[name]
        else:
            res[ds] = d[name][:sizes[ds]]
    return res


def prepare(pools: dict, sizes: dict, docbench_mode: str):
    from src.datasets.orkg_adapter import OrkgEmpireAdapter, build_queries
    from src.datasets.vectara_adapter import VectaraAdapter
    from src.pipeline_core import ensure_manifest
    matched = {f"orkg_{r['paperId']}": (r, p) for r, p in OrkgEmpireAdapter().match_pdfs()}
    va = VectaraAdapter()
    va.load_metadata()
    orkg_bank = json.load(open("data/benchmark_queries_orkg.json", encoding="utf-8"))
    vec_bank = json.load(open("data/benchmark_queries_vectara.json", encoding="utf-8"))
    vec_have = {q["doc_id"] for q in vec_bank}
    for name in ("A", "B"):
        folder = f"data/raw_inputs/pool_{name}"
        os.makedirs(folder, exist_ok=True)
        p = pool(pools, name, sizes, docbench_mode)
        for d in p["docbench"]:
            src = f"data/raw_inputs/docbench/{d}.pdf"
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(folder, d + ".pdf"))
        for d in p["orkg"]:
            r, src = matched[d]
            shutil.copyfile(src, os.path.join(folder, d + ".pdf"))
            orkg_bank.setdefault(d, build_queries(r))
        new_vec = [d for d in p["vectara"]]
        for d in new_vec:
            va.download_paper_pdf(d, output_dir=folder)
        missing = [d for d in new_vec if d not in vec_have]
        if missing:
            tmp = "data/final_pools/_vectara_tmp.json"
            vec_bank += va.export_benchmark_queries(doc_ids=missing, output_path=tmp)
            vec_have |= set(missing)
            os.remove(tmp)
        print(f"pool {name}: {sum(len(v) for v in p.values())} papers in {folder}", flush=True)
    json.dump(orkg_bank, open("data/benchmark_queries_orkg.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(vec_bank, open("data/benchmark_queries_vectara.json", "w", encoding="utf-8"), indent=2)
    # extraction only (free); figure descriptions are made during the runs
    for name in ("A", "B"):
        folder = f"data/raw_inputs/pool_{name}"
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith(".pdf"):
                try:
                    ensure_manifest(os.path.join(folder, f), log=lambda m: None)
                except Exception as e:
                    print("extraction failed:", f, e, flush=True)
        print(f"pool {name}: extracted", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--orkg", type=int, default=300)
    ap.add_argument("--vectara", type=int, default=50)
    ap.add_argument("--docbench", choices=["split", "both"], default="split")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--list", choices=["A", "B"])
    args = ap.parse_args()
    if os.path.exists(POOLS_FILE):
        pools = json.load(open(POOLS_FILE, encoding="utf-8"))
        if pools["seed"] != args.seed:
            sys.exit(f"{POOLS_FILE} was made with seed {pools['seed']}; the pools are fixed - do not re-draw them.")
    else:
        os.makedirs(os.path.dirname(POOLS_FILE), exist_ok=True)
        pools = build(args.seed)
        json.dump(pools, open(POOLS_FILE, "w", encoding="utf-8"), indent=1)
        print("pools written to", POOLS_FILE)
    sizes = {"orkg": args.orkg, "vectara": args.vectara}
    for ds, d in pools["datasets"].items():
        print(f"{ds:9s} eligible {d['eligible']:4d}  pool A max {len(d['A'])}  pool B max {len(d['B'])}")
    if args.list:
        print(" ".join(sum(pool(pools, args.list, sizes, args.docbench).values(), [])))
    if args.prepare:
        prepare(pools, sizes, args.docbench)


if __name__ == "__main__":
    main()
