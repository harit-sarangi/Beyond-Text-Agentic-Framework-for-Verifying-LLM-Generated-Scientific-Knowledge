"""
Final evaluation set (decided Oct 16, 2026 with the supervisor's feedback), split into two balanced halves.

Rule (written down before any final result; seed 2026):
  excluded   the 23 development papers used for tuning (DocBench 12, ORKG 6, Vectara 5); papers from
             earlier full runs that were not used for tuning stay eligible
  ORKG       all matched papers (768 - 6 = 762); balanced by publication year
  DocBench   30 documents per domain (academia, finance, government, law, news) = 150; balanced by domain
  Vectara    150 papers with gold questions (>= 5 questions, >= 1 table/figure question), spread as evenly
             as possible over 8 subject groups (cs, econ, math, stat, q-bio, eess, q-fin, physics incl.
             astro-ph, cond-mat, quant-ph, hep, nlin, gr-qc, math-ph); balanced by group
  Vectara-noq the 100 papers without questions drawn on Oct 16 (general questions, reference-free only);
             balanced by group
  halves     within every stratum (year / domain / group): seeded shuffle, then A, B, A, B, ... (an odd
             stratum's extra item goes to the smaller half) -> two disjoint, equally sized halves, each a complete smaller evaluation across all datasets

    python draw_evaluation_set.py              # draw and record (refuses to re-draw)
    python draw_evaluation_set.py --prepare    # copy/download PDFs into data/raw_inputs/eval_{A,B}/, questions, extraction
    python draw_evaluation_set.py --list A     # document IDs of half A
"""
import argparse
import json
import os
import random
import shutil
import sys
from collections import defaultdict

SET_FILE = "data/final_pools/evaluation_set_2026-10-16.json"
SEED = 2026
DEV = {"docbench": {"docbench_0_P19-1598", "docbench_10_N18-2084", "docbench_11_D18-1360", "docbench_15_P18-1125",
                    "docbench_16_2020.acl-main.423", "docbench_17_N19-1421", "docbench_18_D18-1003",
                    "docbench_19_D18-1034", "docbench_2_P19-1164", "docbench_32_N18-1187", "docbench_3_D19-1539",
                    "docbench_5_C18-1117"},
       "orkg": {"orkg_R113067", "orkg_R193920", "orkg_R211380", "orkg_R280375", "orkg_R583205", "orkg_R605881"},
       "vectara": {"2402.07527v3", "2405.17070v2", "2408.07618v3", "2410.14077v2", "2412.18252v2"}}
PHYSICS = {"physics", "astro-ph", "cond-mat", "quant-ph", "hep-ph", "hep-th", "nlin", "gr-qc", "math-ph", "nucl-th"}


def _group(arxiv_cat: str) -> str:
    top = (arxiv_cat or "?").split(".")[0]
    return "physics" if top in PHYSICS else top


def _halves(strata: dict, rnd: random.Random) -> tuple:
    a, b = [], []
    for key in sorted(strata):
        items = sorted(strata[key])
        rnd.shuffle(items)
        first, second = (a, b) if len(a) <= len(b) else (b, a)   # an odd stratum's extra item goes to the smaller half
        first += items[0::2]
        second += items[1::2]
    return a, b


def draw() -> dict:
    from src.datasets.docbench_adapter import domain_of
    from src.datasets.orkg_adapter import OrkgEmpireAdapter
    from src.datasets.vectara_adapter import VectaraAdapter
    rnd = random.Random(SEED)
    out = {"rule": __doc__.strip().split("\n\n")[1], "seed": SEED, "parts": {}}

    # ORKG: all matched minus dev, by year
    by_year = defaultdict(list)
    for r, _ in OrkgEmpireAdapter().match_pdfs():
        d = f"orkg_{r['paperId']}"
        if d not in DEV["orkg"]:
            by_year[r["year"]].append(d)
    a, b = _halves(by_year, rnd)
    out["parts"]["orkg"] = {"A": a, "B": b, "strata": {str(k): len(v) for k, v in sorted(by_year.items())}}

    # DocBench: 30 per domain (non-dev), by domain
    bank = json.load(open("data/benchmark_queries_docbench.json", encoding="utf-8"))
    by_dom = defaultdict(list)
    for d in bank:
        if d not in DEV["docbench"]:
            by_dom[domain_of(int(d.split("_")[1]))].append(d)
    picked = {dom: rnd.sample(sorted(ids), min(30, len(ids))) for dom, ids in sorted(by_dom.items())}
    a, b = _halves(picked, rnd)
    out["parts"]["docbench"] = {"A": a, "B": b, "strata": {k: len(v) for k, v in picked.items()}}

    # Vectara with questions: 150 spread over subject groups
    cats = json.load(open("experiments/generalisation/vectara_arxiv_categories.json", encoding="utf-8"))
    va = VectaraAdapter()
    va.load_metadata()
    qmap = va.get_document_query_map()
    eligible = defaultdict(list)
    for d, qs in qmap.items():
        if d in DEV["vectara"] or len(qs) < 5:
            continue
        if any(va.queries.get(x, {}).get("source", "text") != "text" for x in qs):
            eligible[_group(cats.get(d))].append(d)
    for g in eligible:
        eligible[g] = sorted(eligible[g])
        rnd.shuffle(eligible[g])
    picked, quota = defaultdict(list), 150
    while quota and any(eligible.values()):          # round-robin over groups: as even as availability allows
        for g in sorted(eligible):
            if quota and eligible[g]:
                picked[g].append(eligible[g].pop())
                quota -= 1
    a, b = _halves(picked, rnd)
    out["parts"]["vectara"] = {"A": a, "B": b, "strata": {k: len(v) for k, v in sorted(picked.items())}}

    # Vectara without questions: the 100 drawn on Oct 16, by group
    noq = json.load(open("experiments/generalisation/vectara_noq_sample.json", encoding="utf-8"))["picked"]
    by_g = defaultdict(list)
    for d in noq:
        by_g[_group(cats.get(d))].append(d)
    a, b = _halves(by_g, rnd)
    out["parts"]["vectara_noq"] = {"A": a, "B": b, "strata": {k: len(v) for k, v in sorted(by_g.items())}}
    return out


def prepare(es: dict):
    from src.datasets.orkg_adapter import OrkgEmpireAdapter, build_queries
    from src.datasets.vectara_adapter import VectaraAdapter
    from src.pipeline_core import ensure_manifest
    matched = {f"orkg_{r['paperId']}": (r, p) for r, p in OrkgEmpireAdapter().match_pdfs()}
    va = VectaraAdapter()
    va.load_metadata()
    orkg_bank = json.load(open("data/benchmark_queries_orkg.json", encoding="utf-8"))
    vec_bank = json.load(open("data/benchmark_queries_vectara.json", encoding="utf-8"))
    vec_have = {q["doc_id"] for q in vec_bank}
    search = ["data/raw_inputs/docbench", "data/raw_inputs/docbench_domains", "data/raw_inputs/vectara",
              "data/raw_inputs/pool_A", "data/raw_inputs/pool_B", "data/raw_inputs/vectara_noq", "data/raw_inputs/orkg"]
    for half in ("A", "B"):
        folder = f"data/raw_inputs/eval_{half}"
        os.makedirs(folder, exist_ok=True)
        for part, d in es["parts"].items():
            for doc in d[half]:
                dst = os.path.join(folder, doc + ".pdf")
                if os.path.exists(dst):
                    continue
                src = next((os.path.join(f, doc + ".pdf") for f in search if os.path.exists(os.path.join(f, doc + ".pdf"))), None)
                if src:
                    shutil.copyfile(src, dst)
                elif part == "orkg":
                    shutil.copyfile(matched[doc][1], dst)
                else:
                    va.download_paper_pdf(doc, output_dir=folder)
                if part == "orkg":
                    orkg_bank.setdefault(doc, build_queries(matched[doc][0]))
        missing = [doc for doc in es["parts"]["vectara"][half] if doc not in vec_have]
        if missing:
            tmp = "data/final_pools/_vec_tmp.json"
            vec_bank += va.export_benchmark_queries(doc_ids=missing, output_path=tmp)
            vec_have |= set(missing)
            os.remove(tmp)
    json.dump(orkg_bank, open("data/benchmark_queries_orkg.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(vec_bank, open("data/benchmark_queries_vectara.json", "w", encoding="utf-8"), indent=2)
    for half in ("A", "B"):
        folder = f"data/raw_inputs/eval_{half}"
        n = 0
        for f in sorted(os.listdir(folder)):
            try:
                ensure_manifest(os.path.join(folder, f), log=lambda m: None)
                n += 1
            except Exception as e:
                print("extraction failed:", f, e, flush=True)
        print(f"half {half}: {n} documents ready in {folder}", flush=True)


SUBSETS_FILE = "data/final_pools/subsets_2026-10-17.json"


def draw_subsets(es: dict) -> dict:
    """Comparison and repeat subsets of half A, fixed before any result (Oct 17, seed 2026).
    comparison: ORKG 2 per publication year, DocBench 5 per domain, Vectara 3 per subject group (as far as
    available) -> every alternative configuration is compared PAIRED with the default on the same papers.
    repeats: 10 per dataset from the comparison subset -> 3 extra repeats (fresh answers and verdicts)."""
    from src.datasets.docbench_adapter import domain_of
    rnd = random.Random(SEED + 1)
    a = es["parts"]
    years = {}
    from src.datasets.orkg_adapter import OrkgEmpireAdapter
    year_of = {f"orkg_{r['paperId']}": r["year"] for r, _ in OrkgEmpireAdapter().match_pdfs()}
    cats = json.load(open("experiments/generalisation/vectara_arxiv_categories.json", encoding="utf-8"))

    def pick(ids, key, n):
        strata = defaultdict(list)
        for d in sorted(ids):
            strata[key(d)].append(d)
        out = []
        for k in sorted(strata):
            out += rnd.sample(strata[k], min(n, len(strata[k])))
        return out
    comp = {"orkg": pick(a["orkg"]["A"], lambda d: year_of.get(d), 2),
            "docbench": pick(a["docbench"]["A"], lambda d: domain_of(int(d.split("_")[1])), 5),
            "vectara": pick(a["vectara"]["A"], lambda d: _group(cats.get(d)), 3)}
    rep = {k: sorted(rnd.sample(v, min(10, len(v)))) for k, v in comp.items()}
    return {"rule": draw_subsets.__doc__.strip(), "seed": SEED + 1, "comparison": comp, "repeats": rep}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--list", choices=["A", "B"])
    ap.add_argument("--subsets", action="store_true", help="draw/record the comparison and repeat subsets of half A")
    args = ap.parse_args()
    if os.path.exists(SET_FILE):
        es = json.load(open(SET_FILE, encoding="utf-8"))
    else:
        es = draw()
        os.makedirs(os.path.dirname(SET_FILE), exist_ok=True)
        json.dump(es, open(SET_FILE, "w", encoding="utf-8"), indent=1)
        print("evaluation set recorded in", SET_FILE)
    for part, d in es["parts"].items():
        print(f"{part:12s} A {len(d['A']):4d}  B {len(d['B']):4d}  strata {d['strata']}")
    if args.subsets:
        if os.path.exists(SUBSETS_FILE):
            sub = json.load(open(SUBSETS_FILE, encoding="utf-8"))
        else:
            sub = draw_subsets(es)
            json.dump(sub, open(SUBSETS_FILE, "w", encoding="utf-8"), indent=1)
            print("subsets recorded in", SUBSETS_FILE)
        for name in ("comparison", "repeats"):
            print(name, {k: len(v) for k, v in sub[name].items()})
    if args.list:
        print(" ".join(sum((d[args.list] for d in es["parts"].values()), [])))
    if args.prepare:
        prepare(es)


if __name__ == "__main__":
    main()
