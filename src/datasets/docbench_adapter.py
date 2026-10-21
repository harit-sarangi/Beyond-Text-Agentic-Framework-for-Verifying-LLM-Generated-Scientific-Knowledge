"""
DocBench adapter (Zou et al., 2024; https://github.com/Anni-Zou/DocBench).

Source layout (official download): <root>/<i>/<i>_qa.jsonl + <i>/<name>.pdf, i = 0..228.
Each QA line: question, answer, type, evidence. Types: text-only, multimodal-t (table),
multimodal-f (figure), meta-data, unanswerable, una-web (needs the web; excluded by default).
Domains by folder index: academia 0-48, finance 49-88, government 89-132, law 133-178, news 179-228.

Questions are kept verbatim (comparable with other DocBench systems); correctness is scored by
the LLM answer judge (src/stage2_evaluation/answer_judge.py).
"""
import argparse
import glob
import json
import os
import re
import shutil

DOMAINS = {"academia": (0, 48), "finance": (49, 88), "government": (89, 132), "law": (133, 178), "news": (179, 228)}
# Questions about the reference list itself: Stage 1 removes the bibliography by design (F58),
# so these are reported separately as out of scope.
_BIBLIOGRAPHY_Q = re.compile(r"\b(?:last|first)\s+reference\b|\bhow\s+many\s+references\b|\bnumber\s+of\s+references\b",
                             re.IGNORECASE)
TYPE_TO_MODALITY = {"text-only": "text", "multimodal-t": "table", "multimodal-f": "image",
                    "meta-data": "text", "unanswerable": "text", "una-web": "text"}


def domain_of(index: int) -> str:
    return next(d for d, (a, b) in DOMAINS.items() if a <= index <= b)


def build_queries(index: int, pdf_stem: str, qa_lines: list, include_una_web: bool = False) -> list:
    doc_id = f"docbench_{index}_{pdf_stem}"
    out = []
    for k, qa in enumerate(qa_lines):
        qtype = qa.get("type", "")
        if qtype == "una-web" and not include_una_web:
            continue
        out.append({
            "query_id": f"{doc_id}_q{k}",
            "question": qa["question"],
            "ground_truth": str(qa["answer"]),
            "gold_evidence": qa.get("evidence", ""),
            "docbench_type": qtype,      # kept for older readers; reports use question_type
            "question_type": qtype,
            "expected_modality": TYPE_TO_MODALITY.get(qtype, "text"),
            "none_gold": qtype in ("unanswerable", "una-web"),
            "judge_correctness": True,
            "out_of_scope": "needs_bibliography" if _BIBLIOGRAPHY_Q.search(qa["question"]) else None,
            "dataset": "docbench",
            "domain": domain_of(index),
        })
    return out


def export(source_root: str, domains=("academia",), corpus_dir: str = "data/raw_inputs/docbench",
           queries_path: str = "data/benchmark_queries_docbench.json", include_una_web: bool = False) -> dict:
    os.makedirs(corpus_dir, exist_ok=True)
    bank = {}
    for d in domains:
        a, b = DOMAINS[d]
        for i in range(a, b + 1):
            folder = os.path.join(source_root, str(i))
            pdfs = glob.glob(os.path.join(folder, "*.pdf"))
            if len(pdfs) != 1:
                print(f"skip {folder}: {len(pdfs)} PDFs")
                continue
            stem = os.path.splitext(os.path.basename(pdfs[0]))[0]
            with open(os.path.join(folder, f"{i}_qa.jsonl"), encoding="utf-8") as f:
                qa = [json.loads(line) for line in f if line.strip()]
            doc_id = f"docbench_{i}_{stem}"
            shutil.copyfile(pdfs[0], os.path.join(corpus_dir, doc_id + ".pdf"))
            bank[doc_id] = build_queries(i, stem, qa, include_una_web)
    with open(queries_path, "w", encoding="utf-8") as f:
        json.dump(bank, f, indent=1, ensure_ascii=False)
    return bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="DocBench data folder (contains 0/, 1/, ...)")
    ap.add_argument("--domains", nargs="+", default=["academia"], choices=list(DOMAINS))
    ap.add_argument("--include-una-web", action="store_true")
    args = ap.parse_args()
    bank = export(args.source, tuple(args.domains), include_una_web=args.include_una_web)
    from collections import Counter
    types = Counter(q["docbench_type"] for qs in bank.values() for q in qs)
    print(f"{len(bank)} documents, {sum(types.values())} questions {dict(types)} "
          f"-> data/benchmark_queries_docbench.json; PDFs in data/raw_inputs/docbench/")


if __name__ == "__main__":
    main()
