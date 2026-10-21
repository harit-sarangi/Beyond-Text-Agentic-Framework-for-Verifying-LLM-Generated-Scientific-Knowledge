"""
E10 dataset-independence test (ANALYSIS_PLAN D5): converts three datasets never used in development into
the common question format (README "Use your own dataset"). Nothing in the pipeline is changed; the run
uses the frozen code with --queries-file.

  QASPER          allenai/qasper, test split (CC-BY-4.0): NLP papers; extractive / free-form / yes-no /
                  unanswerable answers by several annotators; gold evidence paragraphs. PDFs from arXiv.
  SPIQA           google/spiqa, test-A (CC-BY-4.0): questions about one figure or table of a CS paper.
                  PDFs from arXiv.
  MMLongBench-Doc yubo2333/MMLongBench-Doc: long multimodal documents of 7 kinds, partly "Not answerable";
                  PDFs from the dataset (no licence tag: used for evaluation only, not redistributed).

Rules (fixed before any result): a seeded order of 25 documents per dataset (seed 2026; MMLongBench-Doc
round-robin over its document kinds); the first --n usable documents are placed in the corpus folder (a
document whose PDF cannot be downloaded or has no text layer is skipped, the next one in the order taken,
and the skip recorded); the questions are kept word for word, no instruction added; document IDs get a
dataset prefix (QASPER/SPIQA use arXiv IDs, which could collide with Vectara papers).

    python experiments/new_datasets/convert_new_datasets.py --dataset all --n 10

Output: data/raw_inputs/new_datasets/<dataset>/*.pdf, data/new_datasets/<dataset>_questions.json (questions
of the documents in the corpus folder), data/new_datasets/<dataset>_order.json (order, used, skipped).
"""
import argparse
import json
import os
import random
import re
import sys
import tarfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
SEED = 2026
ORDER_SIZE = 25
OUT_DIR = os.path.join("data", "new_datasets")
RAW_DIR = os.path.join(OUT_DIR, "raw")
CORPUS = os.path.join("data", "raw_inputs", "new_datasets")
HF = "https://huggingface.co/datasets"
QASPER_TEST = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz"


def fetch(url: str, path: str, tries: int = 3) -> bool:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return True
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "thesis-e10-converter (research use)"})
            with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as f:
                f.write(r.read())
            os.replace(path + ".part", path)
            return True
        except Exception as e:
            print(f"    download failed ({k + 1}/{tries}): {url}: {str(e)[:120]}")
            time.sleep(5 * (k + 1))
    return False


def usable_pdf(path: str) -> str:
    """'' if the PDF opens and has a text layer in its first pages, else the reason."""
    try:
        import fitz
        with fitz.open(path) as doc:
            if doc.page_count == 0:
                return "no pages"
            if not any(doc[i].get_text().strip() for i in range(min(doc.page_count, 5))):
                return "no text layer"
        return ""
    except Exception as e:
        return f"damaged: {str(e)[:80]}"


# ---------------------------------------------------------------------------------------------- QASPER
def _qasper_answer(a: dict) -> tuple:
    """(answer text, answer type) of one annotation."""
    if a.get("unanswerable"):
        return "Unanswerable", "unanswerable"
    if a.get("yes_no") is not None:
        return ("Yes" if a["yes_no"] else "No"), "yes_no"
    spans = [s.strip() for s in a.get("extractive_spans") or [] if s.strip()]
    if spans:
        return "; ".join(spans), "extractive"
    return (a.get("free_form_answer") or "").strip(), "abstractive"


def _qasper_modality(evidence: list) -> str:
    kinds = {"table" if "FLOAT SELECTED: Table" in e else "image" if "FLOAT SELECTED: Fig" in e else "text"
             for e in evidence or [] if e.strip()}
    return "text" if not kinds else kinds.pop() if len(kinds) == 1 else "multi"


def qasper_items():
    tgz = os.path.join(RAW_DIR, "qasper", "qasper-test-and-evaluator-v0.3.tgz")
    if not fetch(QASPER_TEST, tgz):
        sys.exit("QASPER test set could not be downloaded")
    with tarfile.open(tgz) as t:
        member = next(m for m in t.getmembers() if m.name.endswith("qasper-test-v0.3.json"))
        data = json.load(t.extractfile(member))
    ids = sorted(pid for pid, p in data.items() if len(p["qas"]) >= 2)
    random.Random(SEED).shuffle(ids)
    for pid in ids:
        questions = []
        for n, qa in enumerate(data[pid]["qas"], 1):
            anns = [_qasper_answer(a["answer"]) for a in qa["answers"]]
            unans = sum(t == "unanswerable" for _, t in anns)
            none_gold = unans * 2 > len(anns)
            answers = [] if none_gold else list(dict.fromkeys(txt for txt, t in anns if t != "unanswerable" and txt))
            gold = ("Unanswerable" if none_gold else answers[0] if len(answers) == 1
                    else "Acceptable reference answers: " + " || ".join(f"({i}) {a}" for i, a in enumerate(answers, 1)))
            evidence = [e for a in qa["answers"] for e in a["answer"].get("evidence") or []]
            questions.append({
                "query_id": f"qasper_q{n}", "question": qa["question"].strip(), "ground_truth": gold,
                "judge_correctness": True, "none_gold": none_gold,
                "question_type": "unanswerable" if none_gold else anns[0][1],
                "expected_modality": _qasper_modality(evidence), "gold_evidence": list(dict.fromkeys(evidence)),
                "dataset": "qasper", "source_question_id": qa["question_id"],
            })
        yield f"qasper_{pid}", f"https://arxiv.org/pdf/{pid}", questions


# ----------------------------------------------------------------------------------------------- SPIQA
def spiqa_items():
    path = os.path.join(RAW_DIR, "spiqa", "SPIQA_testA.json")
    if not fetch(f"{HF}/google/spiqa/resolve/main/test-A/SPIQA_testA.json", path):
        sys.exit("SPIQA test-A could not be downloaded")
    data = json.load(open(path, encoding="utf-8"))
    ids = sorted(data)
    random.Random(SEED).shuffle(ids)
    for pid in ids:
        p = data[pid]
        questions = []
        for n, qa in enumerate(p["qa"], 1):
            ref = (p["all_figures"].get(qa["reference"]) or {})
            kind = ref.get("content_type") or "figure"
            questions.append({
                "query_id": f"spiqa_q{n}", "question": qa["question"].strip(), "ground_truth": qa["answer"].strip(),
                "judge_correctness": True, "none_gold": False, "question_type": kind,
                "expected_modality": "table" if kind == "table" else "image",
                "gold_evidence": [ref.get("caption", "")], "gold_reference": qa["reference"], "dataset": "spiqa",
            })
        yield f"spiqa_{pid}", f"https://arxiv.org/pdf/{pid}", questions


# -------------------------------------------------------------------------------------- MMLongBench-Doc
_SOURCE_MODALITY = {"Pure-text (Plain-text)": "text", "Generalized-text (Layout)": "text", "Layout": "text",
                    "Table": "table", "Chart": "image", "Figure": "image"}


def mmlongbench_items():
    import pandas as pd
    path = os.path.join(RAW_DIR, "mmlongbench", "train.parquet")
    if not fetch(f"{HF}/yubo2333/MMLongBench-Doc/resolve/main/data/train-00000-of-00001.parquet", path):
        sys.exit("MMLongBench-Doc questions could not be downloaded")
    df = pd.read_parquet(path)
    rnd = random.Random(SEED)
    by_kind = {}
    for kind in sorted(df.doc_type.unique()):
        docs = sorted(df[df.doc_type == kind].doc_id.unique())
        rnd.shuffle(docs)
        by_kind[kind] = docs
    order = []
    while any(by_kind.values()):                      # round-robin over the document kinds
        for kind in sorted(by_kind):
            if by_kind[kind]:
                order.append(by_kind[kind].pop(0))
    for doc in order:
        rows = df[df.doc_id == doc]
        questions = []
        for n, (_, r) in enumerate(rows.iterrows(), 1):
            sources = re.findall(r"'([^']+)'", str(r.evidence_sources))
            mods = {_SOURCE_MODALITY.get(s, "text") for s in sources}
            none_gold = str(r.answer).strip() == "Not answerable"
            questions.append({
                "query_id": f"mmlb_q{n}", "question": str(r.question).strip(), "ground_truth": str(r.answer).strip(),
                "judge_correctness": True, "none_gold": none_gold, "question_type": str(r.answer_format),
                "expected_modality": "text" if not mods else mods.pop() if len(mods) == 1 else "multi",
                "gold_evidence_pages": str(r.evidence_pages), "doc_type": str(r.doc_type), "dataset": "mmlongbench",
            })
        safe = re.sub(r"[^\w.\-]+", "_", os.path.splitext(doc)[0])
        yield f"mmlb_{safe}", f"{HF}/yubo2333/MMLongBench-Doc/resolve/main/documents/{doc}", questions


# ---------------------------------------------------------------------------------------------- common
DATASETS = {"qasper": qasper_items, "spiqa": spiqa_items, "mmlongbench": mmlongbench_items}


def convert(name: str, n: int):
    print(f"== {name}")
    corpus = os.path.join(CORPUS, name)
    os.makedirs(corpus, exist_ok=True)
    order, used, skipped, questions = [], [], [], {}
    for doc_id, url, qs in DATASETS[name]():
        if len(order) >= ORDER_SIZE:
            break
        order.append(doc_id)
        if len(used) >= n:
            continue
        pdf = os.path.join(corpus, f"{doc_id}.pdf")
        if not fetch(url, pdf):
            skipped.append({"doc_id": doc_id, "reason": "download failed"})
            continue
        reason = usable_pdf(pdf)
        if reason:
            skipped.append({"doc_id": doc_id, "reason": reason})
            os.remove(pdf)
            continue
        used.append(doc_id)
        questions[doc_id] = qs
        print(f"  {len(used):2d}. {doc_id}: {len(qs)} questions")
        if "arxiv.org" in url:
            time.sleep(3)                             # arXiv asks for at most one request every 3 s
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(questions, open(os.path.join(OUT_DIR, f"{name}_questions.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump({"dataset": name, "seed": SEED, "order": order, "used": used, "skipped": skipped},
              open(os.path.join(OUT_DIR, f"{name}_order.json"), "w", encoding="utf-8"), indent=1)
    nq = sum(len(v) for v in questions.values())
    print(f"  {len(used)} documents, {nq} questions, {len(skipped)} skipped {skipped}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    ap.add_argument("--n", type=int, default=10, help="documents placed in the corpus folder (first usable of the order)")
    a = ap.parse_args()
    for name in (DATASETS if a.dataset == "all" else [a.dataset]):
        convert(name, a.n)
