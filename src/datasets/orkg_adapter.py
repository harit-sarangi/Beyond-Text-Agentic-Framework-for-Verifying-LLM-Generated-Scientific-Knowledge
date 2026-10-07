"""
ORKG EMPIRE adapter: questions with gold answers for IEEE RE conference papers annotated in the
Open Research Knowledge Graph (template R186491 "Empirical Research Practice").

Input:  data/orkg/orkg_empire_papers.json (one record per paper: title, DOI, year and the
        annotation fields) and the papers as PDFs under <pdf_root>/<year>/Checked/<title>.pdf.
Output: data/benchmark_queries_orkg.json  {doc_id: [query, ...]} for the pipeline, and copies of
        the sampled PDFs in data/raw_inputs/orkg/ (so `--corpus-dir data/raw_inputs/orkg` runs them).

Six questions per paper. Categorical questions list the category names, so answers are scoreable as
label sets; answers must justify each label with a cited passage (so reference-free metrics have
checkable claims), and "Not found in the paper." is an explicit abstention.

    python -m src.datasets.orkg_adapter --per-year 2 --seed 7
"""
import argparse
import glob
import json
import os
import random
import re
import shutil
from collections import defaultdict

NONE_ANSWER = "Not found in the paper."
EVIDENCE_RULE = (" For each item you name, give the passage from the paper that shows it, with its evidence ID."
                 f" If the paper does not contain this, answer exactly: \"{NONE_ANSWER}\" (no citation needed).")

# Data collection: EMPIRE type labels -> names used in the question (+ synonyms found in answers)
DC_LABELS = {
    "case study": ["case study", "case studies"],
    "experiment": ["experiment", "experiments", "controlled experiment", "quasi-experiment"],
    "survey": ["survey", "surveys", "questionnaire", "questionnaires"],
    "interview": ["interview", "interviews"],
    "secondary research": ["secondary research", "literature review", "systematic literature review",
                           "systematic review", "mapping study", "archive analysis", "document analysis"],
    "action research": ["action research"],
    "other empirical study": ["other empirical study", "observation", "workshop", "focus group",
                              "pilot study", "user study", "field study", "evaluation study", "validation study"],
}
DC_FROM_EMPIRE = {"study": "other empirical study"}

DESCRIPTIVE = {  # EMPIRE flag -> label (+ synonyms)
    "desc_freq_count": ("counts", ["count", "counts", "frequency", "frequencies", "number of"]),
    "desc_freq_percent": ("percentages", ["percentage", "percentages", "percent", "%", "proportion"]),
    "desc_central_mean": ("mean", ["mean", "means", "average", "averages", "averaged"]),
    "desc_central_median": ("median", ["median", "medians"]),
    "desc_central_mode": ("mode", ["mode"]),
    "desc_central_min": ("minimum", ["minimum"]),
    "desc_central_max": ("maximum", ["maximum"]),
    "desc_disp_range": ("range", ["range"]),
    "desc_disp_stddev": ("standard deviation", ["standard deviation", "standard deviations"]),
    "desc_disp_variance": ("variance", ["variance"]),
    "desc_pos_boxplot": ("boxplot", ["boxplot", "box plot", "box-plot"]),
}
# Qualitative / other analysis methods: frequent EMPIRE values grouped into families
OTHER_METHOD_FAMILIES = {
    "coding": ["coding", "open coding", "axial coding", "selective coding", "category coding", "in vivo coding",
               "pattern coding", "two-cycle coding", "a priori coding"],
    "grounded theory": ["grounded theory"],
    "content analysis": ["content analysis"],
    "thematic analysis": ["thematic analysis"],
    "comparative analysis": ["comparative analysis"],
    "triangulation": ["triangulation"],
    "transcript analysis": ["transcript analysis"],
}

THREATS = {  # EMPIRE flag -> label (+ synonyms)
    "construct": ("construct validity", ["construct validity", "construct"]),
    "internal": ("internal validity", ["internal validity", "internal"]),
    "external": ("external validity", ["external validity", "external"]),
    "conclusion": ("conclusion validity", ["conclusion validity", "statistical conclusion"]),
    "reliability": ("reliability", ["reliability"]),
    "generalizability": ("generalizability", ["generalizability", "generalisability", "generalization"]),
    "content_validity": ("content validity", ["content validity"]),
    "descriptive_validity": ("descriptive validity", ["descriptive validity"]),
    "theoretical_validity": ("theoretical validity", ["theoretical validity"]),
    "repeatability": ("repeatability", ["repeatability", "replicability"]),
}
UNCATEGORIZED_THREATS = "threats to validity without a category"

PARADIGMS = ["exploratory", "descriptive", "explanatory", "evaluative", "comparative", "confirmatory", "interpretive"]


def _norm_title(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _values(record: dict, field: str) -> list:
    out = []
    for v in record.get(field) or []:
        v = str(v).strip()
        if v and v not in ("None", "no method") and v not in out:
            out.append(v)
    return out


def _flag(record: dict, field: str) -> bool:
    return "1" in [str(v) for v in record.get(field) or []]


def build_queries(record: dict) -> list:
    """The six questions for one ORKG paper, with gold answers and label vocabularies."""
    pid = record["paperId"]
    qs = []

    # 1. Research questions (free text list; "No question" = none)
    rqs = [q for q in _values(record, "question") if q.lower() != "no question"]
    qs.append({
        "query_id": f"orkg_{pid}_rq",
        "question": "Does the paper state explicit research questions? If so, list them." + EVIDENCE_RULE,
        "answer_type": "text_list", "gold_labels": rqs, "none_gold": not rqs,
        "ground_truth": " ".join(rqs) if rqs else NONE_ANSWER,
    })

    # 2. Data collection methods
    dc = [DC_FROM_EMPIRE.get(v, v) for v in _values(record, "dc_method_type_label")]
    dc = [v for v in dc if v in DC_LABELS]
    qs.append({
        "query_id": f"orkg_{pid}_data_collection",
        "question": "Which data collection methods does the paper use? Choose from: " + ", ".join(DC_LABELS) + "." + EVIDENCE_RULE,
        "answer_type": "label_set", "gold_labels": dc, "none_gold": not dc, "label_vocab": DC_LABELS,
        "ground_truth": ", ".join(dc) if dc else NONE_ANSWER,
    })

    # 3. Data analysis methods (descriptive statistics + qualitative/other methods)
    an = [label for flag, (label, _) in DESCRIPTIVE.items() if _flag(record, flag)]
    vocab = {label: syn for (label, syn) in DESCRIPTIVE.values()}
    vocab.update(OTHER_METHOD_FAMILIES)
    for m in _values(record, "other_method"):
        fam = next((f for f, syn in OTHER_METHOD_FAMILIES.items() if m.lower() in syn), None)
        label = fam or m.lower()
        vocab.setdefault(label, [label])
        if label not in an:
            an.append(label)
    qs.append({
        "query_id": f"orkg_{pid}_data_analysis",
        "question": ("Which data analysis methods does the paper use? Name descriptive statistics (counts, percentages, "
                     "mean, median, mode, minimum, maximum, range, standard deviation, variance, boxplot) and "
                     "qualitative or other analysis methods (e.g. coding, grounded theory, content analysis, thematic "
                     "analysis, comparative analysis)." + EVIDENCE_RULE),
        "answer_type": "label_set", "gold_labels": an, "none_gold": not an, "label_vocab": vocab,
        "ground_truth": ", ".join(an) if an else NONE_ANSWER,
    })

    # 4. Data type
    qual, quant = _flag(record, "data_type_qualitative"), _flag(record, "data_type_quantitative")
    dt = ["both"] if qual and quant else ["qualitative"] if qual else ["quantitative"] if quant else []
    qs.append({
        "query_id": f"orkg_{pid}_data_type",
        "question": ("Is the data the paper collects or analyses qualitative, quantitative, or both? "
                     "Answer with one of: qualitative, quantitative, both." + EVIDENCE_RULE),
        "answer_type": "label", "gold_labels": dt, "none_gold": not dt,
        "label_vocab": {"both": ["both", "mixed", "qualitative and quantitative", "quantitative and qualitative"],
                        "qualitative": ["qualitative"], "quantitative": ["quantitative"]},
        "ground_truth": dt[0] if dt else NONE_ANSWER,
    })

    # 5. Threats to validity
    th = [label for flag, (label, _) in THREATS.items() if _flag(record, flag)]
    if not th and _flag(record, "mentioned_uncategorized"):
        th = [UNCATEGORIZED_THREATS]
    th_vocab = {label: syn for (label, syn) in THREATS.values()}
    th_vocab[UNCATEGORIZED_THREATS] = ["threats to validity", "threat to validity", "limitations"]
    qs.append({
        "query_id": f"orkg_{pid}_validity",
        "question": ("Which threats to validity does the paper discuss? Choose from: " + ", ".join(l for l, _ in THREATS.values())
                     + "; if threats are discussed without these categories, say so." + EVIDENCE_RULE),
        "answer_type": "label_set", "gold_labels": th, "none_gold": not th, "label_vocab": th_vocab,
        "fallback_label": UNCATEGORIZED_THREATS,
        "ground_truth": ", ".join(th) if th else NONE_ANSWER,
    })

    # 6. Research paradigm
    rp = [v for v in _values(record, "research_paradigm_label") if v in PARADIGMS]
    qs.append({
        "query_id": f"orkg_{pid}_paradigm",
        "question": "What is the paper's research paradigm? Answer with one of: " + ", ".join(PARADIGMS) + "." + EVIDENCE_RULE,
        "answer_type": "label", "gold_labels": rp, "none_gold": not rp,
        "label_vocab": {p: [p] for p in PARADIGMS},
        "ground_truth": rp[0] if rp else NONE_ANSWER,
    })

    for q in qs:
        q["question_key"] = q["query_id"].split(f"{pid}_", 1)[1]
        q.update({"expected_modality": "text", "dataset": "orkg_empire", "orkg_paper": pid,
                  "doi": record.get("doi"), "year": record.get("year")})
    return qs


class OrkgEmpireAdapter:
    def __init__(self, records_path: str = "data/orkg/orkg_empire_papers.json",
                 pdf_root: str = "data/raw_inputs/IEEE International Requirements Engineering Conference - Research Track Papers"):
        data = json.load(open(records_path, encoding="utf-8"))
        self.records = data if isinstance(data, list) else next(v for v in data.values() if isinstance(v, list))
        self.pdf_root = pdf_root

    def match_pdfs(self) -> list:
        """(record, pdf_path) for every PDF under <year>/Checked/, matched by normalised title and year."""
        import difflib
        by_title = defaultdict(list)
        for r in self.records:
            by_title[_norm_title(r["paperLabel"])].append(r)
        keys = list(by_title)
        out = []
        for p in sorted(glob.glob(os.path.join(self.pdf_root, "*", "Checked", "*.pdf"))):
            year = int(os.path.normpath(p).split(os.sep)[-3])
            t = _norm_title(os.path.splitext(os.path.basename(p))[0])
            cands = by_title.get(t) or by_title.get((difflib.get_close_matches(t, keys, n=1, cutoff=0.9) or [None])[0], [])
            cands = [r for r in cands if r.get("year") == year]
            if len(cands) == 1:
                out.append((cands[0], p))
        return out

    def sample(self, per_year: int = 2, seed: int = 7, years=(1993, 2025)) -> list:
        by_year = defaultdict(list)
        for r, p in self.match_pdfs():
            if years[0] <= r["year"] <= years[1]:
                by_year[r["year"]].append((r, p))
        rnd = random.Random(seed)
        picked = []
        for y in sorted(by_year):
            pool = sorted(by_year[y], key=lambda rp: rp[0]["paperId"])
            picked += rnd.sample(pool, min(per_year, len(pool)))
        return picked

    def export(self, picked: list, queries_path: str = "data/benchmark_queries_orkg.json",
               corpus_dir: str = "data/raw_inputs/orkg") -> dict:
        os.makedirs(corpus_dir, exist_ok=True)
        bank = {}
        for r, p in picked:
            # doc_id = file name the pipeline sees; ORKG id prefix keeps it unique and traceable
            doc_id = f"orkg_{r['paperId']}"
            shutil.copyfile(p, os.path.join(corpus_dir, doc_id + ".pdf"))
            bank[doc_id] = build_queries(r)
        with open(queries_path, "w", encoding="utf-8") as f:
            json.dump(bank, f, indent=1, ensure_ascii=False)
        return bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-year", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--first-year", type=int, default=1993)
    ap.add_argument("--last-year", type=int, default=2025)
    args = ap.parse_args()
    ad = OrkgEmpireAdapter()
    picked = ad.sample(args.per_year, args.seed, (args.first_year, args.last_year))
    bank = ad.export(picked)
    n_none = sum(q["none_gold"] for qs in bank.values() for q in qs)
    print(f"{len(bank)} papers, {sum(len(v) for v in bank.values())} questions ({n_none} with 'not found' gold) "
          f"-> data/benchmark_queries_orkg.json; PDFs in data/raw_inputs/orkg/")


if __name__ == "__main__":
    main()
