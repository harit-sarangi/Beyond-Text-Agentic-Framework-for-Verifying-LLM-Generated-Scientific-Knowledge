"""Data for the Questions page: every dataset question in one list (dataset, paper, type, gold answer, whether the gold
says "not in the paper"), search and filters over it, the types explained, a paper's title from its extraction, and
what the runs answered to a question. No Streamlit here."""
import ast

from ui import evidence_data as ed

# question types per dataset: key -> (short label, what it means)
TYPES = {
    "orkg": {
        "rq": ("Research questions", "Does the paper state research questions, and which?"),
        "data_collection": ("Data collection", "How the paper collects its data (case study, experiment, survey, ...); "
                                               "labels from a fixed list."),
        "data_analysis": ("Data analysis", "How the paper analyses its data (descriptive statistics, content analysis, "
                                           "...); labels from a fixed list."),
        "data_type": ("Data type", "Whether the data is qualitative, quantitative or both."),
        "validity": ("Threats to validity", "Which threats to validity the paper discusses; labels from a fixed list."),
        "paradigm": ("Research paradigm", "Exploratory, descriptive, evaluative and so on: one label."),
    },
    "docbench": {
        "text-only": ("Text only", "The answer is in the text."),
        "meta-data": ("Metadata", "About the document itself: title, authors, pages, dates."),
        "multimodal-t": ("Table", "The answer needs a table."),
        "multimodal-f": ("Figure", "The answer needs a figure."),
        "unanswerable": ("Unanswerable", "The document does not hold the answer; the right answer is to decline."),
    },
    "vectara": {
        "extractive": ("Extractive", "The gold answer is copied from the paper."),
        "abstractive": ("Abstractive", "The gold answer says it in its own words."),
    },
}


def _flag(v):
    return v is True or str(v).strip().lower() == "true"


def type_of(ds: str, q: dict) -> str:
    return {"orkg": q.get("question_key"), "docbench": q.get("docbench_type"), "vectara": q.get("query_type")}.get(ds) or ""


def type_label(ds: str, t: str) -> str:
    return TYPES.get(ds, {}).get(t, (t or "–", ""))[0]


def gold_labels(q: dict) -> list:
    """ORKG answers are labels; their list, or [] for free text."""
    v = q.get("gold_labels")
    if isinstance(v, str):
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            v = []
    return [str(x) for x in v] if isinstance(v, (list, tuple)) else []


def flatten(banks: dict) -> list:
    """Every dataset question as one row."""
    rows = []
    for ds, papers in banks.items():
        for doc, qs in papers.items():
            for q in qs:
                rows.append({"dataset": ds, "doc": doc, "qid": q.get("query_id", ""), "question": q.get("question", ""),
                             "gold": str(q.get("ground_truth") or ""), "labels": gold_labels(q),
                             "type": type_of(ds, q), "none_gold": _flag(q.get("none_gold")),
                             "expected": q.get("expected_modality") or ""})
    return rows


def search(rows: list, text: str = "", dataset: str = None, qtype: str = None, gold: str = "any",
           doc: str = None) -> list:
    """Rows matching every given filter; text is searched in the question, the gold answer and the paper ID.
    gold: 'any', 'answer' (a gold answer that is not 'not in the paper') or 'none' (gold: not in the paper)."""
    words = [w for w in text.lower().split() if w]
    out = []
    for r in rows:
        if dataset and r["dataset"] != dataset or doc and r["doc"] != doc or qtype and r["type"] != qtype:
            continue
        if gold == "none" and not r["none_gold"] or gold == "answer" and (r["none_gold"] or not r["gold"]):
            continue
        hay = f'{r["question"]} {r["gold"]} {r["doc"]}'.lower()
        if all(w in hay for w in words):
            out.append(r)
    return out


def overview(rows: list) -> dict:
    """Per dataset: papers, questions, questions per type, how many have 'not in the paper' as gold."""
    out = {}
    for r in rows:
        o = out.setdefault(r["dataset"], {"papers": set(), "questions": 0, "types": {}, "none_gold": 0})
        o["papers"].add(r["doc"])
        o["questions"] += 1
        o["types"][r["type"]] = o["types"].get(r["type"], 0) + 1
        o["none_gold"] += r["none_gold"]
    return {k: {**v, "papers": len(v["papers"])} for k, v in out.items()}


VENUE_WORDS = ("conference", "journal", "ieee", "acm ", "proceedings", "workshop", "symposium", "copyright", "©",
               "doi", "vol.", "volume", "issn", "isbn", "license", "springer", "elsevier", "accepted")


def title(doc: str, root: str = ed.EXTRACTED_DIR) -> str:
    """The paper's title as the extraction read it: the first block on page 1 that looks like a title (starts with a
    capital or a digit, at most 200 characters, not a venue line, not a sentence), joined with a short block right
    under it (titles often break over two lines). '' when nothing looks like a title or the paper is not extracted."""
    ps = [p for p in ed.pieces(ed.manifest(doc, root)) if p["kind"] == "Text" and p["page"] == 1]
    text = lambda p: " ".join(str(p["raw"].get("content", "")).split())
    for i, p in enumerate(ps):
        t, low = text(p), text(p).lower()
        if not (12 <= len(t) <= 200) or not (t[0].isupper() or t[0].isdigit()) or t.endswith(".") or                 low.startswith(("arxiv", "preprint", "published", "proceedings")) or any(w in low for w in VENUE_WORDS):
            continue
        if i + 1 < len(ps) and p["bbox"] and ps[i + 1]["bbox"]:
            nxt = text(ps[i + 1])
            if len(nxt) <= 70 and 0 <= ps[i + 1]["bbox"][1] - p["bbox"][3] <= 8 and not nxt.endswith("."):
                t = f"{t} {nxt}"
        return t[:200]
    return ""


def answers(doc: str, qid: str, question: str = "", reports: str = ed.REPORTS) -> list:
    """What every run that asked this question answered: run, answer, cited pieces, correct (1/0/None),
    faithfulness, the judge's verdict. Matched by question ID, else by the question's text."""
    out = []
    for r in ed.usage(doc, reports):
        q = next((x for x in r["questions"] if x["qid"] == qid), None) or \
            next((x for x in r["questions"] if question and x["question"].strip() == question.strip()), None)
        if q:
            out.append({"run_id": r["run_id"], "folder": r["folder"], **q})
    return out
