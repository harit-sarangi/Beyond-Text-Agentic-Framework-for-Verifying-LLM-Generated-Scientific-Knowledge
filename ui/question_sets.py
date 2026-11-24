"""Your question sets: named lists of questions kept between runs (data/question_sets.json), used in New run
(parts B and C) and kept, edited, imported and exported on the Questions page. A set is for all papers (each
question asked on every selected paper) or for chosen papers (each question names its paper). The dataset and
general questions are not here: they are fixed for the thesis. No Streamlit here."""
import json
import os
import shutil
import time

FILE = os.path.join("data", "question_sets.json")
BACKUPS = os.path.join("data", "backups")


def load(path: str = FILE) -> list:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("sets", [])
    except (OSError, ValueError):
        return []


def save(sets: list, path: str = FILE) -> None:
    """Writes the sets; the previous file is copied to data/backups first."""
    if os.path.exists(path):
        os.makedirs(BACKUPS, exist_ok=True)
        shutil.copy(path, os.path.join(BACKUPS, f"question_sets_{time.strftime('%Y%m%d_%H%M%S')}.json"))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"sets": sets}, f, indent=2, ensure_ascii=False)


def clean(questions: list, scope: str) -> list:
    """Questions as a set keeps them: text, optional gold answer and expected kind of evidence, and the paper for
    sets for chosen papers. Empty questions and, in such sets, questions without a paper are dropped."""
    out = []
    for q in questions:
        text = str(q.get("question") or "").strip()
        if not text or text.lower() == "nan":
            continue
        item = {"question": text}
        gold = str(q.get("ground_truth") or "").strip()
        if gold and gold.lower() != "nan":
            item["ground_truth"] = gold
        if q.get("expected_modality") and str(q["expected_modality"]).lower() != "nan":
            item["expected_modality"] = str(q["expected_modality"])
        if scope == "papers":
            doc = str(q.get("doc_id") or "").strip()
            if not doc or doc.lower() == "nan":
                continue
            item["doc_id"] = doc
        out.append(item)
    return out


def upsert(sets: list, name: str, scope: str, questions: list, note: str = "") -> list:
    """Adds the set, or replaces the one with this name. Returns the new list."""
    name = name.strip()
    now = time.strftime("%Y-%m-%d %H:%M")
    old = next((s for s in sets if s["name"] == name), None)
    new = {"name": name, "scope": scope, "questions": clean(questions, scope), "note": note or (old or {}).get("note", ""),
           "created": (old or {}).get("created", now), "updated": now}
    return [s for s in sets if s["name"] != name] + [new]


def delete(sets: list, name: str) -> list:
    return [s for s in sets if s["name"] != name]


def for_all_papers(s: dict) -> list:
    """The set's questions in the form New run uses for 'your questions for all papers' (part B)."""
    return [{**{k: v for k, v in q.items() if k != "doc_id"}, "query_id": f"set_q{i}"}
            for i, q in enumerate(s["questions"], 1)]


def for_papers(s: dict, selected: list) -> tuple:
    """{paper: [questions]} for the selected papers (part C), and the papers of the set that are not selected."""
    out, skipped = {}, set()
    for q in s["questions"]:
        doc = q.get("doc_id")
        if doc in selected:
            lst = out.setdefault(doc, [])
            lst.append({**{k: v for k, v in q.items() if k != "doc_id"}, "query_id": f"set_q{len(lst) + 1}"})
        else:
            skipped.add(doc)
    return out, sorted(skipped)


def _key(text) -> str:
    return " ".join(str(text or "").lower().split())


def used_in(s: dict, reports: str = os.path.join("reports", "Stage_2_Reports")) -> list:
    """Runs whose recorded questions include at least one question of the set (run ids, newest first). A run records
    the questions you added in run_config.json (question_plan_content: 'all_papers' for part B, 'paper_questions'
    for part C; older runs: custom_queries)."""
    import glob
    want_all = {_key(q["question"]) for q in s["questions"]}
    want_pp = {(q.get("doc_id"), _key(q["question"])) for q in s["questions"] if q.get("doc_id")}
    hits = []
    for f in glob.glob(os.path.join(reports, "*", "run_config.json")):
        try:
            with open(f, encoding="utf-8") as fh:
                c = json.load(fh)
        except (OSError, ValueError):
            continue
        plan = c.get("question_plan_content") or {}
        texts = {_key(q.get("question")) for q in (plan.get("all_papers") or []) + (c.get("custom_queries") or [])
                 if isinstance(q, dict)}
        pairs = {(d, _key(q.get("question"))) for d, qs in (plan.get("paper_questions") or {}).items()
                 for q in qs if isinstance(q, dict)}
        if (s["scope"] == "all" and want_all & texts) or (s["scope"] == "papers" and want_pp & pairs):
            name = os.path.basename(os.path.dirname(f))
            hits.append((os.path.getmtime(f), name[len("Stage_2_Report_"):] if name.startswith("Stage_2_Report_") else name))
    return [n for _, n in sorted(hits, reverse=True)]


def duplicates(questions: list, existing: dict = None) -> list:
    """Questions asked twice in the set (same paper, same words), and questions a paper already gets from its
    dataset or the general questions (existing: paper -> set of question keys; '' for all papers). New run asks
    each question once per paper, so these would be skipped there."""
    seen, out = set(), []
    existing = existing or {}
    for q in questions:
        k = (q.get("doc_id") or "", _key(q.get("question")))
        if k in seen:
            out.append((q.get("question"), q.get("doc_id"), "twice in this set"))
        elif k[1] in existing.get(k[0], set()) or k[1] in existing.get("", set()):
            out.append((q.get("question"), q.get("doc_id"), "already a dataset or general question"))
        seen.add(k)
    return out
