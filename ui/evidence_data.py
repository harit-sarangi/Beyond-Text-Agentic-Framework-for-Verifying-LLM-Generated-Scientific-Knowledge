"""Data for the evidence viewer (Results and Evidence): a paper's pieces as the extraction left them (text blocks,
tables, figures with their page and position), what to look at (pieces the extraction doubted, figures without a
description), and where the pieces were used: which runs cited them and which took part in a CMCI conflict.
No Streamlit here."""
import ast
import glob
import json
import os

EXTRACTED_DIR = os.path.join("data", "extracted_modalities")
REPORTS = os.path.join("reports", "Stage_2_Reports")
KIND = {"text": "Text", "tables": "Table", "images": "Figure"}


def _val(v):
    """Manifest values are sometimes stored as text ("[1, 2]", "False"); read them back."""
    if isinstance(v, str) and v[:1] in "[{" or v in ("True", "False", "None"):
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return v
    return v


def manifest(doc: str, root: str = EXTRACTED_DIR) -> dict:
    try:
        with open(os.path.join(root, doc, "extracted_manifest.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def pieces(man: dict) -> list:
    """Every piece in reading order: kind (Text, Table, Figure), id, page (int), bbox, and the raw entry."""
    out = []
    for key, kind in KIND.items():
        for e in (man.get("modalities") or {}).get(key, []):
            page = _val(e.get("page"))
            try:
                page = int(page)
            except (TypeError, ValueError):
                page = None
            bbox = _val(e.get("bbox"))
            out.append({"kind": kind, "id": e.get("id"), "page": page,
                        "bbox": bbox if isinstance(bbox, (list, tuple)) and len(bbox) == 4 else None, "raw": e})
    return sorted(out, key=lambda p: (p["page"] or 0, (p["bbox"] or [0, 0])[1], p["id"] or ""))


def description(raw: dict):
    """The figure description the agents read, or None."""
    pv = _val(raw.get("parsed_vision"))
    if isinstance(pv, dict):
        return pv.get("key_trend") or pv.get("description") or None
    return None


def warnings(ps: list) -> list:
    """(piece id, kind, reason) for what to look at: pieces the extraction doubted and figures without a
    description (the agents then see only the caption)."""
    out, text_doubts = [], {}
    for p in ps:
        raw = p["raw"]
        if _val(raw.get("doubtful")) is True:
            reason = ", ".join(map(str, _val(raw.get("doubt_reasons")) or [])) or "no reason recorded"
            if p["kind"] == "Text":             # many short blocks (headings, labels): one line per reason
                text_doubts.setdefault(reason, []).append(p["id"])
            else:
                out.append((p["id"], p["kind"], "doubtful: " + reason))
        if p["kind"] == "Figure" and not description(raw) and raw.get("extraction_method") not in (
                "docx_native_chart", "docx_shape_drawing"):
            err = raw.get("parsed_vision_error")
            out.append((p["id"], p["kind"], "no description" + (f" ({str(err)[:80]})" if err else "")))
    for reason, ids in text_doubts.items():
        out.append((ids[0] if len(ids) == 1 else f"{len(ids)} text blocks", "Text",
                    f"doubtful: {reason}" + (f" ({', '.join(ids[:4])}{', …' if len(ids) > 4 else ''})"
                                              if len(ids) > 1 else "")))
    return out


def usage(doc: str, reports: str = REPORTS) -> list:
    """Every run that did this paper, newest first: run id, folder, questions, citations per piece, the pieces
    that took part in a confirmed CMCI conflict, and the questions with their answers and citations."""
    out = []
    for trace in glob.glob(os.path.join(reports, "*", f"eval_{doc}", "pipeline_trace.json")):
        try:
            with open(trace, encoding="utf-8") as f:
                t = json.load(f)
        except (OSError, ValueError):
            continue
        folder = os.path.dirname(os.path.dirname(trace))
        cited, conflict, qs = {}, set(), []
        for q in t.get("queries", []):
            ids = [c.get("asset_id") for c in q.get("cited_evidence") or [] if c.get("asset_id")]
            for a in set(ids):
                cited[a] = cited.get(a, 0) + 1
            for d in q.get("cmci_details") or []:
                if d.get("status") == "CONFLICT":
                    conflict.update(v.get("asset_id") for k, v in d.items()
                                    if k in ("text", "table", "image") and isinstance(v, dict) and v.get("asset_id"))
            m = q.get("metrics") or {}
            yes = {"YES": 1, "NO": 0}
            correct = yes.get(m.get("answer_correct"), yes.get(m.get("label_correct")))
            faith = m.get("faithfulness_score")
            try:
                faith = None if faith is None else float(str(faith).rstrip("%")) * (100 if float(str(faith).rstrip("%")) <= 1 else 1)
            except ValueError:
                faith = None
            qs.append({"qid": q.get("query_id"), "question": q.get("question", ""), "answer": q.get("answer") or "",
                       "cited": ids, "correct": correct, "faith": faith, "audit": q.get("audit_status"),
                       "declined": q.get("answerable") is False or m.get("abstention") == "YES"})
        name = os.path.basename(folder)
        out.append({"run_id": name[len("Stage_2_Report_"):] if name.startswith("Stage_2_Report_") else name,
                    "folder": folder, "mtime": os.path.getmtime(trace), "questions": qs, "cited": cited,
                    "conflict": conflict})
    return sorted(out, key=lambda r: r["mtime"], reverse=True)


def marks(runs: list) -> dict:
    """Over several runs: piece -> {"cited": number of citations, "conflict": True if any run found a conflict}."""
    out = {}
    for r in runs:
        for a, n in r["cited"].items():
            out.setdefault(a, {"cited": 0, "conflict": False})["cited"] += n
        for a in r["conflict"]:
            out.setdefault(a, {"cited": 0, "conflict": False})["conflict"] = True
    return out
