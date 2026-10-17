"""Data helpers for the UI (no Streamlit code here, so they can be tested on their own):
documents on disk and their dataset, safe upload of PDF/DOCX/ZIP files, the cost and time estimate,
the remaining API budget and which models accept images."""
import io
import json
import os
import re
import time
import zipfile
from dataclasses import dataclass, field

RAW_DIR = "data/raw_inputs"
UPLOAD_DIR = os.path.join(RAW_DIR, "uploads")
EXTRACTED_DIR = "data/extracted_modalities"
CACHE_DIR = "data/.cache"
# Source archive with original file names (copies with dataset IDs exist elsewhere): not listed
SKIP_DIRS = {"IEEE International Requirements Engineering Conference - Research Track Papers"}
# When the same document is in several folders, the first folder in this order is used
FOLDER_ORDER = ["uploads", "orkg", "docbench_domains", "docbench", "vectara", "vectara_noq",
                "eval_A", "eval_B", "pool_A", "pool_B", "orkg_timing"]

DATASETS = {   # key -> label shown in the UI
    "orkg": "ORKG EmpiRE",
    "docbench": "DocBench",
    "vectara": "Vectara (with questions)",
    "vectara_noq": "Vectara (no questions)",
    "own": "Your own files",
}
MAX_FILE_MB = 200
MAX_ZIP_TOTAL_MB = 2000


# ------------------------------------------------------------------------------------------------
# Documents on disk
# ------------------------------------------------------------------------------------------------
def doc_id_of(path: str) -> str:
    """Document ID = file name without extension (keeps dots inside arXiv IDs such as 2412.10243v3)."""
    base = os.path.basename(path)
    return re.sub(r"\.(pdf|docx)$", "", base, flags=re.IGNORECASE)


def _load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def question_banks() -> dict:
    """{dataset: {doc_id: [questions]}} for the datasets with their own questions."""
    banks = {"orkg": _load_json("data/benchmark_queries_orkg.json", {}),
             "docbench": _load_json("data/benchmark_queries_docbench.json", {})}
    v = _load_json("data/benchmark_queries_vectara.json", {})
    if isinstance(v, list):
        vec = {}
        for q in v:
            if q.get("doc_id"):
                vec.setdefault(q["doc_id"], []).append(q)
        v = vec
    banks["vectara"] = {k: q for k, q in v.items() if not k.startswith("_")}
    return banks


def evaluation_set() -> dict:
    """{dataset: {"A": [ids], "B": [ids]}} of the pre-registered evaluation set (empty if missing)."""
    files = sorted(f for f in os.listdir("data/final_pools") if f.startswith("evaluation_set_")) \
        if os.path.isdir("data/final_pools") else []
    parts = _load_json(os.path.join("data/final_pools", files[-1]), {}).get("parts", {}) if files else {}
    return {k: {h: v.get(h, []) for h in ("A", "B")} for k, v in parts.items()}


@dataclass
class Doc:
    doc_id: str
    path: str
    dataset: str
    folder: str
    extracted: bool
    n_benchmark: int = 0
    extra: dict = field(default_factory=dict)


def scan_documents() -> dict:
    """{doc_id: Doc} for every PDF/DOCX under data/raw_inputs (one entry per document ID)."""
    banks = question_banks()
    thesis = _load_json("data/benchmark_queries.json", {})
    noq = set()
    for half in evaluation_set().get("vectara_noq", {}).values():
        noq.update(half)
    found = {}
    if not os.path.isdir(RAW_DIR):
        return found
    for root, dirs, files in os.walk(RAW_DIR):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        rel = os.path.relpath(root, RAW_DIR)
        top = rel.split(os.sep)[0] if rel != "." else ""
        for name in files:
            if not name.lower().endswith((".pdf", ".docx")):
                continue
            did = doc_id_of(name)
            rank = FOLDER_ORDER.index(top) if top in FOLDER_ORDER else len(FOLDER_ORDER)
            if did in found and found[did].extra["rank"] <= rank:
                continue
            if did in banks["orkg"]:
                ds, nb = "orkg", len(banks["orkg"][did])
            elif did in banks["docbench"]:
                ds, nb = "docbench", len(banks["docbench"][did])
            elif did in banks["vectara"]:
                ds, nb = "vectara", len(banks["vectara"][did])
            elif did in noq or top == "vectara_noq":
                ds, nb = "vectara_noq", 0
            else:   # own files; a few have questions of their own in benchmark_queries.json
                ds, nb = "own", len(thesis.get(did, []) if isinstance(thesis.get(did), list) else [])
            found[did] = Doc(did, os.path.abspath(os.path.join(root, name)), ds, top or "(main folder)",
                             os.path.exists(os.path.join(EXTRACTED_DIR, did, "extracted_manifest.json")),
                             nb, {"rank": rank})
    return found


# ------------------------------------------------------------------------------------------------
# Safe upload (PDF, DOCX, ZIP of those)
# ------------------------------------------------------------------------------------------------
def _safe_name(name: str) -> str:
    base = os.path.basename(name.replace("\\", "/"))
    base = re.sub(r"[^\w.\-() ]+", "_", base).strip(" .")
    return base or "document"


def check_file(name: str, data: bytes) -> str:
    """'' if the file is a real PDF or Word document, else the reason it is skipped."""
    low = name.lower()
    if len(data) == 0:
        return "empty file"
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        return f"larger than {MAX_FILE_MB} MB"
    if low.endswith(".pdf"):
        return "" if b"%PDF-" in data[:1024] else "not a real PDF (the content is something else)"
    if low.endswith(".docx"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                return "" if "word/document.xml" in z.namelist() else "not a real Word document"
        except zipfile.BadZipFile:
            return "not a real Word document"
    return "only PDF and Word (.docx) files can be processed"


def _store(name: str, data: bytes, dest: str) -> str:
    """Writes the file; a different file with the same name gets a suffix instead of being replaced."""
    os.makedirs(dest, exist_ok=True)
    base, ext = os.path.splitext(_safe_name(name))
    target, n = os.path.join(dest, base + ext.lower()), 1
    while os.path.exists(target):
        if os.path.getsize(target) == len(data):
            with open(target, "rb") as f:
                if f.read() == data:
                    return target   # identical file already there
        n += 1
        target = os.path.join(dest, f"{base} ({n}){ext.lower()}")
    with open(target, "wb") as f:
        f.write(data)
    return target


def save_uploads(files, dest: str = UPLOAD_DIR):
    """files: [(name, bytes)]. Returns (saved_paths, skipped[(name, reason)]).
    ZIP files are opened and every PDF/DOCX inside is checked on its own; folders inside the ZIP are
    flattened (nothing is ever written outside `dest`)."""
    saved, skipped = [], []
    for name, data in files:
        if name.lower().endswith(".zip"):
            try:
                z = zipfile.ZipFile(io.BytesIO(data))
            except zipfile.BadZipFile:
                skipped.append((name, "not a valid ZIP file"))
                continue
            with z:
                infos = [i for i in z.infolist() if not i.is_dir()]
                if sum(i.file_size for i in infos) > MAX_ZIP_TOTAL_MB * 1024 * 1024:
                    skipped.append((name, f"unpacked size above {MAX_ZIP_TOTAL_MB} MB"))
                    continue
                for i in infos:
                    inner = f"{name} / {i.filename}"
                    if i.filename.startswith("__MACOSX/") or os.path.basename(i.filename).startswith("."):
                        continue
                    if i.filename.lower().endswith(".zip"):
                        skipped.append((inner, "ZIP inside a ZIP is not opened"))
                        continue
                    if i.file_size > MAX_FILE_MB * 1024 * 1024:
                        skipped.append((inner, f"larger than {MAX_FILE_MB} MB"))
                        continue
                    content = z.read(i)
                    reason = check_file(i.filename, content)
                    if reason:
                        skipped.append((inner, reason))
                    else:
                        saved.append(_store(i.filename, content, dest))
        else:
            reason = check_file(name, data)
            if reason:
                skipped.append((name, reason))
            else:
                saved.append(_store(name, data, dest))
    return saved, skipped


# ------------------------------------------------------------------------------------------------
# Cost and time estimate (measured, experiments/timing/results_2026-10-14.json)
# ------------------------------------------------------------------------------------------------
# per paper: seconds, USD (answering + judging + scoring), questions in that test
MEASURED = {
    "orkg": (33.2, 0.0199, 6.0),
    "docbench": (61.6, 0.0399, 6.8),
    "vectara": (59.1, 0.0599, 9.8),
}
MEASURED["vectara_noq"] = MEASURED["vectara"]
MEASURED["own"] = MEASURED["vectara"]
EXTRACTION_SECONDS, EXTRACTION_USD = 60.0, 0.004   # first reading of a paper incl. figure descriptions


def _price(model: str):
    from src.utils.cost_tracker import OPENROUTER_PRICING, _openrouter_price, normalize_model_name
    m = normalize_model_name(model)
    return OPENROUTER_PRICING.get(m) or _openrouter_price(m)


def price_factor(models: dict, defaults: dict) -> float:
    """How much more (or less) the chosen answering and judge models cost than the defaults
    (blend of input and output price; input usually dominates)."""
    ratios = []
    for role in ("reasoning_model", "auditor_model"):
        p, d = _price(models[role]), _price(defaults[role])
        if p and d:
            ratios.append((5 * p["prompt"] + p["completion"]) / max(5 * d["prompt"] + d["completion"], 1e-12))
    return sum(ratios) / len(ratios) if ratios else 1.0


def estimate(doc: Doc, n_questions: int, factor: float = 1.0, attempts: int = 2) -> tuple:
    """(seconds, usd_low, usd_high) for one paper. The measurement used 2 attempts."""
    sec, usd, q0 = MEASURED[doc.dataset]
    scale = max(n_questions, 1) / q0
    sec, usd = sec * scale, usd * scale * factor * (0.75 + 0.125 * attempts)
    if not doc.extracted:
        sec, usd = sec + EXTRACTION_SECONDS, usd + EXTRACTION_USD
    return sec, usd * 0.5, usd * 1.5


def fmt_seconds(s: float) -> str:
    s = int(round(s))
    if s < 60:
        return f"{s} s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m} min" if s < 30 else f"{m + 1} min"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min"


# ------------------------------------------------------------------------------------------------
# Budget and model capabilities (OpenRouter)
# ------------------------------------------------------------------------------------------------
def budget() -> dict:
    """Remaining weekly API budget (OpenRouter key info). {} if it cannot be read. Never returns the key."""
    try:
        from check_api_budget import key_status, next_reset
        d = key_status()
        reset = next_reset(d.get("limit_reset") or "")
        return {"limit": d.get("limit"), "left": d.get("limit_remaining"), "week": d.get("usage_weekly"),
                "reset": reset.astimezone().strftime("%a %d %b, %H:%M") if reset else None}
    except BaseException:   # key_status raises SystemExit when no key is configured
        return {}


_MODELS_CACHE = os.path.join(CACHE_DIR, "openrouter_models.json")


def model_catalog() -> dict:
    """{model_id: {"name", "image": bool, "prompt", "completion", "context"}} from OpenRouter's public
    model list (no key needed), cached for 7 days. {} if offline."""
    try:
        if os.path.exists(_MODELS_CACHE) and time.time() - os.path.getmtime(_MODELS_CACHE) < 7 * 86400:
            return _load_json(_MODELS_CACHE, {})
        import urllib.request
        data = json.loads(urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=20).read())["data"]
        cat = {m["id"]: {"name": m.get("name", m["id"]),
                         "image": "image" in ((m.get("architecture") or {}).get("input_modalities") or []),
                         "prompt": float((m.get("pricing") or {}).get("prompt") or 0),
                         "completion": float((m.get("pricing") or {}).get("completion") or 0),
                         "context": m.get("context_length")} for m in data}
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(_MODELS_CACHE, "w", encoding="utf-8") as f:
            json.dump(cat, f)
        return cat
    except Exception:
        return _load_json(_MODELS_CACHE, {})


def image_roles(see_evidence: bool) -> set:
    """Model roles that must accept images with the current settings."""
    roles = {"vision_model", "visual_support_model"}
    if see_evidence:
        roles |= {"reasoning_model", "auditor_model"}
    return roles


def role_used(role: str, has_gold_judging: bool, audit_mode: str, verbalize_figures: bool,
              any_unread: bool) -> tuple:
    """(used, reason) - whether a model role is used at all with the current question plan and settings.
    has_gold_judging: some planned question has a gold answer judged by the correctness judge (DocBench,
    Vectara questions; not ORKG labels, general or own questions)."""
    if role == "answer_judge_model" and not has_gold_judging:
        return False, ("only used for DocBench and Vectara questions with gold answers; none are asked in this "
                       "run (other papers, or the standard questions are replaced)")
    if role == "auditor_model" and audit_mode == "none":
        return False, "the judge is switched off"
    if role == "vision_model" and not verbalize_figures:
        return False, "figure descriptions are switched off"
    if role == "vision_model" and not any_unread:
        return False, ("all selected papers were read before; their figure descriptions are stored and reused "
                       "(a different model here would only apply to new papers)")
    return True, ""


# ------------------------------------------------------------------------------------------------
# Question files (JSON / CSV / TXT) and typed questions
# ------------------------------------------------------------------------------------------------
def parse_questions(name: str, data: bytes, prefix: str = "own") -> tuple:
    """(questions, problem). JSON: list of strings or of {"question": ...}, or {id: question};
    CSV: a 'question' (or 'query') column, optional 'query_id' and 'ground_truth'; TXT: one per line."""
    import csv
    text = data.decode("utf-8-sig", errors="replace")
    low, out = name.lower(), []
    try:
        if low.endswith(".json"):
            obj = json.loads(text)
            items = list(obj.items()) if isinstance(obj, dict) else list(enumerate(obj, 1))
            for key, item in items:
                if isinstance(item, str) and item.strip():
                    out.append({"query_id": str(key) if isinstance(obj, dict) else f"{prefix}_q{key}",
                                "question": item.strip()})
                elif isinstance(item, dict) and str(item.get("question", "")).strip():
                    out.append({**item, "question": item["question"].strip(),
                                "query_id": item.get("query_id") or f"{prefix}_q{len(out) + 1}"})
                elif isinstance(item, list):
                    for sub in item:
                        if isinstance(sub, dict) and str(sub.get("question", "")).strip():
                            out.append({**sub, "query_id": sub.get("query_id") or f"{prefix}_q{len(out) + 1}"})
        elif low.endswith(".csv"):
            for row in csv.DictReader(io.StringIO(text)):
                row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
                q = row.get("question") or row.get("query")
                if q:
                    item = {"query_id": row.get("query_id") or row.get("id") or f"{prefix}_q{len(out) + 1}",
                            "question": q}
                    if row.get("ground_truth") or row.get("answer"):
                        item["ground_truth"] = row.get("ground_truth") or row.get("answer")
                    if row.get("doc_id") or row.get("paper"):
                        item["doc_id"] = row.get("doc_id") or row.get("paper")
                    out.append(item)
        elif low.endswith(".txt"):
            out = typed_questions(text, prefix)
        else:
            return [], "only .json, .csv and .txt question files are read"
    except (json.JSONDecodeError, csv.Error) as e:
        return [], f"the file could not be read ({str(e)[:120]})"
    for q in out:
        q.setdefault("expected_modality", "multi")
    return out, "" if out else "no questions found in the file"


def typed_questions(text: str, prefix: str = "own") -> list:
    """One question per line; empty lines and lines starting with # are ignored."""
    lines = [l.strip() for l in (text or "").splitlines() if l.strip() and not l.strip().startswith("#")]
    return [{"query_id": f"{prefix}_q{i}", "question": l, "expected_modality": "multi"} for i, l in enumerate(lines, 1)]


def full_query_bank() -> dict:
    """The question bank exactly as the runner loads it (evaluate_multi_papers.load_queries, without
    importing the pipeline): benchmark_queries.json (incl. the general questions), Vectara, ORKG, DocBench."""
    bank = dict(_load_json("data/benchmark_queries.json", {}))
    v = _load_json("data/benchmark_queries_vectara.json", {})
    if isinstance(v, list):
        for q in v:
            if q.get("doc_id"):
                bank.setdefault(q["doc_id"], []).append(q)
    elif isinstance(v, dict):
        bank.update(v)
    for f in ("data/benchmark_queries_orkg.json", "data/benchmark_queries_docbench.json"):
        bank.update(_load_json(f, {}))
    return bank
