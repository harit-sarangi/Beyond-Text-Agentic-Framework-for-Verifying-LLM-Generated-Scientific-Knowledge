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
        if b"%PDF-" not in data[:1024]:
            return "not a real PDF (the content is something else)"
        try:
            import fitz
            with fitz.open(stream=data, filetype="pdf") as doc:
                if doc.page_count == 0:
                    return "the PDF has no pages"
                if not any(doc[i].get_text().strip() for i in range(min(doc.page_count, 5))):
                    return "no text in the PDF (a scan without a text layer?): the framework needs text to work with"
        except Exception:
            return "the PDF is damaged and cannot be opened"
        return ""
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
# Cost and time estimate
# ------------------------------------------------------------------------------------------------
# Measured cost per question in USD by stage, default models, routed answering + one-call judge, 2 attempts
# (experiments/timing/results_2026-10-14.json, 5 papers per dataset). Correctness judge: per DocBench
# question with a gold answer (same run). Figure descriptions: per paper read for the first time.
STAGE_COST = {
    "orkg": {"answering": 0.00058, "judge": 0.00125, "image_check": 0.00009, "cmci": 0.00002},
    "docbench": {"answering": 0.00060, "judge": 0.00314, "image_check": 0.00042, "cmci": 0.00023},
    "vectara": {"answering": 0.00046, "judge": 0.00354, "image_check": 0.00162, "cmci": 0.00049},
}
STAGE_COST["vectara_noq"] = STAGE_COST["own"] = STAGE_COST["vectara"]
CORRECTNESS_PER_GOLD_Q = 0.00147
FIGURES_PER_NEW_PAPER = 0.008
USD_PER_FIGURE = 0.0003      # one figure description with the default model (measured Oct 20-21)
_FIG_CACHE = {}              # manifest path -> (mtime, figures without a usable description, checked at)
FIG_RECHECK_SECONDS = 60     # New run asks for every selected paper on every click: check the file at most this often


def _described(pv) -> bool:
    """A stored figure description that is real: not a parse error and not the "File not found" placeholder
    stored by runs before the F76 fix (such figures are described again by the next run)."""
    return bool(pv) and pv.get("figure_type") != "parse_error"         and str(pv.get("key_trend", "")).strip().lower() != "file not found"


def figures_to_describe(doc) -> int:
    """Figures of a paper read before that still have no usable description: the next run describes them
    (one vision call each). 0 for papers never read (their figures are estimated per paper)."""
    if not doc.extracted:
        return 0
    mp = os.path.join(EXTRACTED_DIR, doc.doc_id, "extracted_manifest.json")
    hit = _FIG_CACHE.get(mp)
    now = time.time()
    if hit and now - hit[2] < FIG_RECHECK_SECONDS:      # checked a moment ago: no file access at all
        return hit[1]
    try:
        mtime = os.path.getmtime(mp)
    except OSError:
        return 0
    if hit and hit[0] == mtime:
        _FIG_CACHE[mp] = (mtime, hit[1], now)
        return hit[1]
    images = (_load_json(mp, {}).get("modalities") or {}).get("images", [])
    n = sum(1 for im in images if not _described(im.get("parsed_vision")))
    _FIG_CACHE[mp] = (mtime, n, now)
    return n
SECONDS_PER_Q = {"orkg": 4.6, "docbench": 9.1, "vectara": 6.0, "vectara_noq": 6.0, "own": 6.0}
FIRST_READING_SECONDS = 60.0
STAGE_ROLE = {"answering": "reasoning_model", "judge": "auditor_model", "image_check": "visual_support_model",
              "cmci": "cmci_model", "correctness": "answer_judge_model", "figures": "vision_model"}
# Relative to routed answering / one-call agentic judge, from all runs so far (notebook 2026-10-11:
# nominal cost per 100 questions by configuration). Rough, older models; labelled as estimates.
ANSWERING_MODE = {"routed": 1.0, "batch": 0.7, "agentic": 1.6, "hybrid": 1.1}
JUDGE_MODE = {"agentic": 1.0, "llm": 0.4, "none": 0.0}
JUDGE_SEARCH_STEP = 0.4      # each allowed judge search adds about 40% to the judge's cost


def _price(model: str):
    """Price per token: OpenRouter's live list first (the same numbers the model dropdown shows), else the
    price table in cost_tracker."""
    from src.utils.cost_tracker import OPENROUTER_PRICING, _openrouter_price, normalize_model_name
    m = normalize_model_name(model)
    live = model_catalog().get(m)
    if live and (live["prompt"] or live["completion"]):
        return {"prompt": live["prompt"], "completion": live["completion"]}
    return OPENROUTER_PRICING.get(m) or _openrouter_price(m)


ESTIMATE_EXPLANATION = """
**Starting point (measured).** In a timing run on Oct 14 (5 papers per dataset, default models and settings),
the cost of every stage was recorded. Per question, in thousandths of a dollar:

| Stage | ORKG | DocBench | Vectara / own files |
|---|---|---|---|
| Answering | 0.58 | 0.60 | 0.46 |
| Judge | 1.25 | 3.14 | 3.54 |
| Image check | 0.09 | 0.42 | 1.62 |
| Conflict check | 0.02 | 0.23 | 0.49 |

Plus 1.47 per question with a gold answer (correctness judge), and for figure descriptions 8 per paper read
for the first time or 0.3 per figure of a paper read before that has no description yet.

**Your run.** For each paper: number of planned questions x these numbers, then

- each stage x (price of the model you chose / price of the default model; input and output price 5:1),
- answering x 0.7 batch, 1.6 agentic, 1.1 hybrid; judge x 0.4 one-shot, 0 off, +40% per allowed search
  (from earlier runs with each setting; older models, so rough),
- answering and judge x 1.0 at 2 attempts (+12.5% per extra attempt).

The range shown is half to one and a half times the estimate. It assumes fresh answers: papers already run
with exactly the same settings reuse stored answers and cost almost nothing; a repeat number always asks
again. After the run, the billed cost is shown next to it.
"""


def price_ratio(model: str, default: str) -> float:
    """How much the chosen model costs relative to the default (input and output price blended 5:1)."""
    p, d = _price(model), _price(default)
    if not p or not d:
        return 1.0
    return (5 * p["prompt"] + p["completion"]) / max(5 * d["prompt"] + d["completion"], 1e-12)


def estimate_doc(doc: Doc, queries: list, models: dict, defaults: dict, s: dict) -> dict:
    """Estimated {"seconds", "low", "high", "stages": {stage: usd}} for one paper with its planned questions.
    s: reasoner, audit, judge_budget, attempts, verbalize. Assumes nothing is cached (worst case)."""
    n = max(len(queries), 0)
    c = STAGE_COST[doc.dataset]
    ratio = {st: price_ratio(models[r], defaults[r]) for st, r in STAGE_ROLE.items()}
    retry = 0.75 + 0.125 * s["attempts"]
    judge_mult = JUDGE_MODE[s["audit"]] * (1 + JUDGE_SEARCH_STEP * s["judge_budget"] if s["audit"] == "agentic" else 1)
    stages = {
        "answering": n * c["answering"] * ANSWERING_MODE[s["reasoner"]] * ratio["answering"] * (retry if s["audit"] != "none" else 1),
        "judge": n * c["judge"] * judge_mult * ratio["judge"] * retry,
        "image_check": n * c["image_check"] * ratio["image_check"],
        "cmci": n * c["cmci"] * ratio["cmci"],
        "correctness": sum(1 for q in queries if q.get("judge_correctness") and q.get("ground_truth"))
                       * CORRECTNESS_PER_GOLD_Q * ratio["correctness"],
        "figures": ((FIGURES_PER_NEW_PAPER if not doc.extracted else figures_to_describe(doc) * USD_PER_FIGURE)
                    * ratio["figures"]) if s["verbalize"] else 0.0,
    }
    usd = sum(stages.values())
    sec = n * SECONDS_PER_Q[doc.dataset] * (ANSWERING_MODE[s["reasoner"]] if s["reasoner"] == "agentic" else 1)
    if not doc.extracted:
        sec += FIRST_READING_SECONDS
    return {"seconds": sec, "low": usd * 0.5, "high": usd * 1.5, "mid": usd, "stages": stages}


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
    """Remaining weekly API budget and this month's spending (OpenRouter key info). {} if it cannot be read.
    Never returns the key."""
    try:
        from check_api_budget import key_status, next_reset
        d = key_status()
        reset = next_reset(d.get("limit_reset") or "")
        month_reset = next_reset("monthly")
        return {"limit": d.get("limit"), "left": d.get("limit_remaining"), "week": d.get("usage_weekly"),
                "reset": reset.astimezone().strftime("%a %d %b, %H:%M") if reset else None,
                "month": d.get("usage_monthly"),
                "month_reset": month_reset.astimezone().strftime("%a %d %b, %H:%M") if month_reset else None}
    except BaseException:   # key_status raises SystemExit when no key is configured
        return {}


_MODELS_CACHE = os.path.join(CACHE_DIR, "openrouter_models.json")


_CATALOG_MEMO = {"at": 0.0, "data": None}
CATALOG_MEMO_SECONDS = 600


def model_catalog() -> dict:
    """{model_id: {"name", "image": bool, "prompt", "completion", "context"}} from OpenRouter's public
    model list (no key needed), cached for 7 days on disk and for 10 minutes in memory: the cost estimate asks
    for it 12 times per selected paper, so 456 papers read the file 5,472 times per click (33 s from WSL)."""
    now = time.time()
    if _CATALOG_MEMO["data"] and now - _CATALOG_MEMO["at"] < CATALOG_MEMO_SECONDS:
        return _CATALOG_MEMO["data"]
    data = _model_catalog_from_disk_or_web()
    if data:
        _CATALOG_MEMO.update(at=now, data=data)
    return data


def _model_catalog_from_disk_or_web() -> dict:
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
              any_unread: bool, gold_replaced: bool = False) -> tuple:
    """(used, reason) - whether a model role is used at all with the current question plan and settings.
    has_gold_judging: some planned question has a gold answer judged by the correctness judge (DocBench,
    Vectara questions; not ORKG labels, general or own questions)."""
    if role == "answer_judge_model" and not has_gold_judging:
        if gold_replaced:
            return False, ("your own questions replace the DocBench/Vectara questions that have gold answers "
                           "(step 2: 'Instead of the standard questions' or 'only these questions'), so there is "
                           "nothing to compare with")
        return False, "only used for DocBench and Vectara questions with gold answers; no such paper is selected"
    if role == "auditor_model" and audit_mode == "none":
        return False, "the judge is switched off"
    if role == "vision_model" and not verbalize_figures:
        return False, "figure descriptions are switched off"
    if role == "vision_model" and not any_unread:
        return False, ("every figure of the selected papers already has a description; the stored descriptions "
                       "are reused")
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


def save_selection(doc_ids: list) -> str:
    """Saves a paper selection for the CLI, one ID per line, and returns the path; the command reads it with
    --doc-ids $(cat <path>). Named by a hash of the content, like the question plans, so the same selection
    always gives the same file. Kept in data/question_plans, which the main folder shares."""
    import hashlib
    text = "\n".join(doc_ids) + "\n"
    path = f"data/question_plans/selection_{hashlib.sha1(text.encode('utf-8')).hexdigest()[:10]}.txt"
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:      # Linux line ends: read by the WSL shell
            f.write(text)
    return path


def save_question_plan(mode: str, all_papers: list, paper_questions: dict, only_these: list):
    """Saves your own questions for the CLI (--question-plan) and returns the path; None if there are none.
    The file name is a hash of the content, so the same questions always give the same file."""
    if mode == "none":
        all_papers = []
    if not all_papers and not paper_questions:
        return None
    import hashlib
    content = {"mode": mode if all_papers else "none", "all_papers": all_papers,
               "paper_questions": paper_questions, "only_these": only_these}
    text = json.dumps(content, indent=1, ensure_ascii=False, sort_keys=True)
    path = f"data/question_plans/plan_{hashlib.sha1(text.encode('utf-8')).hexdigest()[:10]}.json"
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    return path
