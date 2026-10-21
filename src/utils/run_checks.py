"""
Checks before and during a final run (Final-run checklist, ROADMAP; user's rule after F76, Oct 20-21).

  before   check_code / check_environment / check_corpus / check_budget / check_isolation / check_machine:
           everything a final run depends on, AS THE RUN WILL SEE IT (run them in WSL for a WSL run: e.g.
           image paths are resolved the way Linux resolves them, F76)
  during   inspect_run: reads a (demo or live) run folder and fails on what went wrong silently before:
           placeholder figure descriptions, empty answers, missing metrics, failed papers, mixed models

Read-only: no API calls except the key status in check_budget, nothing is written. Every check returns
a list of Finding(level, item, message) with level PASS | INFO | WARN | FAIL.
"""
import glob
import json
import os
import platform
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass

# Measured in half A (final_A, Oct 19-20): billed $ and seconds per question; a figure description ~ $0.0003
RATE_USD_PER_Q = {"orkg": 0.0031, "docbench": 0.0028, "vectara/other": 0.0035, "other": 0.0035}
RATE_SEC_PER_Q = {"orkg": 10.5, "docbench": 13.9, "vectara/other": 14.9, "other": 14.9}
USD_PER_FIGURE = 0.0003


@dataclass
class Finding:
    level: str      # PASS | INFO | WARN | FAIL
    item: str
    message: str


def _git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        return ""


# ------------------------------------------------------------------------------------------------ code
def check_code() -> list:
    out = []
    head = _git("rev-parse", "--short", "HEAD")
    tags = [t for t in _git("tag", "--points-at", "HEAD").splitlines() if t.startswith("code-freeze")]
    changed = [l for l in _git("status", "--porcelain", "--untracked-files=no").splitlines() if l.strip()]
    out.append(Finding("PASS" if tags else "WARN", "code", f"commit {head or '?'}, freeze tag: "
                       + (", ".join(tags) if tags else "none at this commit (final runs use a freeze tag)")))
    out.append(Finding("FAIL" if changed else "PASS", "code",
                       f"{len(changed)} changed tracked file(s)" + (": " + ", ".join(l[3:] for l in changed[:5]) if changed else "")
                       + ("" if not changed else " - the run would record uncommitted changes")))
    return out


# ----------------------------------------------------------------------------------------- environment
def check_environment(lock_file: str = "requirements-lock.txt") -> list:
    out = [Finding("INFO", "environment", f"Python {platform.python_version()} on {platform.system()}"
                   + (" (WSL)" if "microsoft" in platform.release().lower() else ""))]
    try:
        import torch
        cuda = torch.cuda.is_available()
        out.append(Finding("PASS" if cuda else "FAIL", "environment",
                           f"torch {torch.__version__}, CUDA {'available: ' + torch.cuda.get_device_name(0) if cuda else 'NOT available'}"))
    except Exception as e:
        out.append(Finding("FAIL", "environment", f"torch not importable: {e}"))
    if os.path.exists(lock_file):
        from importlib import metadata
        wrong = []
        for line in open(lock_file, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#") or "==" not in line:
                continue
            name, ver = line.split("==", 1)
            try:
                have = metadata.version(name)
            except metadata.PackageNotFoundError:
                have = None
            if have != ver.strip():
                wrong.append(f"{name} {have or 'missing'} (lock {ver.strip()})")
        out.append(Finding("FAIL" if wrong else "PASS", "environment",
                           f"packages vs {lock_file}: " + ("all match" if not wrong else f"{len(wrong)} differ: " + "; ".join(wrong[:6]))))
    else:
        out.append(Finding("WARN", "environment", f"{lock_file} not found"))
    if not os.path.exists(".env"):
        out.append(Finding("FAIL", "environment", ".env missing (API key, models)"))
    else:
        from dotenv import load_dotenv
        load_dotenv(".env")
        from src.pipeline_core import resolve_models
        models = resolve_models({})
        out.append(Finding("INFO", "environment", "models: " + ", ".join(f"{k.replace('_model', '')}={v}" for k, v in models.items())))
        out.append(Finding("PASS" if (os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")) else "FAIL",
                           "environment", "API key present in .env (not shown)"))
    return out


# -------------------------------------------------------------------------------------------- corpus
def corpus_files(corpus_dir: str, doc_ids=None) -> dict:
    """{doc_id: path} exactly as evaluate_multi_papers selects them (recursive, de-duplicated by ID)."""
    files = []
    for ext in ("*.pdf", "*.docx"):
        files += glob.glob(os.path.join(corpus_dir, ext)) + glob.glob(os.path.join(corpus_dir, "**", ext), recursive=True)
    by_id = {}
    for f in sorted(set(os.path.abspath(f) for f in files)):
        by_id.setdefault(os.path.splitext(os.path.basename(f))[0], f)
    if doc_ids:
        by_id = {d: p for d, p in by_id.items() if d in set(doc_ids)}
    return by_id


def _figure_state(img: dict) -> str:
    from src.stage1_extraction.figure_verbalizer import _unusable
    pv = img.get("parsed_vision")
    if pv and not _unusable(pv):
        return "described"
    if pv:
        return "placeholder"
    return "to_describe"


def check_corpus(corpus_dir: str, queries_file: str = None, doc_ids=None,
                 extracted_dir: str = "data/extracted_modalities") -> tuple:
    """Findings + a plan {dataset: {"papers", "questions", "figures_to_describe"}} for the estimate."""
    from src.utils.vision import _path
    from src.stage3_reasoning.document_tools import _resolve_pdf
    from src.pipeline_core import resolve_doc_queries
    from src.datasets import dataset_of
    sys.path.insert(0, os.getcwd())
    from evaluate_multi_papers import load_queries

    out = []
    files = corpus_files(corpus_dir, doc_ids)
    if not files:
        return [Finding("FAIL", "data", f"no PDF/DOCX found in {corpus_dir}")], {}
    out.append(Finding("INFO", "data", f"{len(files)} documents in {corpus_dir}"))
    bank = load_queries(custom_query_file=queries_file)
    plan = defaultdict(lambda: {"papers": 0, "questions": 0, "figures_to_describe": 0})
    problems = defaultdict(list)
    figs = Counter()
    for d, path in files.items():
        mp = os.path.join(extracted_dir, d, "extracted_manifest.json")
        qs = resolve_doc_queries(d, bank)
        ds = dataset_of(d, {"dataset": next((q.get("dataset") for q in qs if q.get("dataset")), None)},
                        other="vectara/other")
        plan[ds]["papers"] += 1
        plan[ds]["questions"] += len(qs)
        ids = [q.get("query_id") for q in qs]
        if not qs:
            problems["no questions"].append(d)
        if len(ids) != len(set(ids)):
            problems["duplicate question IDs"].append(d)
        if any(not str(q.get("question", "")).strip() for q in qs):
            problems["empty question text"].append(d)
        if not os.path.exists(mp):
            problems["not extracted yet (extracted during the run)"].append(d)
            continue
        try:
            m = json.load(open(mp, encoding="utf-8"))
        except Exception:
            problems["manifest unreadable"].append(d)
            continue
        mods = m.get("modalities", {})
        if not any(mods.get(k) for k in ("text", "tables", "images")):
            problems["no readable content"].append(d)
        doc_dir = os.path.dirname(mp)
        for img in mods.get("images", []):
            state = _figure_state(img)
            figs[state] += 1
            if state != "described":
                plan[ds]["figures_to_describe"] += 1
            if not _path(img.get("image_path"), doc_dir):
                problems["figure image not found (as this system resolves paths)"].append(f"{d}:{img.get('id')}")
        for t in mods.get("tables", []):
            if t.get("screenshot_path") and not _path(t.get("screenshot_path"), doc_dir):
                problems["table screenshot not found"].append(f"{d}:{t.get('id')}")
        if not _resolve_pdf(m, mp) and path.lower().endswith(".pdf"):
            problems["source PDF not found (page views fail)"].append(d)
    fail_keys = {"no questions", "duplicate question IDs", "empty question text", "manifest unreadable",
                 "no readable content", "figure image not found (as this system resolves paths)"}
    warn_keys = {"table screenshot not found", "source PDF not found (page views fail)"}
    for key, items in problems.items():
        level = "FAIL" if key in fail_keys else "WARN" if key in warn_keys else "INFO"
        out.append(Finding(level, "data", f"{key}: {len(items)} (e.g. {', '.join(items[:4])})"))
    for key in fail_keys | warn_keys:
        if key not in problems:
            out.append(Finding("PASS", "data", f"{key}: 0"))
    out.append(Finding("WARN" if figs["placeholder"] else "PASS", "data",
                       f"figures: {figs['described']} described, {figs['to_describe']} to describe during the run, "
                       f"{figs['placeholder']} with an old placeholder (described again during the run)"))
    for ds, p in sorted(plan.items()):
        out.append(Finding("INFO", "data", f"{ds}: {p['papers']} papers, {p['questions']} questions, "
                                           f"{p['figures_to_describe']} figures to describe"))
    return out, dict(plan)


# -------------------------------------------------------------------------------------------- budget
def estimate(plan: dict) -> tuple:
    usd = sum(p["questions"] * RATE_USD_PER_Q.get(ds, RATE_USD_PER_Q["other"]) + p["figures_to_describe"] * USD_PER_FIGURE
              for ds, p in plan.items())
    sec = sum(p["questions"] * RATE_SEC_PER_Q.get(ds, RATE_SEC_PER_Q["other"]) for ds, p in plan.items())
    return usd, sec


def check_budget(plan: dict) -> list:
    usd, sec = estimate(plan)
    out = [Finding("INFO", "budget", f"estimate (half-A rates, before stored answers): ${usd:.2f}, {sec / 3600:.1f} h"
                   " (figures of documents not extracted yet are not included)")]
    try:
        sys.path.insert(0, os.getcwd())
        from check_api_budget import key_status
        left = key_status().get("limit_remaining")
    except BaseException as e:      # key_status raises SystemExit without a key
        return out + [Finding("WARN", "budget", f"key status not readable: {str(e)[:120]}")]
    if left is None:
        return out + [Finding("PASS", "budget", "no spending limit on the key")]
    level = "PASS" if left >= usd * 1.2 else "WARN"
    out.append(Finding(level, "budget", f"${left:.2f} left this week" + (
        "" if level == "PASS" else " - the run will likely stop at the limit (stopped_api) and continue after the reset")))
    return out


# --------------------------------------------------------------------------------- isolation, machine
def check_isolation() -> list:
    if platform.system() != "Linux":
        return [Finding("INFO", "isolation", "process check only on Linux/WSL; make sure no tests, app runs or other runs use the pipeline's files")]
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=20).stdout.splitlines()
    except Exception:
        return [Finding("WARN", "isolation", "could not list processes")]
    me = str(os.getpid())
    busy = [l.strip()[:120] for l in ps if any(k in l for k in ("evaluate_multi_papers", "pytest", "streamlit", "run_parallel"))
            and not l.strip().startswith(me) and "check_final_run" not in l]
    return [Finding("WARN" if busy else "PASS", "isolation",
                    f"other pipeline processes: {len(busy)}" + (": " + " | ".join(busy[:3]) if busy else ""))]


def check_machine() -> list:
    out = [Finding("PASS" if os.getenv("TMUX") else "WARN", "machine",
                   "inside tmux" if os.getenv("TMUX") else "not inside tmux: closing the terminal would end the run")]
    out.append(Finding("INFO", "machine", "Windows sleep off while plugged in: powercfg /change standby-timeout-ac 0 "
                                          "(back to 30 afterwards); new log file per session (tee -i)"))
    return out


# ----------------------------------------------------------------------------------- run inspection
REQUIRED_METRICS = ("faithfulness_score", "citation_f1", "cmci_status", "grounding_rate", "claims")


def inspect_run(run_dir: str, extracted_dir: str = "data/extracted_modalities") -> list:
    """Reads a (demo or live) run folder; FAIL on silent problems (read-only)."""
    from src.datasets import dataset_of
    out = []
    cfg_path = os.path.join(run_dir, "run_config.json")
    cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.exists(cfg_path) else {}
    env = cfg.get("environment") or {}
    out.append(Finding("PASS" if env.get("code_commit") and not env.get("code_uncommitted_changes") else "FAIL", "run",
                       f"code {str(env.get('code_commit') or '?')[:7]}, uncommitted changes: {env.get('code_uncommitted_changes')}"))
    traces = sorted(glob.glob(os.path.join(run_dir, "eval_*", "pipeline_trace.json")))
    out.append(Finding("INFO" if traces else "FAIL", "run", f"{len(traces)} papers finished, outcome: {cfg.get('outcome') or 'running'}"))
    failed = [d for d in (cfg.get("progress") or {}).get("done", []) if d.get("status") not in ("PASS", "FAIL")]
    # only failures of the latest session count (a continued run keeps earlier records)
    done_ids = {os.path.basename(os.path.dirname(t))[5:] for t in traces}
    failed = [d for d in failed if d.get("doc_id") not in done_ids]
    out.append(Finding("FAIL" if failed else "PASS", "run", f"failed papers: {len(failed)}"
                       + (" (" + "; ".join(f"{d['doc_id']}: {str(d.get('error'))[:60]}" for d in failed[:3]) + ")" if failed else "")))
    empty, missing, models = [], Counter(), Counter()
    figs = Counter()
    per_ds = defaultdict(lambda: [0, 0, 0.0, 0.0])
    secs = {d["doc_id"]: d.get("seconds") for d in (cfg.get("progress") or {}).get("done", [])}
    for t_path in traces:
        t = json.load(open(t_path, encoding="utf-8"))
        s_path = os.path.join(os.path.dirname(t_path), "eval_summary.json")
        s = json.load(open(s_path, encoding="utf-8")) if os.path.exists(s_path) else {}
        d = t["doc_id"]
        models[json.dumps(s.get("models_used"), sort_keys=True)] += 1
        for q in t["queries"]:
            if not str(q.get("answer") or "").strip():
                empty.append(f"{d}:{q['query_id']}")
            for k in REQUIRED_METRICS:
                if k not in (q.get("metrics") or {}):
                    missing[k] += 1
        mp = os.path.join(extracted_dir, d, "extracted_manifest.json")
        if os.path.exists(mp):
            for img in json.load(open(mp, encoding="utf-8")).get("modalities", {}).get("images", []):
                figs[_figure_state(img)] += 1
        ds = dataset_of(d, s)
        cs = s.get("cost_summary") or {}
        per_ds[ds][0] += 1
        per_ds[ds][1] += len(t["queries"])
        per_ds[ds][2] += cs.get("billed_cost_usd") or 0
        per_ds[ds][3] += secs.get(d) or 0
    out.append(Finding("FAIL" if empty else "PASS", "answers", f"empty answers: {len(empty)}" + (f" (e.g. {', '.join(empty[:3])})" if empty else "")))
    out.append(Finding("FAIL" if missing else "PASS", "metrics", "missing per-question metrics: "
                       + (", ".join(f"{k} x{v}" for k, v in missing.items()) if missing else "none")))
    bad_figs = figs["placeholder"] + figs["to_describe"]
    out.append(Finding("FAIL" if bad_figs else "PASS", "figures",
                       f"figures of the finished papers: {figs['described']} described, {figs['placeholder']} placeholders, "
                       f"{figs['to_describe']} without a description"))
    out.append(Finding("FAIL" if len(models) > 1 else "PASS", "models", f"{len(models)} model set(s) across papers"))
    for ds, (n, q, usd, sec) in sorted(per_ds.items()):
        out.append(Finding("INFO", "cost", f"{ds}: {n} papers, {q} questions, billed ${usd:.3f} "
                                           f"(${usd / max(q, 1):.4f}/question), {sec / max(q, 1):.1f} s/question"))
    return out


def print_findings(findings: list) -> int:
    """Prints the findings; returns the number of FAILs."""
    mark = {"PASS": "PASS", "INFO": "    ", "WARN": "WARN", "FAIL": "FAIL"}
    for f in findings:
        print(f"[{mark[f.level]}] {f.item:12s} {f.message}")
    fails, warns = sum(f.level == "FAIL" for f in findings), sum(f.level == "WARN" for f in findings)
    print(f"\n{'NOT READY' if fails else 'READY'}: {fails} FAIL, {warns} WARN")
    return fails
