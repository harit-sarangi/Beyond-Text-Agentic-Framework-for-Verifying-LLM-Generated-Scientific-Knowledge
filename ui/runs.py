"""Runs on disk for the Live run page (no Streamlit code here): UI runs and command-line runs alike.

A run is a folder reports/Stage_2_Reports/Stage_2_Report_<run id> with run_config.json (written at the
start; command-line runs also rewrite it after every paper with a 'progress' record) and one
eval_<paper>/eval_summary.json per finished paper."""
import glob
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime

REPORTS = os.path.join("reports", "Stage_2_Reports")
LOG_FILE = os.path.join(os.getenv("PIPELINE_LOG_DIR", "logs"), "pipeline.log")
QUIET_MINUTES = 15          # a command-line run without any new file for this long counts as interrupted


def _load(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


_SUMMARY_CACHE = {}          # path -> (mtime, data): a refresh re-reads only result files that changed


def _load_cached(path):
    """A paper's result file, read again only when it changed (a full run has 581 of them, and the app may
    read them over a slow file system, e.g. /mnt/d from WSL: re-reading all every few seconds made the
    page dim on each refresh)."""
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    hit = _SUMMARY_CACHE.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    data = _load(path)
    _SUMMARY_CACHE[path] = (mtime, data)
    return data


FULL_CHECK_SECONDS = 120     # every file of a run is checked again at most this often (catches a redone paper)
_RUN_CACHE = {}              # folder -> {"stamp", "names", "summaries", "pending", "checked"}


def _summaries(folder) -> dict:
    """doc id -> eval_summary of a run, read incrementally. A refresh costs two date checks (the folder, whose
    date changes when a new paper folder appears, and the run record) plus the papers not finished at the last
    look; every result file is checked again only every FULL_CHECK_SECONDS. Reading all 581 result files of a
    run on every refresh took ~7 s when the app reads D: from WSL."""
    try:
        stamp = (os.path.getmtime(folder),
                 max((os.path.getmtime(f) for f in glob.glob(os.path.join(folder, "run_config*.json"))), default=0))
    except OSError:
        return {}
    c = _RUN_CACHE.get(folder)
    now = time.time()
    if c is None or now - c["checked"] > FULL_CHECK_SECONDS:
        c = {"stamp": None, "names": set(), "summaries": {}, "pending": set(), "checked": now}
        _RUN_CACHE[folder] = c
    if stamp != c["stamp"]:
        names = {n for n in os.listdir(folder) if n.startswith("eval_")}
        c["pending"] |= names - c["names"]
        c["names"], c["stamp"] = names, stamp
    for name in list(c["pending"]):
        s = _load_cached(os.path.join(folder, name, "eval_summary.json"))
        if s:
            c["summaries"][s.get("doc_id") or name[5:]] = s
            c["pending"].discard(name)
    return c["summaries"]


def _ts(text):
    try:
        return datetime.strptime(text, "%Y-%m-%d %H:%M:%S").timestamp()
    except Exception:
        return None


@dataclass
class Run:
    run_id: str
    folder: str
    source: str                     # "UI" or "command line"
    config: dict
    doc_ids: list
    total: int
    summaries: dict                 # doc_id -> eval_summary
    progress: dict                  # command-line progress record (may be empty)
    status: str                     # running / paused / finished / stopped / interrupted
    started: float = None
    ended: float = None
    last_activity: float = None
    current: str = None
    current_step: str = None
    note: str = ""
    stop_kind: str = ""             # "user" or "api" for stopped runs
    exceptions: list = field(default_factory=list)


def _merged_config(folder):
    """run_config.json, plus the per-shard files of parallel runs (run_config_shard*.json)."""
    files = sorted(glob.glob(os.path.join(folder, "run_config*.json")))
    configs = [c for c in (_load(f, {}) for f in files) if c]
    if not configs:
        return {}
    merged = dict(configs[0])
    if len(configs) > 1:
        merged["doc_ids"] = [d for c in configs for d in c.get("doc_ids", [])]
        merged["total_files"] = sum(c.get("total_files", 0) for c in configs)
        merged["exceptions"] = [e for c in configs for e in c.get("exceptions", [])]
        done = [d for c in configs for d in (c.get("progress") or {}).get("done", [])]
        merged["progress"] = {"done": done, "current": next((c["progress"].get("current") for c in configs
                                                            if (c.get("progress") or {}).get("current")), None)}
        if any("end_time" not in c for c in configs):
            merged.pop("end_time", None)
    return merged


def load_run(folder, runner_state=None, with_results=True) -> Run:
    """A run from its folder. with_results=False reads only the run record (enough for status, name and start
    time, e.g. for the run picker) and none of the papers' result files."""
    cfg = _merged_config(folder)
    run_id = os.path.basename(folder).replace("Stage_2_Report_", "")
    summaries = _summaries(folder) if with_results else {}
    # latest activity: the run record (rewritten after every paper) and the folder itself (a new paper folder);
    # listing every file of a 581-paper run on each refresh was slow
    stamps = [folder] + glob.glob(os.path.join(folder, "run_config*.json"))
    last = max((os.path.getmtime(f) for f in stamps if os.path.exists(f)), default=None)
    source = "command line" if cfg.get("query_source") == "CLI Benchmark Execution" else "UI"
    doc_ids = cfg.get("doc_ids") or sorted(summaries)
    run = Run(run_id=run_id, folder=folder, source=source, config=cfg, doc_ids=doc_ids,
              total=cfg.get("total_files") or len(doc_ids), summaries=summaries, progress=cfg.get("progress") or {},
              status="finished", started=_ts(cfg.get("start_time")), ended=_ts(cfg.get("end_time")),
              last_activity=last, exceptions=cfg.get("exceptions", []))
    live_ui = runner_state and runner_state.get("run_timestamp") == run_id and runner_state.get("is_running")
    if live_ui and runner_state.get("should_stop"):
        run.status = "stopping"
        run.current = runner_state.get("current_doc")
        run.current_step = runner_state.get("current_step")
    elif live_ui:
        run.status = "paused" if runner_state.get("is_paused") else "running"
        run.current = runner_state.get("current_doc")
        run.current_step = runner_state.get("current_step")
    elif cfg.get("outcome") == "completed":
        run.status = "finished"
    elif cfg.get("outcome") == "stopped_by_user":
        run.status, run.stop_kind = "stopped", "user"
    elif cfg.get("outcome") == "stopped_api" or cfg.get("stopped"):
        run.status, run.stop_kind = "stopped", "api"
        run.note = str(cfg.get("stopped") or cfg.get("error") or "")[:300]
    elif cfg.get("outcome") == "failed":
        run.status = "failed"
        run.note = str(cfg.get("error") or "")[:300]
    elif runner_state and runner_state.get("run_timestamp") == run_id and \
            runner_state.get("current_step") in ("Stopped by User", "Interrupted / Stopped"):
        run.status, run.stop_kind = "stopped", "user"      # UI runs from before outcomes were recorded
    elif run.ended:                 # runs from before outcomes were recorded (Oct 18)
        run.status = "finished"
    elif time.time() - last < QUIET_MINUTES * 60:
        run.status = "running"
        run.current = run.progress.get("current")
    else:
        run.status = "interrupted"
        run.note = (f"No activity for more than {QUIET_MINUTES} minutes and no end recorded. Run the same command "
                    "again to continue; finished papers are reused.")
    return run


def recent_runs(limit=15, runner_state=None, with_results=False):
    """The latest runs, newest first. Without results by default: the picker needs only name, status and start
    time (reading every result file of 15 runs on each page load took tens of seconds from WSL)."""
    folders = sorted((f for f in glob.glob(os.path.join(REPORTS, "Stage_2_Report_*")) if os.path.isdir(f)),
                     key=os.path.getmtime, reverse=True)
    return [load_run(f, runner_state, with_results) for f in folders[:limit]]


# ------------------------------------------------------------------------------------------------
def paper_rows(run: Run, datasets: dict) -> list:
    """One row per paper of the run, in run order: state, judge result, time, cost."""
    done = {d["doc_id"]: d for d in run.progress.get("done", [])}
    failed = {e.get("doc_id", "").replace(".pdf", ""): e for e in run.exceptions}
    rows = []
    for i, did in enumerate(run.doc_ids, 1):
        s = run.summaries.get(did)
        d = done.get(did, {})
        if s:
            cost = s.get("cost_summary", {})
            info = s.get("run_info", {})
            corr = (s.get("answer_correctness") or {}).get("accuracy")
            if corr is None:            # label-based gold (ORKG EmpiRE): share of exactly right label answers
                corr = (s.get("label_evaluation") or {}).get("label_accuracy")
            state = "done"
            judge = {"PASS": "all accepted", "FAIL": "some rejected",
                     "NO_AUDIT": "no judge", "AUDIT_ERROR": "judge error"}.get(info.get("final_status"),
                                                                             info.get("final_status") or "")
            rows.append({"No.": i, "Paper": did, "Dataset": datasets.get(did, ""), "State": state, "Judge": judge,
                         "Attempts": info.get("attempts"), "Questions": len(s.get("spatial_grounding_details", [])) or None,
                         "Correct": None if corr is None else corr / 100 if corr > 1 else corr,
                         "Faithfulness": (s.get("reference_free_evaluation") or {}).get("avg_faithfulness"),
                         "Time (s)": d.get("seconds"), "Billed": cost.get("billed_cost_usd"),
                         "Nominal": cost.get("total_cost_usd"), "Note": d.get("error", "")})
        elif did in failed:             # failed in the latest session (each session starts a new list)
            e = failed[did]
            rows.append({"No.": i, "Paper": did, "Dataset": datasets.get(did, ""), "State": "failed",
                         "Judge": "", "Note": f"{e.get('stage', 'failed')}: {str(e.get('error', ''))[:160]}"})
        elif d.get("status") in ("STAGE_1_FAIL", "ERROR") and did != run.current:
            # failed in an EARLIER session and not reached again yet: redone when the run gets to it
            active = run.status in ("running", "paused", "stopping")
            rows.append({"No.": i, "Paper": did, "Dataset": datasets.get(did, ""),
                         "State": "waiting (redo)" if active else "not run (failed earlier)",
                         "Judge": "", "Note": f"earlier session: {str(d.get('error', ''))[:140]}"})
        elif did == run.current and run.status in ("running", "paused", "stopping"):
            rows.append({"No.": i, "Paper": did, "Dataset": datasets.get(did, ""), "State": "in progress",
                         "Note": run.current_step or ""})
        else:
            rows.append({"No.": i, "Paper": did, "Dataset": datasets.get(did, ""),
                         "State": "waiting" if run.status in ("running", "paused", "stopping") else "not run"})
    return rows


MIN_PAPERS_FOR_RATE = 3     # finished papers of a dataset before its own measured speed is used


def _eta_by_dataset(rows: list, plan: dict):
    """Seconds left: questions of each paper not done yet x the time per question of its dataset, measured in
    this run once MIN_PAPERS_FOR_RATE of its papers are done; until then the planned rate, scaled by how much
    faster or slower than planned this run is so far. plan: {doc_id: (dataset, questions, planned s/question)}."""
    measured, done_actual, done_planned = {}, 0.0, 0.0
    for r in rows:
        p = plan.get(r["Paper"])
        if r["State"] != "done" or not p or not r.get("Time (s)") or not r.get("Questions"):
            continue
        m = measured.setdefault(p[0], [0, 0.0, 0])
        m[0] += 1
        m[1] += r["Time (s)"]
        m[2] += r["Questions"]
        done_actual += r["Time (s)"]
        done_planned += r["Questions"] * p[2]
    if not done_planned:
        return None
    speed = done_actual / done_planned
    left = 0.0
    for r in rows:
        if r["State"] not in ("waiting", "waiting (redo)", "in progress") or r["Paper"] not in plan:
            continue
        ds, n_q, planned = plan[r["Paper"]]
        m = measured.get(ds)
        rate = m[1] / m[2] if m and m[0] >= MIN_PAPERS_FOR_RATE else planned * speed
        left += n_q * rate
    return left


def totals(run: Run, rows: list, plan: dict = None) -> dict:
    """plan (optional): {doc_id: (dataset, questions, planned s/question)} for a time-left estimate per dataset;
    without it, the average time of the finished papers x papers left."""
    n_done = sum(1 for r in rows if r["State"] == "done")
    n_failed = sum(1 for r in rows if r["State"] == "failed")      # latest session only
    end = run.ended or (time.time() if run.status in ("running", "paused", "stopping") else run.last_activity)
    elapsed = (end - run.started) if run.started and end else None
    secs = [r["Time (s)"] for r in rows if r.get("Time (s)")]
    per_paper = (sum(secs) / len(secs)) if secs else (elapsed / n_done if elapsed and n_done else None)
    remaining = run.total - n_done - n_failed
    eta = _eta_by_dataset(rows, plan) if plan else None
    if eta is None and per_paper:
        eta = per_paper * remaining
    # a run continued after a pause (e.g. the weekly budget reset) has several sessions: 'elapsed' counts the pause,
    # 'working' adds up the papers' own processing times, 'session' is the time since the latest session started
    sessions = (run.config or {}).get("sessions") or []
    session_start = _ts(sessions[-1].get("started")) if sessions else None
    return {"done": n_done, "failed": n_failed, "remaining": max(remaining, 0), "elapsed": elapsed,
            "working": sum(secs) if secs else None, "sessions": len(sessions),
            "session": (end - session_start) if session_start and end else None,
            "eta": eta if run.status in ("running", "paused") else None,
            "billed": sum(r.get("Billed") or 0 for r in rows), "nominal": sum(r.get("Nominal") or 0 for r in rows)}


def events(run: Run, rows: list) -> list:
    """Plain-language event feed, newest first: (time text, kind, message)."""
    out = []
    if run.started:
        out.append((run.started, "info", f"Run {run.run_id} started from the {run.source} with {run.total} papers."))
    for r in rows:
        s = run.summaries.get(r["Paper"])
        t = _ts((s or {}).get("evaluated_at")) if s else None
        if r["State"] == "done":
            extra = f" · {r['Questions']} questions" if r.get("Questions") else ""
            extra += f" · {r['Time (s)']:.0f} s" if r.get("Time (s)") else ""
            extra += f" · ${r['Billed']:.3f} billed" if r.get("Billed") is not None else ""
            kind = "supported" if r["Judge"] == "all accepted" else "unsupported"
            out.append((t or 0, kind, f"Paper {r['No.']} of {run.total} finished: {r['Paper']} — {r['Judge']}{extra}."))
        elif r["State"] == "failed":
            out.append((t or run.last_activity or 0, "contradicted",
                        f"Paper {r['No.']} of {run.total} failed and was skipped: {r['Paper']} — {r.get('Note', '')}"))
    if run.status in ("running", "paused", "stopping") and run.current:
        out.append((time.time(), "info", f"Now working on {run.current}" + (f": {run.current_step}" if run.current_step else "")))
    if run.status == "finished" and run.ended:
        out.append((run.ended, "supported", f"Run finished: {sum(1 for r in rows if r['State'] == 'done')} papers done, "
                                            f"{sum(1 for r in rows if r['State'] == 'failed')} failed."))
    if run.status in ("stopped", "interrupted"):
        out.append((run.last_activity or 0, "unsupported", run.note))
    out.sort(key=lambda e: e[0], reverse=True)
    return [(datetime.fromtimestamp(t).strftime("%d %b %H:%M:%S") if t else "", k, m) for t, k, m in out]


def log_tail(n=200, contains=""):
    try:
        with open(LOG_FILE, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return [], 0
    if contains.strip():
        lines = [l for l in lines if contains.lower() in l.lower()]
    return lines[-n:], len(lines)


def api_reason(note: str) -> str:
    """The API's refusal in plain words, with its code (the raw message stays in the run record)."""
    note = note or ""
    code = re.search(r"\b(40[0-9]|429)\b", note)
    code = f" ({code.group(1)})" if code else ""
    reset = re.search(r"resets (\d{4})-(\d{2})-(\d{2})", note)
    when = (f"; it resets on {int(reset.group(3))} "
            f"{['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][int(reset.group(2)) - 1]}"
            if reset else "")
    low = note.lower()
    if "monthly" in low or "org member budget" in low:
        why = "the organisation's monthly budget cap was reached" + when
    elif "key limit" in low or "weekly" in low or code == " (402)":
        why = "the key's spending limit was reached" + when
    elif code == " (401)" or "invalid" in low:
        why = "the API key was not accepted"
    elif code == " (429)":
        why = "too many calls in a short time (rate limit)"
    else:
        why = note[:160] + ("…" if len(note) > 160 else "")
    return f"the API refused the call{code}: {why}"


def outcome_text(run: Run, tot: dict) -> str:
    """Plain sentence on how the run stands or ended, with the numbers."""
    done, failed, total = tot["done"], tot["failed"], run.total
    processed = done + failed
    where = f" (at {run.config.get('stopped_at_doc')})" if run.config.get("stopped_at_doc") else ""
    if run.status == "finished":
        if failed:
            return (f"All {total} papers were processed: {done} done, {failed} failed and "
                    f"{'was' if failed == 1 else 'were'} skipped (see the Papers tab).")
        return f"All {total} paper{'s were' if total != 1 else ' was'} processed."
    if run.status == "stopped" and run.stop_kind == "user":
        return (f"Stopped by User{where}. {processed} of {total} papers were processed; the rest were not run. "
                "Finished papers are kept.")
    if run.status == "stopped":
        return (f"The run stopped{where} because {api_reason(run.note)}. {processed} of {total} papers were "
                "processed and are kept; start the same run again after fixing it, finished papers are reused.")
    if run.status == "failed":
        return (f"The run stopped because of an error{where}: {run.note} {processed} of {total} papers were "
                "processed and are kept.")
    if run.status == "interrupted":
        return f"{run.note} {processed} of {total} papers were processed."
    if run.status == "stopping":
        return "Stop was requested; the run ends at the next safe point (after the step it is on)."
    if run.status == "paused":
        return "Paused from the UI. Resume to continue with the next step."
    return "Working now. This page refreshes itself every few seconds."
