"""Data for the Home page: the latest runs in one line each, a run's numbers from the run history (one small file
instead of every result file of a run), and the API budget with both limits (the key's weekly limit and the
monthly cap of the organisation that owns the key). No Streamlit here, so it can be tested."""
import json
import os
import time

HISTORY = os.path.join("reports", "run_history.jsonl")

# The organisation behind the API key caps each member's spending per calendar month (found Oct 26 2026, when a run
# stopped at $50.01 of $50). OpenRouter's key info reports the month's spending but not this cap, so it is set here;
# OPENROUTER_MONTHLY_CAP in .env overrides it, 0 hides it.
DEFAULT_MONTHLY_CAP = 50.0
# The key's own count of the month and the organisation's count can differ slightly (the run of Oct 26 stopped at the
# organisation's $50.01), so a small remainder is shown as a warning, not as money to spend.
LOW_BUDGET = 2.0

STATUS = {   # run status -> (label, badge kind of kit.badge)
    "running": ("Running", "info"),
    "paused": ("Paused", "na"),
    "stopping": ("Stopping", "na"),
    "finished": ("Finished", "supported"),
    "stopped_user": ("Stopped by you", "na"),
    "stopped_api": ("Stopped: budget or key", "unsupported"),
    "failed": ("Failed", "contradicted"),
    "interrupted": ("Interrupted", "unsupported"),
}


def monthly_cap():
    raw = os.getenv("OPENROUTER_MONTHLY_CAP")
    try:
        cap = float(raw) if raw not in (None, "") else DEFAULT_MONTHLY_CAP
    except ValueError:
        cap = DEFAULT_MONTHLY_CAP
    return cap if cap > 0 else None


def budget_view(b: dict, cap=None) -> dict:
    """b: corpus.budget() ({} if the key info could not be read). Returns what the page shows: both limits, which
    one binds, and a plain sentence."""
    if not b:
        return {"ok": False, "text": "The API budget could not be read (no key in .env, or OpenRouter not reachable)."}
    week_left, month_spent = b.get("left"), b.get("month")
    month_left = None if cap is None or month_spent is None else max(cap - month_spent, 0.0)
    lefts = [x for x in (week_left, month_left) if x is not None]
    usable = min(lefts) if lefts else None
    binding = None
    if week_left is not None and month_left is not None:
        binding = "month" if month_left < week_left else "week"
    elif month_left is not None:
        binding = "month"
    elif week_left is not None:
        binding = "week"
    limit = "monthly cap" if binding == "month" else "weekly limit"
    when = (b.get("month_reset") if binding == "month" else b.get("reset")) or "the next reset"
    low = usable is not None and usable < LOW_BUDGET
    if usable is None:
        text = "No spending limit is set on the key."
    elif usable <= 0:
        text = f"No budget left: the {limit} is used up. Paid runs fail until {when}."
    elif low:
        text = (f"Only ${usable:.2f} left under the {limit}. A paid run may stop before it finishes; finished "
                f"papers are kept and the same command continues after {when}.")
    else:
        text = f"${usable:.2f} can be spent now; the {limit} is the tighter of the two."
    return {"ok": True, "week_left": week_left, "week_limit": b.get("limit"), "week_reset": b.get("reset"),
            "month_spent": month_spent, "month_cap": cap, "month_left": month_left,
            "month_reset": b.get("month_reset"), "usable": usable, "binding": binding, "low": low, "text": text}


def history_by_run(path=HISTORY) -> dict:
    """run id -> {"papers", "questions", "cost"} from the run history (the latest row per paper counts; cost is
    the nominal cost, i.e. without the cache)."""
    out = {}
    if not os.path.exists(path):
        return out
    latest = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("run_id") and r.get("doc_id"):
                latest[(r["run_id"], r["doc_id"])] = r
    for (run_id, _), r in latest.items():
        o = out.setdefault(run_id, {"papers": 0, "questions": 0, "cost": 0.0})
        o["papers"] += 1
        o["questions"] += int(r.get("queries_count") or 0)
        o["cost"] += float(r.get("cost_usd") or 0)
    return out


def status_key(run) -> str:
    if run.status == "stopped":
        return "stopped_api" if run.stop_kind == "api" else "stopped_user"
    return run.status if run.status in STATUS else "interrupted"


def run_line(run, hist: dict) -> dict:
    """One line per run for the Home page. Papers done come from the run record (command-line runs record them
    after every paper) or, failing that, from the run history."""
    label, kind = STATUS[status_key(run)]
    h = hist.get(run.run_id, {})
    done = len((run.progress or {}).get("done") or []) or h.get("papers", 0)
    started = time.strftime("%d %b, %H:%M", time.localtime(run.started)) if run.started else ""
    return {"run_id": run.run_id, "folder": run.folder, "status": label, "kind": kind, "source": run.source,
            "started": started, "done": done, "total": run.total or done,
            "questions": h.get("questions"), "cost": h.get("cost")}


# ------------------------------------------------------------------------------------ one run in a few numbers
SUMMARY_VERSION = 3           # part of the cache key on disk: raise it when summarize() changes
MODALITY = {"text": "Text", "table": "Table", "image": "Figure", "figure": "Figure"}


def summarize(data: dict, glance: list) -> dict:
    """What Home shows of one run: the headline measures per dataset (the same numbers as Results), where the
    questions end up, what the answers cite, and the billed cost. data: results_data.load(); glance:
    results_data.glance(data). Small and plain, so it can be cached on disk."""
    qs = data["questions"]
    answered = [r for r in qs if not r["abstained"]]
    declined = [r for r in qs if r["abstained"]]
    cited = {}
    for r in qs:
        for c in r["cited"]:
            m = MODALITY.get(c.get("modality"))
            if m:
                cited[m] = cited.get(m, 0) + 1
    checks = [r for r in qs if r["cmci"] is not None]
    billed = sum(p["billed"] for p in data["papers"])
    nominal = sum(p["nominal"] for p in data["papers"])
    return {
        "papers": len(data["papers"]), "questions": len(qs), "billed": billed,
        "cost_q": billed / len(qs) if qs else None,
        "nominal_q": nominal / len(qs) if qs else None,      # without the cache: comparable across runs
        "groups": [{"label": g["label"], "questions": g["questions"],
                    "correct": (g["correct"] or {}).get("mean"), "correct_kind": g["correct_kind"],
                    "faith": (g["faith"] or {}).get("mean"), "cit_f1": (g["cit_f1"] or {}).get("mean")}
                   for g in glance],
        "flow": {"answered": {"right": sum(r["correct"] == 1 for r in answered),
                              "wrong": sum(r["correct"] == 0 for r in answered),
                              "unknown": sum(r["correct"] is None for r in answered)},
                 "declined": {"right": sum(r["gold_none"] is True for r in declined),
                              "wrong": sum(r["gold_none"] is False for r in declined),
                              "unknown": sum(r["gold_none"] is None for r in declined)}},
        "cited": cited,
        "cmci_checks": len(checks), "conflicts": sum(1 for r in checks if r["cmci"] > 0),
    }


def spread(values, fmt="{:.0f}"):
    """'47–86' for values that differ once rounded, '47' when they do not, None without values."""
    v = [x for x in values if x is not None]
    if not v:
        return None
    lo, hi = fmt.format(min(v)), fmt.format(max(v))
    return lo if lo == hi else f"{lo}–{hi}"
