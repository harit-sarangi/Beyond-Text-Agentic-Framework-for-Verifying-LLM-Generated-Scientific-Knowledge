"""Continuing a run in its own folder (CLI resume, UI 'Continue this run' / 'Retry failed papers').

A paper counts as done when its eval_<paper>/eval_summary.json exists in the run folder; it is skipped when
the run continues, so a continued run stays ONE complete result. A run may only be continued with exactly
its recorded settings and the same code version - thesis numbers must never mix versions within a run."""
import glob
import json
import os
from datetime import datetime

# settings that change answers or scores: a continuation must use exactly the recorded values
SETTINGS_KEYS = ("models", "max_retries", "audit_mode", "reasoner_mode", "reasoner_tool_budget", "judge_tool_budget",
                 "verbalize_figures", "see_evidence", "repeat", "include_universal_with_benchmark",
                 "question_plan_content", "custom_queries", "custom_mode")
LABELS = {"models": "models", "max_retries": "attempts", "audit_mode": "judge", "reasoner_mode": "answering mode",
          "reasoner_tool_budget": "agent tool budget", "judge_tool_budget": "judge searches",
          "verbalize_figures": "figure descriptions", "see_evidence": "seeing figures and tables",
          "repeat": "repeat number", "include_universal_with_benchmark": "general questions on dataset papers",
          "question_plan_content": "your questions", "custom_queries": "your questions", "custom_mode": "your questions"}


def done_doc_ids(run_dir: str) -> set:
    """Papers with a finished evaluation in this run folder."""
    out = set()
    for f in glob.glob(os.path.join(run_dir, "eval_*", "eval_summary.json")):
        try:
            with open(f, encoding="utf-8") as fh:
                out.add(json.load(fh).get("doc_id") or os.path.basename(os.path.dirname(f))[5:])
        except (OSError, ValueError):
            pass          # an unreadable summary is not 'done': the paper runs again
    return out


def load_config(run_dir: str, name: str = "run_config.json") -> dict:
    try:
        with open(os.path.join(run_dir, name), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def settings_differences(old: dict, new: dict) -> list:
    """Plain names of the settings in which `new` differs from the recorded `old` (empty = same)."""
    diffs = []
    for k in SETTINGS_KEYS:
        if k in old and (old.get(k) or None) != (new.get(k) or None):
            label = LABELS[k]
            if k == "models":
                changed = [r for r in set(old.get(k) or {}) | set(new.get(k) or {})
                           if (old.get(k) or {}).get(r) != (new.get(k) or {}).get(r)]
                label = "models (" + ", ".join(sorted(changed)) + ")"
            if label not in diffs:
                diffs.append(label)
    return diffs


def code_version_problem(old_env: dict, new_env: dict) -> str:
    """'' if the code version is the same, else why the run must not be continued."""
    a, b = (old_env or {}).get("code_commit"), (new_env or {}).get("code_commit")
    if not a:
        return "the run does not record its code version (it was started before Oct 18), so it is unclear what produced it"
    if a != b:
        return f"the code changed since the run began ({a[:8]} -> {(b or '?')[:8]}); one run must not mix code versions"
    return ""


def start_session(cfg: dict) -> dict:
    sessions = cfg.setdefault("sessions", [])
    sessions.append({"started": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
    return sessions[-1]
