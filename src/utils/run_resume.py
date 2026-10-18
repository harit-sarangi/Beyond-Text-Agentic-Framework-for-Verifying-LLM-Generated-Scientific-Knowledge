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


UI_INPUT_KEYS = ("query_source", "user_custom_queries", "paper_specific_queries", "paper_only_questions")


def ui_continue_config(run_dir: str, path_of=None) -> tuple:
    """(runner config, problems, papers left) to continue a UI run in its own folder with its recorded settings.
    path_of(doc_id) -> file path for runs that did not record their files. Problems are plain sentences;
    the run must not be continued while there are any."""
    from src.utils.environment import environment_info
    cfg = load_config(run_dir)
    problems = []
    if not cfg:
        return None, ["the run has no run_config.json"], 0
    if cfg.get("query_source") == "CLI Benchmark Execution":
        return None, ["it was started from the command line: continue it there with the same command"], 0
    problem = code_version_problem(cfg.get("environment"), environment_info())
    if problem:
        problems.append(problem)
    if cfg.get("query_source", "").startswith(("Add Custom", "Custom Queries")) and "user_custom_queries" not in cfg:
        problems.append("your questions of this run were not recorded (runs before Oct 18)")
    done = done_doc_ids(run_dir)
    paths = dict(zip(cfg.get("doc_ids", []), cfg.get("files_to_run") or [None] * len(cfg.get("doc_ids", []))))
    todo, missing = [], []
    for did in cfg.get("doc_ids", []):
        if did in done:
            continue
        p = paths.get(did) or (path_of(did) if path_of else None)
        if p and os.path.exists(p):
            todo.append(p)
        else:
            missing.append(did)
    if missing:
        problems.append(f"{len(missing)} paper file(s) not found: {', '.join(missing[:5])}")
    if not todo and not missing:
        problems.append("every paper of this run is done")
    run_id = os.path.basename(run_dir).replace("Stage_2_Report_", "")
    config = {"continue_run": run_id, "files_to_run": todo, **(cfg.get("models") or {}),
              "max_retries": cfg.get("max_retries"), "verbalize_figures": cfg.get("verbalize_figures"),
              "include_universal": cfg.get("include_universal_with_benchmark"), "audit_mode": cfg.get("audit_mode"),
              "reasoner_mode": cfg.get("reasoner_mode"), "judge_tool_budget": cfg.get("judge_tool_budget") or 0,
              "see_evidence": cfg.get("see_evidence"), "repeat": cfg.get("repeat", 0),
              **{k: cfg.get(k) for k in UI_INPUT_KEYS if k in cfg}}
    if cfg.get("reasoner_tool_budget") is not None:
        config["reasoner_tool_budget"] = cfg["reasoner_tool_budget"]
    return config, problems, len(todo)
