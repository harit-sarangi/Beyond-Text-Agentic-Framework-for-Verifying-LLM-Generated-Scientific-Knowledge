"""Continuing a run: which papers are done, settings and code-version checks."""
import json

from src.utils import run_resume


def test_done_doc_ids(tmp_path):
    (tmp_path / "eval_p1").mkdir()
    (tmp_path / "eval_p1" / "eval_summary.json").write_text(json.dumps({"doc_id": "p1"}), encoding="utf-8")
    (tmp_path / "eval_p2").mkdir()
    (tmp_path / "eval_p2" / "eval_summary.json").write_text("{broken", encoding="utf-8")   # unreadable -> not done
    assert run_resume.done_doc_ids(str(tmp_path)) == {"p1"}


def test_settings_differences():
    old = {"models": {"reasoning_model": "a", "auditor_model": "b"}, "audit_mode": "agentic", "repeat": 0,
           "question_plan_content": None}
    assert run_resume.settings_differences(old, dict(old)) == []
    new = {**old, "models": {"reasoning_model": "a", "auditor_model": "c"}, "repeat": 1}
    assert run_resume.settings_differences(old, new) == ["models (auditor_model)", "repeat number"]
    assert run_resume.settings_differences({}, new) == []          # nothing recorded -> nothing to compare


def test_code_version_problem():
    env = {"code_commit": "a" * 40}
    assert run_resume.code_version_problem(env, env) == ""
    assert "code changed" in run_resume.code_version_problem(env, {"code_commit": "b" * 40})
    assert "does not record" in run_resume.code_version_problem({}, env)
