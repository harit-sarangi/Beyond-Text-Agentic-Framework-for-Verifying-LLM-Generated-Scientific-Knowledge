"""The real UI runner worker from start to end, with stand-ins for everything expensive (models, extraction,
answering, scoring, API). Guards the control flow: a normal run processes every paper; a stop between papers
ends the run; a stop during startup processes none."""
import time
from types import SimpleNamespace

import pytest

import src.pipeline_core as core
import src.stage2_evaluation.evaluation_metrics as em
import src.utils.cost_ledger as ledger
import src.utils.pipeline_runner as pr

SUMMARY = {"spatial_localization": {"retrieval_precision": 100.0},
           "modality_verification": {"accuracy_rate": 100.0},
           "reference_free_evaluation": {"avg_evidence_alignment": 50.0, "avg_faithfulness": 60.0,
                                         "avg_citation_f1": 70.0, "avg_cmci": 0.0}}


@pytest.fixture
def runner(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pr, "STATUS_FILE", str(tmp_path / "status.json"))
    monkeypatch.setattr(pr, "LOG_FILE", str(tmp_path / "pipeline.log"))
    monkeypatch.setattr(core, "build_reasoner", lambda *a, **k: object())
    monkeypatch.setattr(core, "build_auditor", lambda *a, **k: object())
    monkeypatch.setattr(core, "build_evaluator", lambda *a, **k: object())
    monkeypatch.setattr(em, "wait_for_models", lambda *a, **k: True)
    monkeypatch.setattr(ledger, "openrouter_usage", lambda: None)
    monkeypatch.setattr(ledger, "record_run", lambda *a, **k: None)
    import src.stage1_extraction.extractor as ex
    monkeypatch.setattr(ex, "ModalityExtractorEngine", lambda *a, **k: object())
    import evaluate_multi_papers as emp
    monkeypatch.setattr(emp, "load_queries", lambda *a, **k: {"_universal_queries": [
        {"query_id": "g1", "question": "What is the main claim?"}]})
    monkeypatch.setattr(core, "ensure_manifest",
                        lambda path, **k: (__import__("os").path.splitext(__import__("os").path.basename(path))[0], path))
    import generate_master_report as gmr
    monkeypatch.setattr(gmr, "generate_master_dashboard", lambda *a, **k: None)
    calls = []

    def fake_run_document(**kw):
        calls.append(kw["doc_id"])
        if hook:
            hook[0](len(calls))
        return SimpleNamespace(status="PASS", summary=SUMMARY, error=None)

    hook = []
    monkeypatch.setattr(core, "run_document", fake_run_document)
    r = pr.BackgroundPipelineRunner()
    r.calls, r.hook = calls, hook
    return r


def _wait(r):
    r._thread.join(30)
    assert not r._thread.is_alive()
    return r.get_status()


CFG = {"files_to_run": ["papers/a.pdf", "papers/b.pdf", "papers/c.pdf"], "audit_mode": "agentic",
       "reasoner_mode": "routed"}


def test_normal_run_processes_every_paper(runner):
    assert runner.start(CFG)
    s = _wait(runner)
    assert runner.calls == ["a", "b", "c"]
    assert s["current_step"] == "Completed" and len(s["results"]) == 3 and not s["is_running"]


def test_stop_between_papers(runner):
    runner.hook.append(lambda n: runner.stop() if n == 1 else None)
    assert runner.start(CFG)
    s = _wait(runner)
    assert runner.calls == ["a"]
    assert s["current_step"] == "Stopped by User" and not s["is_running"]


def test_stop_during_startup(runner):
    assert runner.start(CFG)
    runner.stop()
    s = _wait(runner)
    assert runner.calls == [] and s["current_step"] == "Stopped by User"


def _fake_preload(monkeypatch, seconds):
    import threading
    t = threading.Thread(target=time.sleep, args=(seconds,), daemon=True)
    monkeypatch.setitem(em._preload, "state", "loading")
    monkeypatch.setitem(em._preload, "thread", t)
    t.start()
    return t


def _wait_for_step(runner, step, timeout=10.0):
    """Polls instead of a fixed sleep: start-up is slower when the code sits on /mnt/d (WSL)."""
    end = time.time() + timeout
    while runner.get_status()["current_step"] != step and time.time() < end:
        time.sleep(0.05)
    return runner.get_status()["current_step"]


def test_run_waits_for_app_preload_then_processes_papers(runner, monkeypatch):
    t = _fake_preload(monkeypatch, 3.0)
    assert runner.start(CFG)
    assert _wait_for_step(runner, "Waiting for the scoring models") == "Waiting for the scoring models"
    assert runner.calls == [] and t.is_alive()
    s = _wait(runner)
    assert not t.is_alive() and runner.calls == ["a", "b", "c"] and s["current_step"] == "Completed"


def test_stop_while_waiting_for_preload(runner, monkeypatch):
    _fake_preload(monkeypatch, 5.0)
    assert runner.start(CFG)
    time.sleep(0.3)
    runner.stop()
    s = _wait(runner)
    assert runner.calls == [] and s["current_step"] == "Stopped by User"


def test_outcome_recorded_in_run_config(runner):
    import json
    runner.hook.append(lambda n: runner.stop() if n == 1 else None)
    assert runner.start(CFG)
    s = _wait(runner)
    cfg = json.load(open(s["report_dir"] + "/run_config.json", encoding="utf-8"))
    assert cfg["outcome"] == "stopped_by_user" and cfg["end_time"]
    runner.hook.clear()
    assert runner.start(CFG)
    s = _wait(runner)
    assert json.load(open(s["report_dir"] + "/run_config.json", encoding="utf-8"))["outcome"] == "completed"


def test_continue_a_stopped_run_in_its_folder(runner, tmp_path):
    import json
    import os
    from src.utils import run_resume
    os.makedirs("papers", exist_ok=True)
    for name in ("a", "b", "c"):
        open(f"papers/{name}.pdf", "w").close()
    runner.hook.append(lambda n: runner.stop() if n == 1 else None)
    assert runner.start(CFG)
    s = _wait(runner)
    folder = s["report_dir"]
    os.makedirs(os.path.join(folder, "eval_a"), exist_ok=True)          # paper a finished (the stand-in run_document
    with open(os.path.join(folder, "eval_a", "eval_summary.json"), "w") as f:   # does not write summaries itself)
        json.dump({"doc_id": "a"}, f)
    config, problems, left = run_resume.ui_continue_config(folder)
    assert problems == [] and left == 2
    runner.hook.clear()
    runner.calls.clear()
    assert runner.start(config)
    s2 = _wait(runner)
    assert runner.calls == ["b", "c"] and s2["report_dir"] == folder           # same run folder, only papers left
    cfg = json.load(open(os.path.join(folder, "run_config.json"), encoding="utf-8"))
    assert cfg["doc_ids"] == ["a", "b", "c"] and cfg["outcome"] == "completed"
    assert [x["outcome"] for x in cfg["sessions"]] == ["stopped_by_user", "completed"]


def test_paper_finishing_as_stop_arrives_is_counted(runner):
    runner.hook.append(lambda n: runner.stop() if n == 2 else None)   # stop while paper 2 is being processed
    assert runner.start(CFG)
    s = _wait(runner)
    assert runner.calls == ["a", "b"] and len(s["results"]) == 2       # b finished (summary) -> counted
    assert s["current_step"] == "Stopped by User"
