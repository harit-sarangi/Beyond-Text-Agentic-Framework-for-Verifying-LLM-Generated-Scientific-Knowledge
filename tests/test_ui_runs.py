"""Live run page data: run status and per-paper states from a run folder (no API, no Streamlit)."""
import json
import os
import time

from ui import runs


def _make_run(tmp_path, **cfg_extra):
    folder = tmp_path / "Stage_2_Report_final_test"
    (folder / "eval_p1").mkdir(parents=True)
    cfg = {"query_source": "CLI Benchmark Execution", "start_time": "2026-10-19 02:10:00", "total_files": 4,
           "doc_ids": ["p1", "p2", "p3", "p4"], "exceptions": [{"doc_id": "p2.pdf", "stage": "Stage 1 Extraction",
                                                                  "error": "broken PDF"}],
           "progress": {"current": "p3", "done": [{"doc_id": "p1", "status": "PASS", "seconds": 30.0},
                                                  {"doc_id": "p2", "status": "STAGE_1_FAIL", "seconds": 2.0,
                                                   "error": "broken PDF"}]}, **cfg_extra}
    (folder / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (folder / "eval_p1" / "eval_summary.json").write_text(json.dumps({
        "doc_id": "p1", "evaluated_at": "2026-10-19 02:10:30", "run_info": {"final_status": "PASS", "attempts": 1},
        "cost_summary": {"billed_cost_usd": 0.02, "total_cost_usd": 0.03},
        "spatial_grounding_details": [{}, {}, {}]}), encoding="utf-8")
    return folder


def test_running_command_line_run(tmp_path):
    run = runs.load_run(str(_make_run(tmp_path)))
    assert run.source == "command line" and run.status == "running" and run.current == "p3"
    rows = runs.paper_rows(run, {"p1": "ORKG EmpiRE"})
    assert [r["State"] for r in rows] == ["done", "failed", "in progress", "waiting"]
    assert rows[0]["Judge"] == "all answers accepted" and rows[0]["Questions"] == 3
    tot = runs.totals(run, rows)
    assert (tot["done"], tot["failed"], tot["remaining"]) == (1, 1, 2)
    assert abs(tot["billed"] - 0.02) < 1e-9 and abs(tot["nominal"] - 0.03) < 1e-9
    assert tot["eta"] is not None
    assert any("failed and was skipped" in m for _, _, m in runs.events(run, rows))


def test_quiet_run_is_interrupted(tmp_path):
    folder = _make_run(tmp_path)
    old = time.time() - 20 * 60
    for root, _, files in os.walk(folder):
        for f in files:
            os.utime(os.path.join(root, f), (old, old))
        os.utime(root, (old, old))
    run = runs.load_run(str(folder))
    assert run.status == "interrupted"
    assert [r["State"] for r in runs.paper_rows(run, {})][2:] == ["not run", "not run"]


def test_finished_and_stopped(tmp_path):
    assert runs.load_run(str(_make_run(tmp_path, end_time="2026-10-19 09:00:00"))).status == "finished"


def test_stopped_by_budget(tmp_path):
    run = runs.load_run(str(_make_run(tmp_path, stopped="402 key limit exceeded", stopped_at_doc="p3")))
    assert run.status == "stopped" and run.stop_kind == "api"
    assert "(at p3)" in runs.outcome_text(run, runs.totals(run, runs.paper_rows(run, {})))


def _outcome(tmp_path, outcome, **extra):
    run = runs.load_run(str(_make_run(tmp_path, outcome=outcome, end_time="2026-10-19 03:00:00", **extra)))
    return run, runs.outcome_text(run, runs.totals(run, runs.paper_rows(run, {})))


def test_outcomes_are_named_plainly(tmp_path):
    run, text = _outcome(tmp_path / "a", "stopped_by_user", stopped_at_doc="p3")
    assert run.status == "stopped" and run.stop_kind == "user"
    assert text.startswith("You stopped the run (at p3). 2 of 4 papers were processed")
    run, text = _outcome(tmp_path / "b", "completed")
    assert run.status == "finished" and "1 failed" in text            # p2 failed and was skipped
    run, text = _outcome(tmp_path / "c", "stopped_api", stopped="402 key limit exceeded")
    assert run.stop_kind == "api" and "API refused" in text and "402" in text
    run, text = _outcome(tmp_path / "d", "failed", error="KeyError: 'x'")
    assert run.status == "failed" and "error" in text and "KeyError" in text
