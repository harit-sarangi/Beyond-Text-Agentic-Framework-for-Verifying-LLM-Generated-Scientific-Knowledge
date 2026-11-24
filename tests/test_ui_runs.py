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
    assert rows[0]["Judge"] == "all accepted" and rows[0]["Questions"] == 3
    tot = runs.totals(run, rows)
    assert (tot["done"], tot["failed"], tot["remaining"]) == (1, 1, 2)
    assert abs(tot["billed"] - 0.02) < 1e-9 and abs(tot["nominal"] - 0.03) < 1e-9
    assert tot["eta"] is not None
    assert any("failed and was skipped" in m for _, _, m in runs.events(run, rows))


def test_working_time_ignores_pauses_between_sessions(tmp_path):
    # first start days ago, continued now (weekly budget reset): working time = the papers' own times
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    run = runs.load_run(str(_make_run(tmp_path, start_time="2026-10-01 10:00:00",
                                      sessions=[{"started": "2026-10-01 10:00:00"}, {"started": now}])))
    tot = runs.totals(run, runs.paper_rows(run, {}))
    assert tot["elapsed"] > 24 * 3600                      # since the first start, pause included
    assert tot["working"] == sum(r["Time (s)"] for r in runs.paper_rows(run, {}) if r.get("Time (s)"))
    assert tot["working"] < 3600 and tot["sessions"] == 2 and tot["session"] < 600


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
    assert text.startswith("Stopped by User (at p3). 2 of 4 papers were processed")
    run, text = _outcome(tmp_path / "b", "completed")
    assert run.status == "finished" and "1 failed" in text            # p2 failed and was skipped
    run, text = _outcome(tmp_path / "c", "stopped_api", stopped="402 key limit exceeded")
    assert run.stop_kind == "api" and "API refused" in text and "402" in text
    run, text = _outcome(tmp_path / "d", "failed", error="KeyError: 'x'")
    assert run.status == "failed" and "error" in text and "KeyError" in text


def _row(paper, state, secs=None, questions=None):
    return {"Paper": paper, "State": state, "Time (s)": secs, "Questions": questions}


def test_time_left_uses_planned_rate_scaled_until_a_dataset_has_three_papers():
    # 2 Vectara papers done at twice the planned time (10 questions x 6 s planned = 60 s; took 120 s each)
    plan = {"v1": ("vectara", 10, 6.0), "v2": ("vectara", 10, 6.0), "v3": ("vectara", 10, 6.0),
            "o1": ("orkg", 5, 4.6)}
    rows = [_row("v1", "done", 120, 10), _row("v2", "done", 120, 10), _row("v3", "in progress"),
            _row("o1", "waiting")]
    # v3: only 2 Vectara papers measured -> planned 6 s x speed 2 x 10 questions = 120; o1: 4.6 x 2 x 5 = 46
    assert abs(runs._eta_by_dataset(rows, plan) - 166.0) < 1e-6


def test_time_left_uses_the_measured_rate_after_three_papers_of_a_dataset():
    plan = {f"v{i}": ("vectara", 10, 6.0) for i in range(1, 5)} | {"o1": ("orkg", 5, 4.6)}
    rows = [_row("v1", "done", 90, 10), _row("v2", "done", 120, 10), _row("v3", "done", 150, 10),
            _row("v4", "waiting"), _row("o1", "waiting")]
    # Vectara measured: 360 s / 30 questions = 12 s per question -> v4: 120 s;
    # ORKG not reached: planned 4.6 x speed (360 / 180 = 2) x 5 questions = 46 s
    assert abs(runs._eta_by_dataset(rows, plan) - 166.0) < 1e-6


def test_time_left_without_a_plan_or_finished_papers(tmp_path):
    run = runs.load_run(str(_make_run(tmp_path)))
    rows = runs.paper_rows(run, {})
    # p1 done (30 s, 3 questions), p3 in progress, p4 waiting; plan says 3 questions of 5 s each
    plan = {d: ("orkg", 3, 5.0) for d in ("p1", "p2", "p3", "p4")}
    assert abs(runs.totals(run, rows, plan)["eta"] - 2 * 3 * 5.0 * (30 / 15)) < 1e-6
    assert runs.totals(run, rows)["eta"] == 30.0 * 2          # no plan: average per paper x papers left
    assert runs._eta_by_dataset([_row("p3", "waiting")], plan) is None   # nothing finished yet


def test_failure_of_an_earlier_session_is_not_counted_while_redone(tmp_path):
    """A continued run keeps the progress records of earlier sessions; a paper that failed then and is not
    reached again yet is 'waiting (redo)', not failed (Oct 19: 568 'failed' shown during session 2)."""
    folder = _make_run(tmp_path, exceptions=[],                     # the new session has no failure yet
                       progress={"current": "p3", "done": [{"doc_id": "p1", "status": "PASS", "seconds": 30.0},
                                                           {"doc_id": "p2", "status": "STAGE_1_FAIL", "error": "db"}]})
    run = runs.load_run(str(folder))
    rows = runs.paper_rows(run, {})
    assert [r["State"] for r in rows] == ["done", "waiting (redo)", "in progress", "waiting"]
    assert runs.totals(run, rows)["failed"] == 0
    cfg = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    cfg.update(outcome="completed", end_time="2026-10-19 03:00:00")
    (folder / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    finished = runs.load_run(str(folder))
    assert runs.paper_rows(finished, {})[1]["State"] == "not run (failed earlier)"


def test_label_accuracy_fills_the_correct_column(tmp_path):
    folder = _make_run(tmp_path)
    s = json.loads((folder / "eval_p1" / "eval_summary.json").read_text(encoding="utf-8"))
    s["label_evaluation"] = {"label_accuracy": 50.0}
    (folder / "eval_p1" / "eval_summary.json").write_text(json.dumps(s), encoding="utf-8")
    rows = runs.paper_rows(runs.load_run(str(folder)), {})
    assert rows[0]["Correct"] == 0.5


def test_result_files_are_read_again_only_when_changed(tmp_path, monkeypatch):
    folder = _make_run(tmp_path)
    path = folder / "eval_p1" / "eval_summary.json"
    monkeypatch.setattr(runs, "FULL_CHECK_SECONDS", 3600)   # no periodic full check between these two reads
    first = runs.load_run(str(folder)).summaries["p1"]
    assert runs.load_run(str(folder)).summaries["p1"] is first          # unchanged file: served from memory
    data = json.loads(path.read_text(encoding="utf-8"))
    data["run_info"]["attempts"] = 2
    path.write_text(json.dumps(data), encoding="utf-8")
    os.utime(path, (time.time() + 5, time.time() + 5))
    monkeypatch.setattr(runs, "FULL_CHECK_SECONDS", -1)     # the periodic full check, due at once here
    assert runs.load_run(str(folder)).summaries["p1"]["run_info"]["attempts"] == 2


def test_a_refresh_reads_only_new_papers_and_waits_for_unfinished_ones(tmp_path):
    folder = _make_run(tmp_path)
    first = runs.load_run(str(folder))
    assert set(first.summaries) == {"p1"}
    (folder / "eval_p3").mkdir()                                       # paper in progress: folder, no result yet
    os.utime(folder, (time.time() + 5, time.time() + 5))
    assert set(runs.load_run(str(folder)).summaries) == {"p1"}
    (folder / "eval_p3" / "eval_summary.json").write_text(json.dumps({"doc_id": "p3", "run_info": {}}), encoding="utf-8")
    assert set(runs.load_run(str(folder)).summaries) == {"p1", "p3"}  # picked up once it is written
    assert runs.load_run(str(folder)).summaries["p1"] is first.summaries["p1"]   # known papers not read again


def test_run_picker_reads_no_result_files(tmp_path):
    folder = _make_run(tmp_path)
    light = runs.load_run(str(folder), with_results=False)
    assert light.summaries == {} and light.run_id == "final_test" and light.status in ("running", "interrupted")


def test_api_refusal_in_plain_words():
    org = ("Error code: 403 - {'error': {'message': 'Org member budget limit exceeded (monthly limit). Contact your "
           "org admin. 50.01 of 50.00 used; resets 2026-11-01T00:00:00.000Z.', 'code': 403}}")
    assert runs.api_reason(org) == ("the API refused the call (403): the organisation's monthly budget cap was "
                                    "reached; it resets on 1 Nov")
    assert "spending limit" in runs.api_reason("402 key limit exceeded")
    assert "not accepted" in runs.api_reason("401 invalid api key")
