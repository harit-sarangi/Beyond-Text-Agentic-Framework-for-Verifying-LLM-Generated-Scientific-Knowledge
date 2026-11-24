"""Home page data: budget with both limits, run totals from the run history, one line per run."""
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ui import home_data as hd


def test_monthly_cap_binds_when_lower_than_the_weekly_limit():
    b = {"limit": 20.0, "left": 19.40, "reset": "Mon 02 Nov, 01:00", "month": 48.46, "month_reset": "Sun 01 Nov, 01:00"}
    v = hd.budget_view(b, cap=50.0)
    assert v["month_left"] == 50.0 - 48.46
    assert v["binding"] == "month"
    assert abs(v["usable"] - 1.54) < 1e-9
    assert "monthly cap" in v["text"]


def test_small_remainder_is_a_warning_not_money_to_spend():
    v = hd.budget_view({"limit": 20.0, "left": 19.40, "month": 49.0, "month_reset": "Sun 01 Nov, 01:00"}, cap=50.0)
    assert v["low"] is True and v["usable"] == 1.0
    assert "may stop" in v["text"] and "Sun 01 Nov" in v["text"]
    assert hd.budget_view({"limit": 20.0, "left": 19.40, "month": 10.0}, cap=50.0)["low"] is False


def test_used_up_cap_says_runs_fail_until_the_reset():
    v = hd.budget_view({"limit": 20.0, "left": 12.0, "month": 50.01, "month_reset": "Sun 01 Nov, 01:00"}, cap=50.0)
    assert v["usable"] == 0.0
    assert "No budget left" in v["text"] and "Sun 01 Nov" in v["text"]


def test_weekly_limit_binds_and_no_cap_and_unreadable_budget():
    v = hd.budget_view({"limit": 20.0, "left": 3.0, "month": 10.0}, cap=50.0)
    assert v["binding"] == "week" and v["usable"] == 3.0
    v = hd.budget_view({"limit": 20.0, "left": 3.0, "month": 10.0}, cap=None)
    assert v["month_left"] is None and v["binding"] == "week"
    assert hd.budget_view({}, cap=50.0)["ok"] is False


def test_monthly_cap_setting(monkeypatch):
    monkeypatch.delenv("OPENROUTER_MONTHLY_CAP", raising=False)
    assert hd.monthly_cap() == hd.DEFAULT_MONTHLY_CAP
    monkeypatch.setenv("OPENROUTER_MONTHLY_CAP", "0")
    assert hd.monthly_cap() is None
    monkeypatch.setenv("OPENROUTER_MONTHLY_CAP", "75")
    assert hd.monthly_cap() == 75.0


def test_history_counts_the_latest_row_per_paper(tmp_path):
    p = tmp_path / "run_history.jsonl"
    rows = [{"run_id": "A", "doc_id": "d1", "queries_count": 5, "cost_usd": 0.10},
            {"run_id": "A", "doc_id": "d1", "queries_count": 6, "cost_usd": 0.20},    # same paper again: replaces
            {"run_id": "A", "doc_id": "d2", "queries_count": 4, "cost_usd": 0.05},
            {"run_id": "B", "doc_id": "d1", "queries_count": 3, "cost_usd": 0.01}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
    h = hd.history_by_run(str(p))
    assert h["A"] == {"papers": 2, "questions": 10, "cost": 0.25}
    assert h["B"]["papers"] == 1
    assert hd.history_by_run(str(tmp_path / "missing.jsonl")) == {}


def _run(**kw):
    base = dict(run_id="final_A2", folder="reports/Stage_2_Reports/Stage_2_Report_final_A2", status="stopped",
                stop_kind="api", progress={"done": ["a", "b"]}, total=581, started=None, source="command line")
    base.update(kw)
    return SimpleNamespace(**base)


def test_run_line_status_and_counts():
    line = hd.run_line(_run(), {"final_A2": {"papers": 453, "questions": 2950, "cost": 12.82}})
    assert line["status"] == "Stopped: budget or key" and line["kind"] == "unsupported"
    assert line["done"] == 2 and line["total"] == 581          # the run record wins over the history
    assert line["questions"] == 2950 and line["cost"] == 12.82
    line = hd.run_line(_run(status="finished", stop_kind="", progress={}), {"final_A2": {"papers": 7}})
    assert line["status"] == "Finished" and line["done"] == 7
    assert hd.run_line(_run(status="stopped", stop_kind="user"), {})["status"] == "Stopped by you"
    assert hd.run_line(_run(status="weird"), {})["status"] == "Interrupted"


def _q(**kw):
    base = dict(abstained=False, correct=None, gold_none=None, cited=[], cmci=None)
    base.update(kw)
    return base


def test_summary_flow_citations_conflicts_and_cost():
    qs = [_q(correct=1.0, cited=[{"modality": "text"}, {"modality": "image"}], cmci=0.0),
          _q(correct=0.0, cited=[{"modality": "table"}], cmci=50.0),
          _q(),                                                        # answered, no gold answer
          _q(abstained=True, gold_none=True), _q(abstained=True, gold_none=False)]
    data = {"questions": qs, "papers": [{"billed": 0.0, "nominal": 0.05}]}
    glance = [{"label": "SPIQA", "questions": 5, "correct": {"mean": 50.0}, "correct_kind": "judge",
               "faith": {"mean": 70.0}, "cit_f1": None}]
    s = hd.summarize(data, glance)
    assert s["flow"]["answered"] == {"right": 1, "wrong": 1, "unknown": 1}
    assert s["flow"]["declined"] == {"right": 1, "wrong": 1, "unknown": 0}
    assert s["cited"] == {"Text": 1, "Figure": 1, "Table": 1}
    assert s["cmci_checks"] == 2 and s["conflicts"] == 1
    assert s["cost_q"] == 0.0 and abs(s["nominal_q"] - 0.01) < 1e-12      # answered from the cache: billed 0
    assert s["groups"][0]["correct"] == 50.0 and s["groups"][0]["cit_f1"] is None


def test_spread():
    assert hd.spread([47.2, 86.4]) == "47–86"
    assert hd.spread([46.1, 45.9]) == "46"
    assert hd.spread([None]) is None
