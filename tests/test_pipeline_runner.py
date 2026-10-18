import os
import json
import pytest
from src.utils.pipeline_runner import BackgroundPipelineRunner, STATUS_FILE
from src.utils.ui_common import render_sidebar_status


def _reset_status_file():
    if os.path.exists(STATUS_FILE):
        idle_state = {
            "is_running": False,
            "is_paused": False,
            "should_stop": False,
            "progress": 0.0,
            "current_doc": "",
            "current_step": "Idle",
            "current_index": 0,
            "total_docs": 0,
            "start_time": "",
            "start_timestamp": 0.0,
            "elapsed_seconds": 0,
            "results": [],
            "logs": [],
            "error": None,
            "run_timestamp": "",
            "report_dir": "",
            "config": {}
        }
        with open(STATUS_FILE, "w", encoding="utf-8") as f:
            json.dump(idle_state, f, indent=2)


@pytest.fixture(autouse=True)
def clean_pipeline_status():
    _reset_status_file()
    yield
    _reset_status_file()



def test_pipeline_runner_initial_state():
    runner = BackgroundPipelineRunner()
    assert runner.is_running() is False
    status = runner.get_status()
    assert isinstance(status, dict)
    assert "is_running" in status
    assert "current_step" in status
    assert "progress" in status
    assert "logs" in status
    assert "results" in status


def test_pipeline_runner_stop_signal():
    runner = BackgroundPipelineRunner()
    runner._state["is_running"] = True
    runner.stop()
    status = runner.get_status()
    assert status["should_stop"] is True
    assert status["current_step"] == "Stopping..."


def test_render_sidebar_status_idle():
    # Should safely no-op when idle
    render_sidebar_status()


def test_pipeline_runner_pause_resume():
    runner = BackgroundPipelineRunner()
    runner._state["is_running"] = True
    assert runner.is_paused() is False

    runner.pause()
    assert runner.is_paused() is True
    status = runner.get_status()
    assert status["is_paused"] is True
    assert status["current_step"] == "Paused"

    runner.resume()
    assert runner.is_paused() is False
    status = runner.get_status()
    assert status["is_paused"] is False
    assert status["current_step"] == "Resuming..."


def test_pipeline_runner_stop_while_paused():
    runner = BackgroundPipelineRunner()
    runner._state["is_running"] = True
    runner.pause()
    assert runner.is_paused() is True

    runner.stop()
    status = runner.get_status()
    assert status["should_stop"] is True
    assert status["is_paused"] is False
    assert status["current_step"] == "Stopping..."



def test_running_entry_from_a_closed_app_is_interrupted(tmp_path, monkeypatch):
    import json
    import src.utils.pipeline_runner as pr
    status = tmp_path / "status.json"
    status.write_text(json.dumps({"is_running": True, "should_stop": False, "current_step": "Stage 3"}), encoding="utf-8")
    monkeypatch.setattr(pr, "STATUS_FILE", str(status))
    monkeypatch.setattr(pr, "_in_streamlit_app", lambda: False)
    other = pr.BackgroundPipelineRunner()           # a CLI run / MCP server importing the module
    assert json.loads(status.read_text(encoding="utf-8"))["is_running"] is True   # leaves the app's run alone
    monkeypatch.setattr(pr, "_in_streamlit_app", lambda: True)
    runner = pr.BackgroundPipelineRunner()          # a new app process finds the old entry
    assert runner.is_running() is False
    assert runner.get_status()["current_step"] == "Interrupted / Stopped"
