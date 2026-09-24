import pytest
from src.utils.cost_tracker import CostTracker

def test_cost_tracker_calculation():
    tracker = CostTracker()
    usage = {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}
    tracker.log_call("openai/gpt-4o-mini", usage, stage_name="Test Stage")

    summary = tracker.get_summary()
    assert summary["total_api_calls"] == 1
    assert summary["prompt_tokens"] == 1000
    assert summary["completion_tokens"] == 500
    assert summary["total_tokens"] == 1500
    assert summary["total_cost_usd"] > 0.0

def test_cost_tracker_unknown_model_fallback():
    tracker = CostTracker()
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000, "total_tokens": 2000}
    # Should fall back to default pricing without crashing
    tracker.log_call("unknown/exotic-model", usage, stage_name="Fallback Test")
    assert tracker.total_cost_usd > 0.0

