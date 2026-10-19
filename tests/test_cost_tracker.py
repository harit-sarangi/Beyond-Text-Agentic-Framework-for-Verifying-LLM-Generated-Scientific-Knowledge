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

def test_cost_tracker_detailed_breakdown():
    tracker = CostTracker()
    tracker.log_call("z-ai/glm-5.3-flash", {"prompt_tokens": 1000, "completion_tokens": 200}, stage_name="Stage 3 Reasoning")
    tracker.log_call("google/gemini-3.8-flash", {"prompt_tokens": 2000, "completion_tokens": 300}, stage_name="Stage 4 Audit")

    detailed = tracker.get_detailed_breakdown()
    assert "Stage 3 Reasoning" in detailed["by_stage"]
    assert "Stage 4 Audit" in detailed["by_stage"]
    assert detailed["by_stage"]["Stage 3 Reasoning"]["api_calls"] == 1
    assert detailed["by_stage"]["Stage 4 Audit"]["api_calls"] == 1
    assert "z-ai/glm-5.3-flash" in detailed["by_model"]
    assert "google/gemini-3.8-flash" in detailed["by_model"]
    assert detailed["prompt_tokens"] == 3000
    assert detailed["completion_tokens"] == 500

def test_normalize_model_name():
    from src.utils.cost_tracker import normalize_model_name
    assert normalize_model_name("qwen/qwen-3.8-flash") == "qwen/qwen3.8-flash"
    assert normalize_model_name("qwen-3.8-flash") == "qwen/qwen3.8-flash"
    # a model ID is never silently replaced by a different model (a retired one used to be mapped to 2.5-flash)
    assert normalize_model_name("google/gemini-2.0-flash-001") == "google/gemini-2.0-flash-001"
    assert normalize_model_name("openai/gpt-4o-mini") == "openai/gpt-4o-mini"
    assert normalize_model_name("") == "z-ai/glm-5.3-flash"
