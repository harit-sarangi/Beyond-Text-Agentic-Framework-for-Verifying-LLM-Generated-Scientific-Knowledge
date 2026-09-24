import pytest
from src.utils.json_parser import safe_parse_llm_json

def test_safe_parse_clean_json():
    raw = '{"status": "PASS", "confidence": 0.95}'
    result = safe_parse_llm_json(raw)
    assert result["status"] == "PASS"
    assert result["confidence"] == 0.95

def test_safe_parse_markdown_fence():
    raw = '```json\n{"status": "FAIL", "reason": "contradiction"}\n```'
    result = safe_parse_llm_json(raw)
    assert result["status"] == "FAIL"
    assert result["reason"] == "contradiction"

def test_safe_parse_preamble_and_fence():
    raw = 'Here is the requested output:\n```json\n{"overall_status": "PASS"}\n```\nHope this helps!'
    result = safe_parse_llm_json(raw)
    assert result["overall_status"] == "PASS"

def test_safe_parse_trailing_comma():
    raw = '{"query_id": "q1", "items": [1, 2, ], "status": "PASS", }'
    result = safe_parse_llm_json(raw)
    assert result["query_id"] == "q1"
    assert result["status"] == "PASS"

