"""Agents SEE figures and tables (src/utils/vision.py): the answering agent's view tools and the
judge's attached images, with fake models (no API calls)."""
import json
import os
from types import SimpleNamespace

import pytest

from src.stage3_reasoning.agentic_reasoner import AgenticReasoner, PROMPT_VERSION_NO_VIEW, SYSTEM_PROMPT
from src.stage3_reasoning.document_tools import DocumentTools, run_tool
from src.stage4_consistency.agentic_judge import AgenticJudge
from src.stage4_consistency.judge_tools import EvidenceTools
from src.utils import llm_cache

MANIFEST = "data/extracted_modalities/docbench_17_N19-1421/extracted_manifest.json"
needs_doc = pytest.mark.skipif(not os.path.exists(MANIFEST), reason="DocBench extraction not available")


class _FakeCache:
    def __init__(self, *a, **k):
        self.d = {}

    def get(self, k):
        return self.d.get(k)

    def set(self, k, v):
        self.d[k] = v


def _client(reply="noun.food"):
    calls = []

    def create(**payload):
        calls.append(payload)
        msg = SimpleNamespace(content=reply, tool_calls=None)
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=msg, finish_reason="stop")])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def _images(payload):
    return [p for m in payload["messages"] if isinstance(m["content"], list)
            for p in m["content"] if p.get("type") == "image_url"]


def test_view_tools_only_when_seeing():
    on, off = AgenticReasoner(model_name="fake/m"), AgenticReasoner(model_name="fake/m", see_evidence=False)
    names = lambda r: {t["function"]["name"] for t in r.tool_specs}   # noqa: E731
    assert {"view_evidence", "view_page"} <= names(on)
    assert not {"view_evidence", "view_page"} & names(off)
    assert off.prompt_version == PROMPT_VERSION_NO_VIEW and on.prompt_version != off.prompt_version
    assert "view_evidence" not in SYSTEM_PROMPT.format(budget=4, view_tools="")


@needs_doc
def test_view_evidence_and_page(monkeypatch):
    monkeypatch.setattr(llm_cache, "LLMCache", _FakeCache)
    client, calls = _client()
    tools = DocumentTools(MANIFEST)
    assert "error" in run_tool(tools, "view_evidence", {"evidence_id": "tbl_p4_1_table_1", "question": "?"})  # no model set
    tools.vision_model, tools.vision_client = "fake/m", client
    out = run_tool(tools, "view_evidence", {"evidence_id": "tbl_p4_1_table_1", "question": "What is in row 1?"})
    assert out["answer"] == "noun.food" and out["seen"] == "table image"
    assert len(_images(calls[-1])) == 1 and _images(calls[-1])[0]["image_url"]["url"].startswith("data:image/png;base64,")
    out = run_tool(tools, "view_evidence", {"evidence_id": "img_p3_1_figure_2", "question": "Axis?"})
    assert out["seen"] == "figure"
    assert "error" in run_tool(tools, "view_evidence", {"evidence_id": "txt_p1_b1", "question": "?"})  # text is read
    n = len(calls)
    assert run_tool(tools, "view_page", {"page": 4, "question": "Table?"})["seen"] == "page" and len(calls) == n + 1
    assert "error" in run_tool(tools, "view_page", {"page": 99, "question": "?"})


@needs_doc
def test_fatal_api_error_is_not_swallowed(monkeypatch):
    from src.utils.llm_client import FatalAPIError
    tools = DocumentTools(MANIFEST)

    def boom(*a, **k):
        raise FatalAPIError("key limit")
    monkeypatch.setattr(tools, "view_page", boom)
    with pytest.raises(FatalAPIError):
        run_tool(tools, "view_page", {"page": 1, "question": "?"})


@needs_doc
@pytest.mark.parametrize("see", [True, False])
def test_judge_sees_cited_figures_and_tables(see):
    verdict = json.dumps({"status": "PASS", "issues": []})
    client, calls = _client(verdict)
    judge = AgenticJudge(model_name="fake/m", client=client, max_tool_calls=0, see_evidence=see)
    judge.cache = _FakeCache()
    answer = "The dataset has 3 senses [tbl_p4_1_table_1]. Figure 2 shows the model [img_p3_1_figure_2] [txt_p1_b1]."
    out = judge.judge_answer("q1", "What?", answer, EvidenceTools(MANIFEST))
    assert out["status"] == "PASS"
    if see:
        assert out["images_seen"] == ["tbl_p4_1_table_1", "img_p3_1_figure_2"]   # text blocks are read, not seen
        assert len(_images(calls[0])) == 2
    else:
        assert out["images_seen"] == [] and isinstance(calls[0]["messages"][1]["content"], str)


@needs_doc
def test_judge_without_figure_citations_keeps_text_message():
    client, calls = _client(json.dumps({"status": "PASS", "issues": []}))
    judge = AgenticJudge(model_name="fake/m", client=client, max_tool_calls=0)
    judge.cache = _FakeCache()
    judge.judge_answer("q1", "What?", "It is a dataset [txt_p1_b1].", EvidenceTools(MANIFEST))
    assert isinstance(calls[0]["messages"][1]["content"], str)     # same message (and cache key) as before
