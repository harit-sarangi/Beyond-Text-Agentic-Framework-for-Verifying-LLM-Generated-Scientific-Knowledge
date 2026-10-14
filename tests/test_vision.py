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
    judge = AgenticJudge(model_name="fake/m", client=client, max_tool_calls=0, see_evidence=see, image_policy="all")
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


@needs_doc
def test_judge_needed_policy_only_for_claims_text_cannot_settle():
    client, calls = _client(json.dumps({"status": "PASS", "issues": []}))
    judge = AgenticJudge(model_name="fake/m", client=client, max_tool_calls=0, image_policy="needed")
    judge.cache = _FakeCache()
    claims = [{"index": 1, "text": "Table 1 lists 3 senses.", "cited_ids": ["tbl_p4_1_table_1"],
               "flags": ["not_entailed_by_cited_evidence"]},
              {"index": 2, "text": "Figure 2 reports 71.3.", "cited_ids": ["img_p3_1_figure_2"],
               "flags": ["number_not_in_cited_evidence"]}]
    out = judge.judge_answer("q1", "What?", "x", EvidenceTools(MANIFEST), claims=claims)
    assert out["images_seen"] == ["img_p3_1_figure_2"]            # NLI-only flag: text decides
    claims[1]["flags"] = []
    assert judge.judge_answer("q2", "What?", "x", EvidenceTools(MANIFEST), claims=claims)["images_seen"] == []


def test_faithfulness_credits_what_the_image_shows():
    from src.stage2_evaluation.evaluation_metrics import compute_nli_faithfulness
    answer = "The model reaches an accuracy of 71.3 percent on the test set in Figure 4."
    chunks = ["Figure 4: Accuracy of the model on the test set for different training sizes.",
              "We thank the anonymous reviewers for their helpful comments."]
    mods = ["image", "text"]
    seen = []

    def check(claim, idx):
        seen.append(idx)
        return "SUPPORTED"
    base = compute_nli_faithfulness(answer, chunks, chunk_modalities=mods)
    if base["status"] == "SKIPPED":
        pytest.skip("NLI model not available")
    out = compute_nli_faithfulness(answer, chunks, chunk_modalities=mods, visual_check=check)
    assert base["faithfulness_score"] == 0.0 and seen == [0]           # only the figure is looked at
    assert out["faithfulness_score"] == 100.0 and out["faithfulness_text"] == 0.0
    assert out["visual_supported_claims"] == 1 and out["faithfulness_nli_only"] == 0.0
    out = compute_nli_faithfulness(answer, chunks, chunk_modalities=mods, visual_check=lambda c, i: "CONTRADICTED")
    assert out["faithfulness_score"] == 0.0 and out["contradiction_rate"] == 100.0


def test_visual_support_checker_parses_and_caches(monkeypatch):
    from src.stage2_evaluation.visual_support import VisualSupportChecker
    client, calls = _client('{"verdict": "supported", "seen": "71.3 at the last point"}')
    v = VisualSupportChecker(model_name="fake/m", client=client)
    v.cache = _FakeCache()
    png = b"fake png bytes"
    assert v.check("The accuracy is 71.3.", png)["verdict"] == "SUPPORTED"
    assert v.check("The accuracy is 71.3.", png)["verdict"] == "SUPPORTED" and len(calls) == 1


@needs_doc
def test_judge_auto_policy_figures_always_tables_when_flagged():
    client, _ = _client(json.dumps({"status": "PASS", "issues": []}))
    judge = AgenticJudge(model_name="fake/m", client=client, max_tool_calls=0)       # default policy "auto"
    judge.cache = _FakeCache()
    claims = [{"index": 1, "text": "Table 1 lists 3 senses.", "cited_ids": ["tbl_p4_1_table_1"],
               "flags": ["not_entailed_by_cited_evidence"]},
              {"index": 2, "text": "Figure 2 shows the model.", "cited_ids": ["img_p3_1_figure_2"], "flags": []}]
    tools = EvidenceTools(MANIFEST)
    assert judge.judge_answer("q1", "?", "x", tools, claims=claims)["images_seen"] == ["img_p3_1_figure_2"]
    claims[0]["flags"] = ["number_not_in_cited_evidence"]
    assert judge.judge_answer("q2", "?", "x", tools, claims=claims)["images_seen"] == ["tbl_p4_1_table_1", "img_p3_1_figure_2"]


def test_repeat_runs_use_their_own_cache_for_pipeline_calls(tmp_path, monkeypatch):
    from src.utils.llm_cache import LLMCache
    db = str(tmp_path / "c.db")
    pipe, evaluation = LLMCache(db, per_repeat=True), LLMCache(db)
    monkeypatch.delenv("RUN_SEED", raising=False)
    pipe.set("q", "answer of the normal run")
    evaluation.set("e", "score")
    monkeypatch.setenv("RUN_SEED", "1")
    assert pipe.get("q") is None                       # repeat 1 asks the model again
    assert evaluation.get("e") == "score"              # evaluation is shared by all repeats
    pipe.set("q", "answer of repeat 1")
    monkeypatch.setenv("RUN_SEED", "0")
    assert pipe.get("q") == "answer of the normal run"  # repeat 0 = the plain keys, unchanged
