"""Agentic reasoner tool loop with a scripted fake LLM (no API calls) and the document tools."""
import json
import os
from types import SimpleNamespace

import pytest

from src.stage3_reasoning.agentic_reasoner import AgenticReasoner

MANIFEST = "data/extracted_modalities/docbench_0_P19-1598/extracted_manifest.json"


class _FakeCache:
    def __init__(self):
        self.d = {}

    def get(self, k):
        return self.d.get(k)

    def set(self, k, v):
        self.d[k] = v


def _reasoner(script, budget=2):
    """script: list of (content, [(tool_name, args)]) replies, returned in order."""
    calls = []

    def create(**payload):
        content, tools = script[min(len(calls), len(script) - 1)]
        calls.append(payload)
        tcs = [SimpleNamespace(id=f"c{len(calls)}_{i}", function=SimpleNamespace(name=n, arguments=json.dumps(a)))
               for i, (n, a) in enumerate(tools)]
        msg = SimpleNamespace(content=content, tool_calls=tcs or None)
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    r = AgenticReasoner(model_name="fake/model", max_tool_calls=budget, client=SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    r.cache = _FakeCache()
    return r, calls


@pytest.fixture
def tools():
    if not os.path.exists(MANIFEST):
        pytest.skip("DocBench extraction not available")
    from src.stage3_reasoning.document_tools import DocumentTools
    return DocumentTools(MANIFEST)


def test_tool_call_then_answer(tools):
    final = json.dumps({"reasoning_trajectory": "counted", "answerable": True,
                        "answer": "WikiText-2 occurs 28 times (count over the full text)."})
    r, calls = _reasoner([("", [("count_term", {"term": "WikiText-2"})]), (final, [])])
    out = r.answer_question({"query_id": "q1", "question": "How often is WikiText-2 mentioned?"}, "ctx", tools)
    assert out["answerable"] is True and "28" in out["answer"]
    assert out["tool_calls"][0]["tool"] == "count_term" and out["tool_calls"][0]["summary"]["count"] == 28
    tool_msg = [m for m in calls[1]["messages"] if m["role"] == "tool"][0]
    assert json.loads(tool_msg["content"])["count"] == 28


def test_tool_budget_is_enforced(tools):
    final = json.dumps({"reasoning_trajectory": "", "answerable": False, "answer": "Not found in the document."})
    script = [("", [("list_sections", {})])] * 3 + [(final, [])]
    r, calls = _reasoner(script, budget=2)
    out = r.answer_question({"query_id": "q2", "question": "What is in Section 9.9?"}, "ctx", tools)
    assert len(out["tool_calls"]) == 2                    # third request refused
    assert "tools" not in calls[2]                         # no tools offered once the budget is used
    assert out["answerable"] is False


def test_no_json_keeps_text_and_flags_error(tools):
    r, _ = _reasoner([("plain text answer [txt_p1_b1]", [])])
    out = r.answer_question({"query_id": "q3", "question": "?"}, "ctx", tools)
    assert out["error"] == "no JSON answer" and out["answer"].startswith("plain text")


def test_document_tools(tools):
    assert tools.count_term("WikiText-2")["count"] == 28
    secs = tools.list_sections()["sections"]
    assert any(s["number"] == "5.1" for s in secs) and not any(s["number"] == "44.1" for s in secs)
    assert tools.get_page_text(99)["exists"] is False
    assert tools.document_stats()["n_pages"] == 10


def test_hybrid_escalates_only_not_found_answers(monkeypatch):
    from src.stage3_reasoning import hybrid_reasoner as hr

    class FakeBatch:
        model_name = "fake/model"

        def __init__(self, model_name=None):
            pass

        def run_multi_query(self, queries, manifest_path, feedback=None):
            return {"batch_responses": [
                {"query_id": "a", "answerable": True, "answer": "41% [tbl_p5_1_table_2]"},
                {"query_id": "b", "answerable": False, "answer": "Not found in the document."}], "usage": {"total_tokens": 10}}

    class FakeAgent:
        def __init__(self, model_name=None, max_tool_calls=4, see_evidence=True):
            self.calls = []

        def run_multi_query(self, queries, manifest_path, feedback=None):
            self.calls.append(([q["query_id"] for q in queries], feedback))
            return {"batch_responses": [{"query_id": q["query_id"], "answerable": True, "answer": "28 times"}
                                        for q in queries], "usage": {"total_tokens": 5}}

    monkeypatch.setattr(hr, "ReasoningAgent", FakeBatch)
    monkeypatch.setattr(hr, "AgenticReasoner", FakeAgent)
    h = hr.HybridReasoner()
    qs = [{"query_id": "a", "question": "?"}, {"query_id": "b", "question": "?"}]
    out = h.run_multi_query(qs, "m.json")
    assert h.agent.calls == [(["b"], None)]
    assert [r["route"] for r in out["batch_responses"]] == ["batch", "escalated"]
    assert out["batch_responses"][1]["answer"] == "28 times" and out["usage"]["total_tokens"] == 15
    retry = h.run_multi_query([qs[0]], "m.json", feedback={"feedback_for_agent": "- [a] fix"})
    assert retry["batch_responses"][0]["route"] == "retry"


def test_document_tools_are_thread_safe():
    """F61: parallel questions sharing one DocumentTools must all see the complete PDF."""
    import threading
    if not os.path.exists(MANIFEST):
        pytest.skip("DocBench extraction not available")
    from src.stage3_reasoning.document_tools import DocumentTools
    for _ in range(5):
        t = DocumentTools(MANIFEST)          # fresh: nothing read yet
        results = []
        calls = [t.document_stats, lambda: t.get_page_text(3), t.list_sections, lambda: t.count_term("WikiText-2")] * 4
        threads = [threading.Thread(target=lambda f=f: results.append(f())) for f in calls]
        [th.start() for th in threads]
        [th.join() for th in threads]
        assert all(r.get("n_pages", 10) == 10 for r in results if "n_pages" in r)
        assert all(r["count"] == 28 for r in results if "count" in r)
        assert len({r["n_sections"] for r in results if "n_sections" in r}) == 1


def test_route_question():
    from src.stage3_reasoning.hybrid_reasoner import route_question
    for q in ("How many words are there in total in the paper?", "How many times does the paper mention GAN?",
              "What is the first sentence on page 5?", "What is the main content of section 4.2?",
              "Who is the last author of the paper?", "According to Figure 3(b), how does SenseBERT abstract 'bass'?"):
        assert route_question(q) == "agent", q
    for q in ("What is the top-1 accuracy of the Oracle KGLM on birthdate prediction?",
              "Which data collection methods does the paper use?", "Which model achieved the highest accuracy in Table 5?"):
        assert route_question(q) == "batch", q


def test_routed_sends_document_questions_to_agent(monkeypatch):
    from src.stage3_reasoning import hybrid_reasoner as hr

    class FakeBatch:
        model_name = "fake/model"

        def __init__(self, model_name=None):
            self.asked = []

        def run_multi_query(self, queries, manifest_path, feedback=None):
            self.asked.append([q["query_id"] for q in queries])
            return {"batch_responses": [{"query_id": q["query_id"], "answerable": True, "answer": "x [txt_p1_b1]"}
                                        for q in queries], "usage": {"total_tokens": 10}}

    class FakeAgent:
        def __init__(self, model_name=None, max_tool_calls=4, see_evidence=True):
            self.asked = []

        def run_multi_query(self, queries, manifest_path, feedback=None):
            self.asked.append([q["query_id"] for q in queries])
            return {"batch_responses": [{"query_id": q["query_id"], "answerable": True, "answer": "7 pages"}
                                        for q in queries], "usage": {"total_tokens": 5}}

    monkeypatch.setattr(hr, "ReasoningAgent", FakeBatch)
    monkeypatch.setattr(hr, "AgenticReasoner", FakeAgent)
    h = hr.HybridReasoner(route_by_question=True)
    qs = [{"query_id": "a", "question": "What is the F1 of model X?"},
          {"query_id": "b", "question": "How many pages does the paper have?"}]
    out = h.run_multi_query(qs, "m.json")
    assert h.batch.asked == [["a"]] and h.agent.asked == [["b"]]
    assert [r["route"] for r in out["batch_responses"]] == ["batch", "agent"]


def test_general_questions_v2_and_explicit_routes(monkeypatch):
    """The 8 domain-neutral general questions (Oct 16): G2 (source, date) and G5 (key figure) go to the agent
    by their explicit route; the old v1 set stays available for re-scoring earlier runs."""
    from src.pipeline_core import DEFAULT_UNIVERSAL_QUERIES, UNIVERSAL_QUERIES_V1
    from src.stage3_reasoning import hybrid_reasoner as hr
    ids = [q["query_id"] for q in DEFAULT_UNIVERSAL_QUERIES]
    assert len(ids) == 8 == len(set(ids)) and len(UNIVERSAL_QUERIES_V1) == 6
    assert not set(ids) & {q["query_id"] for q in UNIVERSAL_QUERIES_V1}
    assert all("Not found in the document." in q["question"] for q in DEFAULT_UNIVERSAL_QUERIES
               if q["query_id"] in ("g4_key_table_values", "g5_key_figure", "g6_crossmodal_result", "g8_comparison"))

    class Fake:
        model_name = "fake/model"

        def __init__(self, *a, **k):
            self.asked = []

        def run_multi_query(self, queries, manifest_path, feedback=None):
            self.asked.append(sorted(q["query_id"] for q in queries))
            return {"batch_responses": [{"query_id": q["query_id"], "answerable": True, "answer": "x [txt_p1_b1]"}
                                        for q in queries], "usage": {"total_tokens": 1}}

    monkeypatch.setattr(hr, "ReasoningAgent", Fake)
    monkeypatch.setattr(hr, "AgenticReasoner", Fake)
    h = hr.HybridReasoner(route_by_question=True)
    h.run_multi_query(DEFAULT_UNIVERSAL_QUERIES, "m.json")
    assert h.agent.asked == [["g2_source_date", "g5_key_figure"]]


def test_text_format_tool_call_is_executed(tools):
    """GLM sometimes writes a tool call as text; it must be executed, not end as an empty answer."""
    final = json.dumps({"reasoning_trajectory": "page 1", "answerable": True, "answer": "Seen on page 1 [txt_p1_b1]."})
    r, calls = _reasoner([("<tool_call>get_page_text<arg_key>page</arg_key><arg_value>1</arg_value></tool_call>", []),
                          (final, [])])
    out = r.answer_question({"query_id": "q9", "question": "What is on page 1?"}, "ctx", tools)
    assert out["tool_calls"][0]["tool"] == "get_page_text" and out["answer"].startswith("Seen on page 1")
    assert any(m["role"] == "tool" for m in calls[1]["messages"])


def test_empty_agent_answers_never_replace_real_ones(monkeypatch):
    from src.stage3_reasoning import hybrid_reasoner as hr

    class FakeBatch:
        model_name = "fake/model"

        def __init__(self, *a, **k):
            pass

        def run_multi_query(self, queries, manifest_path, feedback=None):
            return {"batch_responses": [{"query_id": q["query_id"], "answerable": False,
                                         "answer": "Not found in the document."} for q in queries], "usage": {}}

    class EmptyAgent(FakeBatch):
        def run_multi_query(self, queries, manifest_path, feedback=None):
            return {"batch_responses": [{"query_id": q["query_id"], "answerable": None, "answer": ""} for q in queries],
                    "usage": {}}

    monkeypatch.setattr(hr, "ReasoningAgent", FakeBatch)
    monkeypatch.setattr(hr, "AgenticReasoner", EmptyAgent)
    h = hr.HybridReasoner(route_by_question=True)
    out = h.run_multi_query([{"query_id": "a", "question": "What is X?"}], "m.json")
    assert out["batch_responses"][0]["answer"] == "Not found in the document."      # escalation was empty
    retry = h.run_multi_query([{"query_id": "a", "question": "What is X?"}], "m.json", feedback={"x": 1})
    assert retry["batch_responses"] == []                                             # previous answer is kept


def test_judge_fails_an_empty_answer_without_an_llm_call():
    from src.stage4_consistency.agentic_judge import AgenticJudge

    class NoCalls:
        def __getattr__(self, name):
            raise AssertionError("no LLM call expected")
    judge = AgenticJudge(model_name="fake/m", client=NoCalls(), max_tool_calls=0)
    out = judge.judge_answer("q1", "What?", "   ", tools=None)
    assert out["status"] == "FAIL" and "empty" in out["issues"][0]
