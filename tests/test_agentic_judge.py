"""Agentic judge (Stage 4) with a scripted fake LLM: tool loop, non-overridable exact facts,
dismissed NLI flags, and selective retry in the pipeline."""
import json
from types import SimpleNamespace

from src.pipeline_core import run_document
from src.stage4_consistency.agentic_judge import AgenticJudge
from src.stage4_consistency.judge_tools import EvidenceTools


def _manifest(tmp_path):
    m = {"doc_id": "d", "modalities": {
        "text": [{"id": "txt_p1_b1", "page": 1, "bbox": [0, 0, 100, 20],
                  "content": "The proposed model reaches an accuracy of 91.2 percent on the test set."},
                 {"id": "txt_p2_b7", "page": 2, "bbox": [0, 0, 100, 20],
                  "content": "Training took 12 hours on a single GPU."}],
        "tables": [{"id": "tbl_p3_1_table_1", "page": 3, "bbox": [0, 0, 100, 50], "caption": "Table 1: Results",
                    "markdown": "| Model | Acc |\n|---|---|\n| Ours | 91.2 |\n| BERT | 85.1 |"}],
        "images": []}}
    p = tmp_path / "extracted_manifest.json"
    p.write_text(json.dumps(m), encoding="utf-8")
    return str(p)


class MemCache:
    def __init__(self):
        self.store = {}

    def get(self, k):
        return self.store.get(k)

    def set(self, k, v):
        self.store[k] = v


class ScriptedLLM:
    """Replies in order; each reply is a final JSON string or a list of tool calls."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.payloads = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **payload):
        self.payloads.append(payload)
        reply = self.replies.pop(0)
        if isinstance(reply, list):
            calls = [SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=n, arguments=json.dumps(a)))
                     for i, (n, a) in enumerate(reply)]
            msg = SimpleNamespace(content="", tool_calls=calls)
        else:
            msg = SimpleNamespace(content=reply, tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15))


def _judge(replies):
    j = AgenticJudge(model_name="fake/judge", client=ScriptedLLM(replies), workers=1)
    j.cache = MemCache()
    return j


def test_claim_split_and_exact_checks(tmp_path):
    tools = EvidenceTools(_manifest(tmp_path))
    claims = tools.analyse_answer("Our model reaches 91.2% accuracy [tbl_p3_1_table_1]. "
                                  "It was trained for 15 hours [txt_p2_b7]. Results are in [tbl_p9_1_table_1].")
    assert [c["cited_ids"] for c in claims] == [["tbl_p3_1_table_1"], ["txt_p2_b7"], ["tbl_p9_1_table_1"]]
    assert "number_not_in_cited_evidence" not in claims[0]["flags"]
    assert claims[1]["numbers_not_in_cited_evidence"] == ["15"]
    assert claims[2]["invalid_citations"][0]["closest_valid_ids"][0] == "tbl_p3_1_table_1"


def test_tool_loop_then_verdict(tmp_path):
    judge = _judge([[("search_evidence", {"query": "training time"})],
                    json.dumps({"status": "FAIL", "issues": [{"claim": 1, "type": "wrong_value",
                                "explanation": "The paper says 12 hours.", "fix": "12 hours [txt_p2_b7]"}]})])
    out = judge.judge_answer("q1", "How long was training?", "Training took 15 hours [txt_p2_b7].",
                             EvidenceTools(_manifest(tmp_path)))
    assert out["status"] == "FAIL" and out["tool_calls"][0]["tool"] == "search_evidence"
    assert "12 hours" in out["issues"][0]
    tool_msgs = [m for m in judge.client.payloads[1]["messages"] if m.get("role") == "tool"]
    assert tool_msgs and "txt_p2_b7" in tool_msgs[0]["content"]


def test_invalid_citation_is_an_issue_even_if_llm_passes(tmp_path):
    judge = _judge([json.dumps({"status": "PASS", "issues": []})])
    out = judge.judge_answer("q1", "What accuracy?", "Accuracy is 91.2 percent [tbl_p9_1_table_1].",
                             EvidenceTools(_manifest(tmp_path)))
    assert out["status"] == "FAIL"
    assert out["issue_details"][0]["type"] == "invalid_citation" and out["issue_details"][0]["source"] == "tool"
    assert "tbl_p3_1_table_1" in out["issues"][0]


def test_dismissed_flags_do_not_fail(tmp_path):
    judge = _judge([json.dumps({"status": "PASS", "issues": [],
                                "dismissed_flags": [{"claim": 1, "flag": "not_entailed_by_cited_evidence",
                                                     "reason": "paraphrase of the table row"}]})])
    out = judge.judge_answer("q1", "What accuracy?", "Ours scores 91.2 [tbl_p3_1_table_1].",
                             EvidenceTools(_manifest(tmp_path)))
    assert out["status"] == "PASS" and out["dismissed_flags"]


def test_audit_batch_shape(tmp_path):
    judge = _judge([json.dumps({"status": "PASS", "issues": []}),
                    json.dumps({"status": "FAIL", "issues": [{"claim": 1, "type": "unsupported",
                                "explanation": "x", "fix": "y"}]})])
    cand = {"batch_responses": [{"query_id": "q1", "answer": "Ours scores 91.2 [tbl_p3_1_table_1]."},
                                {"query_id": "q2", "answer": "Training took 12 hours [txt_p2_b7]."}]}
    out = judge.audit_batch(cand, _manifest(tmp_path), queries=[{"query_id": "q1", "question": "a"},
                                                                 {"query_id": "q2", "question": "b"}])
    assert out["overall_status"] == "FAIL"
    assert [p["status"] for p in out["per_query_audit"]] == ["PASS", "FAIL"]
    assert out["feedback_for_agent"].startswith("- [q2]")


class _Reasoner:
    def __init__(self):
        self.asked = []

    def run_multi_query(self, queries, manifest_path, feedback=None):
        self.asked.append([q["query_id"] for q in queries])
        n = len(self.asked)
        return {"batch_responses": [{"query_id": q["query_id"], "answer": f"{q['query_id']} v{n}"} for q in queries]}


class _Judge:
    def __init__(self):
        self.calls = 0

    def audit_batch(self, candidate, manifest_path, queries=None):
        self.calls += 1
        if self.calls == 1:
            return {"overall_status": "FAIL", "per_query_audit": [
                {"query_id": "q1", "status": "PASS"}, {"query_id": "q2", "status": "FAIL"}]}
        return {"overall_status": "PASS", "per_query_audit": []}


class _Eval:
    def __init__(self):
        self.calls = []

    def evaluate_document(self, **kw):
        self.calls.append(kw)
        return {}


def test_only_failed_questions_are_asked_again():
    reasoner, ev = _Reasoner(), _Eval()
    qs = [{"query_id": "q1", "question": "a"}, {"query_id": "q2", "question": "b"}]
    run = run_document("d", "m.json", qs, reasoner, ev, auditor=_Judge(), audit_mode="agentic",
                       max_retries=2, log=lambda m: None)
    assert reasoner.asked == [["q1", "q2"], ["q2"]]
    answers = {r["query_id"]: r["answer"] for r in ev.calls[0]["batch_responses"]}
    assert answers == {"q1": "q1 v1", "q2": "q2 v2"} and run.status == "PASS"


def test_verdict_demanded_when_tool_budget_is_used_up(tmp_path):
    judge = _judge([[("search_evidence", {"query": "a"})],          # uses the only tool call
                    [("get_evidence", {"evidence_id": "txt_p1_b1"})],  # asks again without budget
                    json.dumps({"status": "PASS", "issues": []})])
    judge.max_tool_calls = 1
    out = judge.judge_answer("q1", "What accuracy?", "Ours scores 91.2 [tbl_p3_1_table_1].",
                             EvidenceTools(_manifest(tmp_path)))
    assert out["status"] == "PASS"
    assert "budget is used up" in judge.client.payloads[2]["messages"][-1]["content"]
