"""Replies cut off at max_tokens (reasoning models spend tokens on thinking first) must not be
treated as verdicts, and must not be cached."""
import json
from types import SimpleNamespace

from src.stage2_evaluation.conflict_adjudicator import ConflictAdjudicator
from src.stage4_consistency.consistency_agent import ConsistencyAuditor


class _MemCache:
    def __init__(self):
        self.store = {}

    def get(self, k):
        return self.store.get(k)

    def set(self, k, v):
        self.store[k] = v


class _FakeClient:
    """Returns the queued (content, finish_reason) replies in order."""
    def __init__(self, replies):
        self.replies = list(replies)
        self.payloads = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **payload):
        self.payloads.append(payload)
        content, finish = self.replies.pop(0)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)],
                               usage=usage)


def test_truncated_judge_reply_is_error_and_not_cached():
    client = _FakeClient([('{"verdict": "CONFLICT", "statement_a', "length")])
    judge = ConflictAdjudicator(model_name="fake/model", client=client)
    judge.cache = _MemCache()
    out = judge.adjudicate("claim", "text", "a", "table", "b")
    assert out["verdict"] == "ERROR"
    assert judge.cache.store == {}
    assert client.payloads[0]["extra_body"]["reasoning"]["max_tokens"] < client.payloads[0]["max_tokens"]


def test_adjudicator_derived_rule_is_default_and_versioned():
    client = _FakeClient([('{"verdict": "CONSISTENT"}', "stop")])
    judge = ConflictAdjudicator(model_name="fake/model", client=client)
    judge.cache = _MemCache()
    judge.adjudicate("claim", "text", "a", "table", "b")
    assert judge.prompt_version == "cmci-adjudicator-v2"
    assert "DERIVED" in client.payloads[0]["messages"][0]["content"]
    old = ConflictAdjudicator(model_name="fake/model", client=client, derived_rule=False)
    assert old.prompt_version == "cmci-adjudicator-v1" and "DERIVED" not in old.system_prompt


def _auditor(tmp_path, replies):
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"modalities": {"text": [], "tables": [], "images": []}}), encoding="utf-8")
    aud = ConsistencyAuditor(model_name="fake/model")
    aud.client = _FakeClient(replies)
    aud.cache = _MemCache()
    candidate = {"batch_responses": [{"query_id": "q1", "answer": "x [txt_p1_b1]"}]}
    return aud, candidate, str(manifest)


def test_truncated_audit_is_retried_with_larger_budget(tmp_path):
    aud, cand, manifest = _auditor(tmp_path, [('{"overall_status": "PA', "length"),
                                              ('{"overall_status": "PASS", "feedback_for_agent": ""}', "stop")])
    out = aud.audit_batch(cand, manifest)
    assert out["overall_status"] == "PASS"
    assert aud.client.payloads[1]["max_tokens"] == 2 * aud.client.payloads[0]["max_tokens"]
    assert len(aud.cache.store) == 1


def test_audit_still_truncated_becomes_audit_error_not_fail(tmp_path):
    aud, cand, manifest = _auditor(tmp_path, [('{"overall_status": "PA', "length"), ('{"per_query', "length")])
    out = aud.audit_batch(cand, manifest)
    assert out["overall_status"] == "AUDIT_ERROR"
    assert aud.cache.store == {}
