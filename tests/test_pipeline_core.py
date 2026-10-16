from src.pipeline_core import run_document, resolve_doc_queries, DEFAULT_UNIVERSAL_QUERIES


class FakeReasoner:
    def __init__(self):
        self.feedbacks = []

    def run_multi_query(self, queries, manifest_path, feedback=None):
        self.feedbacks.append(feedback)
        return {"batch_responses": [{"query_id": q["query_id"], "answer": f"answer {len(self.feedbacks)}"} for q in queries]}


class FakeAuditor:
    def __init__(self, statuses):
        self.statuses = list(statuses)

    def audit_batch(self, candidate, manifest_path, queries=None):
        return {"overall_status": self.statuses.pop(0), "contradictions_found": ["x"]}


class FakeEvaluator:
    def __init__(self):
        self.calls = []

    def evaluate_document(self, **kwargs):
        self.calls.append(kwargs)
        return {"doc_id": kwargs["doc_id"], "run_info": kwargs.get("run_info")}


QUERIES = [{"query_id": "q1", "question": "What?"}]


def test_audit_fail_then_pass_feeds_back_critique_and_evaluates_once():
    reasoner, evaluator = FakeReasoner(), FakeEvaluator()
    run = run_document("d", "m.json", QUERIES, reasoner, evaluator, auditor=FakeAuditor(["FAIL", "PASS"]),
                       max_retries=2, log=lambda m: None)
    assert run.status == "PASS" and run.attempts == 2
    assert reasoner.feedbacks[0] is None and reasoner.feedbacks[1]["overall_status"] == "FAIL"
    assert [h["status"] for h in run.audit_history] == ["FAIL", "PASS"]
    assert len(evaluator.calls) == 1
    assert evaluator.calls[0]["batch_responses"][0]["answer"] == "answer 2"
    assert evaluator.calls[0]["run_info"]["audit_mode"] == "llm"


def test_audit_never_passes_still_evaluates_last_candidate():
    evaluator = FakeEvaluator()
    run = run_document("d", "m.json", QUERIES, FakeReasoner(), evaluator, auditor=FakeAuditor(["FAIL", "FAIL"]),
                       max_retries=2, log=lambda m: None)
    assert run.status == "FAIL" and run.attempts == 2
    assert len(evaluator.calls) == 1


def test_no_audit_mode_is_single_attempt_without_auditor():
    reasoner, evaluator = FakeReasoner(), FakeEvaluator()
    run = run_document("d", "m.json", QUERIES, reasoner, evaluator, auditor=None, audit_mode="none",
                       max_retries=3, log=lambda m: None)
    assert run.status == "NO_AUDIT" and run.attempts == 1
    assert reasoner.feedbacks == [None]
    assert evaluator.calls[0]["run_info"]["audit_mode"] == "none"


def test_resolve_doc_queries_policies():
    bank = {"doc": [{"query_id": "b1", "question": "Bench?"}]}
    assert resolve_doc_queries("doc", bank) == [{"query_id": "b1", "question": "Bench?"}]
    assert resolve_doc_queries("other", bank) == DEFAULT_UNIVERSAL_QUERIES
    combined = resolve_doc_queries("doc", bank, include_universal_with_benchmark=True)
    assert len(combined) == len(DEFAULT_UNIVERSAL_QUERIES) + 1


def test_audit_error_is_not_a_fail_and_does_not_trigger_a_retry():
    reasoner, evaluator = FakeReasoner(), FakeEvaluator()
    run = run_document("d", "m.json", QUERIES, reasoner, evaluator, auditor=FakeAuditor(["AUDIT_ERROR", "PASS"]),
                       max_retries=2, log=lambda m: None)
    assert run.status == "AUDIT_ERROR" and run.attempts == 1
    assert reasoner.feedbacks == [None]  # the reasoner is not asked to "fix" its answers
    assert len(evaluator.calls) == 1
