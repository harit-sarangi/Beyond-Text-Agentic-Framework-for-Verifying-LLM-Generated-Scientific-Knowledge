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


def test_every_model_role_is_configurable(monkeypatch):
    """Explicit choice (CLI / UI / MCP) > environment (.env) > evaluation-based default, for all six roles."""
    from src.pipeline_core import MODEL_ROLES, resolve_models
    assert set(MODEL_ROLES) == {"vision_model", "reasoning_model", "auditor_model", "answer_judge_model",
                                "visual_support_model", "cmci_model"}
    monkeypatch.setenv("REASONING_LLM_MODEL", "env/answer-model")
    m = resolve_models({"auditor_model": "user/judge-model", "vision_model": "  ", "cmci_model": None})
    assert m["reasoning_model"] == "env/answer-model" and m["auditor_model"] == "user/judge-model"
    assert m["vision_model"] and m["cmci_model"]                       # empty choices fall back


def test_evaluation_models_reach_their_components(monkeypatch):
    monkeypatch.setenv("CMCI_ADJUDICATION", "1")
    monkeypatch.setenv("VISUAL_SUPPORT", "1")
    import config as cfg
    monkeypatch.setattr(cfg.config.evaluation, "cmci_adjudication", True)
    monkeypatch.setattr(cfg.config.evaluation, "visual_support", True)
    from src.pipeline_core import build_evaluator, resolve_models
    models = resolve_models({"answer_judge_model": "a/judge", "visual_support_model": "b/eyes", "cmci_model": "c/cmci"})
    ev = build_evaluator("reports/_test_models", models)
    assert ev.cmci_adjudicator.model_name == "c/cmci" and ev.visual_checker.model_name == "b/eyes"
    assert ev.answer_judge.model_name == "a/judge"


def test_any_model_is_priced(monkeypatch):
    from src.utils import cost_tracker as ct
    monkeypatch.setattr(ct, "_openrouter_price", lambda m: {"prompt": 1e-6, "completion": 2e-6} if m == "new/model" else None)
    t = ct.CostTracker()
    t.log_call("new/model", {"prompt_tokens": 1000, "completion_tokens": 500})
    assert abs(t.billed_cost_usd - (1000 * 1e-6 + 500 * 2e-6)) < 1e-12


class _EmptyExtractor:
    def __init__(self, modalities):
        self.modalities = modalities

    def process_file(self, path):
        return {"modalities": self.modalities}


def test_ensure_manifest_refuses_file_without_readable_content(tmp_path):
    import pytest
    from src.pipeline_core import ensure_manifest
    with pytest.raises(ValueError, match="no readable content"):
        ensure_manifest("broken.pdf", extractor=_EmptyExtractor({"text": [], "tables": [], "images": []}),
                        log=lambda m: None, base_dir=str(tmp_path))


def test_ensure_manifest_accepts_file_with_text(tmp_path):
    from src.pipeline_core import ensure_manifest
    doc_id, path = ensure_manifest("paper.pdf", extractor=_EmptyExtractor({"text": [{"id": "txt_1"}]}),
                                   log=lambda m: None, base_dir=str(tmp_path))
    assert doc_id == "paper" and path.endswith("extracted_manifest.json")
