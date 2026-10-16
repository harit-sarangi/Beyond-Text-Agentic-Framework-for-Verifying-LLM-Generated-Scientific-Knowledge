"""DocBench adapter and the LLM answer-correctness judge (with a fake client, no API calls)."""
from types import SimpleNamespace

from src.datasets.docbench_adapter import build_queries, domain_of
from src.stage2_evaluation.answer_judge import AnswerCorrectnessJudge, strip_citations


def test_domains_by_folder_index():
    assert domain_of(0) == domain_of(48) == "academia"
    assert domain_of(49) == "finance" and domain_of(228) == "news"


def test_build_queries_types_and_una_web():
    qa = [{"question": "Q1?", "answer": "A", "type": "multimodal-t", "evidence": "e"},
          {"question": "Q2?", "answer": "The document does not contain it.", "type": "unanswerable", "evidence": ""},
          {"question": "Q3?", "answer": "web", "type": "una-web", "evidence": ""}]
    qs = build_queries(0, "P19-1598", qa)
    assert [q["query_id"] for q in qs] == ["docbench_0_P19-1598_q0", "docbench_0_P19-1598_q1"]
    assert qs[0]["expected_modality"] == "table" and not qs[0]["none_gold"] and qs[0]["judge_correctness"]
    assert qs[1]["none_gold"]
    assert len(build_queries(0, "P19-1598", qa, include_una_web=True)) == 3


def test_strip_citations():
    assert strip_citations("It is 65% [tbl_p6_1_table_1] and rising [txt_p2_b3, img_p4_1].") == "It is 65% and rising."


class _FakeCache:
    def __init__(self):
        self.d = {}

    def get(self, k):
        return self.d.get(k)

    def set(self, k, v):
        self.d[k] = v


def _judge(reply):
    calls = []

    def create(**payload):
        calls.append(payload)
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])
    j = AnswerCorrectnessJudge(model_name="fake", client=SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    j.cache = _FakeCache()
    return j, calls


def test_judge_parses_verdict_and_caches():
    j, calls = _judge('{"correct": true, "confidence": 0.9, "reasoning": "same value"}')
    r = j.judge("Top-1 accuracy?", "65%", "It is 65% [tbl_p6_1_table_1].")
    assert r["correct"] is True and "[tbl_" not in calls[0]["messages"][1]["content"]
    assert j.judge("Top-1 accuracy?", "65%", "It is 65% [tbl_p6_1_table_1].")["correct"] is True
    assert len(calls) == 1


def test_judge_unparseable_is_error_not_cached():
    j, calls = _judge("maybe")
    assert j.judge("q", "a", "b")["correct"] is None
    j.judge("q", "a", "b")
    assert len(calls) == 2


def _cand(cap, rect, gap, below, method="text_region", valid=True):
    return {"cap": cap, "rect": rect, "gap": gap, "below": below, "method": method, "valid": valid,
            "structured": method != "text_region", "pref": (method == "rule_region", -gap, below), "df": None}


def test_two_captions_do_not_share_a_table():
    from src.stage1_extraction.table_extractor import TableExtractor
    # ACL layout: table A above caption 0, table B between caption 0 and caption 1 (above caption 1)
    A, B = (70, 60, 520, 160), (70, 200, 520, 320)
    cands = [_cand(0, A, 6, False), _cand(0, B, 22, True), _cand(1, B, 12, False)]
    chosen = TableExtractor._assign_tables([{}, {}], cands)
    assert chosen[1]["rect"] == B and chosen[0]["rect"] == A


def test_single_caption_keeps_its_preferred_table():
    from src.stage1_extraction.table_extractor import TableExtractor
    near_above, ruled_below = (70, 60, 520, 160), (70, 200, 520, 320)
    cands = [_cand(0, near_above, 2, False), _cand(0, ruled_below, 20, True, method="rule_region")]
    assert TableExtractor._assign_tables([{}], cands)[0]["rect"] == ruled_below


def test_bibliography_questions_are_out_of_scope():
    qa = [{"question": q, "answer": "x", "type": "meta-data", "evidence": ""} for q in (
        "What is the last reference mentioned in the paper?", "How many references are cited in the paper?",
        "How many pages does the paper have, excluding references and appendix?")]
    assert [q["out_of_scope"] for q in build_queries(1, "W18-4401", qa)] == ["needs_bibliography"] * 2 + [None]


def test_key_limit_stops_instead_of_judge_error():
    import pytest
    from src.utils.llm_client import FatalAPIError

    class KeyLimit(Exception):
        status_code = 403

        def __str__(self):
            return "Error code: 403 - Key limit exceeded (weekly limit)"

    def create(**payload):
        raise KeyLimit()
    j = AnswerCorrectnessJudge(model_name="fake", client=SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    j.cache = _FakeCache()
    with pytest.raises(FatalAPIError):
        j.judge("q", "a", "b")


def test_ordinary_errors_are_not_fatal():
    from src.utils.llm_client import raise_if_fatal
    raise_if_fatal(TimeoutError("read timed out"))   # no exception: retried / reported as before
