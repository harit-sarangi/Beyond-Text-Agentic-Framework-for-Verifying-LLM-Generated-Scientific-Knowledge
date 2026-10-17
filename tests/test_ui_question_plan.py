"""The question plan of a UI run (shared by the runner and the New run page's preview)."""
from src.utils.pipeline_runner import CUSTOM_ADD, CUSTOM_ONLY, compose_doc_queries

STD = [{"query_id": "q1", "question": "Standard 1?"}, {"query_id": "q2", "question": "Standard 2?"}]
MINE = [{"query_id": "own_q1", "question": "Mine?"}]
PAPER = {"p1": [{"query_id": "target_q1", "question": "Only for p1?"}]}


def _plan(doc, source, paper_only=()):
    return [(q["question"], s) for q, s in compose_doc_queries(doc, STD, source, MINE, PAPER, paper_only)]


def test_standard_only():
    assert _plan("p2", "Default Benchmark Queries (Standard)") == [("Standard 1?", "standard"), ("Standard 2?", "standard")]


def test_add_and_paper_specific():
    assert _plan("p1", CUSTOM_ADD) == [("Standard 1?", "standard"), ("Standard 2?", "standard"),
                                       ("Mine?", "all"), ("Only for p1?", "paper")]
    assert _plan("p2", CUSTOM_ADD)[-1] == ("Mine?", "all")          # p2 does not get p1's question


def test_instead_replaces_standard():
    assert _plan("p2", CUSTOM_ONLY) == [("Mine?", "all")]


def test_only_these_questions_for_one_paper():
    assert _plan("p1", CUSTOM_ADD, paper_only=["p1"]) == [("Only for p1?", "paper")]
    assert len(_plan("p2", CUSTOM_ADD, paper_only=["p1"])) == 3      # other papers unchanged


def test_paper_question_ids_are_namespaced():
    q, _ = compose_doc_queries("p1", STD, "", [], PAPER)[-1]
    assert q["query_id"] == "p1::target_q1"
