"""Question library: flattening the banks, search and filters, overview, duplicates, which runs used a set."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ui import question_library as ql, question_sets as qs

BANKS = {"orkg": {"orkg_R1": [{"query_id": "orkg_R1_rq", "question": "Research questions?", "ground_truth": "Not found in the paper.",
                               "question_key": "rq", "none_gold": "True", "gold_labels": "[]"},
                              {"query_id": "orkg_R1_paradigm", "question": "Paradigm?", "ground_truth": "exploratory",
                               "question_key": "paradigm", "none_gold": "False", "gold_labels": "['exploratory']"}]},
         "docbench": {"docbench_1": [{"query_id": "d1", "question": "Which table shows accuracy?", "ground_truth": "Table 2",
                                      "docbench_type": "multimodal-t", "none_gold": "False"}]}}


def test_flatten_search_and_overview():
    rows = ql.flatten(BANKS)
    assert len(rows) == 3 and rows[1]["labels"] == ["exploratory"] and rows[0]["none_gold"] is True
    assert [r["qid"] for r in ql.search(rows, "table accuracy")] == ["d1"]
    assert [r["qid"] for r in ql.search(rows, gold="none")] == ["orkg_R1_rq"]
    assert [r["qid"] for r in ql.search(rows, gold="answer", dataset="orkg")] == ["orkg_R1_paradigm"]
    assert [r["qid"] for r in ql.search(rows, qtype="multimodal-t")] == ["d1"]
    ov = ql.overview(rows)
    assert ov["orkg"] == {"papers": 1, "questions": 2, "types": {"rq": 1, "paradigm": 1}, "none_gold": 1}
    assert ql.type_label("docbench", "multimodal-t") == "Table"


def test_duplicates_within_a_set_and_with_existing_questions():
    existing = {"p1": {qs._key("Research questions?")}, "": {qs._key("Main claim?")}}
    d = qs.duplicates([{"question": "Research  questions?", "doc_id": "p1"}, {"question": "New?", "doc_id": "p1"},
                       {"question": "new?", "doc_id": "p1"}, {"question": "Main claim?", "doc_id": "p2"}], existing)
    assert [w for _, _, w in d] == ["already a dataset or general question", "twice in this set",
                                    "already a dataset or general question"]


def test_used_in_reads_the_questions_a_run_recorded(tmp_path):
    for run, plan in (("Stage_2_Report_r1", {"all_papers": [{"question": "Main result?"}], "paper_questions": {}}),
                      ("Stage_2_Report_r2", {"all_papers": [], "paper_questions": {"p1": [{"question": "Only p1?"}]}})):
        (tmp_path / run).mkdir()
        (tmp_path / run / "run_config.json").write_text(json.dumps({"question_plan_content": plan}), encoding="utf-8")
    assert qs.used_in({"scope": "all", "questions": [{"question": "main  result?"}]}, str(tmp_path)) == ["r1"]
    assert qs.used_in({"scope": "papers", "questions": [{"question": "Only p1?", "doc_id": "p1"}]}, str(tmp_path)) == ["r2"]
    assert qs.used_in({"scope": "papers", "questions": [{"question": "Only p1?", "doc_id": "p9"}]}, str(tmp_path)) == []
