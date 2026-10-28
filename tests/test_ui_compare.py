"""Compare page data: what differs, the measures side by side with the difference, like-for-like papers, history."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ui import compare_data as cd


def test_differences_ignore_values_a_run_did_not_record():
    rows = cd.differences([("Answering", "glm"), ("Judge", "gemini"), ("Image check", None)],
                          [("Answering", "glm"), ("Judge", "claude"), ("Image check", "qwen"), ("Repeat", "no")])
    assert [(r[0], r[3]) for r in rows] == [("Answering", True), ("Judge", False), ("Image check", True),
                                            ("Repeat", True)]


def _g(label, correct, faith, conflicts=0, applies=10, decline=None):
    return {"label": label, "papers": 5, "questions": 30, "correct": {"mean": correct} if correct is not None else None,
            "faith": {"mean": faith}, "cit_f1": {"mean": 40.0}, "conflicts": conflicts, "cmci_applies_n": applies,
            "decline_caught": decline}


def test_side_by_side_takes_the_difference_and_keeps_datasets_of_either_run():
    rows = cd.side_by_side([_g("DocBench", 80.0, 50.0, decline=0.9)], [_g("DocBench", 86.0, 47.5, 1), _g("SPIQA", None, 60.0)],
                           [{"label": "DocBench", "billed_q": 0.003, "seconds_q": 10}], [])
    doc, spiqa = rows
    assert doc["correct"] == (80.0, 86.0, 6.0) and doc["faith"] == (50.0, 47.5, -2.5)
    assert doc["decline"] == (90.0, None, None)
    assert doc["conflicts"] == ((0, 10), (1, 10)) and doc["cost_q"] == (0.003, None)
    assert spiqa["label"] == "SPIQA" and spiqa["correct"] == (None, None, None) and spiqa["conflicts"][0] is None


def test_like_for_like_papers():
    a = {"papers": [{"doc": "p1"}, {"doc": "p2"}], "questions": [{"doc": "p1"}, {"doc": "p2"}, {"doc": "p2"}]}
    b = {"papers": [{"doc": "p2"}, {"doc": "p3"}], "questions": []}
    assert cd.shared_papers(a, b) == {"p2"}
    r = cd.restrict(a, {"p2"})
    assert [p["doc"] for p in r["papers"]] == ["p2"] and len(r["questions"]) == 2


def test_history_table_latest_row_per_paper_and_newest_first(tmp_path):
    p = tmp_path / "h.jsonl"
    rows = [{"run_id": "A", "doc_id": "d1", "timestamp": "2026-10-01 10:00", "queries_count": 5, "cost_usd": 0.1,
             "nli_faithfulness": 40, "citation_f1": 30, "cmci": None, "reasoner_model": "z-ai/glm-5.3-flash"},
            {"run_id": "A", "doc_id": "d1", "timestamp": "2026-10-01 11:00", "queries_count": 6, "cost_usd": 0.2,
             "nli_faithfulness": 60, "citation_f1": 50, "cmci": 10},
            {"run_id": "B", "doc_id": "d1", "timestamp": "2026-10-20 09:00", "queries_count": 3, "cost_usd": 0.05}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\nbroken\n", encoding="utf-8")
    t = cd.history_table(str(p))
    assert [r["run"] for r in t] == ["B", "A"]
    a = t[1]
    assert a["papers"] == 1 and a["questions"] == 6 and a["faithfulness"] == 60 and a["cmci"] == 10
    assert t[0]["faithfulness"] is None


def test_short_model():
    assert cd.short_model("z-ai/glm-5.3-flash") == "glm-5.3-flash"
    assert cd.short_model(None) is None and cd.short_model(float("nan")) != "x"


def test_from_cache():
    assert cd.from_cache({"papers": [{"billed": 0.0, "nominal": 1.2}]})
    assert not cd.from_cache({"papers": [{"billed": 0.9, "nominal": 1.2}]})
    assert not cd.from_cache({"papers": [{"billed": 0.0, "nominal": 0.0}]})
