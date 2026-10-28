"""Question sets: kept between runs, used in New run parts B (all papers) and C (chosen papers)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ui import question_sets as qs


def test_save_upsert_delete_with_backup(tmp_path, monkeypatch):
    monkeypatch.setattr(qs, "BACKUPS", str(tmp_path / "backups"))
    f = str(tmp_path / "sets.json")
    assert qs.load(f) == []
    sets = qs.upsert([], " MCP case ", "all", [{"question": "What is shown?"}, {"question": " "},
                                              {"question": "Main result?", "ground_truth": "nan"}])
    qs.save(sets, f)
    got = qs.load(f)
    assert got[0]["name"] == "MCP case" and [q["question"] for q in got[0]["questions"]] == ["What is shown?", "Main result?"]
    assert "ground_truth" not in got[0]["questions"][1]                      # 'nan' from a table is no gold answer
    created = got[0]["created"]
    sets = qs.upsert(got, "MCP case", "all", [{"question": "Only this one?", "ground_truth": "yes"}])
    qs.save(sets, f)
    assert len(qs.load(f)) == 1 and qs.load(f)[0]["created"] == created       # replaced, creation date kept
    assert os.listdir(tmp_path / "backups")                                    # the previous file was copied first
    qs.save(qs.delete(qs.load(f), "MCP case"), f)
    assert qs.load(f) == []


def test_sets_for_chosen_papers_need_a_paper_per_question():
    clean = qs.clean([{"question": "Q1", "doc_id": "p1"}, {"question": "Q2"}, {"question": "Q3", "doc_id": "nan"}], "papers")
    assert clean == [{"question": "Q1", "doc_id": "p1"}]


def test_use_in_new_run():
    s_all = {"questions": [{"question": "A?"}, {"question": "B?", "ground_truth": "b"}]}
    assert qs.for_all_papers(s_all) == [{"question": "A?", "query_id": "set_q1"},
                                        {"question": "B?", "ground_truth": "b", "query_id": "set_q2"}]
    s_pp = {"questions": [{"question": "X?", "doc_id": "p1"}, {"question": "Y?", "doc_id": "p2"},
                          {"question": "Z?", "doc_id": "p1"}]}
    got, skipped = qs.for_papers(s_pp, ["p1"])
    assert [q["question"] for q in got["p1"]] == ["X?", "Z?"] and skipped == ["p2"]
