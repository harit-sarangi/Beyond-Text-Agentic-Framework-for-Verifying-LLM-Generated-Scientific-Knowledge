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


def _qs(doc, vals, qid0=0):
    return [{"doc": doc, "qid": f"q{qid0 + i}", "correct": v, "faith": None} for i, v in enumerate(vals)]


def test_paired_effect_is_the_difference_on_shared_papers_with_a_range():
    a = _qs("p1", [1, 1, 0, 0]) + _qs("p2", [1, 0]) + _qs("p3", [1, 1])
    b = _qs("p1", [1, 1, 1, 0]) + _qs("p2", [1, 1]) + _qs("p4", [0, 0])          # p3 only in A, p4 only in B
    e = cd.paired_effect(a, b, lambda q: 100.0 * q["correct"], n_boot=500)
    assert e["papers"] == 2 and round(e["a"], 1) == 50.0 and round(e["b"], 1) == 83.3
    assert round(e["diff"], 1) == 33.3 and e["lo"] <= e["diff"] <= e["hi"]


def test_clear_only_when_the_range_excludes_zero():
    assert cd.clear({"lo": 0.5, "hi": 3.0}) and cd.clear({"lo": -4.0, "hi": -0.1})
    assert not cd.clear({"lo": -1.0, "hi": 2.0}) and not cd.clear({"lo": None, "hi": None}) and not cd.clear(None)


def test_mcnemar_counts_changed_answers_and_the_exact_p_value():
    a = _qs("p1", [1, 1, 1, 0, 0, 1])
    b = _qs("p1", [0, 0, 0, 0, 1, 1])                 # 3 became wrong, 1 became right
    m = cd.mcnemar(a, b)
    assert (m["questions"], m["became_wrong"], m["became_right"]) == (6, 3, 1)
    assert abs(m["p"] - 0.625) < 1e-9                  # 2 * P(X <= 1), X ~ Bin(4, 0.5) = 2 * 5/16
    assert cd.mcnemar(a, a)["p"] == 1.0


def _run(docs, models=None, commit="6a9051c"):
    return {"papers": [{"doc": d} for d in docs],
            "config": {"models": models or {"reasoning_model": "glm"}, "environment": {"code_commit": commit}}}


def test_comparability_modes(monkeypatch):
    monkeypatch.setattr(cd.rd, "settings", lambda data: [("Judge", data["config"].get("audit", "agentic"))])
    monkeypatch.setattr(cd.rd, "models", lambda data: [("Answering", data["config"]["models"]["reasoning_model"])])
    same = [f"p{i}" for i in range(10)]
    a = _run(same)
    k1 = _run(same)
    k1["config"]["audit"] = "none"
    assert cd.comparability(a, k1)["mode"] == "effect"
    assert [d[0] for _, d in cd.comparability(a, k1)["changed"]] == ["Judge"]
    assert cd.comparability(a, _run(same))["mode"] == "repeat"
    assert cd.comparability(a, _run([f"x{i}" for i in range(10)]))["mode"] == "replication"
    other = _run([f"x{i}" for i in range(10)], {"reasoning_model": "gpt"})
    assert cd.comparability(a, other)["mode"] == "none"
    assert cd.comparability(a, _run(same, commit="abc1234"))["mode"] == "effect"     # another code version


def test_a_run_answered_from_the_cache_is_no_repeat(monkeypatch):
    monkeypatch.setattr(cd.rd, "settings", lambda data: [])
    monkeypatch.setattr(cd.rd, "models", lambda data: [])
    same = [f"p{i}" for i in range(10)]
    a, b = _run(same), _run(same)
    a["papers"] = [{"doc": d, "billed": 0.01, "nominal": 0.01} for d in same]
    b["papers"] = [{"doc": d, "billed": 0.0, "nominal": 0.01} for d in same]
    assert cd.comparability(a, b)["mode"] == "cached"


def test_k1_counts_one_difference_the_rest_follows_from_it():
    # real settings/models functions: no judge -> judge model "not used", who sees images changes with it
    same = [f"p{i}" for i in range(10)]
    base = {"reasoner_mode": "routed", "see_evidence": True, "verbalize_figures": True, "repeat": 0, "max_retries": 2,
            "models": {"auditor_model": "google/gemini-3.8-flash", "reasoning_model": "z-ai/glm-5.3-flash"},
            "environment": {"code_commit": "6a9051c"}}
    a = {"papers": [{"doc": d, "models_used": None} for d in same], "config": {**base, "audit_mode": "agentic"}}
    k1 = {"papers": [{"doc": d, "models_used": None} for d in same], "config": {**base, "audit_mode": "none"}}
    c = cd.comparability(a, k1)
    assert c["mode"] == "effect"
    assert [(g, d[0]) for g, d in c["changed"]] == [("Settings", "Judge")]
    assert sorted(d[0] for _, d in c["follows"]) == ["Agents see images", "Judge"]
    # K5: seeing itself changed -> a real difference, not one that follows
    k5 = {"papers": [{"doc": d, "models_used": None} for d in same], "config": {**base, "audit_mode": "agentic", "see_evidence": False}}
    assert [d[0] for _, d in cd.comparability(a, k5)["changed"]] == ["Agents see images"]


def test_repeat_number_alone_makes_a_repeat_not_an_effect():
    # final_A2 vs rep_R1: same setup, only --repeat differs -> a repeat (chance), shown but not counted as a change
    same = [f"p{i}" for i in range(10)]
    base = {"reasoner_mode": "routed", "audit_mode": "agentic", "see_evidence": True, "verbalize_figures": True,
            "max_retries": 2, "models": {"auditor_model": "google/gemini-3.8-flash"},
            "environment": {"code_commit": "6a9051c"}}
    r0 = {"papers": [{"doc": d, "models_used": None} for d in same], "config": {**base, "repeat": 0}}
    r1 = {"papers": [{"doc": d, "models_used": None} for d in same], "config": {**base, "repeat": 1}}
    c = cd.comparability(r0, r1)
    assert c["mode"] == "repeat"
    assert c["changed"] == []
    assert [(g, d[0]) for g, d in c["repeat"]] == [("Settings", "Repeat")]
    # a real change together with a repeat number is still an effect of that change alone
    k1 = {"papers": r1["papers"], "config": {**base, "repeat": 1, "audit_mode": "none"}}
    assert cd.comparability(r0, k1)["mode"] == "effect"
    assert [d[0] for _, d in cd.comparability(r0, k1)["changed"]] == ["Judge"]
