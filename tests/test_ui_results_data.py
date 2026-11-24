"""Results page data: groups, per-paper mode for own files, averages, conflicts, declines, models, cost split."""
import json

from ui import results_data as rd


def _q(qid, correct=None, faith="50.0%", cmci="N/A", gold_none=None, answerable=True, route="batch", cited=(),
       cmci_details=(), label=False):
    m = {"faithfulness_score": faith, "citation_f1": "40.0%", "grounding_rate": "100.0%", "cmci_score": cmci}
    if correct is not None:
        m["label_correct" if label else "answer_correct"] = "YES" if correct else "NO"
    if gold_none is not None:
        m["gold_is_none"] = "YES" if gold_none else "NO"
    return {"query_id": qid, "question": "Q?", "answer": "A", "ground_truth": "G" if correct is not None else None,
            "metrics": m, "answerable": answerable, "reasoner_route": route, "audit_status": "PASS",
            "cited_evidence": list(cited), "cmci_details": list(cmci_details)}


def _paper(folder, doc, queries, dataset=None, billed=0.01, by_stage=None):
    d = folder / f"eval_{doc}"
    d.mkdir(parents=True)
    (d / "pipeline_trace.json").write_text(json.dumps({"doc_id": doc, "queries": queries}), encoding="utf-8")
    (d / "eval_summary.json").write_text(json.dumps({
        "doc_id": doc, "dataset": dataset, "run_info": {"final_status": "PASS"},
        "cost_summary": {"billed_cost_usd": billed, "total_cost_usd": billed, "total_tokens": 100,
                         "by_stage": by_stage or {"Stage 4 Agentic Judge": {"cost_usd": billed * 0.8},
                                                  "Stage 3 Batch Reasoning": {"cost_usd": billed * 0.2}}}}), encoding="utf-8")


def _run(tmp_path, cfg):
    folder = tmp_path / "Stage_2_Report_t"
    folder.mkdir()
    (folder / "run_config.json").write_text(json.dumps({"query_source": "CLI Benchmark Execution", "outcome": "completed",
                                                        "start_time": "2026-10-21 10:00:00", "end_time": "2026-10-21 10:05:00",
                                                        **cfg}), encoding="utf-8")
    return folder


def test_mixed_run_groups_and_averages(tmp_path):
    folder = _run(tmp_path, {"doc_ids": ["docbench_1_a", "orkg_R1", "own1"], "models": {"reasoning_model": "x/answer"}})
    _paper(folder, "docbench_1_a", [_q("docbench_1_a_q0", True, "100.0%", gold_none=False),
                                    _q("docbench_1_a_q1", False, "0.0%", gold_none=True)], "docbench")
    _paper(folder, "orkg_R1", [_q("orkg_R1_rq", True, label=True, gold_none=True, answerable=False)], "orkg_empire")
    _paper(folder, "own1", [_q("cli_adhoc_q1")])
    data = rd.load(str(folder), {"docbench_1_a": "docbench", "orkg_R1": "orkg"})
    assert rd.groups_in(data) == ["orkg", "docbench", "own"]
    rows = {r["key"]: r for r in rd.glance(data)}
    assert rows["docbench"]["correct"]["mean"] == 50.0 and rows["docbench"]["faith"]["mean"] == 50.0
    assert rows["orkg"]["correct_kind"] == "label" and rows["orkg"]["decline_caught"] == 1.0
    assert rows["docbench"]["decline_caught"] == 0.0            # the 'not in the paper' question was answered
    assert rows["own"]["correct"] is None                         # own questions without gold: not available
    assert [m for m in rd.models(data) if m[1]] == [("Answering", "x/answer")]   # never guessed
    assert rd.run_summary(data)["origins"] == {"dataset": 3, "own": 1}


def test_a_dataset_named_by_the_questions_beats_the_corpus_default_own():
    assert rd.group_of("spiqa_1605", {"spiqa_1605": "own"}, {"dataset": "spiqa"}) == "spiqa"
    assert rd.group_of("mine", {"mine": "own"}, {}) == "own"
    assert rd.group_of("orkg_R1", {"orkg_R1": "orkg"}, {"dataset": "orkg_empire"}) == "orkg"


def test_own_files_are_one_group_like_a_dataset(tmp_path):
    folder = _run(tmp_path, {"doc_ids": ["a", "b"]})
    _paper(folder, "a", [_q("cli_adhoc_q1", faith="80.0%")])
    _paper(folder, "b", [_q("cli_adhoc_q1", faith="20.0%")])
    data = rd.load(str(folder), {})
    rows = rd.glance(data)
    assert [r["label"] for r in rows] == ["Your own files"] and rows[0]["faith"]["mean"] == 50.0
    assert rows[0]["papers"] == 2 and rows[0]["answered"] == 2 and rows[0]["correct_n"] == 0


def test_dismissed_sample_is_fixed_and_leaves_out_conflicts(tmp_path):
    folder = _run(tmp_path, {"doc_ids": ["docbench_1_a"]})
    details = [{"status": "REJECTED_BY_ADJUDICATOR", "adjudication": {"verdict": v, "statement_a": f"a{i}", "statement_b": "b"}}
               for i, v in enumerate(["CONSISTENT", "NOT_ADDRESSED", "SCOPE_DIFFERENCE"] * 10)]
    details.append({"status": "CONFLICT", "adjudication": {"verdict": "CONFLICT"}})
    _paper(folder, "docbench_1_a", [_q("docbench_1_a_q0", True, cmci_details=details)], "docbench")
    data = rd.load(str(folder), {"docbench_1_a": "docbench"})
    s1, s2 = rd.dismissed_sample(data), rd.dismissed_sample(data)
    assert len(s1) == 20 and s1 == s2 and all(x["verdict"] != "CONFLICT" for x in s1)


def test_conflicts_verdicts_and_cost_split(tmp_path):
    folder = _run(tmp_path, {"doc_ids": ["docbench_1_a"]})
    detail = {"status": "CONFLICT", "modality_pair": "table vs text",
              "table": {"asset_id": "tbl_1", "entail": 0.9}, "text": {"asset_id": "txt_1", "entail": 0.0, "contra": 0.9},
              "adjudication": {"statement_a": "table says 38.40", "statement_b": "text says 38.06", "rationale": "differ"}}
    cited = [{"asset_id": "tbl_1", "page": 3, "bbox": [1, 2, 3, 4]}, {"asset_id": "txt_1", "page": 3, "bbox": [5, 6, 7, 8]}]
    _paper(folder, "docbench_1_a", [_q("docbench_1_a_q0", False, cmci="100.0%", cited=cited, cmci_details=[detail])],
           "docbench", billed=0.02, by_stage={"Stage 4 Agentic Judge": {"cost_usd": 0.015}, "Stage 1 Figure Verbalization": {"cost_usd": 0.005}})
    data = rd.load(str(folder), {"docbench_1_a": "docbench"})
    c = rd.conflicts(data)
    assert len(c) == 1 and c[0]["a"] == "table says 38.40" and ("table", "tbl_1", 3) in c[0]["assets"]
    assert rd.citation_verdicts(data["questions"][0]) == {"tbl_1": "supports", "txt_1": "contradicts"}
    assert rd.cost_split(data) == [("Judge", 0.015), ("Figure descriptions", 0.005)]


def test_reference_free_and_based_measures_and_cmci_funnel(tmp_path):
    folder = _run(tmp_path, {"doc_ids": ["docbench_1_a"]})
    q0 = _q("docbench_1_a_q0", True, "80.0%", cmci="0.0%")
    q0["metrics"].update({"exact_match": "FAIL", "answer_containment": "YES", "token_f1": "20.0%", "bertscore_f1": "90.0%",
                          "evidence_alignment": "60.0%", "contradiction_rate": "10.0%", "cmci_v1_score": "40.0%"})
    q0["resource_matching"] = {"expected_modality": "table", "cited_modalities": ["table"], "status": "CORRECT"}
    q0["cmci_details"] = [{"status": "REJECTED_BY_ADJUDICATOR", "adjudication": {"verdict": "CONSISTENT"}},
                          {"status": "REJECTED_BY_ADJUDICATOR", "adjudication": {"verdict": "NOT_ADDRESSED"}}]
    q1 = _q("docbench_1_a_q1", False, "40.0%")
    q1["metrics"].update({"exact_match": "FAIL", "answer_containment": "NO", "token_f1": "0.0%"})
    q1["resource_matching"] = {"expected_modality": "image", "cited_modalities": ["text"], "status": "MISMATCH"}
    q2 = _q("docbench_1_a_q2", None, "N/A (abstention)")
    q2["resource_matching"] = {"expected_modality": "text", "cited_modalities": [], "status": "NO_CITATIONS"}
    _paper(folder, "docbench_1_a", [q0, q1, q2], "docbench")
    data = rd.load(str(folder), {"docbench_1_a": "docbench"})
    assert data["papers"][0]["modality_acc"] == 50.0          # answers without citations are not counted
    ev = rd.evidence_measures(data)[0]
    assert ev["alignment"] == 60.0 and ev["faith"]["mean"] == 60.0 and ev["answered"] == 2
    ref = rd.reference_measures(data)[0]
    assert ref["em"] == 0.0 and ref["contains"] == 50.0 and ref["token_f1"] == 10.0 and ref["n"] == 2
    f = rd.cmci_funnel(data)[0]
    assert f["candidates"] == 2 and f["confirmed"] == 0 and f["verdicts"]["CONSISTENT"] == 1 and f["v1_mean"] == 40.0


def test_judge_rounds_any_number_of_attempts():
    hist = [{"attempt": a, "audit": {"per_query_audit": [{"query_id": "q1", "status": s, "issues": i},
                                                         {"query_id": "q2", "status": "PASS", "issues": []}]}}
            for a, s, i in ((1, "FAIL", ["uncited claim"]), (2, "FAIL", ["number not in evidence"]), (3, "PASS", []))]
    r = rd.judge_rounds({"run_info": {"audit_history": hist}})
    assert [x["status"] for x in r["q1"]] == ["FAIL", "FAIL", "PASS"] and r["q1"][1]["issues"] == ["number not in evidence"]
    assert len(r["q2"]) == 3 and rd.judge_rounds({}) == {}


def test_cmci_marks_are_kept_outside_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(rd, "MARKS_FILE", str(tmp_path / "annotations" / "marks.json"))
    rd.save_mark("final_A", "doc", "q1", "real")
    assert rd.load_marks("final_A") == {"doc|q1": "real"}
    rd.save_mark("final_A", "doc", "q1", None)
    assert rd.load_marks("final_A") == {}


def _setting(cfg, label):
    return dict(rd.settings({"config": cfg}))[label]


def test_models_the_settings_left_unused_are_named_not_shown_as_used():
    # K1: a run records the judge model although no judge ran
    assert rd.unused_models({"config": {"audit_mode": "none"}}) == {"Judge": "not used (no judge)"}
    assert rd.unused_models({"config": {"audit_mode": "agentic", "verbalize_figures": False}}) == {
        "Figure descriptions": "not used (figure descriptions off)"}
    assert rd.unused_models({"config": {"audit_mode": "llm", "verbalize_figures": True}}) == {}
    assert rd.unused_models({"config": {}}) == {}                  # not recorded: nothing claimed


def test_who_sees_images_follows_answering_and_judge():
    see = {"see_evidence": True}
    assert _setting({**see, "reasoner_mode": "routed", "audit_mode": "agentic"}, "Agents see images") == \
        "on: the answering agent and the judge"                                       # default, K4
    assert _setting({**see, "reasoner_mode": "routed", "audit_mode": "none"}, "Agents see images") == \
        "on: the answering agent (no agentic judge)"                                  # K1
    assert _setting({**see, "reasoner_mode": "batch", "audit_mode": "agentic"}, "Agents see images") == \
        "on: the judge only (batch answering reads text)"                             # K3
    assert _setting({**see, "reasoner_mode": "batch", "audit_mode": "llm"}, "Agents see images").startswith(
        "no part looks at images")                                                    # K2
    assert _setting({"see_evidence": False, "reasoner_mode": "routed"}, "Agents see images") == "off: text only"  # K5
    assert _setting({}, "Agents see images") is None                                  # not recorded


def test_compare_shows_an_unused_judge_as_a_difference():
    from ui import compare_data as cd
    rows = dict(cd.model_rows({"config": {"audit_mode": "none", "models": {"auditor_model": "google/gemini-3.8-flash"}},
                               "papers": []}))
    assert rows["Judge"] == "not used (no judge)"
