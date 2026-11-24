"""New run's cost estimate counts figure descriptions for papers read before whose figures were never
described (e.g. after F76), not only for papers read for the first time."""
import json

from ui import corpus

DEFAULTS = {r: "x/model" for r in ("reasoning_model", "auditor_model", "visual_support_model", "cmci_model",
                                   "answer_judge_model", "vision_model")}
S = {"reasoner": "routed", "audit": "agentic", "judge_budget": 0, "attempts": 2, "verbalize": True}


def _doc(tmp_path, monkeypatch, images, extracted=True):
    monkeypatch.setattr(corpus, "EXTRACTED_DIR", str(tmp_path))
    (tmp_path / "p1").mkdir()
    (tmp_path / "p1" / "extracted_manifest.json").write_text(
        json.dumps({"modalities": {"text": [], "tables": [], "images": images}}), encoding="utf-8")
    return corpus.Doc("p1", "p1.pdf", "vectara", "eval_A", extracted)


def test_placeholders_and_missing_descriptions_are_counted(tmp_path, monkeypatch):
    doc = _doc(tmp_path, monkeypatch, [
        {"parsed_vision": {"figure_type": "unknown", "key_trend": "File not found"}},
        {},
        {"parsed_vision": {"figure_type": "line_plot", "key_trend": "rises"}}])
    assert corpus.figures_to_describe(doc) == 2
    est = corpus.estimate_doc(doc, [{"question": "q"}], DEFAULTS, DEFAULTS, S)
    assert abs(est["stages"]["figures"] - 2 * corpus.USD_PER_FIGURE) < 1e-9


def test_fully_described_paper_costs_nothing_for_figures(tmp_path, monkeypatch):
    doc = _doc(tmp_path, monkeypatch, [{"parsed_vision": {"figure_type": "bar_chart", "key_trend": "x"}}])
    assert corpus.figures_to_describe(doc) == 0
    assert corpus.estimate_doc(doc, [{"question": "q"}], DEFAULTS, DEFAULTS, S)["stages"]["figures"] == 0.0


def test_vision_role_is_used_when_figures_need_describing():
    used, _ = corpus.role_used("vision_model", False, "agentic", True, True)
    unused, why = corpus.role_used("vision_model", False, "agentic", True, False)
    assert used and not unused and "already has a description" in why


def test_model_price_list_is_read_once_not_per_paper(monkeypatch):
    calls = []
    monkeypatch.setattr(corpus, "_CATALOG_MEMO", {"at": 0.0, "data": None})
    monkeypatch.setattr(corpus, "_model_catalog_from_disk_or_web", lambda: calls.append(1) or {"m/x": {"prompt": 1e-6, "completion": 2e-6}})
    for _ in range(50):
        corpus.price_ratio("m/x", "m/x")
    assert len(calls) == 1          # 456 papers asked 12 times each used to read the file 5,472 times per click


def test_a_long_selection_is_saved_whole_for_the_terminal_command(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ids = [f"orkg_R{i}" for i in range(456)]
    path = corpus.save_selection(ids)
    assert open(path, encoding="utf-8").read().split() == ids          # all 456, not the first 60
    assert corpus.save_selection(ids) == path                          # same selection, same file
