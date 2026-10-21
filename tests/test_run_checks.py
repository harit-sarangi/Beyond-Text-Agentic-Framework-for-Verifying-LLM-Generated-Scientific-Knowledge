"""The pre-run check and the run inspector must FAIL on the situations that went wrong silently before
(F76: figure images not found / placeholder descriptions; empty answers; missing metrics)."""
import json
import os

from src.utils import run_checks as rc


def _paper(root, doc_id, image_path, parsed_vision=None, make_image=True):
    corpus = root / "corpus"
    corpus.mkdir(exist_ok=True)
    (corpus / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4 test")
    ext = root / "extracted" / doc_id
    (ext / "images").mkdir(parents=True, exist_ok=True)
    if make_image:
        (ext / "images" / "img_p1_1.png").write_bytes(b"png")
    img = {"id": "img_p1_1", "image_path": image_path, "caption": "Figure 1: X."}
    if parsed_vision is not None:
        img["parsed_vision"] = parsed_vision
    manifest = {"doc_id": doc_id, "source_file": str(corpus / f"{doc_id}.pdf"),
                "modalities": {"text": [{"id": "txt_p1_b1", "content": "Some text."}], "tables": [], "images": [img]}}
    (ext / "extracted_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return str(corpus), str(root / "extracted")


def _levels(findings, words):
    return [f.level for f in findings if words in f.message]


def test_windows_path_resolves_and_placeholder_is_flagged(tmp_path):
    corpus, extracted = _paper(tmp_path, "paperA", "data\\extracted_modalities\\paperA\\images\\img_p1_1.png",
                               {"figure_type": "unknown", "key_trend": "File not found"})
    findings, plan = rc.check_corpus(corpus, extracted_dir=extracted)
    assert _levels(findings, "figure image not found") == ["PASS"]
    assert _levels(findings, "old placeholder") == ["WARN"]
    assert sum(p["figures_to_describe"] for p in plan.values()) == 1


def test_missing_figure_image_fails(tmp_path):
    corpus, extracted = _paper(tmp_path, "paperB", "images/img_p1_1.png", make_image=False)
    findings, _ = rc.check_corpus(corpus, extracted_dir=extracted)
    assert _levels(findings, "figure image not found") == ["FAIL"]


def _run(root, answer, metrics, parsed_vision):
    corpus, extracted = _paper(root, "paperC", "images/img_p1_1.png", parsed_vision)
    run = root / "run"
    (run / "eval_paperC").mkdir(parents=True)
    (run / "run_config.json").write_text(json.dumps({
        "environment": {"code_commit": "abc1234", "code_uncommitted_changes": False}, "outcome": "completed",
        "progress": {"done": [{"doc_id": "paperC", "status": "PASS", "seconds": 10}]}}), encoding="utf-8")
    (run / "eval_paperC" / "pipeline_trace.json").write_text(json.dumps({"doc_id": "paperC", "queries": [
        {"query_id": "q1", "answer": answer, "metrics": metrics}]}), encoding="utf-8")
    (run / "eval_paperC" / "eval_summary.json").write_text(json.dumps({"doc_id": "paperC", "models_used": {"m": "x"},
        "cost_summary": {"billed_cost_usd": 0.01}}), encoding="utf-8")
    return rc.inspect_run(str(run), extracted_dir=extracted)


GOOD_METRICS = {k: "1" for k in rc.REQUIRED_METRICS}
GOOD_FIGURE = {"figure_type": "line_plot", "key_trend": "rises", "model": "openai/gpt-6-luna"}


def test_inspector_passes_a_clean_run(tmp_path):
    findings = _run(tmp_path, "An answer [txt_p1_b1].", GOOD_METRICS, GOOD_FIGURE)
    assert not [f for f in findings if f.level == "FAIL"], [f for f in findings if f.level == "FAIL"]


def test_inspector_fails_on_placeholders_empty_answers_and_missing_metrics(tmp_path):
    findings = _run(tmp_path, "  ", {"faithfulness_score": "1"},
                    {"figure_type": "unknown", "key_trend": "File not found"})
    failed = {f.item for f in findings if f.level == "FAIL"}
    assert {"answers", "metrics", "figures"} <= failed
