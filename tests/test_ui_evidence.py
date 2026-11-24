"""Evidence viewer data: a paper's pieces, what to look at, and where runs cited them."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ui import evidence_data as ed

MAN = {"modalities": {
    "text": [{"id": "txt_p2_b1", "page": "2", "bbox": "[10, 50, 100, 60]", "content": "x", "doubtful": "False"},
             {"id": "txt_p1_b1", "page": "1", "bbox": "[10, 20, 100, 30]", "content": "y", "doubtful": "True",
              "doubt_reasons": "['short block']"}],
    "tables": [{"id": "tbl_p1_1", "page": "1", "bbox": "[10, 40, 100, 90]", "markdown": "|a|"}],
    "images": [{"id": "img_p2_1", "page": "2", "bbox": "[1, 2, 3, 4]", "parsed_vision": "{'key_trend': 'rises'}"},
               {"id": "img_p2_2", "page": "2", "bbox": None, "parsed_vision_error": "timeout"}]}}


def test_pieces_are_read_back_and_in_reading_order():
    ps = ed.pieces(MAN)
    # by page, then from the top; a piece without a position comes first on its page
    assert [p["id"] for p in ps] == ["txt_p1_b1", "tbl_p1_1", "img_p2_2", "img_p2_1", "txt_p2_b1"]
    assert ps[0]["page"] == 1 and ps[0]["bbox"] == [10, 20, 100, 30] and ps[2]["bbox"] is None
    assert ed.description(ps[3]["raw"]) == "rises"


def test_warnings_name_doubtful_pieces_and_figures_without_a_description():
    w = ed.warnings(ed.pieces(MAN))
    assert ("txt_p1_b1", "Text", "doubtful: short block") in w
    assert any(i == "img_p2_2" and r.startswith("no description (timeout") for i, _, r in w)
    assert not any(i == "img_p2_1" for i, _, _ in w)


def test_usage_and_marks_over_runs(tmp_path):
    for run, cites, conflict in (("Stage_2_Report_r1", ["tbl_p1_1", "txt_p1_b1"], True), ("Stage_2_Report_r2", ["tbl_p1_1"], False)):
        d = tmp_path / run / "eval_paper1"
        d.mkdir(parents=True)
        q = {"query_id": "q1", "question": "Q?", "answer": "A.", "cited_evidence": [{"asset_id": a} for a in cites],
             "cmci_details": [{"status": "CONFLICT", "table": {"asset_id": "tbl_p1_1"}, "text": {"asset_id": "txt_p1_b1"}}]
             if conflict else []}
        (d / "pipeline_trace.json").write_text(json.dumps({"queries": [q]}), encoding="utf-8")
    runs = ed.usage("paper1", str(tmp_path))
    assert sorted(r["run_id"] for r in runs) == ["r1", "r2"]
    m = ed.marks(runs)
    assert m["tbl_p1_1"] == {"cited": 2, "conflict": True} and m["txt_p1_b1"] == {"cited": 1, "conflict": True}
    assert ed.usage("other", str(tmp_path)) == []
