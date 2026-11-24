"""The CMCI conflict view: which piece is A and B, their pages and positions, the numbers to highlight."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ui import results_data as rd


def _q(pair="table vs text"):
    return {"cmci_details": [
        {"status": "AGREE"},
        {"status": "CONFLICT", "modality_pair": pair,
         "text": {"asset_id": "txt_p3_b16", "evidence": "improves ... 4.1 map"},
         "table": {"asset_id": "tbl_p6_1", "evidence": "| 67.7 | 71.9 |"},
         "adjudication": {"statement_a": "A says 67.7 and 71.9", "statement_b": "B says 4.1",
                          "rationale": "A gives 4.2 (71.9 - 67.7), B states 4.1."}}],
        "cited": [{"asset_id": "txt_p3_b16", "page": 3, "bbox": [1, 2, 3, 4]},
                  {"asset_id": "tbl_p6_1", "page": 6, "bbox": [5, 6, 7, 8]}]}


def test_conflict_view_orders_the_pieces_as_the_pair_names_them():
    v = rd.conflict_view(_q())
    assert [s["kind"] for s in v["sides"]] == ["Table", "Text"]
    assert v["sides"][0]["page"] == 6 and v["sides"][0]["bbox"] == [5, 6, 7, 8]
    assert v["sides"][0]["statement"] == "A says 67.7 and 71.9"
    assert set(v["numbers"]) == {"4.2", "71.9", "67.7", "4.1"}
    assert [s["kind"] for s in rd.conflict_view(_q("text vs table"))["sides"]] == ["Text", "Table"]


def test_no_conflict_no_view():
    assert rd.conflict_view({"cmci_details": [{"status": "AGREE"}], "cited": []}) is None
    assert rd.conflict_view({"cmci_details": [], "cited": []}) is None
