import json
import pytest
from src.stage2_evaluation.grounder import SpatialGrounder

@pytest.fixture
def mock_manifest_file(tmp_path):
    manifest = {
        "doc_id": "test_doc",
        "modalities": {
            "tables": [
                {
                    "id": "tbl_p1_1",
                    "page": 1,
                    "bbox": [10.0, 20.0, 300.0, 200.0],
                    "markdown": "| Metric | Value |\n| Acc | 95.2% |",
                    "caption": "Table 1. Benchmark metrics"
                }
            ],
            "images": [
                {
                    "id": "img_p2_1",
                    "page": 2,
                    "bbox": [50.0, 50.0, 400.0, 350.0],
                    "caption": "Figure 1. Architecture diagram",
                    "path": "images/img_p2_1.png"
                }
            ],
            "text": [
                {
                    "id": "txt_p1_b1",
                    "page": 1,
                    "bbox": [10.0, 10.0, 500.0, 30.0],
                    "content": "This paper presents a multimodal verification framework."
                }
            ]
        }
    }
    manifest_file = tmp_path / "extracted_manifest.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    return str(manifest_file)

def test_resolve_citations_grounded(mock_manifest_file):
    grounder = SpatialGrounder(mock_manifest_file)
    text = "The architecture shown in [img_p2_1] achieves 95.2% as reported in [tbl_p1_1]."
    citations = grounder.resolve_citations(text)

    assert len(citations) == 2
    assert citations[0]["asset_id"] == "img_p2_1"
    assert citations[0]["status"] == "GROUNDED"
    assert citations[0]["modality"] == "image"
    assert citations[1]["asset_id"] == "tbl_p1_1"
    assert citations[1]["status"] == "GROUNDED"
    assert citations[1]["modality"] == "table"

def test_resolve_citations_ungrounded(mock_manifest_file):
    grounder = SpatialGrounder(mock_manifest_file)
    text = "The baseline scores 82% according to [tbl_p99_fake]."
    citations = grounder.resolve_citations(text)

    assert len(citations) == 1
    assert citations[0]["asset_id"] == "tbl_p99_fake"
    assert citations[0]["status"] == "UNGROUNDED_HALLUCINATION"

def test_resource_matching_correct(mock_manifest_file):
    grounder = SpatialGrounder(mock_manifest_file)
    text = "Values in [tbl_p1_1]."
    citations = grounder.resolve_citations(text)
    match_res = grounder.verify_modality_alignment(
        query_id="q1",
        expected_source="table",
        resolved_tags=citations
    )
    assert match_res["status"] == "CORRECT"
    assert match_res["modality_match"] is True

def test_resource_matching_mismatch(mock_manifest_file):
    grounder = SpatialGrounder(mock_manifest_file)
    text = "Overview in [txt_p1_b1]."
    citations = grounder.resolve_citations(text)
    match_res = grounder.verify_modality_alignment(
        query_id="q2",
        expected_source="table",
        resolved_tags=citations
    )
    assert match_res["status"] == "MISMATCH"
    assert match_res["modality_match"] is False

