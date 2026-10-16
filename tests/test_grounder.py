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

def test_resource_matching_composite_modalities(mock_manifest_file):
    grounder = SpatialGrounder(mock_manifest_file)
    # LLM cited table, expected is composite "text-table" (common in Vectara)
    text = "Found in [tbl_p1_1]."
    citations = grounder.resolve_citations(text)
    match_res = grounder.verify_modality_alignment(
        query_id="q3",
        expected_source="text-table",
        resolved_tags=citations
    )
    assert match_res["status"] == "CORRECT"
    assert match_res["modality_match"] is True

    # LLM cited image, expected is "text-image"
    text_img = "Refer to [img_p2_1]."
    citations_img = grounder.resolve_citations(text_img)
    match_res_img = grounder.verify_modality_alignment(
        query_id="q4",
        expected_source="text-image",
        resolved_tags=citations_img
    )
    assert match_res_img["status"] == "CORRECT"
    assert match_res_img["modality_match"] is True

def test_resource_matching_table_with_text_and_synthetic_section(mock_manifest_file):
    grounder = SpatialGrounder(mock_manifest_file)
    # LLM cited both table and text, expected modality is TABLE, expected_assets is ['section_11'] from Vectara
    text = "Overview in [tbl_p1_1] and explanation in [txt_p1_b1]."
    citations = grounder.resolve_citations(text)
    match_res = grounder.verify_modality_alignment(
        query_id="vectara_660775e4",
        expected_source="table",
        resolved_tags=citations,
        expected_assets=["section_11"]
    )
    assert match_res["modality_match"] is True
    assert match_res["status"] == "CORRECT"


def test_resolve_citations_composite_and_ranges(tmp_path):
    manifest = {
        "doc_id": "test_composite",
        "modalities": {
            "tables": [{"id": "tbl_p1_1", "page": 1, "bbox": [0, 0, 10, 10], "markdown": "m"}],
            "images": [{"id": "img_p2_1", "page": 2, "bbox": [0, 0, 10, 10]}],
            "text": [
                {"id": "txt_p1_b1", "page": 1, "bbox": [0, 0, 10, 10], "content": "c1"},
                {"id": "txt_p1_b2", "page": 1, "bbox": [0, 0, 10, 10], "content": "c2"},
                {"id": "txt_p1_b3", "page": 1, "bbox": [0, 0, 10, 10], "content": "c3"}
            ]
        }
    }
    manifest_file = tmp_path / "extracted_manifest.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    grounder = SpatialGrounder(str(manifest_file))

    # Test comma-separated in bracket
    text1 = "See [txt_p1_b1, txt_p1_b2]."
    c1 = grounder.resolve_citations(text1)
    assert len(c1) == 2
    assert {c["asset_id"] for c in c1} == {"txt_p1_b1", "txt_p1_b2"}
    assert all(c["status"] == "GROUNDED" for c in c1)

    # Test range in bracket
    text2 = "Detailed in [txt_p1_b1-b3; tbl_p1_1]."
    c2 = grounder.resolve_citations(text2)
    assert len(c2) == 4
    assert {c["asset_id"] for c in c2} == {"txt_p1_b1", "txt_p1_b2", "txt_p1_b3", "tbl_p1_1"}
    assert all(c["status"] == "GROUNDED" for c in c2)


def test_resolve_asset_path_handling(tmp_path):
    # Setup a mock structure: manifest_dir/images/img1.png
    m_dir = tmp_path / "doc1"
    images_dir = m_dir / "images"
    images_dir.mkdir(parents=True)
    img_file = images_dir / "img1.png"
    img_file.write_bytes(b"fake_image_bytes")

    # Path 1: relative to manifest_dir
    p1 = SpatialGrounder._resolve_asset_path("images/img1.png", str(m_dir))
    assert p1 is not None and p1.replace("\\", "/").endswith("doc1/images/img1.png")

    # Path 2: duplicated path prefix
    dup_path = f"{str(m_dir)}/{str(m_dir)}/images/img1.png"
    p2 = SpatialGrounder._resolve_asset_path(dup_path, str(m_dir))
    assert p2 is not None and p2.replace("\\", "/").endswith("doc1/images/img1.png")

    # Path 3: just filename
    p3 = SpatialGrounder._resolve_asset_path("img1.png", str(m_dir))
    assert p3 is not None and p3.replace("\\", "/").endswith("doc1/images/img1.png")


def test_resource_matching_no_citations_is_not_correct(mock_manifest_file):
    grounder = SpatialGrounder(mock_manifest_file)
    res = grounder.verify_modality_alignment("q_none", "text", resolved_tags=[])
    assert res["status"] == "NO_CITATIONS"
    assert res["modality_match"] is False


def test_resource_matching_strict_coverage(mock_manifest_file):
    grounder = SpatialGrounder(mock_manifest_file)
    tags = grounder.resolve_citations("Only text [txt_p1_b1].")
    res = grounder.verify_modality_alignment("q_cov", "text-table", resolved_tags=tags)
    assert res["status"] == "CORRECT"          # lenient: text is one of the expected modalities
    assert res["modality_coverage"] is False   # strict: table not cited
    tags = grounder.resolve_citations("Both [txt_p1_b1] and [tbl_p1_1].")
    res = grounder.verify_modality_alignment("q_cov2", "text-table", resolved_tags=tags)
    assert res["modality_coverage"] is True


def test_location_flag_and_figure_description(tmp_path):
    manifest = {
        "doc_id": "d",
        "modalities": {
            "tables": [{"id": "tbl_p1_1", "page": 1, "markdown": "| a | b |"}],  # no bbox
            "images": [{"id": "img_p1_1", "page": 1, "bbox": [1, 1, 50, 50], "caption": "Figure 1: Loss.",
                        "parsed_vision": {"figure_type": "line_plot", "key_trend": "Loss decreases.",
                                          "numerical_data": ["epoch 10: 0.2"]}}],
            "text": [],
        },
    }
    path = tmp_path / "extracted_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    cites = {c["asset_id"]: c for c in SpatialGrounder(str(path)).resolve_citations("[tbl_p1_1] [img_p1_1]")}
    assert cites["tbl_p1_1"]["has_location"] is False
    assert cites["img_p1_1"]["has_location"] is True
    assert cites["img_p1_1"]["modality"] == "image"
    assert "Loss decreases." in cites["img_p1_1"]["raw_content"]
    assert "epoch 10: 0.2" in cites["img_p1_1"]["raw_content"]
