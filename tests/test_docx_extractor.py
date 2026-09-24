import os
import pytest
from src.stage1_extraction.docx_extractor import DocxExtractor

def test_docx_extractor_on_sample(tmp_path):
    sample_path = "data/raw_inputs/Sushant_Aggarwal_Doc.docx"
    if not os.path.exists(sample_path):
        pytest.skip("Sample docx file not found")

    table_dir = str(tmp_path / "tables")
    image_dir = str(tmp_path / "images")

    results = DocxExtractor.extract_from_docx(sample_path, table_dir, image_dir)

    assert "text" in results
    assert "tables" in results
    assert "images" in results
    assert len(results["text"]) > 0
    assert len(results["images"]) > 0

    # Ensure uncertainty auditing fields are present
    assert "doubtful" in results["text"][0]
    assert "doubt_reasons" in results["text"][0]

