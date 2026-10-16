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



def test_docx_real_document_structure(tmp_path):
    """Regression checks on the real thesis-style document (skipped if absent)."""
    sample_path = "data/raw_inputs/Sushant_Aggarwal_Doc.docx"
    if not os.path.exists(sample_path):
        pytest.skip("Sample docx file not found")
    r = DocxExtractor.extract_from_docx(sample_path, str(tmp_path / "t"), str(tmp_path / "i"))

    captions = [i["caption"] for i in r["images"]]
    assert len(r["images"]) == 18  # each picture once (no mc:Fallback duplicates)
    assert sum(c.startswith("Figure 5.4:") for c in captions) == 3  # three panels share the caption
    fig43 = next(i for i in r["images"] if i["caption"].startswith("Figure 4.3:"))
    assert fig43["extraction_method"] == "docx_shape_drawing"  # diagram drawn with Word shapes

    tables = {t["caption"].split(":")[0]: t for t in r["tables"]}
    assert set(tables) == {"Table 5.1", "Table 6.1", "Table 6.2"}  # no table of contents
    assert "| Boolean       | 413   | 54.7% (226) |" in tables["Table 6.1"]["markdown"]
    assert tables["Table 6.2"]["extraction_method"] == "docx_tab_text"
    assert not any(b["content"].startswith(("Figure ", "Table ")) for b in r["text"])
