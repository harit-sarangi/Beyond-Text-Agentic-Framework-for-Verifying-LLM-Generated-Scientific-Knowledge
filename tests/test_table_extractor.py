import pymupdf as fitz

from src.stage1_extraction.table_extractor import TableExtractor


def _make_pdf(path):
    """One page: a body sentence mentioning Table 1, a real caption, and a ruled 3x3 table."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 80), "Table 1 shows that our method is better than the baseline.", fontsize=10)
    page.insert_text((72, 140), "Table 1: Accuracy of the compared models", fontsize=10)
    x = [72, 200, 300, 400]
    y = [160, 185, 210, 235]
    for xi in x:
        page.draw_line((xi, y[0]), (xi, y[-1]))
    for yi in y:
        page.draw_line((x[0], yi), (x[-1], yi))
    cells = [["Model", "Accuracy", "F1"], ["Ours", "91.2", "88.4"], ["BERT", "85.1", "82.0"]]
    for r, row in enumerate(cells):
        for c, val in enumerate(row):
            page.insert_text((x[c] + 5, y[r] + 17), val, fontsize=10)
    doc.save(path)
    doc.close()


def test_caption_anchored_table_with_bbox_and_headers(tmp_path):
    pdf = tmp_path / "paper.pdf"
    _make_pdf(str(pdf))
    tables = TableExtractor.extract_from_pdf(str(pdf), str(tmp_path / "tables"))

    # The body sentence "Table 1 shows ..." is not a caption: exactly one table
    assert len(tables) == 1
    t = tables[0]
    assert t["id"] == "tbl_p1_1_table_1"
    assert t["caption"].startswith("Table 1: Accuracy")
    assert t["extraction_method"] == "find_tables"
    assert "Model" in t["markdown"] and "91.2" in t["markdown"] and "Col_" not in t["markdown"]
    x0, y0, x1, y1 = t["bbox"]
    assert x1 > x0 and y1 > y0 and y0 >= 140  # real region below the caption


def _make_booktabs_pdf(path):
    """Booktabs table (three horizontal rules, no vertical lines), duplicate headers, and a
    body sentence ending in "Table 2." plus a hyphenated paragraph."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 80), "Table 1: Results of the compared models", fontsize=10)
    for y in (90, 108, 160):
        page.draw_line((72, y), (400, y))
    rows = [["Model", "Acc", "Acc"], ["Ours", "91.2", "90.0"], ["BERT", "85.1", "84.0"], ["GPT", "80.3", "79.9"]]
    ys = [103, 123, 138, 153]
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            page.insert_text((80 + c * 110, ys[r]), val, fontsize=10)
    page.insert_text((72, 300), "The improvement over the strong baseline is reported in Table 2.", fontsize=10)
    page.insert_text((72, 330), "We evaluate the multi-", fontsize=10)
    page.insert_text((72, 342), "modal pipeline on twenty scientific papers in total.", fontsize=10)
    doc.save(path)
    doc.close()


def test_booktabs_table_region_and_body_sentence(tmp_path):
    pdf = tmp_path / "booktabs.pdf"
    _make_booktabs_pdf(str(pdf))
    tables = TableExtractor.extract_from_pdf(str(pdf), str(tmp_path / "tables"))
    assert [t["id"] for t in tables] == ["tbl_p1_1_table_1"]  # "... in Table 2." is not a caption
    t = tables[0]
    assert t["extraction_method"] == "rule_region"
    assert t["row_count"] == 3 and t["col_count"] == 3
    assert "Acc (2)" in t["markdown"] and "90.0" in t["markdown"]  # duplicate header kept addressable


def test_text_excludes_table_and_caption_and_dehyphenates(tmp_path):
    from src.stage1_extraction.text_extractor import TextExtractor
    pdf = tmp_path / "booktabs.pdf"
    _make_booktabs_pdf(str(pdf))
    t = TableExtractor.extract_from_pdf(str(pdf), str(tmp_path / "tables"))[0]
    exclude = {1: [{"bbox": t["bbox"], "kind": "table"}, {"bbox": t["caption_bbox"], "kind": "caption"}]}
    text = " ".join(b["content"] for b in TextExtractor.extract_from_pdf(str(pdf), exclude_regions=exclude))
    assert "91.2" not in text and "Results of the compared" not in text
    assert "multimodal pipeline" in text
