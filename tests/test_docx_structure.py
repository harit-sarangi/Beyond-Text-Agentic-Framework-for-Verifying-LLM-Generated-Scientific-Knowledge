"""DOCX extraction on a synthetic paper: reading-order caption matching, merged headers,
header logos, references/appendix, and native Word charts."""
import io

import docx
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.packuri import PackURI
from docx.opc.part import Part
from docx.oxml import parse_xml
from docx.shared import Inches
from PIL import Image

from src.stage1_extraction.docx_extractor import DocxExtractor

CHART_XML = b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"
              xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <c:chart>
    <c:title><c:tx><c:rich><a:p><a:r><a:t>Accuracy by model</a:t></a:r></a:p></c:rich></c:tx></c:title>
    <c:plotArea><c:barChart><c:ser>
      <c:tx><c:strRef><c:strCache><c:pt idx="0"><c:v>Accuracy</c:v></c:pt></c:strCache></c:strRef></c:tx>
      <c:cat><c:strRef><c:strCache><c:pt idx="0"><c:v>Ours</c:v></c:pt><c:pt idx="1"><c:v>BERT</c:v></c:pt></c:strCache></c:strRef></c:cat>
      <c:val><c:numRef><c:numCache><c:pt idx="0"><c:v>91.2</c:v></c:pt><c:pt idx="1"><c:v>85.1</c:v></c:pt></c:numCache></c:numRef></c:val>
    </c:ser></c:barChart></c:plotArea>
  </c:chart>
</c:chartSpace>"""


def _png(color):
    buf = io.BytesIO()
    Image.new("RGB", (400, 300), color).save(buf, "PNG")
    buf.seek(0)
    return buf


def _make_docx(path):
    d = docx.Document()
    d.sections[0].header.paragraphs[0].add_run().add_picture(_png("gray"), width=Inches(1))  # logo
    d.add_paragraph("As shown in Table 2 and Figure 2, our method is the most accurate of all systems.")
    d.add_paragraph("Table 1: Accuracy of the compared models")
    t = d.add_table(rows=4, cols=4)
    t.cell(0, 0).text = "Model"
    t.cell(0, 1).merge(t.cell(0, 2)).text = "Accuracy"
    t.cell(0, 3).text = "F1"
    for r, row in enumerate([["", "Acc", "Acc", ""], ["Ours", "91.2", "90.0", "0.70"], ["BERT", "85.1", "84.0", "0.65"]], 1):
        for c, v in enumerate(row):
            if v:
                t.cell(r, c).text = v
    lt = d.add_table(rows=2, cols=2)  # layout table directly above the next caption
    for (r, c), v in {(0, 0): "Author", (0, 1): "Affiliation", (1, 0): "J. Doe", (1, 1): "University of Somewhere"}.items():
        lt.cell(r, c).text = v
    d.add_paragraph("Table 2: Related work compared with our approach")
    t2 = d.add_table(rows=3, cols=2)
    for (r, c), v in {(0, 0): "Work", (0, 1): "Limitation addressed by this thesis",
                      (1, 0): "Smith et al. (2023)", (1, 1): "Evaluates only the textual modality and ignores tables and figures entirely",
                      (2, 0): "Lee et al. (2024)", (2, 1): "Requires gold reference answers, which are unavailable for most questions"}.items():
        t2.cell(r, c).text = v
    d.add_picture(_png("red"))
    d.add_paragraph("Figure 1: Overview of the pipeline architecture")
    # Native chart: a chart part related to the document and referenced from a paragraph
    chart_part = Part(PackURI("/word/charts/chart1.xml"),
                      "application/vnd.openxmlformats-officedocument.drawingml.chart+xml", CHART_XML, d.part.package)
    rid = d.part.relate_to(chart_part, RT.CHART)
    p = d.add_paragraph()
    p._p.append(parse_xml(
        '<w:r xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<c:chart xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
        f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" r:id="{rid}"/></w:r>'))
    d.add_paragraph("Figure 2: Accuracy of the compared models")
    d.add_heading("References", 1)
    d.add_paragraph("[1] A. Smith, B. Jones. Verification of LLMs. In Proc. ACL, pp. 1-10, 2023. doi:10.1000/xyz")
    d.add_heading("Appendix A Additional Results", 1)
    d.add_paragraph("Without the auditor, accuracy drops from 91.2 to 84.0 percent on the benchmark.")
    d.save(path)


def test_docx_reading_order_extraction(tmp_path):
    path = tmp_path / "paper.docx"
    _make_docx(str(path))
    r = DocxExtractor.extract_from_docx(str(path), str(tmp_path / "t"), str(tmp_path / "i"))

    by_caption = {t["caption"]: t for t in r["tables"]}
    t1 = by_caption["Table 1: Accuracy of the compared models"]
    assert t1["markdown"].splitlines()[0].split("|")[1:-1] == [" Model   ", " Accuracy Acc   ", " Accuracy Acc (2)   ", " F1   "]
    assert "90.0" in t1["markdown"] and "0.70" in t1["markdown"]  # numbers kept verbatim
    # The caption between the layout table and Table 2 belongs to Table 2; its long cells are kept
    t2 = by_caption["Table 2: Related work compared with our approach"]
    assert "Smith et al. (2023)" in t2["markdown"]
    assert by_caption[""]["doubtful"]  # uncaptioned layout table is flagged

    # The header logo is not a figure; figures keep their own captions
    assert [i["caption"] for i in r["images"]] == ["Figure 1: Overview of the pipeline architecture",
                                                    "Figure 2: Accuracy of the compared models"]
    chart = r["images"][1]
    assert chart["extraction_method"] == "docx_native_chart"
    assert chart["parsed_vision"]["numerical_data"] == ["Accuracy: Ours=91.2, BERT=85.1"]
    assert all(i["bbox"] is None for i in r["images"] + r["tables"])  # Word has no page geometry

    text = " ".join(b["content"] for b in r["text"])
    assert "Table 1: Accuracy" not in text  # attached captions are not duplicated as text
    assert "Verification of LLMs" not in text  # bibliography removed
    assert "Without the auditor" in text  # appendix after the bibliography kept
