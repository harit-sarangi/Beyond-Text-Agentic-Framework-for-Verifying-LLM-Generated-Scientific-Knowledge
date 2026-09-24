import os
import tempfile
import pytest
from src.models.pipeline_trace import (
    DocumentPipelineTrace,
    QueryPipelineTrace,
    CitationTrace,
    ResourceMatchTrace
)
from src.utils.report_renderer import ReportRenderer
from generate_master_report import generate_master_dashboard

def test_report_renderer_html_generation():
    with tempfile.TemporaryDirectory() as tmpdir:
        out_html = os.path.join(tmpdir, "test_report.html")
        out_json = tmpdir

        # Construct a realistic DocumentPipelineTrace
        trace = DocumentPipelineTrace(
            doc_id="test_paper_001",
            source_file="data/test_paper.pdf",
            timestamp="2026-09-20 18:00:00",
            extraction_summary={"text": 150, "tables": 4, "images": 3},
            queries=[
                QueryPipelineTrace(
                    query_id="q1_metric",
                    question="What was the accuracy achieved on ImageNet?",
                    reasoning_trajectory="Retrieved Table 1 from page 5. Table 1 lists 94.5% top-1 accuracy. Confirmed in paragraph 3.",
                    answer="The model achieved 94.5% top-1 accuracy [tbl_p5_1] as corroborated by text [txt_p5_2].",
                    ground_truth="The proposed architecture achieved 94.5% top-1 accuracy on ImageNet-1K.",
                    cited_evidence=[
                        CitationTrace(
                            asset_id="tbl_p5_1",
                            modality="table",
                            page=5,
                            bbox=[10.0, 20.0, 100.0, 200.0],
                            text_span="| Model | Accuracy |\n|---|---|\n| Proposed | 94.5% |",
                            status="GROUNDED"
                        ),
                        CitationTrace(
                            asset_id="txt_p5_2",
                            modality="text",
                            page=5,
                            bbox=[10.0, 220.0, 100.0, 300.0],
                            text_span="Our method sets a new benchmark at 94.5%.",
                            status="GROUNDED"
                        )
                    ],
                    resource_matching=ResourceMatchTrace(
                        expected_modality="table",
                        cited_modalities=["table", "text"],
                        expected_assets=["tbl_p5_1"],
                        cited_assets=["tbl_p5_1", "txt_p5_2"],
                        modality_match=True,
                        status="CORRECT"
                    ),
                    audit_status="PASS",
                    metrics={
                        "exact_match": 1.0,
                        "token_f1": 0.95,
                        "evidence_alignment": 92.4
                    }
                )
            ],
            aggregate_metrics={"spatial_precision": 100.0},
            cost_summary={"total_cost_usd": 0.0042}
        )

        # 1. Save pipeline trace JSON
        ReportRenderer.save_pipeline_trace(trace, out_json)
        assert os.path.exists(os.path.join(out_json, "pipeline_trace.json"))

        # 2. Render HTML report
        ReportRenderer.render_html_report(trace, out_html)
        assert os.path.exists(out_html)

        with open(out_html, "r", encoding="utf-8") as f:
            content = f.read()

        # Verify key elements
        assert "test_paper_001" in content
        assert "Q1: q1_metric" in content
        assert "Author Golden Ground Truth" in content
        assert "3-Way Provenance &amp; Resource Matching Alignment" in content or "3-Way Provenance & Resource Matching Alignment" in content
        assert "tbl_p5_1" in content
        assert "View Rendered Table Data Grid" in content
        assert "94.5%" in content

def test_master_dashboard_generation():
    with tempfile.TemporaryDirectory() as tmpdir:
        out_html = os.path.join(tmpdir, "master_dashboard.html")
        out_log = os.path.join(tmpdir, "master_log.log")

        # Run generate_master_dashboard on existing Stage_2_Reports
        generate_master_dashboard(
            reports_dir="reports/Stage_2_Reports",
            output_html=out_html,
            output_log=out_log
        )

        assert os.path.exists(out_html)
        assert os.path.exists(out_log)

        with open(out_html, "r", encoding="utf-8") as f:
            html_text = f.read()

        assert "Master Evaluation Dashboard" in html_text
        assert "Reference-Free Exploration Track" in html_text
        assert "masterTable" in html_text

