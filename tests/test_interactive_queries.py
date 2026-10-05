import os
import io
import json
import tempfile
import pytest
from evaluate_multi_papers import load_queries
from src.utils.report_renderer import ReportRenderer
from src.models.pipeline_trace import DocumentPipelineTrace, QueryPipelineTrace

def test_load_queries_custom_json():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump([
            {"query_id": "custom_1", "question": "What is the batch size?", "expected_modality": "text"},
            {"query_id": "custom_2", "question": "What is Table 1 reporting?", "expected_modality": "table"}
        ], f)
        temp_path = f.name

    try:
        queries = load_queries(custom_query_file=temp_path)
        assert "_universal_queries" in queries
        q_ids = [q["query_id"] for q in queries["_universal_queries"]]
        assert "custom_1" in q_ids
        assert "custom_2" in q_ids
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

def test_load_queries_custom_csv():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8") as f:
        f.write("query_id,question,expected_modality\n")
        f.write("q_csv_1,What optimizer was used?,text\n")
        f.write("q_csv_2,What is shown in Figure 3?,image\n")
        temp_path = f.name

    try:
        queries = load_queries(custom_query_file=temp_path)
        assert "_universal_queries" in queries
        q_ids = [q["query_id"] for q in queries["_universal_queries"]]
        assert "q_csv_1" in q_ids
        assert "q_csv_2" in q_ids
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

def test_load_queries_custom_txt():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("# Comment line\n")
        f.write("What are the main results?\n")
        f.write("Explain the ablation study\n")
        temp_path = f.name

    try:
        queries = load_queries(custom_query_file=temp_path)
        assert "_universal_queries" in queries
        questions = [q["question"] for q in queries["_universal_queries"]]
        assert "What are the main results?" in questions
        assert "Explain the ablation study" in questions
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

def test_report_renderer_cost_tooltip():
    trace = DocumentPipelineTrace(
        doc_id="test_doc_cost",
        source_file="test.pdf",
        timestamp="2026-09-29 12:00:00",
        extraction_summary={"text": 10, "tables": 2, "images": 1},
        queries=[
            QueryPipelineTrace(
                query_id="q1",
                question="What is the score?",
                answer="The score is 95% [tbl_1].",
                metrics={"grounding_rate": "100%"}
            )
        ],
        cost_summary={
            "total_cost_usd": 0.00456,
            "total_tokens": 12500,
            "total_api_calls": 3,
            "prompt_tokens": 10000,
            "completion_tokens": 2500,
            "by_stage": {
                "Stage 3 Reasoning": {"cost_usd": 0.00300, "api_calls": 2, "total_tokens": 8000},
                "Stage 4 Audit": {"cost_usd": 0.00156, "api_calls": 1, "total_tokens": 4500}
            },
            "by_model": {
                "z-ai/glm-5.3-flash": {"cost_usd": 0.00300, "api_calls": 2, "total_tokens": 8000},
                "google/gemini-3.8-flash": {"cost_usd": 0.00156, "api_calls": 1, "total_tokens": 4500}
            }
        }
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        report_path = os.path.join(tmp_dir, "report.html")
        ReportRenderer.render_html_report(trace, report_path)

        assert os.path.exists(report_path)
        with open(report_path, "r", encoding="utf-8") as f:
            html_text = f.read()

        # Verify cost tooltip classes and contents exist
        assert "cost-kpi-card" in html_text
        assert "cost-tooltip" in html_text
        assert "Stage 3 Reasoning" in html_text
        assert "Stage 4 Audit" in html_text
        assert "z-ai/glm-5.3-flash" in html_text
        assert "google/gemini-3.8-flash" in html_text
        assert "$0.00456" in html_text
        assert "Prompt Tokens" in html_text
        assert "10,000" in html_text

def test_load_queries_custom_cli_list():
    queries = load_queries(custom_queries_list=["What are the training details?", "Is there an ablation study?"])
    assert "_universal_queries" in queries
    q_texts = [q["question"] for q in queries["_universal_queries"]]
    assert "What are the training details?" in q_texts
    assert "Is there an ablation study?" in q_texts

def test_cost_tracker_per_query_attribution():
    from src.utils.cost_tracker import CostTracker
    tracker = CostTracker()
    tracker.log_call(
        "z-ai/glm-5.3-flash",
        {"prompt_tokens": 1000, "completion_tokens": 200},
        stage_name="Stage 3 Batch Reasoning",
        query_ids=["q1", "q2"]
    )
    detailed = tracker.get_detailed_breakdown()
    assert "by_query" in detailed
    assert "q1" in detailed["by_query"]
    assert "q2" in detailed["by_query"]
    assert detailed["by_query"]["q1"]["api_calls"] == 1
    assert detailed["by_query"]["q2"]["api_calls"] == 1
    assert detailed["by_query"]["q1"]["total_tokens"] == 600
    assert detailed["by_query"]["q2"]["total_tokens"] == 600

def test_query_cost_pill_rendering():
    trace = DocumentPipelineTrace(
        doc_id="test_doc_pill",
        source_file="test.pdf",
        timestamp="2026-09-29 12:00:00",
        extraction_summary={"text": 5, "tables": 1, "images": 0},
        queries=[
            QueryPipelineTrace(
                query_id="q1",
                question="What is the score?",
                answer="The score is 95%.",
                metrics={"grounding_rate": "100%", "query_cost": "$0.00045", "query_tokens": "1,200"}
            )
        ]
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        report_path = os.path.join(tmp_dir, "report.html")
        ReportRenderer.render_html_report(trace, report_path)
        with open(report_path, "r", encoding="utf-8") as f:
            html = f.read()
        assert "badge-cost" in html
        assert "$0.00045" in html
        assert "1,200 tok" in html
