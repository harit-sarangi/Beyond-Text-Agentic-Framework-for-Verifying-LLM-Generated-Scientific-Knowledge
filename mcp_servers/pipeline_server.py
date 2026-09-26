"""
MCP Pipeline Server: Exposes evaluation pipeline stages as callable MCP Tools.

This server wraps the core pipeline stages (extraction, reasoning, auditing,
evaluation) as standardized MCP tools that any AI agent can invoke.

Usage:
    python -m mcp_servers.pipeline_server  (runs via stdio transport)
"""
import os
import sys
import json
import logging
from typing import Optional

# Add project root to path for imports and set working directory
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

try:
    from fastmcp import FastMCP
except ImportError:
    raise ImportError(
        "fastmcp is required for MCP servers. Install it with: pip install fastmcp"
    )

logger = logging.getLogger(__name__)

mcp = FastMCP("PipelineServer")


# ---------------------------------------------------------------------------
# Tool: Stage 1 — Document Extraction
# ---------------------------------------------------------------------------
@mcp.tool()
def extract_document(file_path: str) -> str:
    """Stage 1: Extract text, tables, and images from a PDF or DOCX document.
    
    Args:
        file_path: Absolute path to the PDF or DOCX file to process.
        
    Returns:
        JSON string with extraction results including doc_id and manifest path.
    """
    try:
        from src.stage1_extraction.extractor import ModalityExtractorEngine
        
        if not os.path.exists(file_path):
            return json.dumps({"error": f"File not found: {file_path}"})
        
        extractor = ModalityExtractorEngine()
        manifest = extractor.process_file(file_path)
        doc_id = manifest.get("doc_id", "unknown")
        manifest_path = os.path.join("data/extracted_modalities", doc_id, "extracted_manifest.json")
        
        return json.dumps({
            "status": "SUCCESS",
            "doc_id": doc_id,
            "manifest_path": manifest_path,
            "text_blocks": len(manifest["modalities"].get("text", [])),
            "tables": len(manifest["modalities"].get("tables", [])),
            "images": len(manifest["modalities"].get("images", []))
        }, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e), "status": "FAILED"})


# ---------------------------------------------------------------------------
# Tool: Stage 3 — Reasoning
# ---------------------------------------------------------------------------
@mcp.tool()
def reason_over_evidence(manifest_path: str, queries_json: str) -> str:
    """Stage 3: Run multi-query reasoning over document evidence.
    
    Args:
        manifest_path: Path to the extracted manifest JSON file.
        queries_json: JSON string of query list, each with 'query_id' and 'question' keys.
        
    Returns:
        JSON string with reasoning results for all queries.
    """
    try:
        from src.stage3_reasoning.reasoning_agent import ReasoningAgent
        
        queries = json.loads(queries_json)
        agent = ReasoningAgent()
        result = agent.run_multi_query(queries, manifest_path)
        
        return json.dumps({
            "status": "SUCCESS",
            "doc_id": result.get("doc_id"),
            "model_used": result.get("model_used"),
            "response_count": len(result.get("batch_responses", [])),
            "batch_responses": result.get("batch_responses", [])
        }, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e), "status": "FAILED"})


# ---------------------------------------------------------------------------
# Tool: Stage 4 — Consistency Audit
# ---------------------------------------------------------------------------
@mcp.tool()
def audit_consistency(candidate_json: str, manifest_path: str) -> str:
    """Stage 4: Audit candidate answers for consistency with document evidence.
    
    Args:
        candidate_json: JSON string of candidate result with 'batch_responses' key.
        manifest_path: Path to the extracted manifest JSON file.
        
    Returns:
        JSON string with audit results including pass/fail status.
    """
    try:
        from src.stage4_consistency.consistency_agent import ConsistencyAuditor
        
        candidate = json.loads(candidate_json)
        auditor = ConsistencyAuditor()
        result = auditor.audit_batch(candidate, manifest_path)
        
        return json.dumps(result, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e), "status": "FAILED"})


# ---------------------------------------------------------------------------
# Tool: Stage 2 — Evaluation & Metrics
# ---------------------------------------------------------------------------
@mcp.tool()
def evaluate_document(
    doc_id: str,
    batch_responses_json: str,
    query_metadata_json: str,
    manifest_path: str,
    audit_results_json: Optional[str] = None
) -> str:
    """Stage 2: Run full evaluation with grounding, modality verification, and metrics.
    
    Args:
        doc_id: The document identifier.
        batch_responses_json: JSON string of batch responses from Stage 3.
        query_metadata_json: JSON string of query metadata.
        manifest_path: Path to the extracted manifest JSON file.
        audit_results_json: Optional JSON string of audit results from Stage 4.
        
    Returns:
        JSON string with evaluation summary including all metrics.
    """
    try:
        from src.stage2_evaluation.evaluator import Stage2Evaluator
        
        batch_responses = json.loads(batch_responses_json)
        query_metadata = json.loads(query_metadata_json)
        audit_results = json.loads(audit_results_json) if audit_results_json else None
        
        evaluator = Stage2Evaluator()
        result = evaluator.evaluate_document(
            doc_id=doc_id,
            batch_responses=batch_responses,
            query_metadata=query_metadata,
            manifest_path=manifest_path,
            audit_results=audit_results
        )
        
        return json.dumps(result, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e), "status": "FAILED"})


# ---------------------------------------------------------------------------
# Tool: Full Pipeline
# ---------------------------------------------------------------------------
@mcp.tool()
def run_full_pipeline(file_path: str, queries_json: Optional[str] = None) -> str:
    """Run the complete pipeline: Extract -> Reason -> Audit -> Evaluate.
    
    Args:
        file_path: Absolute path to the PDF or DOCX file.
        queries_json: Optional JSON string of specific queries. If not provided, uses universal queries.
        
    Returns:
        JSON string with complete pipeline results.
    """
    try:
        # Stage 1: Extract
        extract_result = json.loads(extract_document(file_path))
        if extract_result.get("status") != "SUCCESS":
            return json.dumps({"error": "Extraction failed", "details": extract_result})
        
        doc_id = extract_result["doc_id"]
        manifest_path = extract_result["manifest_path"]
        
        # Load queries
        if queries_json:
            queries = json.loads(queries_json)
        else:
            # Universal queries fallback
            queries = [
                {"query_id": "q1_methodology", "question": "What primary methodology, model architecture, or baseline systems are evaluated in the document?"},
                {"query_id": "q2_metrics", "question": "What key empirical metrics and numerical values are reported?"},
                {"query_id": "q3_visual", "question": "What workflows or visual trends are depicted in the figures?"},
                {"query_id": "q4_crosscheck", "question": "Are there numbers in the text that also appear in tables/figures? Do they match?"},
                {"query_id": "q5_setup", "question": "What datasets, sample sizes, or hardware configurations are used?"},
                {"query_id": "q6_limitations", "question": "What failure cases, ablation studies, or limitations are acknowledged?"}
            ]
        
        # Stage 3: Reason
        reason_result = json.loads(reason_over_evidence(manifest_path, json.dumps(queries)))
        if reason_result.get("status") != "SUCCESS":
            return json.dumps({"error": "Reasoning failed", "details": reason_result})
        
        # Stage 4: Audit
        candidate = {"batch_responses": reason_result["batch_responses"]}
        audit_result = json.loads(audit_consistency(json.dumps(candidate), manifest_path))
        
        # Stage 2: Evaluate
        eval_result = json.loads(evaluate_document(
            doc_id=doc_id,
            batch_responses_json=json.dumps(reason_result["batch_responses"]),
            query_metadata_json=json.dumps(queries),
            manifest_path=manifest_path,
            audit_results_json=json.dumps(audit_result)
        ))
        
        return json.dumps({
            "status": "COMPLETE",
            "doc_id": doc_id,
            "extraction": extract_result,
            "audit_status": audit_result.get("overall_status", "UNKNOWN"),
            "evaluation": eval_result
        }, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e), "status": "PIPELINE_FAILED"})


# ---------------------------------------------------------------------------
# Tool: Vectara Dataset Operations
# ---------------------------------------------------------------------------
@mcp.tool()
def download_vectara_papers(sample_count: int = 5) -> str:
    """Download top multimodal papers from Vectara open_ragbench dataset.
    
    Args:
        sample_count: Number of papers to download (ranked by multimodal density).
        
    Returns:
        JSON string with downloaded paper IDs and paths.
    """
    try:
        from src.datasets.vectara_adapter import VectaraAdapter
        
        adapter = VectaraAdapter()
        adapter.load_metadata()
        ranked = adapter.get_multimodal_documents(min_queries=5)
        selected = ranked[:sample_count]
        selected_ids = [d["doc_id"] for d in selected]
        
        results = []
        for doc_id in selected_ids:
            pdf_path = adapter.download_paper_pdf(doc_id)
            results.append({"doc_id": doc_id, "pdf_path": pdf_path})
        
        adapter.export_benchmark_queries(doc_ids=selected_ids)
        
        return json.dumps({
            "status": "SUCCESS",
            "papers_downloaded": len(results),
            "papers": results
        }, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e), "status": "FAILED"})


if __name__ == "__main__":
    mcp.run(transport="stdio")
