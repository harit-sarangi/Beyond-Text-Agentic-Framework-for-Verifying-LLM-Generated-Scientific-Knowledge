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
def run_full_pipeline(file_path: str, queries_json: Optional[str] = None, audit_mode: str = "llm", max_retries: int = 2) -> str:
    """Run the complete pipeline: Extract -> Reason -> Audit (with feedback retries) -> Evaluate.

    Uses the same pipeline core as the CLI and the Streamlit UI, so results are comparable.

    Args:
        file_path: Absolute path to the PDF or DOCX file.
        queries_json: Optional JSON list of queries ({"query_id", "question", ...}). If omitted,
            the document's benchmark queries are used, else the universal queries.
        audit_mode: "llm" (one-shot judge), "agentic" (per-answer judge with tools) or "none" (no judge; ablation).
        max_retries: Maximum reasoning attempts when the audit fails.

    Returns:
        JSON string with run status, audit history and the evaluation summary.
    """
    try:
        from src.pipeline_core import ensure_manifest, resolve_doc_queries, run_document
        from src.stage3_reasoning.reasoning_agent import ReasoningAgent
        from src.stage4_consistency.consistency_agent import ConsistencyAuditor
        from src.stage2_evaluation.evaluator import Stage2Evaluator

        if not os.path.exists(file_path):
            return json.dumps({"error": f"File not found: {file_path}", "status": "FAILED"})

        doc_id, manifest_path = ensure_manifest(file_path, log=logger.info)
        if queries_json:
            queries = json.loads(queries_json)
        else:
            from evaluate_multi_papers import load_queries
            queries = resolve_doc_queries(doc_id, load_queries())

        reasoner = ReasoningAgent()
        if audit_mode == "agentic":
            from src.stage4_consistency.agentic_judge import AgenticJudge
            auditor = AgenticJudge()
        else:
            auditor = ConsistencyAuditor() if audit_mode == "llm" else None
        run = run_document(
            doc_id=doc_id,
            manifest_path=manifest_path,
            queries=queries,
            reasoning_agent=reasoner,
            evaluator=Stage2Evaluator(),
            auditor=auditor,
            audit_mode=audit_mode,
            max_retries=max_retries,
            log=logger.info,
            models_used={"reasoning_model": reasoner.model_name,
                         "auditor_model": auditor.model_name if auditor else None},
        )
        return json.dumps({
            "status": "COMPLETE" if run.summary else "PIPELINE_FAILED",
            "doc_id": doc_id,
            "audit_mode": audit_mode,
            "audit_status": run.status,
            "attempts": run.attempts,
            "audit_history": run.audit_history,
            "error": run.error,
            "evaluation": run.summary,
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
