"""
MCP Data Server: Exposes extracted document modalities as pluggable MCP Resources.

This server makes the pipeline's data layer accessible via standardized URIs,
enabling any MCP-compatible AI host to read document manifests, tables, images,
and benchmark queries without hardcoded file paths.

Usage:
    python -m mcp_servers.data_server  (runs via stdio transport)
"""
import os
import sys
import json
import glob
import logging
from typing import Optional

# Ensure project root is in sys.path and cwd is project root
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

mcp = FastMCP("DataServer")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_EXTRACTED = os.environ.get("EXTRACTED_DIR", "data/extracted_modalities")
BENCHMARK_QUERIES = os.environ.get("BENCHMARK_QUERIES", "data/benchmark_queries.json")
VECTARA_QUERIES = os.environ.get("VECTARA_QUERIES", "data/benchmark_queries_vectara.json")


# ---------------------------------------------------------------------------
# Resources & Tools: Document Manifests
# ---------------------------------------------------------------------------
@mcp.resource("manifest://{doc_id}")
@mcp.tool()
def get_manifest(doc_id: str) -> str:
    """Read the full extracted manifest (metadata, text, tables, images) for a document."""
    path = os.path.join(BASE_EXTRACTED, doc_id, "extracted_manifest.json")
    if not os.path.exists(path):
        return json.dumps({"error": f"Manifest not found for doc_id={doc_id}", "path": path})
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


@mcp.resource("manifest://{doc_id}/tables")
@mcp.tool()
def get_tables(doc_id: str) -> str:
    """Read only the table modalities (markdown format, rows, columns, bbox) from a document manifest."""
    manifest = json.loads(get_manifest(doc_id))
    if "error" in manifest:
        return json.dumps(manifest)
    tables = manifest.get("modalities", {}).get("tables", [])
    return json.dumps(tables, indent=2)


@mcp.resource("manifest://{doc_id}/images")
@mcp.tool()
def get_images(doc_id: str) -> str:
    """Read only the image modalities (asset paths, page numbers, captions) from a document manifest."""
    manifest = json.loads(get_manifest(doc_id))
    if "error" in manifest:
        return json.dumps(manifest)
    images = manifest.get("modalities", {}).get("images", [])
    return json.dumps(images, indent=2)


@mcp.resource("manifest://{doc_id}/text")
@mcp.tool()
def get_text_blocks(doc_id: str) -> str:
    """Read only the text block modalities from a document manifest."""
    manifest = json.loads(get_manifest(doc_id))
    if "error" in manifest:
        return json.dumps(manifest)
    text = manifest.get("modalities", {}).get("text", [])
    return json.dumps(text, indent=2)


# ---------------------------------------------------------------------------
# Resources & Tools: Available Documents Listing
# ---------------------------------------------------------------------------
@mcp.resource("documents://list")
@mcp.tool()
def list_documents() -> str:
    """List all extracted document IDs available in the data store."""
    if not os.path.exists(BASE_EXTRACTED):
        return json.dumps([])
    doc_ids = [
        d for d in os.listdir(BASE_EXTRACTED)
        if os.path.isdir(os.path.join(BASE_EXTRACTED, d))
        and os.path.exists(os.path.join(BASE_EXTRACTED, d, "extracted_manifest.json"))
    ]
    return json.dumps(sorted(doc_ids), indent=2)


# ---------------------------------------------------------------------------
# Resources & Tools: Benchmark Queries
# ---------------------------------------------------------------------------
@mcp.resource("queries://benchmark")
@mcp.tool()
def get_benchmark_queries() -> str:
    """Read the main benchmark queries file."""
    if not os.path.exists(BENCHMARK_QUERIES):
        return json.dumps({"error": "Benchmark queries file not found", "path": BENCHMARK_QUERIES})
    with open(BENCHMARK_QUERIES, "r", encoding="utf-8") as f:
        return f.read()


@mcp.resource("queries://vectara")
@mcp.tool()
def get_vectara_queries() -> str:
    """Read the Vectara benchmark queries file."""
    if not os.path.exists(VECTARA_QUERIES):
        return json.dumps({"error": "Vectara queries file not found", "path": VECTARA_QUERIES})
    with open(VECTARA_QUERIES, "r", encoding="utf-8") as f:
        return f.read()


@mcp.resource("queries://{doc_id}")
@mcp.tool()
def get_queries_for_doc(doc_id: str) -> str:
    """Get benchmark queries for a specific document ID."""
    queries = []
    # Check main benchmark queries
    if os.path.exists(BENCHMARK_QUERIES):
        with open(BENCHMARK_QUERIES, "r", encoding="utf-8") as f:
            data = json.load(f)
            if doc_id in data:
                queries.extend(data[doc_id] if isinstance(data[doc_id], list) else [data[doc_id]])
    # Check Vectara queries
    if os.path.exists(VECTARA_QUERIES):
        with open(VECTARA_QUERIES, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                queries.extend([q for q in data if q.get("doc_id") == doc_id])
    return json.dumps(queries, indent=2)


# ---------------------------------------------------------------------------
# Resources & Tools: Evaluation Reports
# ---------------------------------------------------------------------------
@mcp.resource("reports://{doc_id}")
@mcp.tool()
def get_evaluation_report(doc_id: str) -> str:
    """Read the evaluation summary for a processed document."""
    # Search across all Stage_2_Reports subdirectories
    pattern = os.path.join("reports", "Stage_2_Reports", "**", f"eval_{doc_id}", "eval_summary.json")
    matches = glob.glob(pattern, recursive=True)
    if not matches:
        return json.dumps({"error": f"No evaluation report found for {doc_id}"})
    # Return the most recent
    matches.sort(key=os.path.getmtime, reverse=True)
    with open(matches[0], "r", encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    mcp.run(transport="stdio")
