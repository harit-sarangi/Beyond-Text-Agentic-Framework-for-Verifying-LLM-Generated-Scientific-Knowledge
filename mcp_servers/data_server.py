"""
MCP data server ("thesis-data"): read-only access to extracted papers, without API cost.

The tools are the same ones the pipeline's own agents use (src/stage3_reasoning/document_tools.py,
src/stage4_consistency/judge_tools.py), so an external agent (Claude Desktop, Claude Code, any MCP
host) sees a paper exactly as the answering agent and the judge do: evidence items with stable IDs
(txt_p3_b12, tbl_p5_1_table_2, img_p6_1_figure_4) that can be cited and checked.

All tools take typed arguments and return structured results (dicts/lists). Large results are paged.

    python -m mcp_servers.data_server        (stdio transport)
"""
import glob
import json
import os
import sys
from functools import lru_cache
from typing import Optional

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from fastmcp import FastMCP  # noqa: E402

mcp = FastMCP(
    "DataServer",
    instructions=(
        "Read-only access to scientific papers extracted by the thesis pipeline. Start with list_documents, "
        "then get_document_overview. Evidence items have IDs (txt_..., tbl_..., img_...) that answers cite; "
        "use search_evidence / get_evidence to read them and check_citations to verify an answer's citations."),
)

BASE_EXTRACTED = os.environ.get("EXTRACTED_DIR", "data/extracted_modalities")
MAX_PAGE_SIZE = 100


def _manifest_path(doc_id: str) -> str:
    return os.path.join(BASE_EXTRACTED, doc_id, "extracted_manifest.json")


def _require(doc_id: str) -> Optional[dict]:
    if not os.path.exists(_manifest_path(doc_id)):
        return {"error": f"No extracted document '{doc_id}'. Call list_documents for the available IDs."}
    return None


@lru_cache(maxsize=32)
def _tools(doc_id: str):
    from src.stage3_reasoning.document_tools import DocumentTools
    return DocumentTools(_manifest_path(doc_id))


@lru_cache(maxsize=32)
def _manifest(doc_id: str) -> dict:
    with open(_manifest_path(doc_id), encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ documents
@mcp.tool()
def list_documents() -> list[str]:
    """IDs of all extracted documents."""
    if not os.path.isdir(BASE_EXTRACTED):
        return []
    return sorted(d for d in os.listdir(BASE_EXTRACTED) if os.path.exists(_manifest_path(d)))


@mcp.tool()
def get_document_overview(doc_id: str) -> dict:
    """Size of a document (pages, words, text blocks, tables, figures), its first-page header blocks
    (title, authors, affiliations) and its section headings."""
    if (err := _require(doc_id)):
        return err
    t = _tools(doc_id)
    return {"doc_id": doc_id, **t.document_stats(), "sections": t.list_sections()["sections"]}


@mcp.tool()
def get_text_blocks(doc_id: str, page: Optional[int] = None, offset: int = 0, limit: int = 50) -> dict:
    """Extracted text blocks (with evidence IDs), optionally of one page; paged with offset/limit (max 100)."""
    if (err := _require(doc_id)):
        return err
    blocks = _manifest(doc_id).get("modalities", {}).get("text", [])
    if page is not None:
        blocks = [b for b in blocks if int(b.get("page") or 0) == page]
    limit = max(1, min(limit, MAX_PAGE_SIZE))
    sel = blocks[offset:offset + limit]
    return {"doc_id": doc_id, "total": len(blocks), "offset": offset, "returned": len(sel),
            "blocks": [{"evidence_id": b["id"], "page": b.get("page"), "content": b.get("content", "")} for b in sel]}


@mcp.tool()
def get_tables(doc_id: str, page: Optional[int] = None) -> dict:
    """Extracted tables: evidence ID, page, caption and the table as Markdown."""
    if (err := _require(doc_id)):
        return err
    tables = _manifest(doc_id).get("modalities", {}).get("tables", [])
    if page is not None:
        tables = [t for t in tables if int(t.get("page") or 0) == page]
    return {"doc_id": doc_id, "tables": [{"evidence_id": t["id"], "page": t.get("page"), "caption": t.get("caption", ""),
                                          "rows": t.get("row_count"), "columns": t.get("col_count"),
                                          "markdown": t.get("markdown", "")} for t in tables]}


@mcp.tool()
def get_figures(doc_id: str, page: Optional[int] = None) -> dict:
    """Extracted figures: evidence ID, page, caption, image file and the vision model's description."""
    if (err := _require(doc_id)):
        return err
    images = _manifest(doc_id).get("modalities", {}).get("images", [])
    if page is not None:
        images = [i for i in images if int(i.get("page") or 0) == page]
    return {"doc_id": doc_id, "figures": [{"evidence_id": i["id"], "page": i.get("page"), "caption": i.get("caption", ""),
                                           "image_path": i.get("image_path"), "description": i.get("parsed_vision")}
                                          for i in images]}


# ------------------------------------------------------------------ evidence tools (as used by the agents)
@mcp.tool()
def search_evidence(doc_id: str, query: str, k: int = 5) -> dict:
    """The k evidence items (text blocks, tables, figure descriptions) most relevant to a query."""
    if (err := _require(doc_id)):
        return err
    return {"doc_id": doc_id, "results": _tools(doc_id).search_evidence(query, k)}


@mcp.tool()
def get_evidence(doc_id: str, evidence_id: str) -> dict:
    """Full content of one evidence item; closest valid IDs if it does not exist."""
    if (err := _require(doc_id)):
        return err
    return _tools(doc_id).get_evidence(evidence_id)


@mcp.tool()
def get_page_text(doc_id: str, page: int) -> dict:
    """The text blocks of one page (1-based), with evidence IDs."""
    if (err := _require(doc_id)):
        return err
    return _tools(doc_id).get_page_text(page)


@mcp.tool()
def view_evidence(doc_id: str, evidence_id: str):
    """The original IMAGE of a figure (img_...) or table (tbl_...), for the calling model to look at
    (the pipeline's agents see the same image). No API cost here."""
    if (err := _require(doc_id)):
        return err
    from fastmcp.utilities.types import Image
    from src.utils import vision
    png = vision.evidence_image(_manifest(doc_id), _manifest_path(doc_id), evidence_id)
    if png is None:
        return {"evidence_id": evidence_id, "error": "no image for this ID (text is read with get_evidence)"}
    return Image(data=png, format="png")


@mcp.tool()
def view_page(doc_id: str, page: int):
    """A whole page (1-based) rendered as an IMAGE, e.g. for a table or figure without an evidence ID."""
    if (err := _require(doc_id)):
        return err
    from fastmcp.utilities.types import Image
    from src.utils import vision
    png = vision.page_image(_tools(doc_id).pdf_path, page)
    if png is None:
        return {"page": page, "error": "page not available (not a PDF or out of range)"}
    return Image(data=png, format="png")


@mcp.tool()
def count_term(doc_id: str, term: str) -> dict:
    """How often a word or phrase occurs in the paper (whole word, case-insensitive), per page."""
    if (err := _require(doc_id)):
        return err
    return _tools(doc_id).count_term(term)


@mcp.tool()
def check_citations(doc_id: str, answer: str) -> dict:
    """Exact checks of an answer that cites evidence IDs in brackets, claim by claim: do the cited IDs
    exist (closest valid IDs if not), are the claim's numbers in the cited evidence, does the cited
    evidence entail or contradict the claim (local NLI model). No LLM call, no API cost."""
    if (err := _require(doc_id)):
        return err
    claims = _tools(doc_id).analyse_answer(answer)
    return {"doc_id": doc_id, "claims": [{k: c.get(k) for k in ("index", "text", "cited_ids", "flags", "invalid_citations",
                                                                "numbers_not_in_cited_evidence", "nli")} for c in claims],
            "flagged_claims": sum(1 for c in claims if c.get("flags"))}


# ------------------------------------------------------------------ questions and reports
@mcp.tool()
def get_queries_for_doc(doc_id: str) -> list[dict]:
    """Benchmark questions for a document (Vectara, ORKG EMPIRE, DocBench, custom), with gold answers where available."""
    from evaluate_multi_papers import load_queries
    from src.pipeline_core import resolve_doc_queries
    bank = load_queries()
    return resolve_doc_queries(doc_id, bank) if doc_id in bank else []


@mcp.tool()
def get_evaluation_report(doc_id: str, run: Optional[str] = None) -> dict:
    """Evaluation summary of a processed document: the latest run, or the given run folder name."""
    pattern = os.path.join("reports", "Stage_2_Reports", run or "*", f"eval_{doc_id}", "eval_summary.json")
    matches = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    if not matches:
        return {"error": f"No evaluation report for {doc_id}" + (f" in {run}" if run else "")}
    with open(matches[0], encoding="utf-8") as f:
        summary = json.load(f)
    summary["report_path"] = os.path.dirname(matches[0])
    return summary


# ------------------------------------------------------------------ resources (for hosts that browse resources)
@mcp.resource("documents://list")
def documents_resource() -> str:
    return json.dumps(list_documents())


@mcp.resource("manifest://{doc_id}")
def manifest_resource(doc_id: str) -> str:
    if _require(doc_id):
        return json.dumps(_require(doc_id))
    with open(_manifest_path(doc_id), encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    mcp.run(transport="stdio", show_banner=False)
