"""MCP servers tested through the protocol: each test starts the server as its own process (stdio)
and calls tools with the MCP client, as an MCP host would. No API calls (data tools are local;
the pipeline server is only listed). The end-to-end pipeline check (MCP run = CLI run) needs
cached LLM answers and is opt-in: RUN_MCP_E2E=1."""
import asyncio
import json
import os

import pytest

from mcp_servers.run_via_mcp import call, list_tools

DOC = "docbench_17_N19-1421"
HAS_DOC = os.path.exists(os.path.join("data", "extracted_modalities", DOC, "extracted_manifest.json"))


def test_config_files_point_to_the_servers():
    for path in (".mcp.json", os.path.join("mcp_servers", "config.json")):
        cfg = json.load(open(path, encoding="utf-8"))["mcpServers"]
        args = [" ".join(v.get("args", [])) for v in cfg.values()]
        assert any("mcp_servers.data_server" in a for a in args) and any("mcp_servers.pipeline_server" in a for a in args)


def test_both_servers_start_and_list_typed_tools():
    tools = asyncio.run(list_tools())
    data = {t["name"]: t for t in tools["data"]}
    pipe = {t["name"]: t for t in tools["pipeline"]}
    assert {"list_documents", "get_document_overview", "search_evidence", "get_evidence", "get_page_text",
            "count_term", "check_citations", "get_text_blocks", "view_evidence", "view_page"} <= set(data)
    assert {"extract_document", "answer_questions", "verify_answer", "evaluate_answers", "run_full_pipeline"} <= set(pipe)
    assert pipe["answer_questions"]["arguments"] == ["doc_id", "questions", "reasoner_mode", "reasoning_model"]
    assert {"vision_model", "reasoning_model", "auditor_model", "answer_judge_model", "visual_support_model",
            "cmci_model"} <= set(pipe["run_full_pipeline"]["arguments"])         # every model role is an option
    assert "offset" in data["get_text_blocks"]["arguments"]           # paged, no whole-manifest dumps


@pytest.mark.skipif(not HAS_DOC, reason="DocBench extraction not available")
def test_data_tools_through_mcp():
    docs = asyncio.run(call("data", "list_documents"))
    assert DOC in docs
    ov = asyncio.run(call("data", "get_document_overview", doc_id=DOC))
    assert ov["n_pages"] == 10 and ov["n_tables_extracted"] >= 5
    page = asyncio.run(call("data", "get_text_blocks", doc_id=DOC, page=7, limit=3))
    assert page["returned"] <= 3 and page["total"] > 3
    chk = asyncio.run(call("data", "check_citations", doc_id=DOC,
                           answer="Human accuracy is 88.9% [txt_p7_b81]. It is 99.9% [txt_p99_b1]."))
    flags = [c["flags"] for c in chk["claims"]]
    assert "invalid_citation" in flags[-1] and "invalid_citation" not in flags[0]
    img = asyncio.run(call("data", "view_evidence", doc_id=DOC, evidence_id="tbl_p4_1_table_1"))
    assert img["images"][0]["mime_type"] == "image/png" and len(img["images"][0]["base64"]) > 1000
    assert "error" in asyncio.run(call("data", "view_evidence", doc_id=DOC, evidence_id="txt_p1_b1"))
    assert asyncio.run(call("data", "view_page", doc_id=DOC, page=4))["images"]
    missing = asyncio.run(call("data", "get_document_overview", doc_id="no_such_doc"))
    assert "error" in missing


@pytest.mark.skipif(os.environ.get("RUN_MCP_E2E") != "1" or not HAS_DOC, reason="opt-in: RUN_MCP_E2E=1 (uses cached LLM answers)")
def test_full_pipeline_through_mcp_matches_cli_defaults():
    out = asyncio.run(call("pipeline", "run_full_pipeline",
                           file_path=os.path.join("data", "raw_inputs", "docbench", f"{DOC}.pdf")))
    assert out["status"] == "COMPLETE"
    assert out["config"]["reasoner_mode"] == "routed" and out["config"]["judge_tool_budget"] == 0
    assert out["cost"]["billed_usd"] == 0.0           # everything from the cache
