import pytest
import os
import json

def test_mcp_servers_import():
    # Verify module and server definitions import cleanly
    import mcp_servers
    from mcp_servers.data_server import mcp as data_mcp
    from mcp_servers.pipeline_server import mcp as pipeline_mcp

    assert data_mcp.name == "DataServer"
    assert pipeline_mcp.name == "PipelineServer"

def test_mcp_config_exists():
    config_path = os.path.join("mcp_servers", "config.json")
    assert os.path.exists(config_path)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    assert "mcpServers" in cfg
    assert "data-server" in cfg["mcpServers"]
    assert "pipeline-server" in cfg["mcpServers"]

def test_mcp_data_server_list_documents():
    from mcp_servers.data_server import list_documents
    doc_list_json = list_documents()
    docs = json.loads(doc_list_json)
    assert isinstance(docs, list)

