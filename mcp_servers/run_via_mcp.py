"""
MCP client for the thesis servers: starts them as separate processes (stdio transport) and uses
them only through the MCP protocol, as any MCP host (Claude Desktop, Claude Code, an agent) would.

    python mcp_servers/run_via_mcp.py --list-tools
    python mcp_servers/run_via_mcp.py --list-docs
    python mcp_servers/run_via_mcp.py --overview docbench_17_N19-1421
    python mcp_servers/run_via_mcp.py --search docbench_17_N19-1421 "human accuracy"
    python mcp_servers/run_via_mcp.py --check docbench_17_N19-1421 "Human accuracy is 88.9% [txt_p7_b81]."
    python mcp_servers/run_via_mcp.py --ask docbench_17_N19-1421 "How many tables does the paper contain?"      (API cost)
    python mcp_servers/run_via_mcp.py --verify docbench_17_N19-1421 "QUESTION" "ANSWER with [ids]"               (API cost)
    python mcp_servers/run_via_mcp.py --file data/raw_inputs/docbench/docbench_17_N19-1421.pdf [--question Q ...] (API cost)
"""
import argparse
import asyncio
import json
import os
import sys

from fastmcp import Client
from fastmcp.client.transports import PythonStdioTransport

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVERS = {"data": os.path.join(ROOT, "mcp_servers", "data_server.py"),
           "pipeline": os.path.join(ROOT, "mcp_servers", "pipeline_server.py")}


def _transport(server: str) -> PythonStdioTransport:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1")}
    return PythonStdioTransport(SERVERS[server], cwd=ROOT, env=env, python_cmd=sys.executable)


async def call(server: str, tool: str, **arguments):
    """Calls one tool on a freshly started server process; returns the structured result."""
    async with Client(_transport(server), timeout=1800) as client:
        result = await client.call_tool(tool, arguments)
        if getattr(result, "structured_content", None) is not None:
            data = result.structured_content
            return data.get("result", data) if isinstance(data, dict) and set(data) == {"result"} else data
        texts = [c.text for c in result.content if hasattr(c, "text")]
        images = [c for c in result.content if getattr(c, "type", "") == "image"]
        if images and not texts:   # view_evidence / view_page: an image for the calling model
            return {"images": [{"mime_type": getattr(c, "mime_type", None) or c.mimeType, "base64": c.data} for c in images]}
        try:
            return json.loads(texts[0]) if len(texts) == 1 else texts
        except (json.JSONDecodeError, IndexError):
            return texts


async def list_tools() -> dict:
    out = {}
    for name in SERVERS:
        async with Client(_transport(name), timeout=300) as client:
            out[name] = [{"name": t.name, "description": (t.description or "").split("\n")[0],
                          "arguments": list((getattr(t, "input_schema", None) or {}).get("properties", {}))} for t in await client.list_tools()]
    return out


def _show(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str)[:20000])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list-tools", action="store_true")
    g.add_argument("--list-docs", action="store_true")
    g.add_argument("--overview", metavar="DOC_ID")
    g.add_argument("--search", nargs=2, metavar=("DOC_ID", "QUERY"))
    g.add_argument("--check", nargs=2, metavar=("DOC_ID", "ANSWER"))
    g.add_argument("--ask", nargs="+", metavar="DOC_ID QUESTION")
    g.add_argument("--verify", nargs=3, metavar=("DOC_ID", "QUESTION", "ANSWER"))
    g.add_argument("--file", metavar="PATH")
    ap.add_argument("--question", action="append", help="with --file: your own question (repeatable)")
    a = ap.parse_args()

    if a.list_tools:
        _show(asyncio.run(list_tools()))
    elif a.list_docs:
        _show(asyncio.run(call("data", "list_documents")))
    elif a.overview:
        _show(asyncio.run(call("data", "get_document_overview", doc_id=a.overview)))
    elif a.search:
        _show(asyncio.run(call("data", "search_evidence", doc_id=a.search[0], query=a.search[1])))
    elif a.check:
        _show(asyncio.run(call("data", "check_citations", doc_id=a.check[0], answer=a.check[1])))
    elif a.ask:
        _show(asyncio.run(call("pipeline", "answer_questions", doc_id=a.ask[0], questions=a.ask[1:])))
    elif a.verify:
        _show(asyncio.run(call("pipeline", "verify_answer", doc_id=a.verify[0], question=a.verify[1], answer=a.verify[2])))
    elif a.file:
        _show(asyncio.run(call("pipeline", "run_full_pipeline", file_path=a.file, questions=a.question)))


if __name__ == "__main__":
    main()
