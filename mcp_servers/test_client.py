"""
Interactive MCP Test Script: Tests DataServer resources and PipelineServer tools.
Run with: python mcp_servers/test_client.py
"""
import sys
import os
import json
import asyncio

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_data_server_resources():
    print("=" * 65)
    print("1. TESTING MCP DATA SERVER RESOURCES")
    print("=" * 65)
    
    from mcp_servers.data_server import (
        list_documents,
        get_tables,
        get_manifest,
        get_queries_for_doc
    )
    
    # Test 1: documents://list
    print("\n[Resource: documents://list]")
    doc_list_json = list_documents()
    docs = json.loads(doc_list_json)
    print(f"-> Found {len(docs)} extracted documents in data store:")
    for d in docs[:5]:
        print(f"   * {d}")
    if len(docs) > 5:
        print(f"   ... and {len(docs) - 5} more.")
        
    # Test 2: manifest://{doc_id}/tables
    if docs:
        sample_doc = docs[0]
        print(f"\n[Resource: manifest://{sample_doc}/tables]")
        tables_json = get_tables(sample_doc)
        tables = json.loads(tables_json)
        print(f"-> Extracted {len(tables)} tables for {sample_doc}")
        if tables:
            first_tbl = tables[0]
            print(f"   Table ID: {first_tbl.get('id')}, Page: {first_tbl.get('page')}")
            caption = first_tbl.get('caption', 'N/A')
            print(f"   Caption: {caption[:60]}...")
            
        # Test 3: queries://{doc_id}
        sample_with_queries = "2412.10243v3" if "2412.10243v3" in docs else docs[0]
        print(f"\n[Resource: queries://{sample_with_queries}]")
        queries_json = get_queries_for_doc(sample_with_queries)
        queries = json.loads(queries_json)
        print(f"-> Found {len(queries)} benchmark queries for {sample_with_queries}")
        if queries:
            print(f"   Sample Question: {queries[0].get('question', 'N/A')[:80]}...")

    print("\n[OK] DataServer Resources verified successfully!")

def test_pipeline_server_tools():
    print("\n" + "=" * 65)
    print("2. TESTING MCP PIPELINE SERVER TOOLS")
    print("=" * 65)
    
    from mcp_servers.pipeline_server import mcp as pipeline_mcp
    
    print("\nListing all registered tools from PipelineServer:")
    tools = asyncio.run(pipeline_mcp.list_tools())
    for t in tools:
        print(f"   [Tool] {t.name}()")
        print(f"          Description: {t.description}")

    print("\n[OK] PipelineServer Tools verified successfully!")

if __name__ == "__main__":
    test_data_server_resources()
    test_pipeline_server_tools()
    print("\n" + "=" * 65)
    print("ALL MCP SERVERS, RESOURCES & TOOLS VERIFIED SUCCESSFULLY!")
    print("=" * 65)

