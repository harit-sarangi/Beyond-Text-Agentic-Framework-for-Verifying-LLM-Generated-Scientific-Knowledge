"""
Agentic MCP Runner: Invokes individual pipeline stages or complete verification via MCP.

Individual Stage Commands:
    # Stage 1: Modality Extraction (PDF/DOCX -> Tables, Images, Text)
    python mcp_servers/run_via_mcp.py --stage1 data/raw_inputs/vectara/2412.10243v3.pdf

    # Stage 3: Reasoning (Answers queries with multimodal citations)
    python mcp_servers/run_via_mcp.py --stage3 2412.10243v3

    # Stage 4: Consistency Audit (Audits candidate answers against raw tables/figures)
    python mcp_servers/run_via_mcp.py --stage4 2412.10243v3

    # Stage 2: Evaluation & Metrics (Computes grounding, NLI faithfulness, CMCI, F1)
    python mcp_servers/run_via_mcp.py --stage2 2412.10243v3

Full Pipeline & Resource Commands:
    python mcp_servers/run_via_mcp.py --file data/raw_inputs/vectara/2412.10243v3.pdf
    python mcp_servers/run_via_mcp.py --list-docs
    python mcp_servers/run_via_mcp.py --read-tables 2412.10243v3
    python mcp_servers/run_via_mcp.py --read-images 2412.10243v3
    python mcp_servers/run_via_mcp.py --read-queries 2412.10243v3
    python mcp_servers/run_via_mcp.py --read-report 2412.10243v3
"""
import sys
import os
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def list_documents_resource():
    print("=" * 65)
    print("QUERYING MCP RESOURCE: documents://list")
    print("=" * 65)
    from mcp_servers.data_server import list_documents
    raw_res = list_documents()
    docs = json.loads(raw_res)
    print(f"-> Found {len(docs)} documents registered in MCP data store:")
    for idx, d in enumerate(docs, 1):
        print(f"   {idx:2d}. {d}")

def read_tables_resource(doc_id: str):
    print("=" * 65)
    print(f"QUERYING MCP RESOURCE: manifest://{doc_id}/tables")
    print("=" * 65)
    from mcp_servers.data_server import get_tables
    raw_res = get_tables(doc_id)
    tables = json.loads(raw_res)
    if isinstance(tables, dict) and "error" in tables:
        print(f"-> Error: {tables['error']}")
        return
    print(f"-> Retrieved {len(tables)} tables via MCP Resource:")
    for idx, t in enumerate(tables, 1):
        caption = t.get("caption") or "No caption"
        print(f"   {idx}. ID: {t.get('id')} | Page: {t.get('page', 'N/A')} | Caption: {caption[:70]}")

def read_images_resource(doc_id: str):
    print("=" * 65)
    print(f"QUERYING MCP RESOURCE: manifest://{doc_id}/images")
    print("=" * 65)
    from mcp_servers.data_server import get_images
    raw_res = get_images(doc_id)
    images = json.loads(raw_res)
    if isinstance(images, dict) and "error" in images:
        print(f"-> Error: {images['error']}")
        return
    print(f"-> Retrieved {len(images)} figure/image assets via MCP Resource:")
    for idx, img in enumerate(images, 1):
        caption = img.get("caption") or "No caption"
        print(f"   {idx}. ID: {img.get('id')} | Page: {img.get('page', 'N/A')} | Caption: {caption[:70]}")

def read_queries_resource(doc_id: str):
    print("=" * 65)
    print(f"QUERYING MCP RESOURCE: queries://{doc_id}")
    print("=" * 65)
    from mcp_servers.data_server import get_queries_for_doc
    raw_res = get_queries_for_doc(doc_id)
    queries = json.loads(raw_res)
    print(f"-> Retrieved {len(queries)} benchmark queries via MCP Resource:")
    for idx, q in enumerate(queries, 1):
        q_text = q.get("question") if isinstance(q, dict) else str(q)
        exp_mod = q.get("expected_modality", "N/A") if isinstance(q, dict) else "N/A"
        print(f"   {idx:2d}. [Expected: {exp_mod.upper()}] {q_text[:75]}...")

def read_report_resource(doc_id: str):
    print("=" * 65)
    print(f"QUERYING MCP RESOURCE: reports://{doc_id}")
    print("=" * 65)
    from mcp_servers.data_server import get_evaluation_report
    raw_res = get_evaluation_report(doc_id)
    report = json.loads(raw_res)
    if "error" in report:
        print(f"-> Error: {report['error']}")
        return
    print(f"-> Document ID: {report.get('doc_id')}")
    print(f"   Evaluation Mode: {report.get('mode')}")
    print(f"   Timestamp: {report.get('evaluated_at')}")

    spatial = report.get("spatial_localization", {})
    mod = report.get("modality_verification", {})
    rf = report.get("reference_free_evaluation", {})

    print("\n--- Verified Metric Summary ---")
    print(f"   • Citation Validity:   {spatial.get('retrieval_precision', 0):.1f}%")
    print(f"   • Grounded Citations:  {spatial.get('grounded_citations', 0)} / {spatial.get('total_citations', 0)}")
    print(f"   • Modality Accuracy:   {mod.get('accuracy_rate', 0):.1f}%")
    print(f"   • Evidence Alignment:  {rf.get('avg_evidence_alignment', 0):.1f}%")
    print(f"   • NLI Faithfulness:    {rf.get('avg_faithfulness', 0):.1f}%")
    print(f"   • Citation F1:         {rf.get('avg_citation_f1', 0):.1f}%")
    print(f"   • CMCI Conflict Index: {'N/A' if rf.get('avg_cmci') is None else format(rf['avg_cmci'], '.1f') + '%'}")

# ---------------------------------------------------------------------------
# Stage 1: Modality Extraction
# ---------------------------------------------------------------------------
def run_stage1_tool(file_path: str):
    print("=" * 65)
    print(f"CALLING MCP TOOL: extract_document('{file_path}') [STAGE 1]")
    print("=" * 65)
    from mcp_servers.pipeline_server import extract_document
    raw_res = extract_document(file_path)
    result = json.loads(raw_res)
    if result.get("status") == "SUCCESS":
        print("[OK] Stage 1 extraction tool completed:")
        print(f"   • Document ID:   {result.get('doc_id')}")
        print(f"   • Manifest:      {result.get('manifest_path')}")
        print(f"   • Text Blocks:   {result.get('text_blocks')}")
        print(f"   • Tables:        {result.get('tables')}")
        print(f"   • Images:        {result.get('images')}")
    else:
        print(f"[FAILED] Extraction tool error: {result}")

# ---------------------------------------------------------------------------
# Stage 3: Multi-modal Reasoning
# ---------------------------------------------------------------------------
def run_stage3_tool(doc_id: str):
    print("=" * 65)
    print(f"CALLING MCP TOOL: reason_over_evidence() [STAGE 3] FOR '{doc_id}'")
    print("=" * 65)
    from mcp_servers.data_server import get_manifest, get_queries_for_doc
    from mcp_servers.pipeline_server import reason_over_evidence

    manifest_path = os.path.join("data/extracted_modalities", doc_id, "extracted_manifest.json")
    if not os.path.exists(manifest_path):
        print(f"Error: Manifest not found for {doc_id} at {manifest_path}")
        return

    queries_json = get_queries_for_doc(doc_id)
    queries = json.loads(queries_json)
    if not queries:
        queries = [{"query_id": "q1", "question": "What primary methodology and numerical results are reported in tables or text?"}]
        queries_json = json.dumps(queries)

    print(f"-> Dispatched {len(queries)} query(ies) to Stage 3 Reasoning MCP tool...")
    raw_res = reason_over_evidence(manifest_path, queries_json)
    result = json.loads(raw_res)

    if result.get("status") == "SUCCESS":
        print(f"[OK] Stage 3 reasoning completed (Model: {result.get('model_used')}):")
        for idx, resp in enumerate(result.get("batch_responses", []), 1):
            print(f"\n   [{idx}] Query: {resp.get('query_id')}")
            print(f"       Reasoning: {resp.get('reasoning_trajectory', 'N/A')[:90]}...")
            print(f"       Answer:    {resp.get('answer', 'N/A')[:110]}...")
    else:
        print(f"[FAILED] Stage 3 error: {result}")

# ---------------------------------------------------------------------------
# Stage 4: Consistency Audit
# ---------------------------------------------------------------------------
def run_stage4_tool(doc_id: str):
    print("=" * 65)
    print(f"CALLING MCP TOOL: audit_consistency() [STAGE 4] FOR '{doc_id}'")
    print("=" * 65)
    from mcp_servers.data_server import get_queries_for_doc
    from mcp_servers.pipeline_server import reason_over_evidence, audit_consistency

    manifest_path = os.path.join("data/extracted_modalities", doc_id, "extracted_manifest.json")
    if not os.path.exists(manifest_path):
        print(f"Error: Manifest not found for {doc_id}")
        return

    queries_json = get_queries_for_doc(doc_id)
    queries = json.loads(queries_json) or [{"query_id": "q1", "question": "Summarize key table findings."}]

    # Run reasoning first to have candidate to audit
    print("-> Obtaining candidate answer to audit...")
    raw_reason = reason_over_evidence(manifest_path, json.dumps(queries[:2]))
    candidate = {"batch_responses": json.loads(raw_reason).get("batch_responses", [])}

    print("-> Calling Stage 4 Audit MCP tool with candidate answer...")
    raw_audit = audit_consistency(json.dumps(candidate), manifest_path)
    audit_res = json.loads(raw_audit)

    print(f"\n[OK] Stage 4 Audit completed:")
    print(f"   • Overall Status: {audit_res.get('overall_status', 'UNKNOWN')}")
    print(f"   • Contradictions: {audit_res.get('contradictions_found', [])}")
    print(f"   • Ungrounded:     {audit_res.get('ungrounded_claims', [])}")
    print(f"   • Conflicts:      {len(audit_res.get('evidence_conflicts', []))} detected")

# ---------------------------------------------------------------------------
# Stage 2: Evaluation & Metrics
# ---------------------------------------------------------------------------
def run_stage2_tool(doc_id: str):
    print("=" * 65)
    print(f"CALLING MCP TOOL: evaluate_document() [STAGE 2] FOR '{doc_id}'")
    print("=" * 65)
    from mcp_servers.data_server import get_queries_for_doc
    from mcp_servers.pipeline_server import reason_over_evidence, evaluate_document

    manifest_path = os.path.join("data/extracted_modalities", doc_id, "extracted_manifest.json")
    if not os.path.exists(manifest_path):
        print(f"Error: Manifest not found for {doc_id}")
        return

    queries_json = get_queries_for_doc(doc_id)
    queries = json.loads(queries_json) or [{"query_id": "q1", "question": "What is the primary method?"}]

    # Run quick reasoning to evaluate
    print("-> Sourcing candidate synthesis...")
    raw_reason = reason_over_evidence(manifest_path, json.dumps(queries[:2]))
    responses = json.loads(raw_reason).get("batch_responses", [])

    print("-> Calling Stage 2 Evaluator MCP tool...")
    raw_eval = evaluate_document(
        doc_id=doc_id,
        batch_responses_json=json.dumps(responses),
        query_metadata_json=json.dumps(queries[:2]),
        manifest_path=manifest_path
    )
    eval_res = json.loads(raw_eval)

    spatial = eval_res.get("spatial_localization", {})
    mod = eval_res.get("modality_verification", {})
    rf = eval_res.get("reference_free_evaluation", {})

    print(f"\n[OK] Stage 2 Evaluation completed:")
    print(f"   • Citation Validity:   {spatial.get('retrieval_precision', 0):.1f}%")
    print(f"   • Modality Accuracy:   {mod.get('accuracy_rate', 0):.1f}%")
    print(f"   • Evidence Alignment:  {rf.get('avg_evidence_alignment', 0):.1f}%")
    print(f"   • NLI Faithfulness:    {rf.get('avg_faithfulness', 0):.1f}%")
    print(f"   • Citation F1:         {rf.get('avg_citation_f1', 0):.1f}%")
    print(f"   • CMCI Conflict Index: {'N/A' if rf.get('avg_cmci') is None else format(rf['avg_cmci'], '.1f') + '%'}")

def run_download_tool(sample_count: int):
    print("=" * 65)
    print(f"CALLING MCP TOOL: download_vectara_papers(sample_count={sample_count})")
    print("=" * 65)
    from mcp_servers.pipeline_server import download_vectara_papers
    raw_res = download_vectara_papers(sample_count=sample_count)
    result = json.loads(raw_res)
    if result.get("status") == "SUCCESS":
        print(f"\n[OK] Ingested {result.get('papers_downloaded')} benchmark papers:")
        for p in result.get("papers", []):
            print(f"   * {p['doc_id']} -> {p['pdf_path']}")
    else:
        print(f"\n[FAILED] Download failed: {result}")

def run_pipeline_tool(file_path: str):
    print("=" * 65)
    print(f"CALLING MCP TOOL: run_full_pipeline('{file_path}')")
    print("=" * 65)
    from mcp_servers.pipeline_server import run_full_pipeline
    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        return
    print("-> Executing 4-stage verification pipeline via MCP...")
    raw_res = run_full_pipeline(file_path)
    result = json.loads(raw_res)
    if result.get("status") == "COMPLETE":
        print("\n[OK] Full pipeline MCP execution completed successfully!")
        print(f"Document ID: {result.get('doc_id')}")
        print(f"Audit Status: {result.get('audit_status')}")

        eval_data = result.get("evaluation", {})
        spatial = eval_data.get("spatial_localization", {})
        mod = eval_data.get("modality_verification", {})
        rf = eval_data.get("reference_free_evaluation", {})

        print("\n--- Verified Evaluation Metrics ---")
        print(f"  • Citation Validity:   {spatial.get('retrieval_precision', 0):.1f}%")
        print(f"  • Modality Accuracy:   {mod.get('accuracy_rate', 0):.1f}%")
        print(f"  • Evidence Alignment:  {rf.get('avg_evidence_alignment', 0):.1f}%")
        print(f"  • NLI Faithfulness:    {rf.get('avg_faithfulness', 0):.1f}%")
        print(f"  • Citation F1:         {rf.get('avg_citation_f1', 0):.1f}%")
        print(f"  • CMCI Conflict Index: {'N/A' if rf.get('avg_cmci') is None else format(rf['avg_cmci'], '.1f') + '%'}")
    else:
        print(f"\n[FAILED] Pipeline MCP tool returned error: {result}")

def main():
    parser = argparse.ArgumentParser(description="Run Agentic Framework tasks via MCP")
    parser.add_argument("--stage1", type=str, help="Run Stage 1 Extraction MCP tool on a PDF/DOCX file")
    parser.add_argument("--stage3", type=str, help="Run Stage 3 Reasoning MCP tool for a document ID")
    parser.add_argument("--stage4", type=str, help="Run Stage 4 Consistency Audit MCP tool for a document ID")
    parser.add_argument("--stage2", type=str, help="Run Stage 2 Evaluation MCP tool for a document ID")
    parser.add_argument("--file", type=str, help="Run full pipeline MCP tool on a PDF/DOCX file")
    parser.add_argument("--download-vectara", type=int, help="Run download_vectara_papers MCP tool")
    parser.add_argument("--list-docs", action="store_true", help="Query documents://list MCP resource")
    parser.add_argument("--read-tables", type=str, help="Query manifest://{doc_id}/tables MCP resource")
    parser.add_argument("--read-images", type=str, help="Query manifest://{doc_id}/images MCP resource")
    parser.add_argument("--read-queries", type=str, help="Query queries://{doc_id} MCP resource")
    parser.add_argument("--read-report", type=str, help="Query reports://{doc_id} MCP resource")

    args = parser.parse_args()

    if args.stage1:
        run_stage1_tool(args.stage1)
    elif args.stage3:
        run_stage3_tool(args.stage3)
    elif args.stage4:
        run_stage4_tool(args.stage4)
    elif args.stage2:
        run_stage2_tool(args.stage2)
    elif args.file:
        run_pipeline_tool(args.file)
    elif args.download_vectara:
        run_download_tool(args.download_vectara)
    elif args.list_docs:
        list_documents_resource()
    elif args.read_tables:
        read_tables_resource(args.read_tables)
    elif args.read_images:
        read_images_resource(args.read_images)
    elif args.read_queries:
        read_queries_resource(args.read_queries)
    elif args.read_report:
        read_report_resource(args.read_report)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
