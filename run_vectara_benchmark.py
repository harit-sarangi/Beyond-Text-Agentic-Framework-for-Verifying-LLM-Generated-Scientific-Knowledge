"""
run_vectara_benchmark.py — Dedicated Stress-Test Benchmark Runner for Vectara open_ragbench (arXiv).

Executes the full agentic verification pipeline:
  Stage 1: Multimodal Extraction Engine
  Stage 3: Reasoning Agent (Dense Vector Store Retrieval)
  Stage 4: Consistency Audit & Inter-evidence Conflict Loop
  Stage 2: Comprehensive Evaluation against Vectara Author Golden Answers
"""

import os
import sys
import time
import json
import logging
import argparse
from datetime import datetime
from typing import Dict, List, Any, Optional
from src.datasets.vectara_adapter import VectaraAdapter
from src.stage1_extraction.extractor import ModalityExtractorEngine
from src.stage3_reasoning.reasoning_agent import ReasoningAgent
from src.stage4_consistency.consistency_agent import ConsistencyAuditor
from src.stage2_evaluation.evaluator import Stage2Evaluator
from src.utils.cost_tracker import tracker
from src.utils.logging_config import setup_logging
from generate_master_report import generate_master_dashboard

logger = logging.getLogger(__name__)

def run_vectara_benchmark(
    sample_size: int = 3,
    target_docs: Optional[List[str]] = None,
    download_pdfs: bool = True,
    queries_file: str = "data/benchmark_queries_vectara.json",
    pdf_dir: str = "data/raw_inputs/vectara",
    reports_base_dir: str = "reports/Stage_2_Reports",
    max_retries: int = 2
):
    setup_logging()
    logger.info("Initializing Vectara open_ragbench stress test benchmark...")

    adapter = VectaraAdapter()
    adapter.load_metadata()

    # 1. Determine target documents
    if target_docs:
        selected_docs = target_docs
    else:
        ranked = adapter.get_multimodal_documents(min_queries=5)
        selected_docs = [d["doc_id"] for d in ranked[:sample_size]]

    print(f"\n================================================================================")
    print(f" VECTARA open_ragbench MULTIMODAL STRESS TEST ({len(selected_docs)} Papers)")
    print(f"================================================================================")
    for idx, doc_id in enumerate(selected_docs, 1):
        print(f"  {idx}. arXiv ID: {doc_id}")

    # 2. Download PDFs if requested
    if download_pdfs:
        print(f"\nVerifying / Downloading source PDFs into {pdf_dir}...")
        for doc_id in selected_docs:
            adapter.download_paper_pdf(doc_id, output_dir=pdf_dir)

    # 3. Export benchmark queries with golden answers
    adapter.export_benchmark_queries(doc_ids=selected_docs, output_path=queries_file)
    with open(queries_file, "r", encoding="utf-8") as f:
        all_queries = json.load(f)

    # Group queries by document ID
    queries_by_doc = {}
    for q in all_queries:
        did = q.get("doc_id")
        if did not in queries_by_doc:
            queries_by_doc[did] = []
        queries_by_doc[did].append(q)

    # 4. Initialize pipeline components
    print("\nInitializing Pipeline Stages...")
    extractor = ModalityExtractorEngine()
    reasoning_agent = ReasoningAgent()
    auditor = ConsistencyAuditor()

    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(reports_base_dir, f"Vectara_Run_{run_timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    benchmark_records = []

    # 5. Process each document
    for doc_idx, doc_id in enumerate(selected_docs, 1):
        pdf_path = os.path.join(pdf_dir, f"{doc_id}.pdf")
        if not os.path.exists(pdf_path):
            print(f"\n[SKIP] PDF not found for {doc_id} at {pdf_path}")
            continue

        print(f"\n--------------------------------------------------------------------------------")
        print(f" [{doc_idx}/{len(selected_docs)}] Processing: {doc_id}")
        print(f"--------------------------------------------------------------------------------")

        tracker.reset()
        t0 = time.time()

        # STAGE 1: Multimodal Extraction
        print(f"  -> Stage 1: Multimodal Extraction Engine...")
        manifest = extractor.process_file(pdf_path)
        manifest_path = manifest.get("manifest_path") or os.path.join("data/extracted_modalities", doc_id, "extracted_manifest.json")
        if not os.path.exists(manifest_path):
            print(f"  [ERROR] Manifest file not found at: {manifest_path}")
            continue

        n_txt = len(manifest.get("modalities", {}).get("text", []))
        n_tbl = len(manifest.get("modalities", {}).get("tables", []))
        n_img = len(manifest.get("modalities", {}).get("images", []))
        print(f"  [Stage 1 OK] Assets Extracted -> Text: {n_txt} | Tables: {n_tbl} | Images: {n_img}")

        # Get Golden Queries for this paper
        doc_queries = queries_by_doc.get(doc_id, [])
        print(f"  -> Evaluating {len(doc_queries)} Vectara queries with Golden Truth Targets...")

        feedback = None
        final_audit_status = "FAIL"
        candidate_res = None
        audit_res = None

        # STAGE 3 & 4: Reasoning & Consistency Audit Loop
        for attempt in range(1, max_retries + 1):
            print(f"  -> Attempt {attempt}: Stage 3 Agentic Reasoning (Vector Retrieval)...")
            try:
                candidate_res = reasoning_agent.run_multi_query(
                    queries=doc_queries,
                    manifest_path=manifest_path,
                    feedback=feedback
                )

                print(f"  -> Attempt {attempt}: Stage 4 Consistency Audit...")
                audit_res = auditor.audit_batch(candidate_res, manifest_path)
                status = audit_res.get("overall_status", "FAIL")

                if status == "PASS":
                    final_audit_status = "PASS"
                    print(f"  [Stage 4 OK] Audit PASSED on attempt {attempt}!")
                    break
                else:
                    conflicts = audit_res.get("contradictions_found", [])
                    print(f"  [Stage 4 RETRY] Contradictions: {len(conflicts)} | Sending feedback to Stage 3...")
                    feedback = audit_res

            except Exception as e:
                logger.error("Error in reasoning/audit loop: %s", e)
                break

        # STAGE 2: Evaluation & Rich Report Generation
        print(f"  -> Stage 2: Grounding, Reference-Based & Reference-Free Evaluation...")
        stage2_evaluator = Stage2Evaluator(base_report_dir=run_dir)
        doc_eval_dir = os.path.join(run_dir, f"eval_{doc_id}")

        if candidate_res and candidate_res.get("batch_responses"):
            stage2_summary = stage2_evaluator.evaluate_document(
                doc_id=doc_id,
                batch_responses=candidate_res.get("batch_responses", []),
                query_metadata=doc_queries,
                manifest_path=manifest_path,
                audit_results=audit_res
            )

            cost_info = tracker.get_summary()
            elapsed = time.time() - t0

            sp = stage2_summary.get("spatial_localization", {})
            m = stage2_summary.get("modality_verification", {})
            rb = stage2_summary.get("reference_based_evaluation", {})
            rf = stage2_summary.get("reference_free_evaluation", {})

            prec = sp.get("retrieval_precision", 0.0)
            mod_acc = m.get("accuracy_rate", 0.0)
            align = rf.get("avg_evidence_alignment", 0.0)
            tok_f1 = rb.get("track_2_token_f1", {}).get("f1_score", "N/A")

            print(f"  [Stage 2 OK] Precision: {prec:.1f}% | Modality Acc: {mod_acc:.1f}% | Golden Token F1: {tok_f1} | Time: {elapsed:.1f}s")
            print(f"  [Trace Report] Generated -> {os.path.join(doc_eval_dir, 'report.html')}")

            benchmark_records.append({
                "doc_id": doc_id,
                "audit_status": final_audit_status,
                "precision": prec,
                "modality_acc": mod_acc,
                "alignment": align,
                "token_f1": tok_f1,
                "cost_usd": cost_info.get("total_cost_usd", 0.0),
                "time_sec": round(elapsed, 1)
            })

    # 6. Regenerate Master Dashboard
    print(f"\n================================================================================")
    print(f" Updating Master Evaluation Dashboard...")
    print(f"================================================================================")
    master_report_dir = os.path.join("reports/Master_Reports", f"Master_Report_{run_timestamp}")
    os.makedirs(master_report_dir, exist_ok=True)
    ts_html = os.path.join(master_report_dir, "master_evaluation_dashboard.html")
    ts_log = os.path.join(master_report_dir, "master_benchmark_report.log")
    root_html = "reports/Master_Reports/master_evaluation_dashboard.html"
    root_log = "reports/Master_Reports/master_benchmark_report.log"

    # Generate timestamped run report (reflecting this Vectara run)
    generate_master_dashboard(
        reports_dir=run_dir,
        output_html=ts_html,
        output_log=ts_log
    )

    # Also update global master dashboard (reflecting full corpus across all runs)
    generate_master_dashboard(
        reports_dir=reports_base_dir,
        output_html=root_html,
        output_log=root_log
    )

    print(f"\n[OK] Vectara Benchmark Run Complete!")
    print(f"     Run-Specific Dashboard: {ts_html}")
    print(f"     Global Corpus Dashboard: {root_html}\n")

def main():
    parser = argparse.ArgumentParser(description="Run Vectara open_ragbench stress test benchmark")
    parser.add_argument("--sample", type=int, default=2, help="Number of multimodal papers to test")
    parser.add_argument("--doc-id", nargs="+", help="Specific arXiv document ID(s) to benchmark")
    parser.add_argument("--no-download", action="store_true", help="Skip downloading PDFs")
    parser.add_argument("--max-retries", type=int, default=2, help="Max Stage 4 audit retries")
    args = parser.parse_args()

    run_vectara_benchmark(
        sample_size=args.sample,
        target_docs=args.doc_id,
        download_pdfs=not args.no_download,
        max_retries=args.max_retries
    )

if __name__ == "__main__":
    main()

