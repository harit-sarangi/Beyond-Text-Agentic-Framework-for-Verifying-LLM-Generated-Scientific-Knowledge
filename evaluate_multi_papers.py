import os
import glob
import json
import time
from datetime import datetime
from src.stage1_extraction.extractor import ModalityExtractorEngine
from src.stage3_reasoning.reasoning_agent import ReasoningAgent
from src.stage4_consistency.consistency_agent import ConsistencyAuditor
from src.stage2_evaluation.evaluator import Stage2Evaluator
from src.utils.cost_tracker import tracker
from src.utils.logging_config import setup_logging

from src.datasets.vectara_adapter import VectaraAdapter

logger = setup_logging()

def load_queries(
    query_file: str = "data/benchmark_queries.json",
    vectara_query_file: str = "data/benchmark_queries_vectara.json",
    custom_query_file: str = None,
    custom_queries_list: list = None
) -> dict:
    queries = {}
    # 1. Load custom thesis queries
    if os.path.exists(query_file):
        try:
            with open(query_file, "r", encoding="utf-8") as f:
                queries.update(json.load(f))
        except Exception as e:
            print(f"⚠️ Error reading {query_file}: {e}")

    # 2. Load Vectara author golden queries
    if os.path.exists(vectara_query_file):
        try:
            with open(vectara_query_file, "r", encoding="utf-8") as f:
                v_data = json.load(f)
                if isinstance(v_data, list):
                    for q in v_data:
                        did = q.get("doc_id")
                        if did:
                            if did not in queries:
                                queries[did] = []
                            queries[did].append(q)
                elif isinstance(v_data, dict):
                    queries.update(v_data)
        except Exception as e:
            print(f"⚠️ Error reading {vectara_query_file}: {e}")

    # 3. Load user-specified custom queries file if provided
    if custom_query_file and os.path.exists(custom_query_file):
        try:
            fname = custom_query_file.lower()
            if fname.endswith(".json"):
                with open(custom_query_file, "r", encoding="utf-8") as f:
                    c_data = json.load(f)
                if isinstance(c_data, dict):
                    for k, v in c_data.items():
                        if k in queries and isinstance(v, list) and isinstance(queries[k], list):
                            queries[k].extend(v)
                        else:
                            queries[k] = v
                elif isinstance(c_data, list):
                    if "_universal_queries" not in queries:
                        queries["_universal_queries"] = []
                    queries["_universal_queries"].extend(c_data)
            elif fname.endswith(".csv"):
                import csv
                with open(custom_query_file, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    c_queries = []
                    for idx, row in enumerate(reader, 1):
                        q_text = row.get("question") or row.get("query") or ""
                        if q_text.strip():
                            c_queries.append({
                                "query_id": row.get("query_id") or f"cli_csv_q{idx}",
                                "question": q_text.strip(),
                                "expected_modality": row.get("expected_modality", "multi"),
                                "ground_truth": row.get("ground_truth") or None
                            })
                    if "_universal_queries" not in queries:
                        queries["_universal_queries"] = []
                    queries["_universal_queries"].extend(c_queries)
            elif fname.endswith(".txt"):
                with open(custom_query_file, "r", encoding="utf-8") as f:
                    lines = [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]
                c_queries = [
                    {"query_id": f"cli_txt_q{i}", "question": l, "expected_modality": "multi"}
                    for i, l in enumerate(lines, 1)
                ]
                if "_universal_queries" not in queries:
                    queries["_universal_queries"] = []
                queries["_universal_queries"].extend(c_queries)
            print(f"✅ Loaded custom queries from {custom_query_file}")
        except Exception as e:
            print(f"⚠️ Error reading custom queries file {custom_query_file}: {e}")

    # 4. Load ad-hoc CLI query strings if passed
    if custom_queries_list:
        c_queries = [
            {"query_id": f"cli_adhoc_q{i}", "question": q_str.strip(), "expected_modality": "multi"}
            for i, q_str in enumerate(custom_queries_list, 1) if q_str and q_str.strip()
        ]
        if "_universal_queries" not in queries:
            queries["_universal_queries"] = []
        queries["_universal_queries"].extend(c_queries)
        print(f"✅ Injected {len(c_queries)} ad-hoc CLI queries")

    return queries

def run_benchmark(
    corpus_dir: str = "data/raw_inputs",
    max_retries: int = 2,
    vectara_sample: int = 0,
    target_docs: list = None,
    custom_query_file: str = None,
    custom_queries_list: list = None
):
    # If dynamic Vectara count requested, download papers and export queries automatically
    if vectara_sample > 0:
        print(f"\n[Vectara Ingestion] Dynamically sampling top {vectara_sample} multimodal papers...")
        adapter = VectaraAdapter()
        adapter.load_metadata()
        ranked = adapter.get_multimodal_documents(min_queries=5)
        selected = ranked[:vectara_sample]
        selected_ids = [d["doc_id"] for d in selected]

        vectara_pdf_dir = os.path.join(corpus_dir, "vectara")
        os.makedirs(vectara_pdf_dir, exist_ok=True)
        for doc_id in selected_ids:
            adapter.download_paper_pdf(doc_id, output_dir=vectara_pdf_dir)
        
        adapter.export_benchmark_queries(
            doc_ids=selected_ids,
            output_path="data/benchmark_queries_vectara.json"
        )
        print(f"[Vectara Ingestion OK] {len(selected_ids)} papers ready in {vectara_pdf_dir}\n")

    # Discover all physical files (both in root corpus_dir and subdirectories like vectara/)
    target_extensions = ("*.pdf", "*.docx")
    files_to_test = []
    for ext in target_extensions:
        files_to_test.extend(glob.glob(os.path.join(corpus_dir, ext)))
        files_to_test.extend(glob.glob(os.path.join(corpus_dir, "**", ext), recursive=True))

    # De-duplicate file paths and normalize
    files_to_test = sorted(list(set(os.path.abspath(f) for f in files_to_test)))

    # Optional filter by document ID
    if target_docs:
        filtered = []
        for f in files_to_test:
            fname = os.path.splitext(os.path.basename(f))[0]
            if any(td in fname for td in target_docs):
                filtered.append(f)
        files_to_test = filtered

    if not files_to_test:
        print(f"❌ No test files found in '{corpus_dir}'. Place your benchmark files there.")
        return

    reasoning_agent = ReasoningAgent()
    auditor = ConsistencyAuditor()
    extractor = ModalityExtractorEngine()

    # Create timestamped run folder structure with explicit prefixes
    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_start_time = time.time()
    run_start_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_exceptions = []
    stage2_eval_dir = os.path.join("reports", "Stage_2_Reports", f"Stage_2_Report_{run_timestamp}")
    master_report_dir = os.path.join("reports", "Master_Reports", f"Master_Report_{run_timestamp}")

    os.makedirs(stage2_eval_dir, exist_ok=True)
    os.makedirs(master_report_dir, exist_ok=True)

    run_config_data = {
        "run_timestamp": run_timestamp,
        "start_time": run_start_iso,
        "reasoning_model": reasoning_agent.model_name,
        "auditor_model": auditor.model_name,
        "max_retries": max_retries,
        "total_files": len(files_to_test),
        "query_source": "CLI Benchmark Execution",
        "exceptions": run_exceptions
    }
    with open(os.path.join(stage2_eval_dir, "run_config.json"), "w", encoding="utf-8") as f_rc:
        json.dump(run_config_data, f_rc, indent=2)

    stage2_evaluator = Stage2Evaluator(base_report_dir=stage2_eval_dir)

    query_bank = load_queries(custom_query_file=custom_query_file, custom_queries_list=custom_queries_list)
    universal_queries = query_bank.get("_universal_queries", [
        {"query_id": "q1_methodology_models", "question": "What primary methodology, model architecture, or baseline systems are evaluated in the document, and what empirical advantages are claimed?"},
        {"query_id": "q2_quantitative_metrics", "question": "What key empirical metrics, numerical values, and standard deviations are reported across the tables or text? Retain exact numerical values."},
        {"query_id": "q3_visual_trends", "question": "What workflows, visual trends, or pipeline architectures are depicted across the figures?"},
        {"query_id": "q4_multimodal_crosscheck", "question": "Identify any numbers, metrics, or claims that are stated in the narrative text and also appear in the tables or figures. Do they match exactly, or are there scoping differences?"},
        {"query_id": "q5_experimental_setup", "question": "What specific datasets, sample sizes, benchmark splits, or hardware configurations are used to generate the reported results?"},
        {"query_id": "q6_limitations_ablations", "question": "What failure cases, ablation studies, or structural limitations are acknowledged regarding the presented approach or data?"}
    ])

    print("\n" + "=" * 135)
    print(f"       STARTING BATCH MULTI-QUERY BENCHMARK EVALUATION ({len(files_to_test)} DOCUMENTS FOUND)")
    print(f"       Stage 3 Reasoner : {reasoning_agent.model_name}")
    print(f"       Stage 4 Auditor  : {auditor.model_name}")
    print(f"       Reports Root     : reports/ (Run ID: {run_timestamp})")
    print("=" * 135 + "\n")

    corpus_results = []
    benchmark_start_time = time.time()

    for idx, file_path in enumerate(files_to_test, 1):
        filename = os.path.basename(file_path)
        base_doc_id = filename.replace('.pdf', '').replace('.PDF', '').replace('.docx', '').replace('.DOCX', '')
        print(f"[{idx}/{len(files_to_test)}] Processing: {filename}")
        
        doc_start_time = time.time()
        tracker.reset()

        manifest_path = os.path.join("data/extracted_modalities", base_doc_id, "extracted_manifest.json")
        
        if os.path.exists(manifest_path):
            print(f"  ⚡ Manifest already exists at {manifest_path}. Reusing cached extraction.")
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
                doc_id = manifest.get("doc_id", base_doc_id)
            except Exception as e:
                print(f"  ⚠️ Error loading cached manifest: {e}. Re-running extraction...")
                manifest = None
        else:
            manifest = None

        if manifest is None:
            try:
                print(f"  ⚙️ Running Stage 1 Modality Extraction for {filename}...")
                manifest = extractor.process_file(file_path)
                manifest["doc_id"] = base_doc_id
                doc_id = base_doc_id
                
                os.makedirs(os.path.join("data/extracted_modalities", doc_id), exist_ok=True)
                manifest_path = os.path.join("data/extracted_modalities", doc_id, "extracted_manifest.json")
                with open(manifest_path, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, indent=2)
            except Exception as e:
                print(f"  ❌ Stage 1 Extraction Failed for {filename}: {e}\n")
                corpus_results.append({
                    "doc_id": filename,
                    "queries": 0,
                    "text_blocks": 0,
                    "tables": 0,
                    "images": 0,
                    "status": "STAGE_1_FAIL",
                    "attempts": 0,
                    "tokens": 0,
                    "cost_usd": 0.0,
                    "precision": 0.0,
                    "modality_acc": 0.0,
                    "time_sec": round(time.time() - doc_start_time, 2)
                })
                continue

        n_txt = len(manifest["modalities"].get("text", []))
        n_tbl = len(manifest["modalities"].get("tables", []))
        n_img = len(manifest["modalities"].get("images", []))

        doc_queries = query_bank.get(doc_id, universal_queries)
        print(f"  🔍 Evaluating {len(doc_queries)} queries in consolidated batch mode...")

        feedback = None
        final_status = "FAIL"
        attempts_used = 0
        stage2_summary = None

        for attempt in range(1, max_retries + 1):
            attempts_used = attempt
            try:
                print(f"  └─ Attempt {attempt}: Running Batch Reasoning (Stage 3)...")
                candidate = reasoning_agent.run_multi_query(doc_queries, manifest_path, feedback=feedback)

                print(f"  └─ Attempt {attempt}: Running Consistency Audit (Stage 4)...")
                audit = auditor.audit_batch(candidate, manifest_path)
                
                status = audit.get("overall_status", "FAIL")
                if status == "PASS":
                    final_status = "PASS"
                    print(f"  └─ Attempt {attempt}: Batch Audit PASSED ✅")

                    print(f"  └─ Running Stage 2 Grounding & Evaluation...")
                    stage2_summary = stage2_evaluator.evaluate_document(
                        doc_id=doc_id,
                        batch_responses=candidate.get("batch_responses", []),
                        query_metadata=doc_queries,
                        manifest_path=manifest_path,
                        audit_results=audit,
                        models_used={"reasoning_model": reasoning_agent.model_name, "auditor_model": auditor.model_name}
                    )
                    prec = stage2_summary['spatial_localization']['retrieval_precision']
                    mod_acc = stage2_summary['modality_verification']['accuracy_rate']
                    align = stage2_summary['reference_free_evaluation']['avg_evidence_alignment']
                    print(f"  └─ Stage 2 Complete | Precision: {prec}% | Modality Acc: {mod_acc}% | Evidence Align: {align}% ✅")
                    break
                else:
                    contradictions = audit.get("contradictions_found", [])
                    feedback_msg = str(audit.get("feedback_for_agent", "Check evidence."))[:75]
                    print(f"  └─ Attempt {attempt}: Batch Audit FAILED ⚠️ | Contradictions: {len(contradictions)} | Feedback: {feedback_msg}...")
                    feedback = audit

            except Exception as e:
                print(f"  └─ Attempt {attempt} Error: {e}")
                final_status = "ERROR"
                break

        # If audit did not pass within max_retries, still run Stage 2 evaluation to generate trace
        if stage2_summary is None and 'candidate' in locals() and candidate and candidate.get("batch_responses"):
            print("  └─ Generating Stage 2 Diagnostic Trace for unverified candidate...")
            try:
                stage2_summary = stage2_evaluator.evaluate_document(
                    doc_id=doc_id,
                    batch_responses=candidate.get("batch_responses", []),
                    query_metadata=doc_queries,
                    manifest_path=manifest_path,
                    audit_results=locals().get("audit"),
                    models_used={"reasoning_model": reasoning_agent.model_name, "auditor_model": auditor.model_name}
                )
            except Exception as e:
                print(f"  ⚠️ Stage 2 Diagnostic Trace generation failed: {e}")

        summary = tracker.get_summary()
        doc_duration = round(time.time() - doc_start_time, 2)

        retrieval_prec = stage2_summary['spatial_localization']['retrieval_precision'] if stage2_summary else 0.0
        modality_acc = stage2_summary['modality_verification']['accuracy_rate'] if stage2_summary else 0.0

        corpus_results.append({
            "doc_id": doc_id,
            "queries": len(doc_queries),
            "text_blocks": n_txt,
            "tables": n_tbl,
            "images": n_img,
            "status": final_status,
            "attempts": attempts_used,
            "tokens": summary["total_tokens"],
            "cost_usd": summary["total_cost_usd"],
            "precision": retrieval_prec,
            "modality_acc": modality_acc,
            "time_sec": doc_duration
        })
        print(f"  Completed in {doc_duration}s | Tokens: {summary['total_tokens']:,} | Cost: ${summary['total_cost_usd']:.5f}\n")

        # Record into run_history.jsonl for trend tracking
        try:
            os.makedirs("reports", exist_ok=True)
            history_record = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "run_id": run_timestamp,
                "doc_id": doc_id,
                "reasoner_model": reasoning_agent.model_name,
                "auditor_model": auditor.model_name,
                "queries_count": len(doc_queries),
                "spatial_precision": retrieval_prec,
                "modality_acc": modality_acc,
                "evidence_alignment": stage2_summary.get("reference_free_evaluation", {}).get("avg_evidence_alignment", 0.0) if stage2_summary else 0.0,
                "nli_faithfulness": stage2_summary.get("reference_free_evaluation", {}).get("avg_faithfulness", 0.0) if stage2_summary else 0.0,
                "citation_f1": stage2_summary.get("reference_free_evaluation", {}).get("avg_citation_f1", 0.0) if stage2_summary else 0.0,
                "cmci": stage2_summary.get("reference_free_evaluation", {}).get("avg_cmci", 0.0) if stage2_summary else 0.0,
                "status": final_status,
                "tokens": summary["total_tokens"],
                "cost_usd": summary["total_cost_usd"]
            }
            with open(os.path.join("reports", "run_history.jsonl"), "a", encoding="utf-8") as f_hist:
                f_hist.write(json.dumps(history_record) + "\n")
        except Exception:
            pass

    total_benchmark_time = round(time.time() - benchmark_start_time, 2)

    print("\n" + "=" * 135)
    print("                                      CORPUS BENCHMARK SUMMARY TABLE")
    print(f" Models Active -> Reasoner: {reasoning_agent.model_name} | Auditor: {auditor.model_name}")
    print(f" Run Reports Root -> reports/ (ID: {run_timestamp})")
    print("=" * 135)
    header = f"{'Document ID':<26} | {'Q Count':<7} | {'Text':<5} | {'Tbl':<4} | {'Img':<4} | {'Status':<6} | {'Precision':<10} | {'Mod-Acc':<8} | {'Tokens':<9} | {'Cost ($)':<9} | {'Time (s)':<7}"
    print(header)
    print("-" * 135)

    total_tokens_all = 0
    total_cost_all = 0.0
    passed_count = 0
    avg_prec_sum = 0.0

    for res in corpus_results:
        total_tokens_all += res["tokens"]
        total_cost_all += res["cost_usd"]
        avg_prec_sum += res["precision"]
        if res["status"] == "PASS":
            passed_count += 1

        row = (
            f"{res['doc_id'][:24]:<26} | "
            f"{res['queries']:<7} | "
            f"{res['text_blocks']:<5} | "
            f"{res['tables']:<4} | "
            f"{res['images']:<4} | "
            f"{res['status']:<6} | "
            f"{res['precision']:<9.1f}% | "
            f"{res['modality_acc']:<7.1f}% | "
            f"{res['tokens']:<9,d} | "
            f"${res['cost_usd']:<8.5f} | "
            f"{res['time_sec']:<7}"
        )
        print(row)

    print("-" * 135)
    pass_percentage = (passed_count / len(corpus_results)) * 100 if corpus_results else 0.0
    avg_precision = (avg_prec_sum / len(corpus_results)) if corpus_results else 0.0
    print(f"Summary: Pass Rate: {passed_count}/{len(corpus_results)} ({pass_percentage:.1f}%) | "
          f"Avg Spatial Precision: {avg_precision:.1f}% | "
          f"Total Tokens: {total_tokens_all:,} | "
          f"Total Cost: ${total_cost_all:.5f} | "
          f"Total Wall Time: {total_benchmark_time}s")
    print("=" * 135 + "\n")

    m, s = divmod(int(total_benchmark_time), 60)
    h, m = divmod(m, 60)
    formatted_duration = f"{h:02d}:{m:02d}:{s:02d}"

    run_config_data.update({
        "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_duration_seconds": int(total_benchmark_time),
        "total_duration_formatted": formatted_duration,
        "total_cost_usd": round(total_cost_all, 6),
        "total_tokens": total_tokens_all,
        "completed_files": len(corpus_results),
        "failed_files": len(run_exceptions),
        "exceptions": run_exceptions
    })

    try:
        with open(os.path.join(stage2_eval_dir, "run_config.json"), "w", encoding="utf-8") as f_rc:
            json.dump(run_config_data, f_rc, indent=2)
        with open(os.path.join(master_report_dir, "run_config.json"), "w", encoding="utf-8") as f_mc:
            json.dump(run_config_data, f_mc, indent=2)
    except Exception:
        pass

    # Automatically trigger master dashboard generation into the timestamped Master Reports folder
    try:
        from generate_master_report import generate_master_dashboard
        output_html = os.path.join(master_report_dir, "master_evaluation_dashboard.html")
        output_log = os.path.join(master_report_dir, "master_benchmark_report.log")
        
        # 1. Generate run-specific timestamped dashboard
        generate_master_dashboard(reports_dir=stage2_eval_dir, output_html=output_html, output_log=output_log)
        
        # 2. Also refresh the global master dashboard
        generate_master_dashboard(
            reports_dir="reports/Stage_2_Reports",
            output_html="reports/Master_Reports/master_evaluation_dashboard.html",
            output_log="reports/Master_Reports/master_benchmark_report.log"
        )
        print(f"✅ Master Evaluation Dashboard updated: {output_html}")
    except Exception as e:
        print(f"⚠️ Could not generate master dashboard automatically: {e}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Unified Multimodal Benchmark Evaluation")
    parser.add_argument("--corpus-dir", type=str, default="data/raw_inputs", help="Root corpus directory")
    parser.add_argument("--vectara-sample", type=int, default=0, help="Dynamically download and test N multimodal papers from Vectara open_ragbench")
    parser.add_argument("--doc-ids", nargs="+", default=None, help="Filter benchmark to specific document ID(s)")
    parser.add_argument("--max-retries", type=int, default=2, help="Max Stage 4 audit retries per paper")
    parser.add_argument("--queries-file", type=str, default=None, help="Path to custom query file (.json, .csv, or .txt) to evaluate")
    parser.add_argument("--custom-queries", nargs="+", default=None, help="One or more custom question strings to run directly")
    args = parser.parse_args()

    run_benchmark(
        corpus_dir=args.corpus_dir,
        max_retries=args.max_retries,
        vectara_sample=args.vectara_sample,
        target_docs=args.doc_ids,
        custom_query_file=args.queries_file,
        custom_queries_list=args.custom_queries
    )