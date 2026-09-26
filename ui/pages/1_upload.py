"""Page 1: Upload & Process Documents through the pipeline."""
import streamlit as st
import os
import sys
import json
import time
import glob
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

st.set_page_config(page_title="Upload & Process", page_icon="📄", layout="wide")
st.title("📄 Upload & Process Documents")
st.caption("Upload PDF or DOCX files and execute the 4-stage multimodal verification pipeline")

# Initialize session state
if "pipeline_running" not in st.session_state:
    st.session_state.pipeline_running = False
if "pipeline_results" not in st.session_state:
    st.session_state.pipeline_results = []

raw_inputs_dir = "data/raw_inputs"
os.makedirs(raw_inputs_dir, exist_ok=True)

# Discover existing corpus files
existing_files = []
for ext in ("*.pdf", "*.docx"):
    existing_files.extend(glob.glob(os.path.join(raw_inputs_dir, ext)))
    existing_files.extend(glob.glob(os.path.join(raw_inputs_dir, "**", ext), recursive=True))
existing_files = sorted(list(set(os.path.abspath(f) for f in existing_files)))

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("Pipeline Configuration")
    max_retries = st.slider("Max Stage 4 Audit Retries", 1, 4, 2)
    vectara_count = st.number_input(
        "Vectara Papers to Ingest", 0, 20, 0,
        help="Set to 0 to skip. Set to N to download top N multimodal papers from Vectara open_ragbench."
    )
    st.markdown("---")
    st.markdown("**Active LLM Models**")
    reasoning_model = os.getenv("REASONING_LLM_MODEL", "z-ai/glm-5.3-flash")
    auditor_model = os.getenv("AUDITOR_LLM_MODEL", "google/gemini-3.8-flash")
    st.code(f"Reasoner: {reasoning_model}\nAuditor:  {auditor_model}", language="text")

# --- Layout: 2 Columns (Upload & Execution Scope) ---
col_upload, col_scope = st.columns([1, 1])

with col_upload:
    st.subheader("1. Upload New Documents")
    uploaded_files = st.file_uploader(
        "Drop PDF or DOCX files here",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        help="Upload files to save into data/raw_inputs/"
    )
    if uploaded_files:
        st.success(f"{len(uploaded_files)} file(s) ready for ingestion.")

with col_scope:
    st.subheader("2. Select Processing Scope")
    scope = st.radio(
        "Choose what to run:",
        [
            "Single Document (Fast test)",
            "Uploaded Files Only",
            "All Corpus Documents"
        ],
        index=0
    )

    selected_single_file = None
    if scope == "Single Document (Fast test)":
        if existing_files:
            file_options = {os.path.basename(f): f for f in existing_files}
            chosen_name = st.selectbox("Select document to verify:", list(file_options.keys()))
            selected_single_file = file_options[chosen_name]
        else:
            st.info("No documents in corpus yet. Upload one on the left!")

st.markdown("---")

# --- Run Button & Live Status ---
col_btn, col_info = st.columns([1, 3])
with col_btn:
    run_clicked = st.button("🚀 Run Pipeline", type="primary", use_container_width=True)

# Container for live streaming logs
log_container = st.empty()
status_container = st.container()

if run_clicked:
    st.session_state.pipeline_results = []
    
    # 1. Save uploaded files
    saved_uploaded_paths = []
    if uploaded_files:
        for uf in uploaded_files:
            target = os.path.join(raw_inputs_dir, uf.name)
            with open(target, "wb") as f:
                f.write(uf.getbuffer())
            saved_uploaded_paths.append(target)
            st.toast(f"Saved: {uf.name}", icon="💾")

    # 2. Determine target files
    if scope == "Single Document (Fast test)" and selected_single_file:
        files_to_run = [selected_single_file]
    elif scope == "Uploaded Files Only":
        files_to_run = saved_uploaded_paths
        if not files_to_run:
            st.warning("No files uploaded! Please drop a file first or select 'Single Document'.")
            st.stop()
    else:
        # Re-scan to include newly uploaded
        files_to_run = []
        for ext in ("*.pdf", "*.docx"):
            files_to_run.extend(glob.glob(os.path.join(raw_inputs_dir, ext)))
            files_to_run.extend(glob.glob(os.path.join(raw_inputs_dir, "**", ext), recursive=True))
        files_to_run = sorted(list(set(os.path.abspath(f) for f in files_to_run)))

    if not files_to_run:
        st.error("No documents found to process. Please upload a file or check data/raw_inputs/.")
        st.stop()

    # 3. Live Pipeline Execution
    with status_container:
        st.info(f"Starting pipeline on **{len(files_to_run)} document(s)**...")
        progress_bar = st.progress(0, text="Initializing components...")

        live_logs = []
        def append_log(msg: str):
            live_logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
            log_container.code("\n".join(live_logs[-12:]), language="text")

        try:
            append_log("Loading pipeline modules (ReasoningAgent, ConsistencyAuditor, ModalityExtractorEngine)...")
            from src.stage1_extraction.extractor import ModalityExtractorEngine
            from src.stage3_reasoning.reasoning_agent import ReasoningAgent
            from src.stage4_consistency.consistency_agent import ConsistencyAuditor
            from src.stage2_evaluation.evaluator import Stage2Evaluator
            from src.utils.cost_tracker import tracker
            from evaluate_multi_papers import load_queries

            reasoning_agent = ReasoningAgent()
            auditor = ConsistencyAuditor()
            extractor = ModalityExtractorEngine()

            run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            stage2_eval_dir = os.path.join("reports", "Stage_2_Reports", f"Stage_2_Report_{run_timestamp}")
            evaluator = Stage2Evaluator(base_report_dir=stage2_eval_dir)

            query_bank = load_queries()
            universal_queries = query_bank.get("_universal_queries", [
                {"query_id": "q1_methodology_models", "question": "What primary methodology, model architecture, or baseline systems are evaluated in the document?"},
                {"query_id": "q2_quantitative_metrics", "question": "What key empirical metrics, numerical values, and standard deviations are reported across the tables or text?"},
                {"query_id": "q3_visual_trends", "question": "What workflows, visual trends, or pipeline architectures are depicted across the figures?"},
                {"query_id": "q4_multimodal_crosscheck", "question": "Identify any numbers, metrics, or claims that are stated in the narrative text and also appear in the tables or figures. Do they match exactly?"},
                {"query_id": "q5_experimental_setup", "question": "What specific datasets, sample sizes, benchmark splits, or hardware configurations are used?"},
                {"query_id": "q6_limitations_ablations", "question": "What failure cases, ablation studies, or structural limitations are acknowledged?"}
            ])

            # Ingest Vectara papers if requested
            if vectara_count > 0:
                append_log(f"Sampling {vectara_count} papers from Vectara open_ragbench...")
                from src.datasets.vectara_adapter import VectaraAdapter
                adapter = VectaraAdapter()
                adapter.load_metadata()
                ranked = adapter.get_multimodal_documents(min_queries=5)
                selected = ranked[:vectara_count]
                selected_ids = [d["doc_id"] for d in selected]
                vectara_dir = os.path.join(raw_inputs_dir, "vectara")
                os.makedirs(vectara_dir, exist_ok=True)
                for did in selected_ids:
                    adapter.download_paper_pdf(did, output_dir=vectara_dir)
                adapter.export_benchmark_queries(doc_ids=selected_ids)
                append_log(f"Downloaded {len(selected_ids)} Vectara papers.")
                query_bank = load_queries()

            # Iterate through files
            total_files = len(files_to_run)
            for idx, file_path in enumerate(files_to_run, 1):
                filename = os.path.basename(file_path)
                doc_id = os.path.splitext(filename)[0]
                progress_bar.progress((idx - 1) / total_files, text=f"[{idx}/{total_files}] Processing {filename}...")

                append_log(f"--- Processing [{idx}/{total_files}]: {filename} ---")
                tracker.reset()

                # Stage 1: Extraction
                manifest_path = os.path.join("data/extracted_modalities", doc_id, "extracted_manifest.json")
                if os.path.exists(manifest_path):
                    append_log("  Stage 1: Using cached extraction manifest.")
                    with open(manifest_path, "r", encoding="utf-8") as f:
                        manifest = json.load(f)
                    doc_id = manifest.get("doc_id", doc_id)
                else:
                    append_log("  Stage 1: Extracting text, tables, images...")
                    manifest = extractor.process_file(file_path)
                    manifest["doc_id"] = doc_id
                    os.makedirs(os.path.join("data/extracted_modalities", doc_id), exist_ok=True)
                    manifest_path = os.path.join("data/extracted_modalities", doc_id, "extracted_manifest.json")
                    with open(manifest_path, "w", encoding="utf-8") as f:
                        json.dump(manifest, f, indent=2)

                doc_queries = query_bank.get(doc_id, universal_queries)
                append_log(f"  Stage 3: Running Reasoning Agent ({len(doc_queries)} queries)...")

                feedback = None
                final_status = "FAIL"
                stage2_summary = None

                for attempt in range(1, max_retries + 1):
                    append_log(f"  Attempt {attempt}/{max_retries}: Reasoning & Consistency Audit...")
                    candidate = reasoning_agent.run_multi_query(doc_queries, manifest_path, feedback=feedback)
                    audit = auditor.audit_batch(candidate, manifest_path)

                    if audit.get("overall_status") == "PASS":
                        final_status = "PASS"
                        append_log(f"  Attempt {attempt}: Audit PASSED [OK]")
                        append_log("  Stage 2: Calculating metrics, grounding & traces...")
                        stage2_summary = evaluator.evaluate_document(
                            doc_id=doc_id,
                            batch_responses=candidate.get("batch_responses", []),
                            query_metadata=doc_queries,
                            manifest_path=manifest_path,
                            audit_results=audit
                        )
                        break
                    else:
                        feedback = audit
                        append_log(f"  Attempt {attempt}: Audit FAILED (Contradictions found). Self-correcting...")

                if stage2_summary is None and 'candidate' in locals() and candidate:
                    append_log("  Generating Stage 2 diagnostic evaluation for candidate...")
                    stage2_summary = evaluator.evaluate_document(
                        doc_id=doc_id,
                        batch_responses=candidate.get("batch_responses", []),
                        query_metadata=doc_queries,
                        manifest_path=manifest_path,
                        audit_results=locals().get("audit")
                    )

                if stage2_summary:
                    prec = stage2_summary['spatial_localization']['retrieval_precision']
                    mod_acc = stage2_summary['modality_verification']['accuracy_rate']
                    align = stage2_summary['reference_free_evaluation']['avg_evidence_alignment']
                    faith = stage2_summary['reference_free_evaluation'].get('avg_faithfulness', 0.0)
                    cit_f1 = stage2_summary['reference_free_evaluation'].get('avg_citation_f1', 0.0)
                    cmci = stage2_summary['reference_free_evaluation'].get('avg_cmci', 0.0)

                    append_log(f"  Metrics: Prec={prec}% | ModAcc={mod_acc}% | Align={align}% | Faith={faith}% | CitF1={cit_f1}% | CMCI={cmci}%")

                    st.session_state.pipeline_results.append({
                        "Document ID": doc_id,
                        "Status": final_status,
                        "Spatial Precision": f"{prec:.1f}%",
                        "Modality Accuracy": f"{mod_acc:.1f}%",
                        "Evidence Alignment": f"{align:.1f}%",
                        "NLI Faithfulness": f"{faith:.1f}%",
                        "Citation F1": f"{cit_f1:.1f}%",
                        "CMCI": f"{cmci:.1f}%"
                    })

            # Refresh Master Dashboard
            try:
                from generate_master_report import generate_master_dashboard
                master_dir = os.path.join("reports", "Master_Reports", f"Master_Report_{run_timestamp}")
                generate_master_dashboard(
                    reports_dir=stage2_eval_dir,
                    output_html=os.path.join(master_dir, "master_evaluation_dashboard.html"),
                    output_log=os.path.join(master_dir, "master_benchmark_report.log")
                )
                generate_master_dashboard()
                append_log("Master Dashboard updated successfully!")
            except Exception as e:
                append_log(f"Master Dashboard refresh warning: {e}")

            progress_bar.progress(1.0, text="Pipeline Execution Complete!")
            st.success("Verification Pipeline Execution Completed!")

        except Exception as e:
            st.error(f"Pipeline Execution Error: {e}")
            append_log(f"ERROR: {e}")

# Display results table if available
if st.session_state.pipeline_results:
    st.subheader("Run Execution Results")
    import pandas as pd
    df_results = pd.DataFrame(st.session_state.pipeline_results)
    st.dataframe(df_results, use_container_width=True, hide_index=True)
    st.info("Tip: Go to **3_dashboard** in the left sidebar to view the interactive HTML report drill-downs!")
