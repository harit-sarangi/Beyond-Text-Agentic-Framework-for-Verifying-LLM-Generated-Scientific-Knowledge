"""Background Pipeline Runner for persistent asynchronous execution.

Allows the verification pipeline to run in a dedicated background thread,
independent of Streamlit's script lifecycle. Users can navigate across different
Streamlit pages without terminating or interrupting pipeline execution.
"""
import os
import sys
import glob
import json
import time
import logging
import threading
from datetime import datetime
from typing import Dict, Any, List, Optional

logger = logging.getLogger("doc_agent.pipeline_runner")

STATUS_FILE = "logs/pipeline_status.json"
LOG_FILE = "logs/pipeline.log"


class BackgroundPipelineRunner:
    """Manages background verification pipeline execution with thread-safe status tracking."""

    def __init__(self):
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._active_clients: list = []
        self._state: Dict[str, Any] = {
            "is_running": False,
            "is_paused": False,
            "should_stop": False,
            "progress": 0.0,
            "current_doc": "",
            "current_step": "Idle",
            "current_index": 0,
            "total_docs": 0,
            "start_time": "",
            "start_timestamp": 0.0,
            "elapsed_seconds": 0,
            "results": [],
            "logs": [],
            "error": None,
            "run_timestamp": "",
            "report_dir": "",
            "config": {}
        }
        # Try loading previous status from disk if idle
        self._load_status_from_disk()

    def _append_log(self, msg: str, step: str = None):
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{timestamp}] {msg}"
        with self._lock:
            self._state["logs"].append(formatted)
            if step:
                self._state["current_step"] = step
            # Keep last 300 logs in memory
            if len(self._state["logs"]) > 300:
                self._state["logs"] = self._state["logs"][-300:]

        # Also append to log file
        try:
            os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
        except Exception:
            pass

        self._save_status_to_disk()

    def _save_status_to_disk(self):
        try:
            os.makedirs(os.path.dirname(STATUS_FILE), exist_ok=True)
            with self._lock:
                copy_state = dict(self._state)
            with open(STATUS_FILE, "w", encoding="utf-8") as f:
                json.dump(copy_state, f, indent=2)
        except Exception as e:
            logger.debug(f"Failed to save status file: {e}")

    def _load_status_from_disk(self):
        if os.path.exists(STATUS_FILE):
            try:
                with open(STATUS_FILE, "r", encoding="utf-8") as f:
                    disk_state = json.load(f)
                    if disk_state.get("is_running"):
                        start_ts = disk_state.get("start_timestamp", 0)
                        # If process was interrupted or no thread is running
                        if start_ts and (time.time() - start_ts > 1800):
                            disk_state["is_running"] = False
                            disk_state["is_paused"] = False
                            disk_state["current_step"] = "Interrupted / Stopped"
                    self._state.update(disk_state)
            except Exception:
                pass

    def is_running(self) -> bool:
        with self._lock:
            if self._state.get("should_stop", False):
                return False
            if self._thread and self._thread.is_alive() and self._state.get("is_running", False):
                return True
        # Check disk status if thread reference is absent in this session
        self._load_status_from_disk()
        with self._lock:
            if self._state.get("should_stop", False):
                return False
            return bool(self._state.get("is_running", False))

    def register_active_client(self, client):
        with self._lock:
            if not hasattr(self, "_active_clients"):
                self._active_clients = []
            if client not in self._active_clients:
                self._active_clients.append(client)

    def unregister_active_client(self, client):
        with self._lock:
            if hasattr(self, "_active_clients") and client in self._active_clients:
                self._active_clients.remove(client)

    def _abort_active_clients(self):
        with self._lock:
            clients = list(getattr(self, "_active_clients", []))
            self._active_clients = []
        for c in clients:
            try:
                c.close()
            except Exception:
                pass

    def is_paused(self) -> bool:
        with self._lock:
            return bool(self._state.get("is_paused", False))

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            if not (self._thread and self._thread.is_alive()):
                self._load_status_from_disk()
            st = dict(self._state)
            if st.get("is_running") and st.get("start_timestamp", 0) > 0:
                st["elapsed_seconds"] = int(time.time() - st["start_timestamp"])
            return st

    def pause(self):
        with self._lock:
            if self._state.get("is_running"):
                self._state["is_paused"] = True
                self._state["current_step"] = "Paused"
        self._append_log("⏸️ Pipeline paused by user.", step="Paused")
        self._save_status_to_disk()

    def resume(self):
        with self._lock:
            if self._state.get("is_running"):
                self._state["is_paused"] = False
                self._state["current_step"] = "Resuming..."
        self._append_log("▶️ Pipeline resumed by user.", step="Resuming...")
        self._save_status_to_disk()

    def stop(self):
        with self._lock:
            self._state["should_stop"] = True
            self._state["is_paused"] = False
            self._state["current_step"] = "Stopping..."
            if not (self._thread and self._thread.is_alive()):
                self._state["is_running"] = False
        self._append_log("⏹️ Stop signal requested by user. Pipeline halted immediately.", step="Stopping...")
        self._save_status_to_disk()
        self._abort_active_clients()

    def _check_pause_and_stop(self) -> bool:
        """Returns False if stop was requested; suspends execution while paused; returns True when ready to proceed."""
        while True:
            with self._lock:
                if self._state.get("should_stop"):
                    return False
                if not self._state.get("is_paused"):
                    return True
            time.sleep(0.5)

    def start(self, config: Dict[str, Any]) -> bool:
        """Starts the pipeline in a background thread."""
        with self._lock:
            if self._thread and self._thread.is_alive() and self._state.get("is_running", False):
                return False  # Already running

            now = datetime.now()
            run_timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
            self._state = {
                "is_running": True,
                "is_paused": False,
                "should_stop": False,
                "progress": 0.0,
                "current_doc": "Initializing",
                "current_step": "Starting Background Thread",
                "current_index": 0,
                "total_docs": len(config.get("files_to_run", [])),
                "start_time": now.strftime("%Y-%m-%d %H:%M:%S"),
                "start_timestamp": time.time(),
                "elapsed_seconds": 0,
                "results": [],
                "logs": [],
                "error": None,
                "run_timestamp": run_timestamp,
                "report_dir": os.path.join("reports", "Stage_2_Reports", f"Stage_2_Report_{run_timestamp}"),
                "config": config
            }

        self._save_status_to_disk()
        self._thread = threading.Thread(target=self._run_worker, args=(config,), daemon=True)
        self._thread.start()
        return True

    def _run_worker(self, config: Dict[str, Any]):
        """Worker thread executing the entire verification pipeline."""
        files_to_run = config.get("files_to_run", [])
        query_source = config.get("query_source", "Default Benchmark Queries (Standard)")
        user_custom_queries = config.get("user_custom_queries", [])
        paper_specific_queries = config.get("paper_specific_queries", {})
        reasoning_model = config.get("reasoning_model", "z-ai/glm-5.3-flash")
        auditor_model = config.get("auditor_model", "google/gemini-3.8-flash")
        max_retries = config.get("max_retries", 2)
        run_timestamp = self._state["run_timestamp"]
        stage2_eval_dir = self._state["report_dir"]
        total_files = len(files_to_run)

        self._append_log(f"🚀 Background Pipeline started for {total_files} document(s).", step="Starting Pipeline")
        self._append_log(f"Models: Reasoner={reasoning_model} | Auditor={auditor_model} | MaxRetries={max_retries}")

        run_start_time = time.time()
        run_start_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        run_exceptions = []

        os.makedirs(stage2_eval_dir, exist_ok=True)
        run_config_data = {
            "run_timestamp": run_timestamp,
            "start_time": run_start_iso,
            "reasoning_model": reasoning_model,
            "auditor_model": auditor_model,
            "max_retries": max_retries,
            "total_files": total_files,
            "query_source": query_source,
            "exceptions": run_exceptions
        }
        with open(os.path.join(stage2_eval_dir, "run_config.json"), "w", encoding="utf-8") as f:
            json.dump(run_config_data, f, indent=2)

        try:
            self._append_log("1/4 Loading Reasoning Agent...", step="1/4 Initializing Reasoner")
            from src.stage3_reasoning.reasoning_agent import ReasoningAgent
            from src.utils.cost_tracker import tracker, normalize_model_name
            reasoning_agent = ReasoningAgent(model_name=normalize_model_name(reasoning_model))

            self._append_log("2/4 Loading Consistency Auditor...", step="2/4 Initializing Auditor")
            from src.stage4_consistency.consistency_agent import ConsistencyAuditor
            auditor = ConsistencyAuditor(model_name=normalize_model_name(auditor_model))

            self._append_log("3/4 Loading Modality Extractor...", step="3/4 Initializing Extractor")
            from src.stage1_extraction.extractor import ModalityExtractorEngine
            extractor = ModalityExtractorEngine()

            self._append_log("4/4 Loading Stage 2 Evaluator...", step="4/4 Initializing Evaluator")
            from src.stage2_evaluation.evaluator import Stage2Evaluator
            from src.stage2_evaluation.evaluation_metrics import wait_for_models
            evaluator = Stage2Evaluator(base_report_dir=stage2_eval_dir)
            self._append_log("  Verifying neural evaluation models readiness...")
            wait_for_models(timeout=90.0, logger_fn=lambda msg: self._append_log(msg))

            from evaluate_multi_papers import load_queries
            query_bank = load_queries()
            universal_queries = query_bank.get("_universal_queries", [
                {"query_id": "q1_methodology_models", "question": "What primary methodology, model architecture, or baseline systems are evaluated in the document?"},
                {"query_id": "q2_quantitative_metrics", "question": "What key empirical metrics, numerical values, and standard deviations are reported across the tables or text?"},
                {"query_id": "q3_visual_trends", "question": "What workflows, visual trends, or pipeline architectures are depicted across the figures?"},
                {"query_id": "q4_multimodal_crosscheck", "question": "Identify any numbers, metrics, or claims that are stated in the narrative text and also appear in the tables or figures. Do they match exactly?"},
                {"query_id": "q5_experimental_setup", "question": "What specific datasets, sample sizes, benchmark splits, or hardware configurations are used?"},
                {"query_id": "q6_limitations_ablations", "question": "What failure cases, ablation studies, or structural limitations are acknowledged?"}
            ])

            self._append_log(f"Pipeline ready. Beginning verification of {total_files} documents...", step="Pipeline Ready")

            total_files = len(files_to_run)

            for idx, file_path in enumerate(files_to_run, 1):
                # Check for pause or stop request
                if not self._check_pause_and_stop():
                    break

                filename = os.path.basename(file_path)
                doc_id = os.path.splitext(filename)[0]

                with self._lock:
                    self._state["current_doc"] = doc_id
                    self._state["current_index"] = idx
                    self._state["current_step"] = "Stage 1 Extraction"
                    self._state["progress"] = (idx - 1) / total_files
                self._save_status_to_disk()

                self._append_log(f"--- Processing [{idx}/{total_files}]: {filename} ---")
                tracker.reset()

                # Stage 1: Extraction
                manifest_path = os.path.join("data/extracted_modalities", doc_id, "extracted_manifest.json")
                if os.path.exists(manifest_path):
                    self._append_log("  Stage 1: Using cached extraction manifest.")
                    with open(manifest_path, "r", encoding="utf-8") as f:
                        manifest = json.load(f)
                    doc_id = manifest.get("doc_id", doc_id)
                else:
                    self._append_log("  Stage 1: Extracting text, tables, images...")
                    try:
                        manifest = extractor.process_file(file_path)
                        manifest["doc_id"] = doc_id
                        os.makedirs(os.path.join("data/extracted_modalities", doc_id), exist_ok=True)
                        manifest_path = os.path.join("data/extracted_modalities", doc_id, "extracted_manifest.json")
                        with open(manifest_path, "w", encoding="utf-8") as f:
                            json.dump(manifest, f, indent=2)
                    except Exception as e_ext:
                        err_msg = f"Stage 1 Extraction failed: {e_ext}"
                        self._append_log(f"  ❌ {err_msg}")
                        run_exceptions.append({
                            "doc_id": doc_id,
                            "filename": filename,
                            "stage": "Stage 1 Extraction",
                            "error": str(e_ext)
                        })
                        result_entry = {
                            "Document ID": doc_id,
                            "Status": "EXTRACTION_ERROR",
                            "Queries": 0,
                            "Spatial Precision": "0.0%",
                            "Modality Accuracy": "0.0%",
                            "Evidence Alignment": "0.0%",
                            "NLI Faithfulness": "0.0%",
                            "Citation F1": "0.0%",
                            "CMCI": "0.0%",
                            "Inference Cost": "$0.00000",
                            "Tokens": "0"
                        }
                        with self._lock:
                            self._state["results"].append(result_entry)
                            self._state["progress"] = idx / total_files
                        self._save_status_to_disk()
                        continue

                # Resolve query set: start with universal queries
                doc_benchmark = list(universal_queries)
                existing_ids = {q.get("query_id") for q in doc_benchmark}

                # 1. Add doc-specific benchmark queries if available for this doc
                doc_specific_from_bank = query_bank.get(doc_id, [])
                if doc_specific_from_bank != universal_queries:
                    for bq in doc_specific_from_bank:
                        clean_qid = bq.get("query_id") or f"doc_q{len(existing_ids)+1}"
                        if clean_qid in existing_ids:
                            clean_qid = f"{doc_id}::{clean_qid}"
                        doc_benchmark.append({**bq, "query_id": clean_qid})
                        existing_ids.add(clean_qid)

                # 2. Add or override based on query_source
                if query_source == "Custom Queries Only (Override Benchmark)" and user_custom_queries:
                    doc_queries = list(user_custom_queries)
                    existing_ids = {q.get("query_id") for q in doc_queries}
                elif query_source == "Add Custom Queries (Combine with Benchmark)" and user_custom_queries:
                    doc_queries = list(doc_benchmark)
                    for cq in user_custom_queries:
                        raw_id = cq.get("query_id")
                        if raw_id not in existing_ids:
                            doc_queries.append(cq)
                            existing_ids.add(raw_id)
                        else:
                            unique_id = f"{doc_id}::{raw_id}"
                            doc_queries.append({**cq, "query_id": unique_id})
                            existing_ids.add(unique_id)
                else:
                    doc_queries = list(doc_benchmark)

                # 3. Add paper-specific queries targeted specifically at this paper
                targeted_for_this_doc = paper_specific_queries.get(doc_id, [])
                for tq in targeted_for_this_doc:
                    raw_id = tq.get("query_id", f"target_q{len(existing_ids)+1}")
                    namespaced_id = f"{doc_id}::{raw_id}"
                    if namespaced_id not in existing_ids and raw_id not in existing_ids:
                        doc_queries.append({**tq, "query_id": namespaced_id})
                        existing_ids.add(namespaced_id)
                    else:
                        suffixed_id = f"{doc_id}::{raw_id}_{len(existing_ids)+1}"
                        doc_queries.append({**tq, "query_id": suffixed_id})
                        existing_ids.add(suffixed_id)

                with self._lock:
                    self._state["current_step"] = f"Stage 3 Reasoning ({len(doc_queries)} queries)"
                self._save_status_to_disk()

                self._append_log(f"  Stage 3: Running Reasoning Agent ({len(doc_queries)} queries)...")

                feedback = None
                final_status = "FAIL"
                stage2_summary = None
                candidate = None
                audit = None

                def eval_step_cb(cur, tot, qid=""):
                    pct = int((cur / tot) * 100) if tot else 0
                    step_lbl = f"Stage 2 Evaluation [{cur}/{tot}] ({pct}%)"
                    with self._lock:
                        self._state["current_step"] = step_lbl
                    self._append_log(f"  Stage 2: Evaluating query [{cur}/{tot}] ({qid})...", step=step_lbl)
                    self._save_status_to_disk()

                eval_stop_cb = lambda: not self._check_pause_and_stop()

                last_error = None
                for attempt in range(1, max_retries + 1):
                    if not self._check_pause_and_stop():
                        break
                    with self._lock:
                        self._state["current_step"] = f"Reasoning & Audit (Attempt {attempt}/{max_retries})"
                    self._save_status_to_disk()

                    self._append_log(f"  Attempt {attempt}/{max_retries}: Reasoning & Consistency Audit...")
                    try:
                        candidate = reasoning_agent.run_multi_query(doc_queries, manifest_path, feedback=feedback)
                        audit = auditor.audit_batch(candidate, manifest_path)

                        if audit.get("overall_status") == "PASS":
                            final_status = "PASS"
                            self._append_log(f"  Attempt {attempt}: Audit PASSED [OK]")
                            self._append_log("  Stage 2: Calculating metrics, grounding & traces...")
                            with self._lock:
                                self._state["current_step"] = "Stage 2 Evaluation & Trace Rendering"
                            stage2_summary = evaluator.evaluate_document(
                                doc_id=doc_id,
                                batch_responses=candidate.get("batch_responses", []),
                                query_metadata=doc_queries,
                                manifest_path=manifest_path,
                                audit_results=audit,
                                progress_callback=eval_step_cb,
                                should_stop_callback=eval_stop_cb,
                                models_used={"reasoning_model": reasoning_model, "auditor_model": auditor_model}
                            )
                            break
                        else:
                            feedback = audit
                            self._append_log(f"  Attempt {attempt}: Audit FAILED (Contradictions found). Self-correcting...")
                    except Exception as e_att:
                        last_error = str(e_att)
                        self._append_log(f"  ⚠️ Attempt {attempt}/{max_retries} warning: {e_att}")
                        if attempt < max_retries:
                            time.sleep(2)

                if not self._check_pause_and_stop():
                    break

                if stage2_summary is None and candidate:
                    try:
                        self._append_log("  Generating Stage 2 diagnostic evaluation for candidate...")
                        with self._lock:
                            self._state["current_step"] = "Stage 2 Diagnostic Evaluation"
                        stage2_summary = evaluator.evaluate_document(
                            doc_id=doc_id,
                            batch_responses=candidate.get("batch_responses", []),
                            query_metadata=doc_queries,
                            manifest_path=manifest_path,
                            audit_results=audit if 'audit' in locals() else None,
                            progress_callback=eval_step_cb,
                            should_stop_callback=eval_stop_cb,
                            models_used={"reasoning_model": reasoning_model, "auditor_model": auditor_model}
                        )
                    except Exception as e_diag:
                        self._append_log(f"  Stage 2 diagnostic eval warning: {e_diag}")

                if stage2_summary:
                    prec = stage2_summary["spatial_localization"]["retrieval_precision"]
                    mod_acc = stage2_summary["modality_verification"]["accuracy_rate"]
                    align = stage2_summary["reference_free_evaluation"]["avg_evidence_alignment"]
                    faith = stage2_summary["reference_free_evaluation"].get("avg_faithfulness", 0.0)
                    cit_f1 = stage2_summary["reference_free_evaluation"].get("avg_citation_f1", 0.0)
                    cmci = stage2_summary["reference_free_evaluation"].get("avg_cmci", 0.0)
                    cost_info = tracker.get_summary()

                    self._append_log(
                        f"  Metrics: Prec={prec:.1f}% | ModAcc={mod_acc:.1f}% | Align={align:.1f}% | "
                        f"Faith={faith:.1f}% | CitF1={cit_f1:.1f}% | CMCI={cmci:.1f}% | Cost=${cost_info.get('total_cost_usd', 0.0):.5f}"
                    )

                    result_entry = {
                        "Document ID": doc_id,
                        "Status": final_status,
                        "Queries": len(doc_queries),
                        "Spatial Precision": f"{prec:.1f}%",
                        "Modality Accuracy": f"{mod_acc:.1f}%",
                        "Evidence Alignment": f"{align:.1f}%",
                        "NLI Faithfulness": f"{faith:.1f}%",
                        "Citation F1": f"{cit_f1:.1f}%",
                        "CMCI": f"{cmci:.1f}%",
                        "Inference Cost": f"${cost_info.get('total_cost_usd', 0.0):.5f}",
                        "Tokens": f"{cost_info.get('total_tokens', 0):,}"
                    }

                    with self._lock:
                        self._state["results"].append(result_entry)
                        self._state["progress"] = idx / total_files
                    self._save_status_to_disk()

                    # Record to run_history.jsonl
                    try:
                        os.makedirs("reports", exist_ok=True)
                        history_record = {
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "run_id": run_timestamp,
                            "doc_id": doc_id,
                            "reasoner_model": reasoning_model,
                            "auditor_model": auditor_model,
                            "queries_count": len(doc_queries),
                            "spatial_precision": prec,
                            "modality_acc": mod_acc,
                            "evidence_alignment": align,
                            "nli_faithfulness": faith,
                            "citation_f1": cit_f1,
                            "cmci": cmci,
                            "status": final_status,
                            "tokens": cost_info.get("total_tokens", 0),
                            "cost_usd": cost_info.get("total_cost_usd", 0.0)
                        }
                        with open(os.path.join("reports", "run_history.jsonl"), "a", encoding="utf-8") as f_hist:
                            f_hist.write(json.dumps(history_record) + "\n")
                    except Exception:
                        pass
                else:
                    err_cause = last_error or "Stage 2 Evaluation failed to generate valid summary"
                    self._append_log(f"  ⚠️ Could not generate evaluation summary for {doc_id}: {err_cause}")
                    run_exceptions.append({
                        "doc_id": doc_id,
                        "filename": filename,
                        "stage": "Stage 2 Evaluation",
                        "error": str(err_cause)
                    })
                    result_entry = {
                        "Document ID": doc_id,
                        "Status": "ERROR",
                        "Queries": len(doc_queries),
                        "Spatial Precision": "0.0%",
                        "Modality Accuracy": "0.0%",
                        "Evidence Alignment": "0.0%",
                        "NLI Faithfulness": "0.0%",
                        "Citation F1": "0.0%",
                        "CMCI": "0.0%",
                        "Inference Cost": "$0.00000",
                        "Tokens": "0",
                        "Error": str(err_cause)
                    }
                    with self._lock:
                        self._state["results"].append(result_entry)
                        self._state["progress"] = idx / total_files
                    self._save_status_to_disk()

            # Record final run summary metrics into run_config.json
            run_end_time = time.time()
            total_duration_sec = int(run_end_time - run_start_time)
            m, s = divmod(total_duration_sec, 60)
            h, m = divmod(m, 60)
            formatted_duration = f"{h:02d}:{m:02d}:{s:02d}"

            # Calculate total run cost and tokens from run_history.jsonl or results
            total_run_cost = 0.0
            total_run_tokens = 0
            completed_count = 0
            try:
                hist_file = os.path.join("reports", "run_history.jsonl")
                if os.path.exists(hist_file):
                    with open(hist_file, "r", encoding="utf-8") as f_h:
                        for line in f_h:
                            if line.strip():
                                rec = json.loads(line)
                                if rec.get("run_id") == run_timestamp:
                                    total_run_cost += float(rec.get("cost_usd", 0.0))
                                    total_run_tokens += int(rec.get("tokens", 0))
                                    completed_count += 1
            except Exception:
                pass

            run_config_data.update({
                "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "total_duration_seconds": total_duration_sec,
                "total_duration_formatted": formatted_duration,
                "total_cost_usd": round(total_run_cost, 6),
                "total_tokens": total_run_tokens,
                "completed_files": completed_count,
                "failed_files": len(run_exceptions),
                "exceptions": run_exceptions
            })

            # Save updated run_config.json in stage2_eval_dir
            try:
                with open(os.path.join(stage2_eval_dir, "run_config.json"), "w", encoding="utf-8") as f_rc:
                    json.dump(run_config_data, f_rc, indent=2)
            except Exception:
                pass

            # Check if execution was terminated early by user
            if self._state.get("should_stop"):
                with self._lock:
                    self._state["is_running"] = False
                    self._state["should_stop"] = False
                    self._state["is_paused"] = False
                    self._state["current_step"] = "Stopped by User"
                self._append_log("⏹️ Pipeline execution halted and terminated by user.", step="Stopped by User")
                self._save_status_to_disk()
                return

            # Generate Master Dashboard
            try:
                from generate_master_report import generate_master_dashboard
                master_dir = os.path.join("reports", "Master_Reports", f"Master_Report_{run_timestamp}")
                os.makedirs(master_dir, exist_ok=True)
                try:
                    with open(os.path.join(master_dir, "run_config.json"), "w", encoding="utf-8") as f_mc:
                        json.dump(run_config_data, f_mc, indent=2)
                except Exception:
                    pass
                generate_master_dashboard(
                    reports_dir=stage2_eval_dir,
                    output_html=os.path.join(master_dir, "master_evaluation_dashboard.html"),
                    output_log=os.path.join(master_dir, "master_benchmark_report.log")
                )
                generate_master_dashboard()
                self._append_log("Master Dashboard updated successfully!")
            except Exception as e:
                self._append_log(f"Master Dashboard refresh warning: {e}")

            with self._lock:
                self._state["is_running"] = False
                self._state["is_paused"] = False
                self._state["should_stop"] = False
                self._state["progress"] = 1.0
                self._state["current_step"] = "Completed"

            self._append_log("✅ Pipeline run complete.", step="Completed")

        except Exception as e:
            logger.exception("Background pipeline execution error")
            with self._lock:
                self._state["is_running"] = False
                self._state["is_paused"] = False
                self._state["error"] = str(e)
                self._state["current_step"] = f"Error: {e}"
            self._append_log(f"❌ PIPELINE ERROR: {e}")

        finally:
            with self._lock:
                self._state["is_running"] = False
                self._state["is_paused"] = False
                if self._state.get("current_step") == "Stopping...":
                    self._state["current_step"] = "Stopped by User"
            self._save_status_to_disk()


# Global singleton instance
pipeline_runner = BackgroundPipelineRunner()
