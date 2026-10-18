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

_LOG_DIR = os.getenv("PIPELINE_LOG_DIR", "logs")         # tests point this to a temporary folder
STATUS_FILE = os.path.join(_LOG_DIR, "pipeline_status.json")
LOG_FILE = os.path.join(_LOG_DIR, "pipeline.log")


def _in_streamlit_app() -> bool:
    """True inside the Streamlit app. Only the app owns UI runs; other processes that import this module
    (CLI runs, the MCP server, tests) must never change the status of the app's run."""
    try:
        from streamlit import runtime
        return runtime.exists()
    except Exception:
        return False


class _StopRequested(Exception):
    """Raised at a startup checkpoint when the user stopped the run."""


class BackgroundPipelineRunner:
    """Manages background verification pipeline execution with thread-safe status tracking."""

    def __init__(self):
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._queued: Optional[Dict[str, Any]] = None      # a run started while a stopped run was finishing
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
        # Try loading previous status from disk if idle (at app start: a 'running' entry is an older app's run)
        if self._load_status_from_disk(at_start=_in_streamlit_app()):
            self._save_status_to_disk()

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

    def _load_status_from_disk(self, at_start: bool = False):
        if os.path.exists(STATUS_FILE):
            try:
                with open(STATUS_FILE, "r", encoding="utf-8") as f:
                    disk_state = json.load(f)
                    # UI runs live in a thread of the app process: at app start, a 'running' entry is the run
                    # of an app that was closed or crashed -> interrupted (it would otherwise block new runs)
                    interrupted = at_start and disk_state.get("is_running")
                    if interrupted:
                        disk_state["is_running"] = False
                        disk_state["is_paused"] = False
                        disk_state["should_stop"] = False
                        disk_state["current_step"] = "Interrupted / Stopped"
                    self._state.update(disk_state)
                    return bool(interrupted)
            except Exception:
                pass
        return False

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
            st["queued"] = self._queued is not None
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
        self._append_log("⏹️ Stop requested by the user: the run stops at the next safe point (after the step it is on).",
                         step="Stopping...")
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
        """Starts the pipeline in a background thread. If a stopped run is still finishing (e.g. loading the
        scoring models), the new run is queued and starts as soon as it has ended - runs never overlap, so
        neither can overwrite the other's status. Returns False if a run is really running or one is queued."""
        with self._lock:
            if self._thread and self._thread.is_alive():
                if self._queued is not None or not self._state.get("should_stop"):
                    return False  # already running (not stopping), or a run is already queued
                self._queued = config
                old = self._thread
                threading.Thread(target=self._start_after, args=(old,), daemon=True).start()
                return True
        self._start_now(config)
        return True

    def queued(self) -> bool:
        """A run waits for a stopped run to finish."""
        return self._queued is not None

    def _start_after(self, old: threading.Thread):
        old.join()
        with self._lock:
            config, self._queued = self._queued, None
        if config is not None:
            self._start_now(config)

    def _start_now(self, config: Dict[str, Any]):
        with self._lock:
            now = datetime.now()
            run_timestamp, n = now.strftime("%Y-%m-%d_%H-%M-%S"), 1
            if config.get("continue_run"):              # continue an existing run in its own folder
                run_timestamp = config["continue_run"]
            while not config.get("continue_run") and \
                    os.path.exists(os.path.join("reports", "Stage_2_Reports", f"Stage_2_Report_{run_timestamp}")):
                n += 1                                   # two runs started within the same second
                run_timestamp = f"{now.strftime('%Y-%m-%d_%H-%M-%S')}_{n}"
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

            self._thread = threading.Thread(target=self._run_worker, args=(config,), daemon=True)
        self._save_status_to_disk()
        self._thread.start()

    def _run_worker(self, config: Dict[str, Any]):
        """Worker thread executing the entire verification pipeline."""
        files_to_run = config.get("files_to_run", [])
        query_source = config.get("query_source", "Default Benchmark Queries (Standard)")
        user_custom_queries = config.get("user_custom_queries") or []
        paper_specific_queries = config.get("paper_specific_queries") or {}
        paper_only = set(config.get("paper_only_questions") or [])   # papers asked only their own questions
        from src.pipeline_core import MODEL_ROLES, resolve_models
        models = resolve_models({role: config.get(role) for role in MODEL_ROLES})   # UI choice > .env > default
        reasoning_model, auditor_model = models["reasoning_model"], models["auditor_model"]
        max_retries = config.get("max_retries", 2)
        from src.pipeline_core import (DEFAULT_AUDIT_MODE, DEFAULT_JUDGE_TOOL_BUDGET, DEFAULT_REASONER_MODE,
                                       DEFAULT_REASONER_TOOL_BUDGET, DEFAULT_SEE_EVIDENCE)
        audit_mode = config.get("audit_mode", DEFAULT_AUDIT_MODE)
        reasoner_mode = config.get("reasoner_mode", DEFAULT_REASONER_MODE)
        reasoner_tool_budget = int(config.get("reasoner_tool_budget", DEFAULT_REASONER_TOOL_BUDGET))
        judge_tool_budget = int(config.get("judge_tool_budget", DEFAULT_JUDGE_TOOL_BUDGET))
        see_evidence = bool(config.get("see_evidence", DEFAULT_SEE_EVIDENCE))
        # Same defaults as the CLI, so UI and CLI runs of the same papers are comparable
        verbalize_figures = config.get("verbalize_figures", True)
        include_universal = config.get("include_universal", False)
        # Repeat number (= CLI --repeat): fresh answers/judgements in their own cache namespace
        repeat = int(config.get("repeat", 0) or 0)
        previous_seed = os.environ.get("RUN_SEED")
        os.environ["RUN_SEED"] = str(repeat)
        run_timestamp = self._state["run_timestamp"]
        stage2_eval_dir = self._state["report_dir"]
        total_files = len(files_to_run)

        self._append_log(f"🚀 Background Pipeline started for {total_files} document(s).", step="Starting Pipeline")
        self._append_log(f"Models: Reasoner={reasoning_model} | Auditor={auditor_model} | MaxRetries={max_retries}")

        run_start_time = time.time()
        from src.utils import cost_ledger
        openrouter_before = cost_ledger.openrouter_usage()
        run_start_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        run_exceptions = []

        os.makedirs(stage2_eval_dir, exist_ok=True)
        new_config = {
            "run_timestamp": run_timestamp,
            "start_time": run_start_iso,
            "reasoning_model": reasoning_model,
            "auditor_model": auditor_model,
            "max_retries": max_retries,
            "audit_mode": audit_mode,
            "reasoner_mode": reasoner_mode,
            "reasoner_tool_budget": reasoner_tool_budget if reasoner_mode in ("agentic", "hybrid", "routed") else None,
            "judge_tool_budget": judge_tool_budget if audit_mode == "agentic" else None,
            "verbalize_figures": verbalize_figures,
            "see_evidence": see_evidence,
            "models": models,
            "include_universal_with_benchmark": include_universal,
            "repeat": repeat,
            "total_files": total_files,
            "doc_ids": [os.path.splitext(os.path.basename(f))[0] for f in files_to_run],   # in run order
            "environment": __import__("src.utils.environment", fromlist=["x"]).environment_info(),
            "query_source": query_source,
            # everything needed to continue this run or copy it into New run
            "files_to_run": [os.path.abspath(f) for f in files_to_run],
            "user_custom_queries": user_custom_queries,
            "paper_specific_queries": paper_specific_queries,
            "paper_only_questions": sorted(paper_only),
            "exceptions": run_exceptions
        }
        from src.utils import run_resume
        if config.get("continue_run"):
            # same folder, recorded settings (built by run_resume.ui_continue_config); papers done earlier
            # are not in files_to_run; the paper list of the run is kept
            run_config_data = run_resume.load_config(stage2_eval_dir) or new_config
            for k in ("end_time", "outcome", "stopped", "stopped_at_doc", "error"):
                run_config_data.pop(k, None)
            run_config_data["environment"] = new_config["environment"]
            run_config_data["exceptions"] = run_exceptions
            self._append_log(f"Continuing run {run_timestamp}: {len(files_to_run)} paper(s) left to do.")
        else:
            run_config_data = new_config
        run_resume.start_session(run_config_data)
        with open(os.path.join(stage2_eval_dir, "run_config.json"), "w", encoding="utf-8") as f:
            json.dump(run_config_data, f, indent=2)

        def gate():
            """Startup checkpoint: waits while paused, ends the startup when stopped."""
            if not self._check_pause_and_stop():
                raise _StopRequested()

        start_aborted = False
        try:
            try:
                # The app may still be loading the scoring models it preloads at start-up: wait for it, so
                # torch/transformers are never imported by two threads at once (F53)
                from src.stage2_evaluation import evaluation_metrics as _em
                if _em.get_warmup_status()["is_warming"]:
                    self._append_log("Waiting for the scoring models (the app has been loading them since it "
                                     "started)...", step="Waiting for the scoring models")
                    if not _em.wait_for_preload(should_stop=lambda: bool(self._state.get("should_stop"))):
                        raise _StopRequested()
                gate()
                self._append_log("1/4 Loading Reasoning Agent...", step="1/4 Initializing Reasoner")
                from src.pipeline_core import build_auditor, build_reasoner
                from src.utils.cost_tracker import tracker, normalize_model_name
                reasoning_agent = build_reasoner(reasoner_mode, normalize_model_name(reasoning_model), reasoner_tool_budget,
                                                 see_evidence=see_evidence)

                gate()
                self._append_log(f"2/4 Loading Stage 4 judge ({audit_mode})...", step="2/4 Initializing Auditor")
                auditor = build_auditor(audit_mode if audit_mode != "none" else "llm",
                                        normalize_model_name(auditor_model), judge_tool_budget,
                                        see_evidence=see_evidence)

                gate()
                self._append_log("3/4 Loading Modality Extractor...", step="3/4 Initializing Extractor")
                from src.stage1_extraction.extractor import ModalityExtractorEngine
                extractor = ModalityExtractorEngine()

                gate()
                self._append_log("4/4 Loading Stage 2 Evaluator...", step="4/4 Initializing Evaluator")
                from src.stage2_evaluation.evaluator import Stage2Evaluator
                from src.stage2_evaluation.evaluation_metrics import wait_for_models
                from src.pipeline_core import build_evaluator
                evaluator = build_evaluator(stage2_eval_dir, models)
                self._append_log("  Verifying neural evaluation models readiness...")
                # not interrupted by Stop: the models stay loaded in the app and the next run needs them anyway
                wait_for_models(timeout=90.0, logger_fn=lambda msg: self._append_log(msg))
                gate()

                from evaluate_multi_papers import load_queries
                query_bank = load_queries()
                from src.pipeline_core import DEFAULT_UNIVERSAL_QUERIES
                universal_queries = query_bank.get("_universal_queries") or DEFAULT_UNIVERSAL_QUERIES

                self._append_log(f"Pipeline ready. Beginning verification of {total_files} documents...", step="Pipeline Ready")
            except _StopRequested:
                start_aborted = True
                self._append_log("⏹️ Run stopped during startup; no paper was processed.", step="Stopping...")

            total_files = len(files_to_run)

            for idx, file_path in enumerate([] if start_aborted else files_to_run, 1):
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

                # Stage 1: Extraction (+ figure descriptions), shared with the CLI
                try:
                    from src.pipeline_core import ensure_manifest
                    doc_id, manifest_path = ensure_manifest(
                        file_path, extractor=extractor, verbalize_figures=verbalize_figures,
                        log=lambda m: self._append_log(m), vision_model=models["vision_model"])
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
                        "Citation Validity": "0.0%",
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

                from src.pipeline_core import resolve_doc_queries
                doc_benchmark = resolve_doc_queries(doc_id, query_bank, universal_queries,
                                                    include_universal_with_benchmark=include_universal)
                doc_queries = [q for q, _ in compose_doc_queries(doc_id, doc_benchmark, query_source,
                                                                 user_custom_queries, paper_specific_queries,
                                                                 paper_only)]

                with self._lock:
                    self._state["current_step"] = f"Stage 3 Reasoning ({len(doc_queries)} queries)"
                self._save_status_to_disk()

                self._append_log(f"  Stage 3: Running Reasoning Agent ({len(doc_queries)} queries)...")

                def eval_step_cb(cur, tot, qid=""):
                    pct = int((cur / tot) * 100) if tot else 0
                    step_lbl = f"Stage 2 Evaluation [{cur}/{tot}] ({pct}%)"
                    with self._lock:
                        self._state["current_step"] = step_lbl
                    self._append_log(f"  Stage 2: Evaluating query [{cur}/{tot}] ({qid})...", step=step_lbl)
                    self._save_status_to_disk()

                eval_stop_cb = lambda: not self._check_pause_and_stop()

                from src.pipeline_core import run_document
                run = run_document(
                    doc_id=doc_id,
                    manifest_path=manifest_path,
                    queries=doc_queries,
                    reasoning_agent=reasoning_agent,
                    evaluator=evaluator,
                    auditor=auditor,
                    audit_mode=audit_mode,
                    max_retries=max_retries,
                    log=self._append_log,
                    should_stop=eval_stop_cb,
                    progress_callback=eval_step_cb,
                    models_used={**models, "auditor_model": auditor_model if audit_mode != "none" else None},
                )
                final_status = run.status
                stage2_summary = run.summary
                last_error = run.error

                stop_now = run.status == "STOPPED" or not self._check_pause_and_stop()
                if stop_now and not stage2_summary:
                    break           # stopped in the middle of this paper: it is not done

                if stage2_summary:
                    prec = stage2_summary["spatial_localization"]["retrieval_precision"]
                    mod_acc = stage2_summary["modality_verification"]["accuracy_rate"]
                    align = stage2_summary["reference_free_evaluation"]["avg_evidence_alignment"]
                    faith = stage2_summary["reference_free_evaluation"].get("avg_faithfulness", 0.0)
                    cit_f1 = stage2_summary["reference_free_evaluation"].get("avg_citation_f1", 0.0)
                    cmci = stage2_summary["reference_free_evaluation"].get("avg_cmci")
                    cmci_str = "N/A" if cmci is None else f"{cmci:.1f}%"
                    cost_info = tracker.get_summary()

                    self._append_log(
                        f"  Metrics: Prec={prec:.1f}% | ModAcc={mod_acc:.1f}% | Align={align:.1f}% | "
                        f"Faith={faith:.1f}% | CitF1={cit_f1:.1f}% | CMCI={cmci_str} | Cost=${cost_info.get('total_cost_usd', 0.0):.5f}"
                    )

                    result_entry = {
                        "Document ID": doc_id,
                        "Status": final_status,
                        "Queries": len(doc_queries),
                        "Citation Validity": f"{prec:.1f}%",
                        "Modality Accuracy": f"{mod_acc:.1f}%",
                        "Evidence Alignment": f"{align:.1f}%",
                        "NLI Faithfulness": f"{faith:.1f}%",
                        "Citation F1": f"{cit_f1:.1f}%",
                        "CMCI": cmci_str,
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
                        "Citation Validity": "0.0%",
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

                if stop_now:
                    break           # the paper finished as the stop arrived: counted above, then stop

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
                "environment": __import__("src.utils.environment", fromlist=["x"]).environment_info(),   # now with GPU
                "total_duration_seconds": total_duration_sec,
                "total_duration_formatted": formatted_duration,
                "total_cost_usd": round(total_run_cost, 6),
                "total_tokens": total_run_tokens,
                "completed_files": completed_count,
                "failed_files": len(run_exceptions),
                "exceptions": run_exceptions,
                # how the run ended (Live run page): completed / stopped_by_user / stopped_api / failed
                "outcome": "stopped_by_user" if self._state.get("should_stop") else "completed",
                "stopped_at_doc": self._state.get("current_doc") if self._state.get("should_stop") else None,
                "completed_files_total": len(run_resume.done_doc_ids(stage2_eval_dir)),
            })
            run_config_data["sessions"][-1].update(ended=run_config_data["end_time"], outcome=run_config_data["outcome"],
                                                   processed=len(self._state.get("results", [])))

            # Save updated run_config.json in stage2_eval_dir
            try:
                with open(os.path.join(stage2_eval_dir, "run_config.json"), "w", encoding="utf-8") as f_rc:
                    json.dump(run_config_data, f_rc, indent=2)
            except Exception:
                pass
            cost_ledger.record_run(stage2_eval_dir, "pipeline_ui", run_config_data, time.time() - run_start_time,
                                   openrouter_before, status="stopped" if self._state.get("should_stop") else "completed")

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
            from src.utils.llm_client import FatalAPIError
            run_config_data.update({
                "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "outcome": "stopped_api" if isinstance(e, FatalAPIError) else "failed",
                "error": str(e)[:500], "stopped_at_doc": self._state.get("current_doc"),
                "exceptions": run_exceptions,
            })
            if run_config_data.get("sessions"):
                run_config_data["sessions"][-1].update(ended=run_config_data["end_time"],
                                                       outcome=run_config_data["outcome"])
            try:
                with open(os.path.join(stage2_eval_dir, "run_config.json"), "w", encoding="utf-8") as f_rc:
                    json.dump(run_config_data, f_rc, indent=2)
            except Exception:
                pass
            with self._lock:
                self._state["is_running"] = False
                self._state["is_paused"] = False
                self._state["error"] = str(e)
                self._state["current_step"] = f"Error: {e}"
            self._append_log(f"❌ PIPELINE ERROR: {e}")

        finally:
            if previous_seed is None:
                os.environ.pop("RUN_SEED", None)
            else:
                os.environ["RUN_SEED"] = previous_seed
            with self._lock:
                self._state["is_running"] = False
                self._state["is_paused"] = False
                if self._state.get("current_step") == "Stopping...":
                    self._state["current_step"] = "Stopped by User"
            self._save_status_to_disk()


# Question plan of a paper (shared with the CLI): moved to src/pipeline_core.py, re-exported here
from src.pipeline_core import CUSTOM_ADD, CUSTOM_ONLY, compose_doc_queries  # noqa: E402,F401

# Global singleton instance
pipeline_runner = BackgroundPipelineRunner()
