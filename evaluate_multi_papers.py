import argparse
import sys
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
from src.pipeline_core import ensure_manifest, resolve_doc_queries, run_document, DEFAULT_UNIVERSAL_QUERIES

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

    # 2b. Dataset question banks produced by adapters (e.g. ORKG EMPIRE), {doc_id: [query, ...]}
    for bank_file in ("data/benchmark_queries_orkg.json", "data/benchmark_queries_docbench.json"):
        if os.path.exists(bank_file):
            try:
                with open(bank_file, "r", encoding="utf-8") as f:
                    queries.update(json.load(f))
            except Exception as e:
                print(f"Error reading {bank_file}: {e}")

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
        # also kept apart, so they can be asked on papers that have benchmark questions (--custom-mode)
        queries.setdefault("_custom_queries", []).extend(c_queries)
        print(f"✅ Injected {len(c_queries)} ad-hoc CLI queries")

    return queries

from src.pipeline_core import (DEFAULT_AUDIT_MODE, DEFAULT_JUDGE_TOOL_BUDGET,  # noqa: E402
                                DEFAULT_REASONER_MODE, DEFAULT_SEE_EVIDENCE, DEFAULT_VERBALIZE_FIGURES)


def _pct(v, width):
    """'93.5%' padded, or 'n/a' when the value is undefined."""
    return f"{v:<{width}.1f}%" if v is not None else f"{'n/a':<{width + 1}}"


def _rc_name(shard_tag):
    return f"run_config_{shard_tag}.json" if shard_tag else "run_config.json"


_ACTIVE_RUN = {}      # run_config of the run in progress, so Ctrl+C or a crash can record how it ended


def _record_outcome(outcome: str, error: str = None):
    """Writes how the run ended into its run_config.json (Live run page); bookkeeping only."""
    if not _ACTIVE_RUN.get("path") or _ACTIVE_RUN["data"].get("outcome"):
        return
    data = _ACTIVE_RUN["data"]
    progress = data.get("progress") or {}
    data.update(outcome=outcome, end_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                stopped_at_doc=progress.get("current"), **({"error": error[:500]} if error else {}))
    if data.get("sessions"):
        data["sessions"][-1].update(ended=data["end_time"], outcome=outcome)
    try:
        with open(_ACTIVE_RUN["path"], "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except OSError:
        pass


def run_benchmark(
    corpus_dir: str = "data/raw_inputs",
    max_retries: int = 2,
    vectara_sample: int = 0,
    target_docs: list = None,
    custom_query_file: str = None,
    custom_queries_list: list = None,
    audit_mode: str = DEFAULT_AUDIT_MODE,
    verbalize_figures: bool = False,
    include_universal: bool = False,
    reasoner_mode: str = DEFAULT_REASONER_MODE,
    reasoner_tool_budget: int = 4,
    judge_tool_budget: int = DEFAULT_JUDGE_TOOL_BUDGET,
    see_evidence: bool = DEFAULT_SEE_EVIDENCE,
    models: dict = None,
    run_id: str = None,
    shard: str = None,
    custom_mode: str = "only",
    question_plan: str = None,
    resume: bool = True,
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

    # De-duplicate by document ID (the same paper can sit in several folders, e.g. pool_A and eval_A;
    # it is run once, from the first path in sorted order)
    by_id = {}
    for f in sorted(set(os.path.abspath(f) for f in files_to_test)):
        by_id.setdefault(os.path.splitext(os.path.basename(f))[0], f)
    files_to_test = sorted(by_id.values())

    # Optional filter by document ID (exact IDs; a part of an ID no longer matches other papers)
    if target_docs:
        wanted = set(target_docs)
        files_to_test = [f for f in files_to_test if os.path.splitext(os.path.basename(f))[0] in wanted]
        missing = wanted - {os.path.splitext(os.path.basename(f))[0] for f in files_to_test}
        if missing:
            print(f"⚠️ Not found in '{corpus_dir}': {', '.join(sorted(missing))}")

    if not files_to_test:
        print(f"❌ No test files found in '{corpus_dir}'. Place your benchmark files there.")
        return

    from src.pipeline_core import build_auditor, build_evaluator, build_reasoner, resolve_models
    models = resolve_models(models)          # explicit flags > .env > evidence-based defaults
    reasoning_agent = build_reasoner(reasoner_mode, model_name=models["reasoning_model"], tool_budget=reasoner_tool_budget,
                                     see_evidence=see_evidence)
    # the one-shot auditor also serves as a placeholder for audit_mode='none' (its model name is logged)
    auditor = build_auditor(audit_mode if audit_mode != "none" else "llm", model_name=models["auditor_model"],
                            tool_budget=judge_tool_budget,
                            see_evidence=see_evidence)
    extractor = ModalityExtractorEngine()

    # Parallel runs (run_parallel.py): each process takes every K-th paper ("I/K") and all
    # processes write into the same run folder (shared --run-id)
    shard_tag = None
    if shard:
        i, k = (int(x) for x in shard.split("/"))
        files_to_test = sorted(files_to_test)[i - 1::k]
        shard_tag = f"shard{i}of{k}"

    # Create timestamped run folder structure with explicit prefixes
    run_timestamp = run_id or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_start_time = time.time()
    run_start_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_exceptions = []
    stage2_eval_dir = os.path.join("reports", "Stage_2_Reports", f"Stage_2_Report_{run_timestamp}")
    master_report_dir = os.path.join("reports", "Master_Reports", f"Master_Report_{run_timestamp}")

    os.makedirs(stage2_eval_dir, exist_ok=True)
    os.makedirs(master_report_dir, exist_ok=True)

    query_bank_preview = load_queries(custom_query_file=custom_query_file, custom_queries_list=custom_queries_list) \
        if (custom_query_file or custom_queries_list) else {}
    plan_file = None
    if question_plan:
        with open(question_plan, "r", encoding="utf-8") as f:
            plan_file = json.load(f)
        print(f"Question plan: {question_plan} ({len(plan_file.get('all_papers', []))} question(s) for all papers, "
              f"{sum(len(v) for v in plan_file.get('paper_questions', {}).values())} for specific papers)")
    new_config = {
        "run_timestamp": run_timestamp,
        "start_time": run_start_iso,
        "reasoning_model": reasoning_agent.model_name,
        "auditor_model": auditor.model_name,
        "max_retries": max_retries,
        "audit_mode": audit_mode,
        "reasoner_mode": reasoner_mode,
        "reasoner_tool_budget": reasoner_tool_budget if reasoner_mode in ("agentic", "hybrid", "routed") else None,
        "judge_tool_budget": judge_tool_budget if audit_mode == "agentic" else None,
        "shard": shard,
        "verbalize_figures": verbalize_figures,
        "see_evidence": see_evidence,
        "models": models,
        "repeat": int(os.getenv("RUN_SEED", "0") or 0),
        "include_universal_with_benchmark": include_universal,
        "total_files": len(files_to_test),
        "query_source": "CLI Benchmark Execution",
        "doc_ids": [os.path.splitext(os.path.basename(f))[0] for f in files_to_test],   # in run order
        "question_plan": question_plan,       # file with your own questions (UI-saved), None if not used
        "question_plan_content": plan_file,
        "environment": __import__("src.utils.environment", fromlist=["x"]).environment_info(),
        "custom_queries": [q.get("question") for q in (query_bank_preview.get("_custom_queries") or [])] or None,
        "custom_mode": custom_mode if query_bank_preview.get("_custom_queries") else None,
        "command": " ".join(sys.argv) if sys.argv and sys.argv[0].endswith("evaluate_multi_papers.py") else None,
        "exceptions": run_exceptions
    }
    # Continuing an existing run folder (same --run-id): same settings and code version only; finished papers
    # are skipped (they keep their results), so the run stays one complete result
    from src.utils import run_resume
    existing = run_resume.load_config(stage2_eval_dir, _rc_name(shard_tag))
    done_before = set()
    if existing and resume:
        diffs = run_resume.settings_differences(existing, new_config)
        problem = run_resume.code_version_problem(existing.get("environment"), new_config["environment"])
        if diffs or problem:
            print(f"\n❌ Cannot continue run '{run_timestamp}':"
                  + (f" different settings ({', '.join(diffs)})." if diffs else "")
                  + (f" {problem}." if problem else "")
                  + "\n   Start a new run with another --run-id, or use the recorded settings."
                  + (f"\n   Recorded command: {existing['command']}" if existing.get("command") else ""))
            raise SystemExit(3)
        done_before = run_resume.done_doc_ids(stage2_eval_dir)
        run_config_data = existing
        for k in ("end_time", "outcome", "stopped", "stopped_at_doc", "error"):
            run_config_data.pop(k, None)
        run_config_data["environment"] = new_config["environment"]
        run_config_data["exceptions"] = run_exceptions
        run_config_data["doc_ids"] = list(dict.fromkeys(existing.get("doc_ids", []) + new_config["doc_ids"]))
        run_config_data["total_files"] = len(run_config_data["doc_ids"])
        n_skip = sum(1 for d in new_config["doc_ids"] if d in done_before)
        print(f"Continuing run '{run_timestamp}': {n_skip} of {len(new_config['doc_ids'])} papers already done "
              f"(skipped), {len(new_config['doc_ids']) - n_skip} to do.")
    else:
        run_config_data = new_config
    run_resume.start_session(run_config_data)
    with open(os.path.join(stage2_eval_dir, _rc_name(shard_tag)), "w", encoding="utf-8") as f_rc:
        json.dump(run_config_data, f_rc, indent=2)
    _ACTIVE_RUN.update(path=os.path.join(stage2_eval_dir, _rc_name(shard_tag)), data=run_config_data)

    stage2_evaluator = build_evaluator(stage2_eval_dir, models)

    query_bank = load_queries(custom_query_file=custom_query_file, custom_queries_list=custom_queries_list)
    universal_queries = query_bank.get("_universal_queries") or DEFAULT_UNIVERSAL_QUERIES

    print("\n" + "=" * 135)
    print(f"       STARTING BATCH MULTI-QUERY BENCHMARK EVALUATION ({len(files_to_test)} DOCUMENTS FOUND)")
    print(f"       Stage 3 Reasoner : {reasoning_agent.model_name}")
    print(f"       Stage 4 Auditor  : {auditor.model_name}")
    print(f"       Reports Root     : reports/ (Run ID: {run_timestamp})")
    print("=" * 135 + "\n")

    corpus_results = []
    benchmark_start_time = time.time()
    from src.utils import cost_ledger
    openrouter_before = cost_ledger.openrouter_usage() if not shard else None

    def _progress(**update):
        """Live progress for the UI's Live run page (bookkeeping only; no effect on results)."""
        prog = run_config_data.setdefault("progress", {"current": None, "done": []})
        done = update.pop("done", None)
        if done:
            prog["done"].append(done)
        prog.update(update, updated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        try:
            with open(os.path.join(stage2_eval_dir, _rc_name(shard_tag)), "w", encoding="utf-8") as f_p:
                json.dump(run_config_data, f_p, indent=2)
        except OSError:
            pass

    for idx, file_path in enumerate(files_to_test, 1):
        filename = os.path.basename(file_path)
        if os.path.splitext(filename)[0] in done_before:
            print(f"[{idx}/{len(files_to_test)}] Done earlier in this run, skipped: {filename}")
            continue
        print(f"[{idx}/{len(files_to_test)}] Processing: {filename}")
        _progress(current=os.path.splitext(filename)[0], current_index=idx)
        doc_start_time = time.time()
        tracker.reset()

        try:
            doc_id, manifest_path = ensure_manifest(file_path, extractor=extractor, verbalize_figures=verbalize_figures,
                                                    vision_model=models["vision_model"])
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception as e:
            print(f"  ❌ Stage 1 Extraction Failed for {filename}: {e}\n")
            run_exceptions.append({"doc_id": filename, "stage": "Stage 1 Extraction", "error": str(e)})
            corpus_results.append({
                "doc_id": filename, "queries": 0, "text_blocks": 0, "tables": 0, "images": 0,
                "status": "STAGE_1_FAIL", "attempts": 0, "tokens": 0, "cost_usd": 0.0,
                "precision": 0.0, "modality_acc": 0.0, "time_sec": round(time.time() - doc_start_time, 2)
            })
            _progress(current=None, done={"doc_id": os.path.splitext(filename)[0], "status": "STAGE_1_FAIL",
                                          "seconds": round(time.time() - doc_start_time, 1), "error": str(e)[:300]})
            continue

        n_txt = len(manifest["modalities"].get("text", []))
        n_tbl = len(manifest["modalities"].get("tables", []))
        n_img = len(manifest["modalities"].get("images", []))

        doc_queries = resolve_doc_queries(doc_id, query_bank, universal_queries, include_universal_with_benchmark=include_universal)
        # Your own questions (--custom-queries) on every selected paper, as in the UI:
        # 'only' = instead of the paper's benchmark questions, 'add' = in addition to them
        custom = query_bank.get("_custom_queries") or []
        if plan_file:
            # --question-plan (saved by the UI): the same composition as a UI run, incl. questions for
            # specific papers; own questions for all papers come from the plan, not from --custom-queries
            from src.pipeline_core import compose_doc_queries, CUSTOM_ADD, CUSTOM_ONLY
            source = {"add": CUSTOM_ADD, "only": CUSTOM_ONLY}.get(plan_file.get("mode"), "")
            doc_queries = [q for q, _ in compose_doc_queries(
                doc_id, doc_queries, source, plan_file.get("all_papers", []),
                plan_file.get("paper_questions", {}), plan_file.get("only_these", []))]
        elif custom and custom_mode == "only":
            doc_queries = list(custom)
        elif custom and custom_mode == "add":
            have = {q.get("query_id") for q in doc_queries}
            doc_queries = list(doc_queries) + [q for q in custom if q.get("query_id") not in have]
        print(f"  🔍 Evaluating {len(doc_queries)} queries in consolidated batch mode (audit={audit_mode})...")

        from src.utils.llm_client import FatalAPIError
        try:
            run = run_document(
                doc_id=doc_id,
                manifest_path=manifest_path,
                queries=doc_queries,
                reasoning_agent=reasoning_agent,
                evaluator=stage2_evaluator,
                auditor=auditor,
                audit_mode=audit_mode,
                max_retries=max_retries,
                models_used={**models, "auditor_model": models["auditor_model"] if audit_mode != "none" else None},
            )
        except FatalAPIError as e:
            # No further API call can succeed: stop instead of writing a misleading report (F60)
            print(f"\n  STOPPED at {doc_id}: {e}\n  Fix the API key / spending limit and re-run; finished papers are cached.")
            run_config_data.update({"stopped": str(e)[:300], "stopped_at_doc": doc_id, "outcome": "stopped_api",
                                    "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
            run_config_data["sessions"][-1].update(ended=run_config_data["end_time"], outcome="stopped_api")
            if not shard:
                cost_ledger.record_run(stage2_eval_dir, "pipeline_cli", run_config_data, time.time() - benchmark_start_time,
                                       openrouter_before, status="stopped", note=str(e)[:200])
            with open(os.path.join(stage2_eval_dir, _rc_name(shard_tag)), "w", encoding="utf-8") as f_rc:
                json.dump(run_config_data, f_rc, indent=2)
            raise SystemExit(2)
        stage2_summary = run.summary
        final_status = run.status
        if run.error:
            run_exceptions.append({"doc_id": doc_id, "stage": "Pipeline", "error": run.error})

        summary = tracker.get_summary()
        doc_duration = round(time.time() - doc_start_time, 2)

        retrieval_prec = stage2_summary['spatial_localization']['retrieval_precision'] if stage2_summary else 0.0
        modality_acc = stage2_summary['modality_verification']['accuracy_rate'] if stage2_summary else 0.0
        if stage2_summary and not stage2_summary['spatial_localization'].get('total_citations'):
            # Nothing cited (e.g. every answer "not found"): precision is undefined, not 0 (F56)
            retrieval_prec = modality_acc = None

        corpus_results.append({
            "doc_id": doc_id,
            "queries": len(doc_queries),
            "text_blocks": n_txt,
            "tables": n_tbl,
            "images": n_img,
            "status": final_status,
            "attempts": run.attempts,
            "tokens": summary["total_tokens"],
            "cost_usd": summary["total_cost_usd"],
            "precision": retrieval_prec,
            "modality_acc": modality_acc,
            "time_sec": doc_duration
        })
        print(f"  Completed in {doc_duration}s | Status: {final_status} | Tokens: {summary['total_tokens']:,} | Cost: ${summary['total_cost_usd']:.5f}\n")
        _progress(current=None, done={"doc_id": doc_id, "status": final_status, "seconds": doc_duration,
                                      **({"error": str(run.error)[:300]} if run.error else {})})

        # Record into run_history.jsonl for trend tracking
        try:
            os.makedirs("reports", exist_ok=True)
            rf = stage2_summary.get("reference_free_evaluation", {}) if stage2_summary else {}
            history_record = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "run_id": run_timestamp,
                "doc_id": doc_id,
                "reasoner_model": reasoning_agent.model_name,
                "auditor_model": auditor.model_name if audit_mode != "none" else None,
                "audit_mode": audit_mode,
                "queries_count": len(doc_queries),
                "spatial_precision": retrieval_prec,
                "modality_acc": modality_acc,
                "evidence_alignment": rf.get("avg_evidence_alignment", 0.0),
                "nli_faithfulness": rf.get("avg_faithfulness", 0.0),
                "citation_f1": rf.get("avg_citation_f1", 0.0),
                "cmci": rf.get("avg_cmci"),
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
    n_prec = 0

    for res in corpus_results:
        total_tokens_all += res["tokens"]
        total_cost_all += res["cost_usd"]
        avg_prec_sum += res["precision"] or 0.0
        n_prec += res["precision"] is not None
        if res["status"] == "PASS":
            passed_count += 1

        row = (
            f"{res['doc_id'][:24]:<26} | "
            f"{res['queries']:<7} | "
            f"{res['text_blocks']:<5} | "
            f"{res['tables']:<4} | "
            f"{res['images']:<4} | "
            f"{res['status']:<6} | "
            f"{_pct(res['precision'], 9)} | "
            f"{_pct(res['modality_acc'], 7)} | "
            f"{res['tokens']:<9,d} | "
            f"${res['cost_usd']:<8.5f} | "
            f"{res['time_sec']:<7}"
        )
        print(row)

    print("-" * 135)
    pass_percentage = (passed_count / len(corpus_results)) * 100 if corpus_results else 0.0
    avg_precision = (avg_prec_sum / n_prec) if n_prec else None
    # Without a judge nothing can pass: the pass rate is not applicable (roadmap 1.29)
    pass_text = ("n/a (no judge)" if audit_mode == "none"
                 else f"{passed_count}/{len(corpus_results)} ({pass_percentage:.1f}%)")
    print(f"Summary: Pass Rate: {pass_text} | "
          f"Avg Citation Validity: {_pct(avg_precision, 0).strip()} | "
          f"Total Tokens: {total_tokens_all:,} | "
          f"Total Cost: ${total_cost_all:.5f} | "
          f"Total Wall Time: {total_benchmark_time}s")
    print("=" * 135 + "\n")

    m, s = divmod(int(total_benchmark_time), 60)
    h, m = divmod(m, 60)
    formatted_duration = f"{h:02d}:{m:02d}:{s:02d}"

    run_config_data.update({
        "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "environment": __import__("src.utils.environment", fromlist=["x"]).environment_info(),   # now with GPU
        "total_duration_seconds": int(total_benchmark_time),
        "total_duration_formatted": formatted_duration,
        "total_cost_usd": round(total_cost_all, 6),
        "total_tokens": total_tokens_all,
        "completed_files": len(corpus_results),
        "failed_files": len(run_exceptions),
        "exceptions": run_exceptions,
        "outcome": "completed",
        "completed_files_total": len(__import__("src.utils.run_resume", fromlist=["x"]).done_doc_ids(stage2_eval_dir)),
    })
    run_config_data["sessions"][-1].update(ended=run_config_data["end_time"], outcome="completed",
                                           processed=len(corpus_results))

    try:
        with open(os.path.join(stage2_eval_dir, _rc_name(shard_tag)), "w", encoding="utf-8") as f_rc:
            json.dump(run_config_data, f_rc, indent=2)
        with open(os.path.join(master_report_dir, _rc_name(shard_tag)), "w", encoding="utf-8") as f_mc:
            json.dump(run_config_data, f_mc, indent=2)
    except Exception:
        pass
    if not shard:
        cost_ledger.record_run(stage2_eval_dir, "pipeline_cli", run_config_data, time.time() - benchmark_start_time,
                               openrouter_before)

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


def _run_from_args(args):
    run_benchmark(
        corpus_dir=args.corpus_dir,
        max_retries=args.max_retries,
        vectara_sample=args.vectara_sample,
        target_docs=args.doc_ids,
        custom_query_file=args.queries_file,
        custom_queries_list=args.custom_queries,
        audit_mode=args.audit,
        verbalize_figures=args.verbalize_figures,
        include_universal=args.include_universal,
        reasoner_mode=args.reasoner,
        reasoner_tool_budget=args.reasoner_tool_budget,
        judge_tool_budget=args.judge_tool_budget,
        see_evidence=args.see_evidence,
        models={role: getattr(args, role) for role in MODEL_ROLES},
        run_id=args.run_id,
        shard=args.shard,
        custom_mode=args.custom_mode,
        question_plan=args.question_plan,
        resume=args.resume,
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Unified Multimodal Benchmark Evaluation")
    parser.add_argument("--corpus-dir", type=str, default="data/raw_inputs", help="Root corpus directory")
    parser.add_argument("--vectara-sample", type=int, default=0, help="Dynamically download and test N multimodal papers from Vectara open_ragbench")
    parser.add_argument("--doc-ids", nargs="+", default=None, help="Filter benchmark to specific document ID(s)")
    parser.add_argument("--max-retries", type=int, default=2, help="Max Stage 4 audit retries per paper")
    parser.add_argument("--queries-file", type=str, default=None, help="Path to custom query file (.json, .csv, or .txt) to evaluate")
    parser.add_argument("--custom-queries", nargs="+", default=None, help="One or more custom question strings to run directly")
    parser.add_argument("--no-resume", dest="resume", action="store_false",
                        help="With an existing --run-id: process every paper again instead of skipping the papers "
                             "already finished in that run folder (default: skip them, i.e. continue the run)")
    parser.add_argument("--question-plan", default=None,
                        help="JSON file saved by the UI (New run, step 4): your questions for all papers (add/only) "
                             "and for specific papers, asked exactly as in a UI run")
    parser.add_argument("--custom-mode", choices=["only", "add"], default="only",
                        help="With --custom-queries: 'only' asks just your questions on every selected paper (UI: Custom Queries Only), "
                             "'add' asks them in addition to the paper's benchmark questions (UI: Combine with Benchmark)")
    parser.add_argument("--audit", choices=["llm", "agentic", "none"], default=DEFAULT_AUDIT_MODE,
                        help="Stage 4 judge: 'llm' one-shot batch judge (B0), 'agentic' per-answer judge with tools, 'none' no judge (ablation)")
    parser.add_argument("--verbalize-figures", action=argparse.BooleanOptionalAction, default=DEFAULT_VERBALIZE_FIGURES,
                        help="Describe figures with the vision model before reasoning (cached, once per figure). Default on (as in the UI); --no-verbalize-figures to switch off")
    parser.add_argument("--include-universal", action="store_true", help="Also ask the 6 universal questions on documents that have benchmark questions")
    parser.add_argument("--reasoner", choices=["batch", "agentic", "hybrid", "routed"], default=DEFAULT_REASONER_MODE,
                        help="Stage 3: 'batch' all questions in one prompt (B0..D1), 'agentic' one question at a time "
                             "with tools, 'hybrid' batch first and the tool-using agent for 'not found' answers and judge retries, "
                             "'routed' document-level and figure questions to the agent, the rest batch")
    parser.add_argument("--reasoner-tool-budget", type=int, default=4, help="Max tool calls per question (agentic reasoner)")
    parser.add_argument("--run-id", default=None, help="Use this run ID (folder name) instead of the current time (parallel runs)")
    parser.add_argument("--shard", default=None, help="'I/K': process only every K-th paper starting at the I-th (parallel runs)")
    parser.add_argument("--judge-tool-budget", type=int, default=DEFAULT_JUDGE_TOOL_BUDGET,
                        help="Max search/get calls per answer for the agentic judge (4 = validated v1; 0 = exact checks only, ~65%% cheaper)")
    parser.add_argument("--see-evidence", action=argparse.BooleanOptionalAction, default=DEFAULT_SEE_EVIDENCE,
                        help="Agents SEE figures and tables as images: the answering agent may look at a figure, table or "
                             "page (view_evidence / view_page), the judge gets the images of the figures/tables an answer "
                             "cites. Default on; --no-see-evidence = text only (as before Oct 13)")
    parser.add_argument("--repeat", type=int, default=0,
                        help="Repeat number for repeated runs (E7): 1, 2, ... ask the answering and judging models again "
                             "(own cache per repeat); extraction and evaluation stay shared. 0 = normal run")
    from src.pipeline_core import MODEL_ROLES
    for role, info in MODEL_ROLES.items():
        parser.add_argument(info["flag"], dest=role, default=None,
                            help=f"{info['label']}: any OpenRouter model ID (default: {info['env']} in .env, "
                                 f"else the evaluation-based default)")
    args = parser.parse_args()
    if args.repeat:
        os.environ["RUN_SEED"] = str(args.repeat)   # inherited by every component (and shard processes)

    try:
        _run_from_args(args)
    except KeyboardInterrupt:
        _record_outcome("stopped_by_user")
        print("\nStopped by User (Ctrl+C). Finished papers are kept; run the same command again to continue.")
        raise SystemExit(130)
    except Exception as e:
        _record_outcome("failed", f"{type(e).__name__}: {e}")
        raise
