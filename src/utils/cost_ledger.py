"""
Cost ledger: one JSON line per paid action (pipeline runs from the CLI or the UI, experiments),
appended to reports/cost_ledger.jsonl. It keeps a complete, auditable record of API spending for
budget control and for reporting cost-effectiveness (cost per paper / question per configuration).

Each entry stores the configuration, the number of papers and questions, billed and nominal cost
(billed = OpenRouter's billed cost of the calls made; nominal = as if no response came from the
cache), cost per stage, tokens, time, and — when the API key is reachable — OpenRouter's own usage
counter before and after, so the ledger can be reconciled with the provider's bill.
Summaries: `python cost_report.py`.
"""
import glob
import json
import os
from datetime import datetime
from typing import Optional

LEDGER = os.path.join("reports", "cost_ledger.jsonl")
SYSTEM_STAGES = ("Stage 1", "Stage 3", "Stage 4")   # system cost; Stage 2 calls are evaluation cost


def openrouter_status() -> Optional[dict]:
    """The API key's own counters from OpenRouter (usage, usage_weekly, limit, ...), or None."""
    try:
        import urllib.request
        from dotenv import load_dotenv
        load_dotenv()
        key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not key:
            return None
        req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"})
        return json.load(urllib.request.urlopen(req, timeout=10)).get("data", {})
    except Exception:
        return None


def openrouter_usage() -> Optional[float]:
    """Total usage of the API key in USD as counted by OpenRouter (None if not reachable)."""
    try:
        import urllib.request
        from dotenv import load_dotenv
        load_dotenv()
        key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not key:
            return None
        req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"})
        data = json.load(urllib.request.urlopen(req, timeout=10)).get("data", {})
        return float(data.get("usage")) if data.get("usage") is not None else None
    except Exception:
        return None


def summarize_run_dir(run_dir: str) -> dict:
    """Cost, tokens and size of a pipeline run, from its eval_summary.json files."""
    billed = nominal = 0.0
    tokens = calls = cached = questions = papers = 0
    by_stage, by_model, datasets = {}, {}, {}
    for f in glob.glob(os.path.join(run_dir, "eval_*", "eval_summary.json")):
        try:
            s = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        c = s.get("cost_summary") or {}
        papers += 1
        doc = s.get("doc_id", "")
        ds = "docbench" if doc.startswith("docbench_") else "orkg" if doc.startswith("orkg_") else "other"
        datasets[ds] = datasets.get(ds, 0) + 1
        billed += c.get("billed_cost_usd", 0) or 0
        nominal += c.get("total_cost_usd", 0) or 0
        tokens += c.get("total_tokens", 0) or 0
        calls += c.get("total_api_calls", 0) or 0
        cached += c.get("cached_api_calls", 0) or 0
        for st, v in (c.get("by_stage") or {}).items():
            by_stage[st] = round(by_stage.get(st, 0) + (v.get("cost_usd", 0) or 0), 6)
        for m, v in (c.get("by_model") or {}).items():
            by_model[m] = round(by_model.get(m, 0) + (v.get("cost_usd", 0) or 0), 6)
        rb = s.get("reference_free_evaluation", {}).get("query_scores")
        questions += len(rb) if isinstance(rb, list) else 0
    system_nominal = sum(v for k, v in by_stage.items() if k.startswith(SYSTEM_STAGES))
    return {"papers": papers, "questions": questions, "datasets": datasets,
            "billed_usd": round(billed, 6), "nominal_usd": round(nominal, 6),
            "system_nominal_usd": round(system_nominal, 6), "evaluation_nominal_usd": round(nominal - system_nominal, 6),
            "nominal_usd_per_paper": round(nominal / papers, 6) if papers else None,
            "nominal_usd_per_question": round(nominal / questions, 6) if questions else None,
            "system_usd_per_question": round(system_nominal / questions, 6) if questions else None,
            "tokens": tokens, "api_calls": calls, "cached_api_calls": cached,
            "by_stage_nominal_usd": by_stage, "by_model_nominal_usd": by_model}


def record(entry: dict, ledger: str = LEDGER) -> dict:
    """Appends one entry (adds a timestamp); never raises."""
    entry = {"recorded_at": datetime.now().isoformat(timespec="seconds"), **entry}
    try:
        os.makedirs(os.path.dirname(ledger), exist_ok=True)
        with open(ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"  [cost ledger] could not record: {e}")
    return entry


def record_run(run_dir: str, kind: str, config: dict = None, wall_seconds: float = None,
               openrouter_before: Optional[float] = None, status: str = "completed", note: str = None) -> dict:
    """Ledger entry for a pipeline run folder (reports/Stage_2_Reports/<run>)."""
    after = openrouter_usage() if openrouter_before is not None else None
    cfg = config or {}
    entry = {
        "kind": kind, "run": os.path.basename(os.path.normpath(run_dir)), "status": status,
        "config": {k: cfg.get(k) for k in ("reasoner_mode", "reasoner_tool_budget", "audit_mode", "judge_tool_budget",
                                           "reasoning_model", "auditor_model", "verbalize_figures", "max_retries",
                                           "parallel_shards", "query_source") if k in cfg},
        **summarize_run_dir(run_dir),
        "wall_seconds": round(wall_seconds, 1) if wall_seconds is not None else None,
        "openrouter_usage_before": openrouter_before, "openrouter_usage_after": after,
        "openrouter_delta_usd": round(after - openrouter_before, 6) if after is not None and openrouter_before is not None else None,
    }
    if note:
        entry["note"] = note
    return record(entry)
