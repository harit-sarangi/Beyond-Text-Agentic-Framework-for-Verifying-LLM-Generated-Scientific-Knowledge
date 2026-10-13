"""
Summary of API spending from the cost ledger (reports/cost_ledger.jsonl).

    python cost_report.py              # totals by week and kind, cost per question per configuration
    python cost_report.py --backfill   # one-time: add entries for runs and experiments made before the ledger

Billed = what the calls of that action were charged (cache hits are free); nominal = what the action
would cost without the cache (use this to compare configurations).
"""
import argparse
import glob
import json
import os
from collections import defaultdict
from datetime import datetime

from src.utils import cost_ledger

REPORTS = os.path.join("reports", "Stage_2_Reports")


def load(ledger=cost_ledger.LEDGER):
    if not os.path.exists(ledger):
        return []
    out = []
    for line in open(ledger, encoding="utf-8"):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _run_time(run_name: str):
    try:
        return datetime.strptime(run_name.replace("Stage_2_Report_", "")[:19], "%Y-%m-%d_%H-%M-%S")
    except ValueError:
        return None


def backfill():
    """Adds ledger entries for pipeline runs and experiment results that predate the ledger."""
    have = {e.get("run") for e in load()}
    added = 0
    for d in sorted(glob.glob(os.path.join(REPORTS, "Stage_2_Report_*"))):
        name = os.path.basename(d)
        if name in have or not glob.glob(os.path.join(d, "eval_*")):
            continue
        cfg = {}
        p = os.path.join(d, "run_config.json")
        if os.path.exists(p):
            try:
                cfg = json.load(open(p, encoding="utf-8"))
            except Exception:
                pass
        t = _run_time(name)
        kind = "rescore" if "rescore" in name or "faith" in name else "pipeline_cli"
        e = cost_ledger.record_run(d, kind, cfg, wall_seconds=cfg.get("total_duration_seconds"),
                                   status="stopped" if cfg.get("stopped") else "completed",
                                   note="backfilled from run folder")
        e_time = t.isoformat() if t else None
        # rewrite the timestamp of the line just written to the run's own time
        lines = open(cost_ledger.LEDGER, encoding="utf-8").read().splitlines()
        last = json.loads(lines[-1])
        last["recorded_at"] = e_time or last["recorded_at"]
        last["backfilled"] = True
        lines[-1] = json.dumps(last, ensure_ascii=False)
        open(cost_ledger.LEDGER, "w", encoding="utf-8").write("\n".join(lines) + "\n")
        added += 1
    # experiment result files written before the ledger
    for f in glob.glob("experiments/judge_validation/results*.json"):
        key = "experiment:" + os.path.basename(f)
        if key in have:
            continue
        s = json.load(open(f, encoding="utf-8")).get("summary", {})
        cost_ledger.record({"kind": "experiment:planted_errors", "run": key, "judges": list(s),
                            "billed_usd": round(sum(v.get("billed_usd", 0) or 0 for v in s.values()), 6),
                            "nominal_usd": round(sum(v.get("nominal_usd", 0) or 0 for v in s.values()), 6) or None,
                            "backfilled": True,
                            "recorded_at_file": datetime.fromtimestamp(os.path.getmtime(f)).isoformat(timespec="seconds")})
        added += 1
    print(f"backfilled {added} entries -> {cost_ledger.LEDGER}")


def week_of(ts: str) -> str:
    try:
        d = datetime.fromisoformat(ts)
    except Exception:
        return "?"
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def report(entries):
    if not entries:
        print("ledger is empty — run with --backfill once")
        return
    by_week = defaultdict(lambda: defaultdict(float))
    for e in entries:
        ts = e.get("recorded_at_file") or e.get("recorded_at", "")
        by_week[week_of(ts)][e.get("kind", "?")] += e.get("billed_usd") or 0
    print("Billed cost by week (USD; OpenRouter weeks run Monday-Sunday, UTC)")
    for w in sorted(by_week):
        kinds = by_week[w]
        print(f"  {w}: total {sum(kinds.values()):7.2f}   " + "  ".join(f"{k} {v:.2f}" for k, v in sorted(kinds.items())))
    total = sum(e.get("billed_usd") or 0 for e in entries)
    print(f"  ledger total billed: ${total:.2f}")
    status = cost_ledger.openrouter_status()
    if status:
        this_week = week_of(datetime.now().isoformat())
        wk = sum(by_week.get(this_week, {}).values())
        print(f"  OpenRouter this week: ${status.get('usage_weekly', 0):.2f} of ${status.get('limit') or 0:.2f} "
              f"(ledger this week ${wk:.2f}); all time ${status.get('usage', 0):.2f} (ledger ${total:.2f}; "
              f"difference = calls made before the ledger existed or outside the pipeline)")

    print("\nPipeline runs: nominal cost per 100 questions by configuration (system = answering + judge + figures)")
    groups = defaultdict(list)
    for e in entries:
        if e.get("kind", "").startswith("pipeline") and e.get("questions"):
            c = e.get("config") or {}
            # agentic-judge runs before the --judge-tool-budget option (Oct 12) used 4 searches
            budget = c.get("judge_tool_budget")
            key = (c.get("reasoner_mode") or "batch", c.get("audit_mode") or "llm",
                   (4 if budget is None else budget) if c.get("audit_mode") == "agentic" else "-")
            groups[key].append(e)
    print(f"  {'answering':9s} {'judge':8s} {'tools':5s} {'runs':>4s} {'papers':>6s} {'questions':>9s} {'system $/100q':>13s} {'all $/100q':>10s} {'$/paper':>8s}")
    for key, es in sorted(groups.items(), key=lambda kv: str(kv[0])):
        q = sum(e["questions"] for e in es); p = sum(e["papers"] for e in es)
        sysn = sum(e.get("system_nominal_usd") or 0 for e in es); alln = sum(e.get("nominal_usd") or 0 for e in es)
        print(f"  {key[0]:9s} {key[1]:8s} {str(key[2]):5s} {len(es):4d} {p:6d} {q:9d} {sysn / q * 100:13.3f} {alln / q * 100:10.3f} {alln / max(p, 1):8.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backfill", action="store_true")
    args = ap.parse_args()
    if args.backfill:
        backfill()
    report(load())


if __name__ == "__main__":
    main()
