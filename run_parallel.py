"""
Runs evaluate_multi_papers.py as K parallel processes over disjoint shares of the papers
(every K-th paper each), all writing into one run folder; then merges the per-process
run configs into run_config.json and builds the master dashboard once.

Separate processes keep per-paper cost tracking and the local GPU models independent.
On an RTX 3060 (12 GB), 3 processes fit.

Usage (all arguments after -- go to evaluate_multi_papers.py):
    python run_parallel.py --shards 3 -- --corpus-dir data/raw_inputs/docbench --verbalize-figures \
        --audit agentic --reasoner agentic --judge-tool-budget 0
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from datetime import datetime


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", type=int, default=3, help="number of parallel processes")
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="-- followed by evaluate_multi_papers.py arguments")
    args = ap.parse_args()
    rest = args.rest[1:] if args.rest[:1] == ["--"] else args.rest
    if any(a in ("--shard", "--run-id") for a in rest):
        sys.exit("--shard and --run-id are set by run_parallel.py")

    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    from src.utils import cost_ledger
    openrouter_before = cost_ledger.openrouter_usage()
    os.makedirs("logs", exist_ok=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    t0 = time.time()
    procs = []
    for i in range(1, args.shards + 1):
        log = os.path.join("logs", f"parallel_{run_id}_shard{i}of{args.shards}.log")
        cmd = [sys.executable, "-u", "evaluate_multi_papers.py", *rest, "--run-id", run_id, "--shard", f"{i}/{args.shards}"]
        procs.append((i, log, subprocess.Popen(cmd, stdout=open(log, "w", encoding="utf-8"), stderr=subprocess.STDOUT, env=env)))
        print(f"shard {i}/{args.shards} started -> {log}")
        time.sleep(5)  # stagger model loading
    codes = {i: p.wait() for i, _, p in procs}
    wall = time.time() - t0

    stage2 = os.path.join("reports", "Stage_2_Reports", f"Stage_2_Report_{run_id}")
    master = os.path.join("reports", "Master_Reports", f"Master_Report_{run_id}")
    shards = []
    for f in sorted(glob.glob(os.path.join(stage2, "run_config_shard*.json"))):
        with open(f, encoding="utf-8") as fh:
            shards.append(json.load(fh))
    merged = {k: v for k, v in (shards[0] if shards else {}).items()
              if k not in ("shard", "total_files", "exceptions", "total_cost_usd", "total_tokens",
                           "completed_files", "failed_files", "end_time", "total_duration_seconds",
                           "total_duration_formatted", "stopped", "stopped_at_doc")}
    merged.update({
        "run_timestamp": run_id,
        "parallel_shards": args.shards,
        "total_files": sum(s.get("total_files", 0) for s in shards),
        "completed_files": sum(s.get("completed_files", 0) for s in shards),
        "failed_files": sum(s.get("failed_files", 0) for s in shards),
        "total_cost_usd": round(sum(s.get("total_cost_usd", 0) for s in shards), 6),
        "total_tokens": sum(s.get("total_tokens", 0) for s in shards),
        "exceptions": [e for s in shards for e in (s.get("exceptions") or [])],
        "total_duration_seconds": round(wall),
        "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "stopped": [s["stopped"] for s in shards if s.get("stopped")] or None,
    })
    cost_ledger.record_run(stage2, "pipeline_cli_parallel", merged, wall, openrouter_before,
                           status="completed" if all(c == 0 for c in codes.values()) else "incomplete")
    for d in (stage2, master):
        if os.path.isdir(d):
            with open(os.path.join(d, "run_config.json"), "w", encoding="utf-8") as fh:
                json.dump(merged, fh, indent=2)
    try:
        from generate_master_report import generate_master_dashboard
        generate_master_dashboard(reports_dir=stage2, output_html=os.path.join(master, "master_evaluation_dashboard.html"),
                                  output_log=os.path.join(master, "master_benchmark_report.log"))
    except Exception as e:
        print(f"master dashboard not generated: {e}")

    print(f"\nRun {run_id}: {merged['completed_files']}/{merged['total_files']} papers, "
          f"${merged['total_cost_usd']:.4f} (nominal), {wall / 60:.1f} min wall time, {args.shards} processes")
    for i, log, _ in procs:
        status = "ok" if codes[i] == 0 else ("STOPPED (API refused calls)" if codes[i] == 2 else f"exit {codes[i]}")
        print(f"  shard {i}: {status}  ({log})")
    print(f"  reports: {stage2}")
    sys.exit(0 if all(c == 0 for c in codes.values()) else 1)


if __name__ == "__main__":
    main()
