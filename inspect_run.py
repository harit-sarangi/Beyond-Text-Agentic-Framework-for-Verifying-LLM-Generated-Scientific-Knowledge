"""
Inspects a demo run or a running final run (read-only) and fails on silent problems: placeholder or missing
figure descriptions, empty answers, missing per-question metrics, failed papers, mixed models, uncommitted code.

    python inspect_run.py fixcheck2_2026-10-20
    python inspect_run.py final_A2            # also while it runs, e.g. after the first ~20 papers
"""
import os
import sys

from src.utils import run_checks as rc

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run = sys.argv[1]
    folder = run if os.path.isdir(run) else os.path.join("reports", "Stage_2_Reports", f"Stage_2_Report_{run}")
    if not os.path.isdir(folder):
        sys.exit(f"No run folder {folder}")
    sys.exit(1 if rc.print_findings(rc.inspect_run(folder)) else 0)
