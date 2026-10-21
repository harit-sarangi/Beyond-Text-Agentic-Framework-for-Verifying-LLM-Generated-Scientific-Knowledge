"""
Checks everything a final run depends on, before it starts (Final-run checklist in ROADMAP.md).
Run it in the environment of the run (WSL for the final runs): paths are checked the way that system
resolves them. Read-only, no API calls except the key status. Exit code 1 if anything FAILs.

    python check_final_run.py --corpus-dir data/raw_inputs/eval_A
    python check_final_run.py --corpus-dir data/raw_inputs/qasper --queries-file data/new_datasets/qasper_questions.json
"""
import argparse
import sys

from src.utils import run_checks as rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--queries-file", default=None)
    ap.add_argument("--doc-ids", nargs="+", default=None)
    a = ap.parse_args()
    findings = rc.check_code() + rc.check_environment()
    data, plan = rc.check_corpus(a.corpus_dir, a.queries_file, a.doc_ids)
    findings += data + rc.check_budget(plan) + rc.check_isolation() + rc.check_machine()
    findings.append(rc.Finding("INFO", "next", "then a demo run of ~6 papers with the exact command and a separate "
                                               "--run-id, checked with: python inspect_run.py <run-id>"))
    sys.exit(1 if rc.print_findings(findings) else 0)


if __name__ == "__main__":
    main()
