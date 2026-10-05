"""
Utilities to sync and maintain Streamlit static reports within Streamlit's 1GB folder size limit.
Streamlit disables static serving if the static directory exceeds 1GB on startup.
This utility ensures only active/recent runs are mirrored to ui/static/reports.
"""
import os
import glob
import logging

logger = logging.getLogger(__name__)

STATIC_BASE = os.path.join("ui", "static")
STATIC_REPORTS_DIR = os.path.join(STATIC_BASE, "reports", "Stage_2_Reports")

def get_static_folder_size_bytes() -> int:
    total = 0
    if not os.path.exists(STATIC_BASE):
        return 0
    for root, _, files in os.walk(STATIC_BASE):
        for f in files:
            fp = os.path.join(root, f)
            try:
                total += os.path.getsize(fp)
            except Exception:
                pass
    return total

def sync_active_runs_to_static(keep_runs_count: int = 2) -> float:
    """Prunes ui/static/reports and mirrors only the top N most recent runs."""
    os.makedirs(STATIC_REPORTS_DIR, exist_ok=True)
    
    # Clean out current static reports directory
    for root, dirs, files in os.walk(STATIC_REPORTS_DIR, topdown=False):
        for f in files:
            try:
                os.remove(os.path.join(root, f))
            except Exception:
                pass
        for d in dirs:
            try:
                os.rmdir(os.path.join(root, d))
            except Exception:
                pass

    # Find the most recent runs in reports/Stage_2_Reports
    stage2_dir = os.path.join("reports", "Stage_2_Reports")
    if not os.path.exists(stage2_dir):
        return 0.0

    runs = sorted(
        [os.path.join(stage2_dir, d) for d in os.listdir(stage2_dir) if os.path.isdir(os.path.join(stage2_dir, d))],
        key=os.path.getmtime,
        reverse=True
    )

    linked_runs = 0
    for r_dir in runs:
        # Check if this run has report.html files
        reports = glob.glob(os.path.join(r_dir, "**", "report.html"), recursive=True)
        if not reports:
            continue
        
        # Link this run's reports
        for r_path in reports:
            proj_rel = os.path.relpath(r_path, os.path.abspath(".")).lstrip(".\\/")
            dst = os.path.join(STATIC_BASE, proj_rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(dst):
                try:
                    os.remove(dst)
                except Exception:
                    pass
            try:
                os.link(r_path, dst)
            except Exception as e:
                logger.debug("Failed to link %s: %s", r_path, e)
        
        linked_runs += 1
        if linked_runs >= keep_runs_count:
            break

    sz_mb = get_static_folder_size_bytes() / (1024 * 1024)
    logger.info("Static directory synced: %d runs, total size: %.1f MB", linked_runs, sz_mb)
    return sz_mb

def ensure_single_run_linked(run_dir: str):
    """Ensures a specific run's reports are linked in ui/static without exceeding size limit."""
    reports = glob.glob(os.path.join(run_dir, "**", "report.html"), recursive=True)
    if not reports:
        return
    
    # If adding this would make static dir too big (>750 MB), prune first
    if get_static_folder_size_bytes() > 750 * 1024 * 1024:
        sync_active_runs_to_static(keep_runs_count=1)

    for r_path in reports:
        proj_rel = os.path.relpath(r_path, os.path.abspath(".")).lstrip(".\\/")
        dst = os.path.join(STATIC_BASE, proj_rel)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                os.link(r_path, dst)
            except Exception:
                pass

if __name__ == "__main__":
    mb = sync_active_runs_to_static(keep_runs_count=2)
    print(f"Static folder now contains active runs, total size: {mb:.2f} MB")
