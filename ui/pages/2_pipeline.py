"""Page 2: Pipeline Monitor - View running pipeline status and logs."""
import streamlit as st
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

st.set_page_config(page_title="Pipeline Monitor", page_icon="⚡", layout="wide")
st.title("Pipeline Monitor")
st.caption("View pipeline execution logs and status")

# Show log file
log_path = "logs/pipeline.log"
if os.path.exists(log_path):
    st.subheader("Pipeline Log")
    
    # Auto-refresh option
    auto_refresh = st.checkbox("Auto-refresh (every 5 seconds)")
    if auto_refresh:
        import time
        st.empty()
    
    # Read and display log
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        log_content = f.read()
    
    # Show last N lines
    lines = log_content.strip().split("\n")
    n_lines = st.slider("Lines to show", 50, 500, 200)
    recent_lines = lines[-n_lines:] if len(lines) > n_lines else lines
    
    st.code("\n".join(recent_lines), language="log")
    
    st.caption(f"Total log lines: {len(lines)}")
else:
    st.info("No pipeline log found at logs/pipeline.log. Run the pipeline to generate logs.")

# Show recent reports
st.markdown("---")
st.subheader("Recent Evaluation Reports")
import glob
import json

report_dirs = glob.glob(os.path.join("reports", "Stage_2_Reports", "Stage_2_Report_*"))
report_dirs.sort(key=os.path.getmtime, reverse=True)

if report_dirs:
    for rd in report_dirs[:5]:  # Show last 5 runs
        run_name = os.path.basename(rd)
        summaries = glob.glob(os.path.join(rd, "**", "eval_summary.json"), recursive=True)
        st.text(f"{run_name}: {len(summaries)} documents evaluated")
else:
    st.info("No evaluation runs found yet.")
