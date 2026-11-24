"""Page 2: Pipeline Monitor - Real-time background execution monitor and logs."""
import streamlit as st
import os
import sys
import time
import glob
import json
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.utils.pipeline_runner import pipeline_runner

st.set_page_config(page_title="Pipeline Monitor", page_icon="⚡", layout="wide")
st.title("⚡ Pipeline Execution Monitor")
st.caption("Real-time background pipeline state, live telemetry, and system execution logs")

is_running = pipeline_runner.is_running()
runner_status = pipeline_runner.get_status()

# ==============================================================================
# 1. Active Run Section
# ==============================================================================
if is_running:
    is_paused = runner_status.get("is_paused", False) or pipeline_runner.is_paused()
    status_bg = "#422006" if is_paused else "#1e1b4b"
    status_border = "#f59e0b" if is_paused else "#6366f1"
    badge_bg = "#78350f" if is_paused else "#312e81"
    badge_color = "#fcd34d" if is_paused else "#a5b4fc"
    badge_text = "⏸️ PIPELINE PAUSED" if is_paused else "🟢 ACTIVE RUN IN BACKGROUND"

    st.markdown(f"""
    <div style="background:{status_bg};border:1px solid {status_border};border-radius:10px;padding:16px 20px;margin-bottom:16px;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
            <div>
                <span style="background:{badge_bg};color:{badge_color};padding:4px 10px;border-radius:12px;font-size:12px;font-weight:700;">
                    {badge_text}
                </span>
                <h3 style="color:#ffffff;margin:8px 0 2px 0;">Processing Document: <code>{runner_status.get('current_doc', 'Initializing')}</code> ({runner_status.get('current_index', 0)}/{runner_status.get('total_docs', 0)})</h3>
                <span style="color:#94a3b8;font-size:13px;">Stage: <strong>{runner_status.get('current_step', 'Working...')}</strong></span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_pause, col_stop, col_info = st.columns([1, 1.2, 2.8])
    with col_pause:
        if is_paused:
            if st.button("▶️ Resume Pipeline", type="primary", use_container_width=True):
                pipeline_runner.resume()
                st.toast("Pipeline resumed!", icon="▶️")
                st.rerun()
        else:
            if st.button("⏸️ Pause Pipeline", type="secondary", use_container_width=True):
                pipeline_runner.pause()
                st.toast("Pipeline paused!", icon="⏸️")
                st.rerun()

    with col_stop:
        if st.button("⏹️ Stop Complete Execution", type="secondary", use_container_width=True):
            pipeline_runner.stop()
            st.toast("Stop signal sent! Halting immediately...", icon="⏹️")
            st.rerun()

    with col_info:
        if is_paused:
            st.warning("Pipeline is suspended. Click **Resume Pipeline** to continue, or **Stop Complete Execution** to abort.")
        else:
            st.info("Pipeline executes in a persistent background worker. You can navigate between any pages freely.")

    # Progress bar
    prog = max(0.0, min(1.0, float(runner_status.get("progress", 0.0))))
    st.progress(prog, text=f"{runner_status.get('current_step', 'Processing')} ({int(prog * 100)}%)")

    # Live KPI metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Document", runner_status.get("current_doc") or "—")
    c2.metric("Active Stage", runner_status.get("current_step") or "—")
    c3.metric("Completed Documents", f"{len(runner_status.get('results', []))} / {runner_status.get('total_docs', 0)}")
    mins, secs = divmod(runner_status.get("elapsed_seconds", 0), 60)
    c4.metric("Elapsed Time", f"{mins:02d}:{secs:02d}")

    # Intermediate results
    results = runner_status.get("results", [])
    if results:
        st.subheader("Completed Documents in Current Run")
        st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)

    # Live console feed
    st.subheader("Live Execution Telemetry")
    logs = runner_status.get("logs", [])
    st.code("\n".join(logs[-25:]) if logs else "Awaiting execution logs...", language="text")

    # Auto-refresh
    time.sleep(2)
    st.rerun()

else:
    # ==============================================================================
    # 2. Idle State & Previous Run Summary
    # ==============================================================================
    col_status, col_action = st.columns([3, 1])
    with col_status:
        last_step = runner_status.get("current_step", "Idle")
        if runner_status.get("should_stop") or runner_status.get("current_step") == "Stopped by User":
            st.warning("⚠️ Pipeline is **Idle** (Execution was stopped by user).")
        elif runner_status.get("error"):
            st.error(f"⚠️ Pipeline is **Idle** (Last run encountered error: {runner_status.get('error')})")
        elif runner_status.get("results"):
            st.success(f"✅ Pipeline is **Idle** (Last run finished {len(runner_status['results'])} documents successfully).")
        else:
            st.info("⚪ Pipeline is **Idle** (No active background runs).")
    with col_action:
        st.page_link("views/new_run.py", label="Start a new run", icon=":material/play_circle:")

    # Show previous run results if available
    prev_results = runner_status.get("results", [])
    if prev_results:
        with st.expander(f"📊 Results from Last Run ({len(prev_results)} docs)", expanded=True):
            st.dataframe(pd.DataFrame(prev_results), use_container_width=True, hide_index=True)
            if runner_status.get("report_dir") and os.path.exists(runner_status.get("report_dir")):
                st.caption(f"Reports saved to: `{runner_status['report_dir']}`")

    st.markdown("---")

    # ==============================================================================
    # 3. Full Log File Viewer
    # ==============================================================================
    st.subheader("📜 Pipeline Execution Log (`logs/pipeline.log`)")
    log_path = "logs/pipeline.log"
    if os.path.exists(log_path):
        col_ctrl1, col_ctrl2 = st.columns([1, 2])
        with col_ctrl1:
            n_lines = st.slider("Lines to display", min_value=20, max_value=500, value=100, step=20)
        with col_ctrl2:
            search_query = st.text_input("Filter log lines (regex/text)", placeholder="e.g. ERROR, Stage 2, Audit")

        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            all_lines = f.readlines()

        if search_query.strip():
            filtered_lines = [l for l in all_lines if search_query.lower() in l.lower()]
        else:
            filtered_lines = all_lines

        display_lines = filtered_lines[-n_lines:] if len(filtered_lines) > n_lines else filtered_lines
        log_text = "".join(display_lines)

        st.code(log_text, language="log")
        st.caption(f"Showing {len(display_lines)} of {len(filtered_lines)} matching lines (Total log size: {len(all_lines)} lines)")

        st.download_button(
            "📥 Download Full Log",
            data="".join(all_lines),
            file_name=f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
            mime="text/plain"
        )
    else:
        st.info("No log file found at `logs/pipeline.log`. Run the pipeline to generate logs.")

    st.markdown("---")

    # ==============================================================================
    # 4. Recent Evaluation Reports
    # ==============================================================================
    st.subheader("📁 Recent Evaluation Runs")
    report_dirs = glob.glob(os.path.join("reports", "Stage_2_Reports", "Stage_2_Report_*"))
    report_dirs.sort(key=os.path.getmtime, reverse=True)

    if report_dirs:
        for rd in report_dirs[:8]:
            run_name = os.path.basename(rd)
            summaries = glob.glob(os.path.join(rd, "**", "eval_summary.json"), recursive=True)
            mod_time = datetime.fromtimestamp(os.path.getmtime(rd)).strftime("%Y-%m-%d %H:%M:%S")
            col_r1, col_r2 = st.columns([3, 1])
            with col_r1:
                st.text(f"📁 {run_name} — {len(summaries)} documents evaluated ({mod_time})")
            with col_r2:
                report_html = os.path.join(rd, "report.html")
                if os.path.exists(report_html):
                    st.caption("HTML report available")
    else:
        st.info("No evaluation runs found yet.")
