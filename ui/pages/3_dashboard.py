"""Page 3: Results Dashboard with run scoping, metrics overview, and drill-down."""
import streamlit as st
import os
import sys
import json
import glob
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

st.set_page_config(page_title="Results Dashboard", page_icon="📊", layout="wide")

from src.utils.ui_common import render_sidebar_status
render_sidebar_status()

st.title("📊 Evaluation Results Dashboard")
st.caption("Deep inspection of verification runs, multimodal evidence alignment, and query traces")

reports_dir = "reports/Stage_2_Reports"
if not os.path.exists(reports_dir):
    st.info("No evaluation reports directory found. Run the pipeline first!")
    st.stop()

# Discover all run folders
run_dirs = glob.glob(os.path.join(reports_dir, "Stage_2_Report_*"))
run_dirs += glob.glob(os.path.join(reports_dir, "Vectara_Run_*"))
run_dirs = sorted(list(set(run_dirs)), key=os.path.getmtime, reverse=True)

if not run_dirs:
    # Check for direct eval folders if any
    direct_evals = glob.glob(os.path.join(reports_dir, "eval_*"))
    if not direct_evals:
        st.info("No evaluation runs found. Run the pipeline to generate reports!")
        st.stop()
    run_options = ["All Historical Direct Evals"]
    run_dir_map = {"All Historical Direct Evals": reports_dir}
else:
    run_options = []
    run_dir_map = {}
    for rd in run_dirs:
        folder_name = os.path.basename(rd)
        summary_count = len(glob.glob(os.path.join(rd, "**", "eval_summary.json"), recursive=True))
        try:
            mtime = datetime.fromtimestamp(os.path.getmtime(rd)).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            mtime = "Unknown"
        label = f"{folder_name} ({summary_count} papers) — {mtime}"
        run_options.append(label)
        run_dir_map[label] = rd

    # Add Cumulative option at the end
    cumulative_label = "🌐 All Historical Unique Papers (Cumulative Summary)"
    run_options.append(cumulative_label)
    run_dir_map[cumulative_label] = reports_dir

# --- Run Selector ---
col_sel, col_stat = st.columns([3, 1])
with col_sel:
    selected_run_label = st.selectbox(
        "Select Verification Run",
        run_options,
        index=0,
        help="Select a specific pipeline run to view its exact papers and metrics, or choose the cumulative summary."
    )

selected_run_dir = run_dir_map[selected_run_label]
is_cumulative = (selected_run_label == "🌐 All Historical Unique Papers (Cumulative Summary)")

# Load summaries for selected run
all_summaries = []
if is_cumulative:
    summary_files = glob.glob(os.path.join(reports_dir, "**", "eval_summary.json"), recursive=True)
    summary_files.sort(key=os.path.getmtime, reverse=True)
    seen = set()
    for sf in summary_files:
        try:
            with open(sf, "r", encoding="utf-8") as f:
                data = json.load(f)
                doc_id = data.get("doc_id")
                if doc_id and doc_id not in seen:
                    seen.add(doc_id)
                    data["_path"] = sf
                    all_summaries.append(data)
        except Exception:
            pass
else:
    summary_files = glob.glob(os.path.join(selected_run_dir, "**", "eval_summary.json"), recursive=True)
    summary_files.sort(key=os.path.getmtime, reverse=True)
    for sf in summary_files:
        try:
            with open(sf, "r", encoding="utf-8") as f:
                data = json.load(f)
                data["_path"] = sf
                all_summaries.append(data)
        except Exception:
            pass

if not all_summaries:
    st.warning("No evaluation summaries found inside the selected run directory.")
    st.stop()

total = len(all_summaries)

# Extract Run Metadata from run_config.json
run_reasoner = "Unknown"
run_auditor = "Unknown"
run_total_cost = 0.0
run_total_tokens = 0
run_runtime_fmt = "N/A"
run_total_files = total
run_exceptions = []

cfg_path = os.path.join(selected_run_dir, "run_config.json")
if os.path.exists(cfg_path):
    try:
        with open(cfg_path, "r", encoding="utf-8") as f_rc:
            rc_data = json.load(f_rc)
            run_reasoner = rc_data.get("reasoning_model", run_reasoner)
            run_auditor = rc_data.get("auditor_model", run_auditor)
            run_total_cost = float(rc_data.get("total_cost_usd", 0.0))
            run_total_tokens = int(rc_data.get("total_tokens", 0))
            run_runtime_fmt = rc_data.get("total_duration_formatted", "N/A")
            run_total_files = int(rc_data.get("total_files", total))
            run_exceptions = rc_data.get("exceptions", [])
    except Exception:
        pass

# Fallback: compute total cost and tokens from all_summaries or run_history
if run_total_cost == 0.0 and all_summaries:
    run_total_cost = sum(s.get("cost_summary", {}).get("total_cost_usd", 0.0) for s in all_summaries)
if run_total_tokens == 0 and all_summaries:
    run_total_tokens = sum(s.get("cost_summary", {}).get("total_tokens", 0) for s in all_summaries)

if (run_reasoner == "Unknown" or run_auditor == "Unknown") and all_summaries:
    for s in all_summaries:
        mu = s.get("models_used", {})
        if mu.get("reasoning_model"):
            if run_reasoner == "Unknown": run_reasoner = mu.get("reasoning_model")
            if run_auditor == "Unknown": run_auditor = mu.get("auditor_model", run_auditor)
        by_mod = s.get("cost_summary", {}).get("by_model", {})
        if by_mod and (run_reasoner == "Unknown" or run_auditor == "Unknown"):
            mods = list(by_mod.keys())
            if len(mods) >= 2:
                if run_reasoner == "Unknown": run_reasoner = mods[0]
                if run_auditor == "Unknown": run_auditor = mods[1]
            elif len(mods) == 1 and run_reasoner == "Unknown":
                run_reasoner = mods[0]

if run_reasoner == "Unknown" or run_auditor == "Unknown":
    hist_path = os.path.join("reports", "run_history.jsonl")
    if os.path.exists(hist_path):
        try:
            with open(hist_path, "r", encoding="utf-8") as f_h:
                for line in f_h:
                    if line.strip():
                        h_rec = json.loads(line)
                        if h_rec.get("run_id") and h_rec["run_id"] in selected_run_label:
                            run_reasoner = h_rec.get("reasoner_model", run_reasoner)
                            run_auditor = h_rec.get("auditor_model", run_auditor)
                            break
        except Exception:
            pass

if run_reasoner == "Unknown":
    run_reasoner = os.getenv("REASONING_LLM_MODEL", "z-ai/glm-5.3-flash")
if run_auditor == "Unknown":
    run_auditor = os.getenv("AUDITOR_LLM_MODEL", "google/gemini-3.8-flash")

with col_stat:
    if run_total_files > total:
        st.metric("Papers Completed", f"{total} / {run_total_files}", delta=f"-{run_total_files - total} failed", delta_color="inverse")
    else:
        st.metric("Papers in Run", total)

# Banner: Models, Total Runtime, Total Inference Cost, Total Tokens
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
with col_m1:
    st.markdown(f"""
    <div style="background:#111827;border:1px solid #1f2937;border-radius:8px;padding:10px 14px;margin-bottom:12px;">
        <span style="color:#94a3b8;font-size:11px;text-transform:uppercase;letter-spacing:0.5px;font-weight:600;">🧠 Reasoner Model</span>
        <div style="color:#38bdf8;font-weight:700;font-size:13px;font-family:monospace;margin-top:2px;">{run_reasoner}</div>
    </div>
    """, unsafe_allow_html=True)
with col_m2:
    st.markdown(f"""
    <div style="background:#111827;border:1px solid #1f2937;border-radius:8px;padding:10px 14px;margin-bottom:12px;">
        <span style="color:#94a3b8;font-size:11px;text-transform:uppercase;letter-spacing:0.5px;font-weight:600;">⚖️ Auditor Model</span>
        <div style="color:#a78bfa;font-weight:700;font-size:13px;font-family:monospace;margin-top:2px;">{run_auditor}</div>
    </div>
    """, unsafe_allow_html=True)
with col_m3:
    st.markdown(f"""
    <div style="background:#111827;border:1px solid #1f2937;border-radius:8px;padding:10px 14px;margin-bottom:12px;">
        <span style="color:#94a3b8;font-size:11px;text-transform:uppercase;letter-spacing:0.5px;font-weight:600;">⏱️ Total Runtime</span>
        <div style="color:#10b981;font-weight:700;font-size:14px;font-family:monospace;margin-top:2px;">{run_runtime_fmt}</div>
    </div>
    """, unsafe_allow_html=True)
with col_m4:
    cost_str = f"${run_total_cost:.5f}" if run_total_cost > 0 else "$0.00"
    st.markdown(f"""
    <div style="background:#111827;border:1px solid #1f2937;border-radius:8px;padding:10px 14px;margin-bottom:12px;">
        <span style="color:#94a3b8;font-size:11px;text-transform:uppercase;letter-spacing:0.5px;font-weight:600;">💰 Total Inference Cost</span>
        <div style="color:#f59e0b;font-weight:700;font-size:14px;font-family:monospace;margin-top:2px;">{cost_str} <span style="font-size:11px;color:#94a3b8;">({run_total_tokens:,} tok)</span></div>
    </div>
    """, unsafe_allow_html=True)

# Exception & Diagnostic Warning Section if any paper encountered errors
if run_exceptions:
    with st.expander(f"⚠️ Run Diagnostics: {len(run_exceptions)} Paper(s) Encountered Exceptions", expanded=True):
        st.caption("The following papers failed to complete all stages during this execution run. Click to view failure causes:")
        for exc in run_exceptions:
            st.error(
                f"**Document**: `{exc.get('doc_id', 'Unknown')}` ({exc.get('filename', 'Unknown')}) &bull; "
                f"**Stage**: `{exc.get('stage', 'Unknown')}`\n\n"
                f"**Error**: `{exc.get('error', 'Unknown')}`"
            )

# --- KPI Cards ---
st.subheader("Run Performance Overview")
avg_prec = sum(s.get("spatial_localization", {}).get("retrieval_precision", 0) for s in all_summaries) / total
avg_mod = sum(s.get("modality_verification", {}).get("accuracy_rate", 0) for s in all_summaries) / total
avg_align = sum(s.get("reference_free_evaluation", {}).get("avg_evidence_alignment", 0) for s in all_summaries) / total
avg_faith = sum(s.get("reference_free_evaluation", {}).get("avg_faithfulness", 0) for s in all_summaries) / total
avg_cit_f1 = sum(s.get("reference_free_evaluation", {}).get("avg_citation_f1", 0) for s in all_summaries) / total
_cmci_vals = [s.get("reference_free_evaluation", {}).get("avg_cmci") for s in all_summaries]
_cmci_vals = [v for v in _cmci_vals if v is not None]
avg_cmci = sum(_cmci_vals) / len(_cmci_vals) if _cmci_vals else None

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Avg Citation Validity", f"{avg_prec:.1f}%")
k2.metric("Avg Modality Accuracy", f"{avg_mod:.1f}%")
k3.metric("Evidence Alignment", f"{avg_align:.1f}%")
k4.metric("NLI Faithfulness", f"{avg_faith:.1f}%")
k5.metric("Citation F1", f"{avg_cit_f1:.1f}%")
k6.metric("CMCI (Conflict)", "N/A" if avg_cmci is None else f"{avg_cmci:.1f}%", help="Cross-Modal Conflict Index v2 (lower is better). Averaged only over queries citing two or more comparable modalities.")

st.markdown("---")

# Filter controls
col_filter1, col_filter2 = st.columns(2)
with col_filter1:
    mode_filter = st.selectbox("Filter by Mode", ["All", "REFERENCE_BASED", "REFERENCE_FREE_EXPLORATION"])
with col_filter2:
    search = st.text_input("Search Document ID", placeholder="e.g. 2402.03953v4")

filtered = all_summaries
if mode_filter != "All":
    filtered = [s for s in filtered if s.get("mode") == mode_filter]
if search:
    filtered = [s for s in filtered if search.lower() in str(s.get("doc_id", "")).lower()]

# Document table
st.subheader(f"Evaluated Documents ({len(filtered)} papers)")
import pandas as pd
rows = []
for s in filtered:
    sp = s.get("spatial_localization", {})
    mv = s.get("modality_verification", {})
    rf = s.get("reference_free_evaluation", {})
    rows.append({
        "Document ID": s.get("doc_id", "Unknown"),
        "Mode": s.get("mode", "N/A"),
        "Citation Validity": f"{sp.get('retrieval_precision', 0):.1f}%",
        "Modality Accuracy": f"{mv.get('accuracy_rate', 0):.1f}%",
        "Evidence Alignment": f"{rf.get('avg_evidence_alignment', 0):.1f}%",
        "Faithfulness": f"{rf.get('avg_faithfulness', 0):.1f}%",
        "Citation F1": f"{rf.get('avg_citation_f1', 0):.1f}%",
        "CMCI": "N/A" if rf.get("avg_cmci") is None else f"{rf['avg_cmci']:.1f}%",
        "Grounded Citations": f"{sp.get('grounded_citations', 0)} / {sp.get('total_citations', 0)}"
    })

df = pd.DataFrame(rows)
st.dataframe(df, use_container_width=True, hide_index=True)

# Document Drill-Down
st.markdown("---")
st.subheader("🔬 Document Trace & Verification Drill-Down")

doc_ids_available = [s.get("doc_id") for s in filtered if s.get("doc_id")]

# Check if a specific document is requested via URL query params (e.g. ?doc=Sushant_Aggarwal_Doc)
default_idx = 0
query_doc = st.query_params.get("doc")
if query_doc and query_doc in doc_ids_available:
    default_idx = doc_ids_available.index(query_doc)

selected_doc = st.selectbox(
    "Select Paper to Inspect",
    doc_ids_available,
    index=default_idx,
    help="Examine complete query responses, cited multimodal bounding boxes, and audit trajectories."
)

if selected_doc:
    doc_summary = next((s for s in filtered if s.get("doc_id") == selected_doc), None)
    if doc_summary:
        report_dir = os.path.dirname(doc_summary["_path"])
        report_html_path = os.path.join(report_dir, "report.html")

        tab_trace, tab_json = st.tabs(["📄 Full Interactive Verification Trace", "📦 Raw JSON Summary"])

        with tab_trace:
            if os.path.exists(report_html_path):
                with open(report_html_path, "r", encoding="utf-8") as f:
                    html_content = f.read()
                st.components.v1.html(html_content, height=900, scrolling=True)
            else:
                st.warning(f"Detailed HTML report not found at `{report_html_path}`.")

        with tab_json:
            st.json(doc_summary)
