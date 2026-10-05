"""
Beyond Text: Agentic Framework for Verifying LLM-Generated Scientific Knowledge

Main Streamlit Application Entry Point.
Run with: streamlit run ui/app.py
"""
import streamlit as st
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

st.set_page_config(
    page_title="Beyond Text - Agentic Verification Framework",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark theme consistent with existing reports
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .stApp { background-color: #0f1117; }
    .metric-card {
        background: #1e2130;
        border: 1px solid #2d3148;
        border-radius: 10px;
        padding: 16px 20px;
        text-align: center;
    }
    .metric-value {
        font-size: 28px;
        font-weight: 700;
        margin-top: 4px;
    }
    .metric-label {
        font-size: 12px;
        text-transform: uppercase;
        color: #9ca3af;
        letter-spacing: 0.5px;
    }
    .stage-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 700;
    }
    .stage-pass { background: #064e3b; color: #34d399; }
    .stage-fail { background: #4c0519; color: #fda4af; }
    .stage-running { background: #1e1b4b; color: #a5b4fc; }
</style>
""", unsafe_allow_html=True)

from src.utils.ui_common import render_sidebar_status
render_sidebar_status()

if "static_synced" not in st.session_state:
    try:
        from src.utils.static_sync import sync_active_runs_to_static
        sync_active_runs_to_static(keep_runs_count=1)
        st.session_state.static_synced = True
    except Exception:
        pass

st.title("Beyond Text: Agentic Verification Framework")
st.caption("Multimodal Scientific Knowledge Verification Pipeline")

st.markdown("---")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.page_link("pages/1_upload.py", label="Upload & Process", icon="📄")
with col2:
    st.page_link("pages/3_dashboard.py", label="Results Dashboard", icon="📊")
with col3:
    st.page_link("pages/6_query_bank.py", label="Query Bank & Stress-Test", icon="⚡")
with col4:
    st.page_link("pages/5_comparison.py", label="Compare Benchmarks", icon="🔍")

st.markdown("---")

# Quick stats from existing reports
try:
    import glob
    import json
    import pandas as pd
    reports_dir = "reports/Stage_2_Reports"
    summary_files = glob.glob(os.path.join(reports_dir, "**", "eval_summary.json"), recursive=True)
    
    if summary_files:
        total_docs = 0
        total_precision = 0.0
        total_mod_acc = 0.0
        total_alignment = 0.0
        total_cost = 0.0
        total_tokens = 0
        seen = set()
        for sf in summary_files:
            try:
                with open(sf, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    doc_id = data.get("doc_id")
                    if doc_id and doc_id not in seen:
                        seen.add(doc_id)
                        total_docs += 1
                        total_precision += data.get("spatial_localization", {}).get("retrieval_precision", 0)
                        total_mod_acc += data.get("modality_verification", {}).get("accuracy_rate", 0)
                        total_alignment += data.get("reference_free_evaluation", {}).get("avg_evidence_alignment", 0)
                        cost_s = data.get("cost_summary", {})
                        total_cost += cost_s.get("total_cost_usd", 0.0)
                        total_tokens += cost_s.get("total_tokens", 0)
            except Exception:
                pass
        
        if total_docs > 0:
            st.subheader("Current Benchmark Overview")
            c1, c2, c3 = st.columns(3)
            c1.metric("Documents Evaluated", total_docs)
            c2.metric("Avg Retrieval Precision", f"{total_precision/total_docs:.1f}%")
            c3.metric("Avg Modality Accuracy", f"{total_mod_acc/total_docs:.1f}%")

            c4, c5, c6 = st.columns(3)
            c4.metric("Avg Evidence Alignment", f"{total_alignment/total_docs:.1f}%")
            c5.metric("Total Inference Spend", f"${total_cost:.5f}")
            c6.metric("Total Tokens Processed", f"{total_tokens:,}")

    # Historical Evaluation Trends
    history_file = os.path.join("reports", "run_history.jsonl")
    if os.path.exists(history_file):
        records = []
        with open(history_file, "r", encoding="utf-8") as hf:
            for line in hf:
                if line.strip():
                    try:
                        records.append(json.loads(line.strip()))
                    except Exception:
                        pass
        if records:
            st.markdown("---")
            st.subheader("📈 Historical Evaluation Trends Across Runs")
            df_hist = pd.DataFrame(records)
            
            tab_acc, tab_faith, tab_cost = st.tabs(["🎯 Precision & Modality", "🔬 Faithfulness & CMCI", "💰 Cost & Tokens"])
            with tab_acc:
                acc_cols = [c for c in ["spatial_precision", "modality_acc", "evidence_alignment"] if c in df_hist.columns]
                if acc_cols:
                    st.line_chart(df_hist[acc_cols])
            with tab_faith:
                faith_cols = [c for c in ["nli_faithfulness", "citation_f1", "cmci"] if c in df_hist.columns]
                if faith_cols:
                    st.line_chart(df_hist[faith_cols])
            with tab_cost:
                if "cost_usd" in df_hist.columns:
                    st.line_chart(df_hist[["cost_usd"]])
                    st.caption("Per-document inference cost ($) progression")

            with st.expander("Recent Execution Log History", expanded=False):
                st.dataframe(df_hist.tail(20), use_container_width=True, hide_index=True)

    elif not summary_files:
        st.info("No evaluation reports found yet. Upload documents to get started!")
except Exception as e:
    st.warning(f"Could not load existing reports: {e}")
