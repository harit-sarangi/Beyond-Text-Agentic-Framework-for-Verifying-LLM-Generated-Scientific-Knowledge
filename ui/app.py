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

st.title("Beyond Text: Agentic Verification Framework")
st.caption("Multimodal Scientific Knowledge Verification Pipeline")

st.markdown("---")

col1, col2, col3 = st.columns(3)
with col1:
    st.page_link("pages/1_upload.py", label="Upload & Process Documents", icon="📄")
with col2:
    st.page_link("pages/3_dashboard.py", label="View Results Dashboard", icon="📊")
with col3:
    st.page_link("pages/5_comparison.py", label="Compare Benchmarks", icon="🔍")

st.markdown("---")

# Quick stats from existing reports
try:
    import glob
    import json
    reports_dir = "reports/Stage_2_Reports"
    summary_files = glob.glob(os.path.join(reports_dir, "**", "eval_summary.json"), recursive=True)
    
    if summary_files:
        total_docs = 0
        total_precision = 0
        total_mod_acc = 0
        total_alignment = 0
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
            except Exception:
                pass
        
        if total_docs > 0:
            st.subheader("Current Benchmark Overview")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Documents Evaluated", total_docs)
            c2.metric("Avg Retrieval Precision", f"{total_precision/total_docs:.1f}%")
            c3.metric("Avg Modality Accuracy", f"{total_mod_acc/total_docs:.1f}%")
            c4.metric("Avg Evidence Alignment", f"{total_alignment/total_docs:.1f}%")
    else:
        st.info("No evaluation reports found yet. Upload documents to get started!")
except Exception as e:
    st.warning(f"Could not load existing reports: {e}")
