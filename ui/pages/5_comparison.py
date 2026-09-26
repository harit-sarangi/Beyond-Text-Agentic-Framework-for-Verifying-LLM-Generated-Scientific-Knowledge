"""Page 5: Multi-document benchmark comparison view."""
import streamlit as st
import os
import sys
import json
import glob

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

st.set_page_config(page_title="Benchmark Comparison", page_icon="📈", layout="wide")
st.title("📈 Benchmark Comparison")
st.caption("Compare evaluation runs and view master dashboard")

# Find available master dashboards
master_dir = "reports/Master_Reports"
if os.path.exists(master_dir):
    dashboards = glob.glob(os.path.join(master_dir, "**", "master_evaluation_dashboard.html"), recursive=True)
    dashboards.sort(key=os.path.getmtime, reverse=True)
    
    if dashboards:
        st.subheader("Master Evaluation Dashboard")
        selected_dashboard = st.selectbox(
            "Select Dashboard", 
            dashboards,
            format_func=lambda x: os.path.basename(os.path.dirname(x)) or "Global"
        )
        
        if selected_dashboard and os.path.exists(selected_dashboard):
            with open(selected_dashboard, "r", encoding="utf-8") as f:
                html_content = f.read()
            st.components.v1.html(html_content, height=900, scrolling=True)
    else:
        st.info("No master dashboards found. Run the pipeline to generate one.")
else:
    st.info("No master reports directory found.")

st.markdown("---")

# Export functionality
st.subheader("Export Results")
if st.button("Export All Results as JSON"):
    reports_dir = "reports/Stage_2_Reports"
    summary_files = glob.glob(os.path.join(reports_dir, "**", "eval_summary.json"), recursive=True)
    
    all_data = []
    for sf in summary_files:
        try:
            with open(sf, "r", encoding="utf-8") as f:
                all_data.append(json.load(f))
        except Exception:
            pass
    
    if all_data:
        json_str = json.dumps(all_data, indent=2)
        st.download_button(
            label="Download JSON",
            data=json_str,
            file_name="evaluation_results_export.json",
            mime="application/json"
        )
    else:
        st.warning("No results to export.")

if st.button("Export as CSV"):
    import pandas as pd
    reports_dir = "reports/Stage_2_Reports"
    summary_files = glob.glob(os.path.join(reports_dir, "**", "eval_summary.json"), recursive=True)
    
    rows = []
    for sf in summary_files:
        try:
            with open(sf, "r", encoding="utf-8") as f:
                data = json.load(f)
                sp = data.get("spatial_localization", {})
                mv = data.get("modality_verification", {})
                rf = data.get("reference_free_evaluation", {})
                rows.append({
                    "doc_id": data.get("doc_id"),
                    "mode": data.get("mode"),
                    "retrieval_precision": sp.get("retrieval_precision", 0),
                    "modality_accuracy": mv.get("accuracy_rate", 0),
                    "evidence_alignment": rf.get("avg_evidence_alignment", 0),
                    "faithfulness": rf.get("avg_faithfulness", 0),
                    "citation_f1": rf.get("avg_citation_f1", 0),
                    "cmci": rf.get("avg_cmci", 0),
                    "grounded_citations": sp.get("grounded_citations", 0),
                    "total_citations": sp.get("total_citations", 0)
                })
        except Exception:
            pass
    
    if rows:
        df = pd.DataFrame(rows)
        csv = df.to_csv(index=False)
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name="evaluation_results_export.csv",
            mime="text/csv"
        )
    else:
        st.warning("No results to export.")
