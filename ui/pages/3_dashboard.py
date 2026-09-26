"""Page 3: Results Dashboard with metrics overview and drill-down."""
import streamlit as st
import os
import sys
import json
import glob

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

st.set_page_config(page_title="Results Dashboard", page_icon="📊", layout="wide")
st.title("📊 Evaluation Results Dashboard")

# Load all evaluation summaries
reports_dir = "reports/Stage_2_Reports"
summary_files = glob.glob(os.path.join(reports_dir, "**", "eval_summary.json"), recursive=True)
summary_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)

# De-duplicate by doc_id
seen = set()
all_summaries = []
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

if not all_summaries:
    st.info("No evaluation reports found. Run the pipeline first!")
    st.stop()

total = len(all_summaries)

# KPI Cards
st.subheader("Aggregate Performance Metrics")
avg_prec = sum(s.get("spatial_localization", {}).get("retrieval_precision", 0) for s in all_summaries) / total
avg_mod = sum(s.get("modality_verification", {}).get("accuracy_rate", 0) for s in all_summaries) / total
avg_align = sum(s.get("reference_free_evaluation", {}).get("avg_evidence_alignment", 0) for s in all_summaries) / total

# New metrics averages
avg_faith = sum(s.get("reference_free_evaluation", {}).get("avg_faithfulness", 0) for s in all_summaries) / total
avg_cit_f1 = sum(s.get("reference_free_evaluation", {}).get("avg_citation_f1", 0) for s in all_summaries) / total
avg_cmci = sum(s.get("reference_free_evaluation", {}).get("avg_cmci", 0) for s in all_summaries) / total

c1, c2, c3, c4 = st.columns(4)
c1.metric("Documents", total)
c2.metric("Avg Retrieval Precision", f"{avg_prec:.1f}%")
c3.metric("Avg Modality Accuracy", f"{avg_mod:.1f}%")
c4.metric("Avg Evidence Alignment", f"{avg_align:.1f}%")

# New metrics row
c5, c6, c7 = st.columns(3)
c5.metric("Avg NLI Faithfulness", f"{avg_faith:.1f}%")
c6.metric("Avg Citation F1", f"{avg_cit_f1:.1f}%")
c7.metric("Avg CMCI (lower=better)", f"{avg_cmci:.1f}%")

st.markdown("---")

# Filter controls
col_filter1, col_filter2 = st.columns(2)
with col_filter1:
    mode_filter = st.selectbox("Filter by Mode", ["All", "REFERENCE_BASED", "REFERENCE_FREE_EXPLORATION"])
with col_filter2:
    search = st.text_input("Search Document ID")

# Apply filters
filtered = all_summaries
if mode_filter != "All":
    filtered = [s for s in filtered if s.get("mode") == mode_filter]
if search:
    filtered = [s for s in filtered if search.lower() in s.get("doc_id", "").lower()]

# Document table
st.subheader(f"Document Results ({len(filtered)} documents)")

import pandas as pd
rows = []
for s in filtered:
    sp = s.get("spatial_localization", {})
    mv = s.get("modality_verification", {})
    rf = s.get("reference_free_evaluation", {})
    rows.append({
        "Document ID": s.get("doc_id", "Unknown"),
        "Mode": s.get("mode", "N/A"),
        "Retrieval Precision": f"{sp.get('retrieval_precision', 0):.1f}%",
        "Modality Accuracy": f"{mv.get('accuracy_rate', 0):.1f}%",
        "Evidence Alignment": f"{rf.get('avg_evidence_alignment', 0):.1f}%",
        "Faithfulness": f"{rf.get('avg_faithfulness', 0):.1f}%",
        "Citation F1": f"{rf.get('avg_citation_f1', 0):.1f}%",
        "CMCI": f"{rf.get('avg_cmci', 0):.1f}%",
        "Grounded": f"{sp.get('grounded_citations', 0)}/{sp.get('total_citations', 0)}"
    })

df = pd.DataFrame(rows)
st.dataframe(df, use_container_width=True, hide_index=True)

# Drill-down
st.markdown("---")
st.subheader("Document Drill-Down")
selected_doc = st.selectbox("Select a document to view detailed report", 
                            [s.get("doc_id") for s in filtered])

if selected_doc:
    # Find the report HTML
    doc_summary = next((s for s in filtered if s.get("doc_id") == selected_doc), None)
    if doc_summary:
        report_dir = os.path.dirname(doc_summary["_path"])
        report_html_path = os.path.join(report_dir, "report.html")
        
        if os.path.exists(report_html_path):
            with open(report_html_path, "r", encoding="utf-8") as f:
                html_content = f.read()
            st.components.v1.html(html_content, height=800, scrolling=True)
        else:
            st.warning("Detailed HTML report not found for this document.")
        
        # Also show raw JSON
        with st.expander("Raw Evaluation Summary (JSON)"):
            st.json(doc_summary)
