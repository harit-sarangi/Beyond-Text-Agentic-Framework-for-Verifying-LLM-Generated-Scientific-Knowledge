"""
Beyond Text: Agentic Framework for Verifying LLM-Generated Scientific Knowledge

Streamlit entry point with the top menu. Run with: streamlit run ui/app.py
Pages are being redesigned one at a time (Oct 2026); pages not yet redesigned open their classic version.
Light/dark mode: menu at the top right -> Settings -> Theme.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

st.set_page_config(page_title="Beyond Text", page_icon=":material/fact_check:", layout="wide")

# Load the scoring models once in the background when the app opens (runs wait for it; see
# evaluation_metrics.start_background_preload). Switch off with UI_PRELOAD_MODELS=0 in .env.
if os.getenv("UI_PRELOAD_MODELS", "1") != "0":
    from src.stage2_evaluation.evaluation_metrics import start_background_preload
    start_background_preload()

pages = [
    st.Page("pages/0_home.py", title="Home", icon=":material/home:", default=True),
    st.Page("views/new_run.py", title="New run", icon=":material/play_circle:", url_path="new-run"),
    st.Page("views/live_run.py", title="Live run", icon=":material/monitoring:", url_path="live-run"),
    st.Page("views/results.py", title="Results", icon=":material/insights:", url_path="results"),
    st.Page("pages/4_evidence.py", title="Evidence", icon=":material/plagiarism:", url_path="evidence"),
    st.Page("pages/5_comparison.py", title="Compare", icon=":material/compare_arrows:", url_path="compare"),
    st.Page("pages/6_query_bank.py", title="Questions", icon=":material/quiz:", url_path="questions"),
    st.Page("views/glossary.py", title="Glossary", icon=":material/menu_book:", url_path="glossary"),
    st.Page("pages/1_upload.py", title="Upload (classic)", icon=":material/history:", url_path="upload-classic"),
    st.Page("pages/2_pipeline.py", title="Live run (classic)", icon=":material/history:", url_path="monitor-classic"),
    st.Page("pages/3_dashboard.py", title="Results (classic)", icon=":material/history:", url_path="results-classic"),
]
st.navigation(pages, position="top").run()
