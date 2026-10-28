"""
Beyond Text: Agentic Framework for Verifying LLM-Generated Scientific Knowledge

Streamlit entry point with the top menu. Run with: streamlit run ui/app.py
The pages of the first interface are kept in ui/old_pages/ (not in the menu; the redesigned pages cover them).
Light/dark mode: menu at the top right -> Settings -> Theme.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

BRAND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "brand")
st.set_page_config(page_title="Beyond Text", page_icon=os.path.join(BRAND, "icon.png"), layout="wide")
# the logo: three kinds of evidence (text, table, figure) joined into one checked answer, beside the BT monogram;
# the browser tab shows the mark alone on the dark tile
st.logo(os.path.join(BRAND, "logo.svg"), size="large")      # (an icon_image would replace it in the top menu)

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
]
from ui import kit
kit.style()          # the same width, header and transitions on every page (also the pages not yet redesigned)
st.navigation(pages, position="top").run()
