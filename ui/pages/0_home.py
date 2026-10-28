"""
Beyond Text: Agentic Framework for Verifying LLM-Generated Scientific Knowledge

Home page: what the app does, where to go, the latest runs, the API budget (weekly limit and monthly cap) and,
folded away, the development history. Entry point: ui/app.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import streamlit as st

from ui import corpus, home_data, kit, runs
from src.utils.pipeline_runner import pipeline_runner

ss = st.session_state

if "static_synced" not in ss:
    try:
        from src.utils.static_sync import sync_active_runs_to_static
        sync_active_runs_to_static(keep_runs_count=1)
        ss.static_synced = True
    except Exception:
        pass


@st.cache_data(ttl=120, show_spinner=False)
def _budget():
    return corpus.budget()


@st.cache_data(show_spinner=False)
def _history(stamp):
    return home_data.history_by_run()


def _history_stamp():
    try:
        return os.path.getmtime(home_data.HISTORY)
    except OSError:
        return 0


kit.header("Verify what language models say about scientific papers",
           "Ask questions about papers and get answers in which every sentence cites a text block, table or "
           "figure. A judge checks each answer against what it cites, and the results show how correct the answers "
           "are, how well the evidence supports them, and where text, tables and figures disagree.",
           eyebrow="Beyond Text")
kit.run_banner()

# ---------------------------------------------------------------- where to go
cards = [
    ("views/new_run.py", "New run", ":material/play_circle:",
     "Choose papers and questions, pick the models, check the cost estimate, start."),
    ("views/results.py", "Results", ":material/insights:",
     "Correctness, evidence support and conflicts per run, down to each answer and its evidence on the page."),
    ("pages/4_evidence.py", "Evidence", ":material/plagiarism:",
     "Look at any paper as the system sees it: text blocks, tables and figures with their identifiers."),
]
for col, (page, title, icon, text) in zip(st.columns(3), cards):
    with col.container(border=True, height="stretch"):
        st.page_link(page, label=f"**{title}**", icon=icon)
        st.caption(text)
links = st.columns(4)
links[0].page_link("views/live_run.py", label="Live run", icon=":material/monitoring:")
links[1].page_link("pages/5_comparison.py", label="Compare runs", icon=":material/compare_arrows:")
links[2].page_link("pages/6_query_bank.py", label="Questions", icon=":material/quiz:")
links[3].page_link("views/glossary.py", label="Glossary", icon=":material/menu_book:")

st.write("")
left, right = st.columns([3, 2], gap="large")

# ---------------------------------------------------------------- latest runs
hist = _history(_history_stamp())
all_runs = runs.recent_runs(15, pipeline_runner.get_status())


def _run_card(r, key):
    line = home_data.run_line(r, hist)
    with st.container(border=True):
        c1, c2 = st.columns([5, 1.2], vertical_alignment="center")
        with c1:
            color, icon = kit.VERDICTS.get(line["kind"], kit.VERDICTS["na"])
            st.markdown(f"**{line['run_id']}** &nbsp; :{color}-badge[{icon} {line['status']}]")
            facts = [f"{line['done']} of {line['total']} papers"]
            if line["questions"]:
                facts.append(f"{line['questions']:,} questions")
            if line["cost"]:
                facts.append(f"${line['cost']:.2f} without cache")
            facts += [line["source"]] + ([f"started {line['started']}"] if line["started"] else [])
            st.caption(" · ".join(facts))
        if c2.button("Results", key=f"home_open_{key}", icon=":material/insights:", use_container_width=True,
                     help="Open this run on the Results page"):
            ss.res_open = line["folder"]        # Results selects it (a hand-over key, not the widget's own)
            st.switch_page("views/results.py")


with left:
    st.subheader("Latest runs", anchor=False)
    if not all_runs:
        st.info("No runs yet. Start one under New run.")
    for i, r in enumerate(all_runs[:5]):
        _run_card(r, i)
    if len(all_runs) > 5:
        with st.expander(f"Older runs ({len(all_runs) - 5} more)"):
            for i, r in enumerate(all_runs[5:], start=5):
                _run_card(r, i)
    st.caption("Costs are nominal (what the calls would cost without the cache); the Results page shows the billed "
               "amount. A run stopped by the budget continues with the same command after the reset.")

# ---------------------------------------------------------------- budget
with right:
    st.subheader("API budget", anchor=False)
    b = home_data.budget_view(_budget(), home_data.monthly_cap())
    with st.container(border=True):
        if not b["ok"]:
            st.caption(b["text"])
        else:
            c1, c2 = st.columns(2)
            wl, wlim = b["week_left"], b["week_limit"]
            c1.metric("Left this week", "no limit" if wl is None else f"${wl:.2f}",
                      help=None if wlim is None else f"Weekly limit of the key: ${wlim:.2f}. "
                      f"Resets {b['week_reset'] or 'on Monday, 00:00 UTC'}.")
            if b["month_cap"] is None:
                c2.metric("Spent this month", "–" if b["month_spent"] is None else f"${b['month_spent']:.2f}")
            else:
                c2.metric("Left this month", "–" if b["month_left"] is None else f"${b['month_left']:.2f}",
                          help=f"Monthly cap of the organisation that owns the key: ${b['month_cap']:.2f}; the key "
                          f"has spent ${b['month_spent'] or 0:.2f} this month by its own count, and the "
                          f"organisation's count can be slightly higher. Resets {b['month_reset'] or 'on the 1st'}. "
                          "OpenRouter does not report the cap; it is set in the app (OPENROUTER_MONTHLY_CAP in .env).")
            if b["usable"] is not None and b["usable"] <= 0:
                st.error(b["text"], icon=":material/block:")
            elif b["low"]:
                st.warning(b["text"], icon=":material/warning:")
            else:
                st.caption(b["text"])
    kit.models_status_caption()

# ---------------------------------------------------------------- development history (classic charts)
st.write("")
with st.expander("Development history: every paper of every run since September"):
    st.caption("One row per paper and run from reports/run_history.jsonl, in the order they were processed. "
               "The measures changed during development, so early and late values are not directly comparable.")
    records = []
    if os.path.exists(home_data.HISTORY):
        with open(home_data.HISTORY, encoding="utf-8") as hf:
            for line in hf:
                try:
                    records.append(json.loads(line))
                except ValueError:
                    pass
    if records:
        df = pd.DataFrame(records)
        t1, t2, t3 = st.tabs(["Citations and modality", "Faithfulness and CMCI", "Cost"])
        with t1:
            cols = [c for c in ["spatial_precision", "modality_acc", "evidence_alignment"] if c in df.columns]
            if cols:
                st.line_chart(df[cols])
        with t2:
            cols = [c for c in ["nli_faithfulness", "citation_f1", "cmci"] if c in df.columns]
            if cols:
                st.line_chart(df[cols])
        with t3:
            if "cost_usd" in df.columns:
                st.line_chart(df[["cost_usd"]])
                st.caption("Nominal cost per paper in US dollars.")
        st.dataframe(df.tail(20), use_container_width=True, hide_index=True)
    else:
        st.caption("No history yet.")
