"""Live run: follow a run while it works, for runs started from the UI and from the command line.

Replaces the classic 'Pipeline Monitor' (all its functions are here: pause/resume/stop, progress, current
paper and step, finished papers, elapsed time, live log, last-run status, full log viewer with filter and
download, recent runs)."""
from datetime import datetime

import pandas as pd
import streamlit as st

from src.utils.pipeline_runner import pipeline_runner
from ui import corpus, kit, runs

ss = st.session_state
STATUS = {   # status -> (label, badge kind, plain explanation)
    "running": ("Running", "info", "Working now. This page refreshes itself every few seconds."),
    "paused": ("Paused", "unsupported", "Paused from the UI. Resume to continue with the next step."),
    "stopping": ("Stopping…", "contradicted", "Stop was requested. The run ends at the next safe point, after the step "
                                             "it is on (loading a model or finishing the current paper's step)."),
    "finished": ("Finished", "supported", "All papers were processed."),
    "stopped": ("Stopped", "contradicted", "The run was stopped before the end. Finished papers are kept."),
    "interrupted": ("Interrupted", "unsupported", "The run ended without finishing (closed window, crash or restart)."),
    "failed": ("Failed", "contradicted", "The run itself stopped because of an error."),
}


@st.cache_data(ttl=300, show_spinner=False)
def _datasets():
    return {d.doc_id: corpus.DATASETS[d.dataset] for d in corpus.scan_documents().values()}


def _fmt_secs(s):
    return corpus.fmt_seconds(s) if s else "–"


kit.header("Live run", "Follow a run while it works — started here or from the command line. "
           "Every paper's state, a plain account of what happened, and the full log.", eyebrow="Run the framework")

state = pipeline_runner.get_status()
all_runs = runs.recent_runs(15, state)
if not all_runs:
    st.info("No runs yet.")
    st.page_link("views/new_run.py", label="Start a new run", icon=":material/play_circle:")
    st.stop()

active = [r for r in all_runs if r.status in ("running", "paused", "stopping")]
ids = [r.run_id for r in all_runs]
if ss.get("lr_run_next") in ids:            # a queued run has started: follow it
    ss.lr_run = ss.pop("lr_run_next")
if ss.get("lr_run") not in ids:
    ss.lr_run = (active[0] if active else all_runs[0]).run_id
c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
c1.selectbox("Run", ids, key="lr_run",
             format_func=lambda i: next(f"{r.run_id}  ·  {r.source}  ·  {STATUS[r.status][0].lower()}  ·  "
                                        f"{len(r.summaries)}/{r.total} papers" for r in all_runs if r.run_id == i))
c2.page_link("views/new_run.py", label="Start a new run", icon=":material/play_circle:")


@st.fragment(run_every=4 if active else None)
def live_view():
    run = runs.load_run(next(r.folder for r in all_runs if r.run_id == ss.lr_run), pipeline_runner.get_status())
    now = pipeline_runner.get_status()
    if run.status not in ("running", "paused", "stopping") and now.get("is_running")             and now.get("run_timestamp") not in (None, "", run.run_id):
        ss.lr_run_next = now["run_timestamp"]      # the run that was queued behind this one has started
        st.rerun(scope="app")
    rows = runs.paper_rows(run, _datasets())
    tot = runs.totals(run, rows)
    label, kind, explanation = STATUS[run.status]
    if run.status == "stopped":
        label = "Stopped by User" if run.stop_kind == "user" else "Stopped: API problem"

    # --- status card -----------------------------------------------------------------------------
    with st.container(border=True):
        h1, h2 = st.columns([3, 2], vertical_alignment="center")
        with h1:
            kit.badge(label, kind)
            st.markdown(f"**{run.run_id}** — started from the {run.source}"
                        + (f" on {datetime.fromtimestamp(run.started):%a %d %b, %H:%M}" if run.started else ""))
            st.caption(runs.outcome_text(run, tot))
            if pipeline_runner.queued():
                st.info("A new run is queued. It starts automatically as soon as this run has stopped, and it "
                        "reuses the scoring models loaded here.", icon=":material/schedule:")
        with h2:
            if run.source == "UI" and run.status in ("running", "paused"):
                b1, b2 = st.columns(2)
                if run.status == "paused":
                    b1.button("Resume", icon=":material/play_arrow:", type="primary", width="stretch",
                              on_click=pipeline_runner.resume)
                else:
                    b1.button("Pause", icon=":material/pause:", width="stretch", on_click=pipeline_runner.pause,
                              help="Pauses after the current step; nothing is lost.")
                with b2.popover("Stop", icon=":material/stop:", width="stretch"):
                    st.markdown("Stop the run? Finished papers are kept; the paper in progress is not finished.")
                    st.button("Yes, stop the run", type="primary", on_click=pipeline_runner.stop)
            elif run.source == "command line" and run.status == "running":
                st.caption("Started from the terminal: stop it there with Ctrl+C. Running the same command again "
                           "continues where it stopped (finished papers are reused).")
        done_all = tot["done"] + tot["failed"]
        st.progress(min(done_all / run.total, 1.0) if run.total else 0.0,
                    text=f"{done_all} of {run.total} papers processed"
                         + (f" — now: {run.current}" + (f" ({run.current_step})" if run.current_step else "")
                            if run.status in ("running", "paused", "stopping") and run.current else ""))
        if run.source == "UI" and run.status in ("running", "paused", "stopping"):
            kit.models_status_caption()
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Done", tot["done"])
        m2.metric("Failed", tot["failed"], help="Papers that failed are skipped; the run continues with the next one.")
        m3.metric("Elapsed", _fmt_secs(tot["elapsed"]))
        m4.metric("Time left", _fmt_secs(tot["eta"]) if run.status in ("running", "paused") else "–",
                  help="Average time of the finished papers × papers left.")
        m5.metric("Billed so far", f"${tot['billed']:.2f}",
                  help=f"What OpenRouter charged. Without stored answers it would have cost ${tot['nominal']:.2f} "
                       "(nominal); stored answers from earlier runs are free.")

    # --- papers / events / log ------------------------------------------------------------------
    t1, t2, t3 = st.tabs(["Papers", "What happened", "Full log"])
    with t1:
        df = pd.DataFrame(rows)
        states = [s for s in ("in progress", "failed", "done", "waiting", "not run") if s in set(df["State"])]
        f1, f2 = st.columns(2)
        pick_state = f1.multiselect("Show", states, default=states, key="lr_states")
        dsets = sorted(x for x in df["Dataset"].unique() if x)
        pick_ds = f2.multiselect("Dataset", dsets, default=dsets, key="lr_ds") if dsets else []
        view = df[df["State"].isin(pick_state) & (df["Dataset"].isin(pick_ds) if pick_ds else True)]
        cols = [c for c in ("No.", "Paper", "Dataset", "State", "Judge", "Questions", "Correct", "Faithfulness",
                            "Time (s)", "Billed", "Note") if c in view.columns]
        st.dataframe(
            view[cols], hide_index=True, width="stretch", height=min(36 * (len(view) + 1) + 2, 560),
            column_config={
                "Paper": st.column_config.TextColumn(width="medium"),
                "Judge": st.column_config.TextColumn(help="Did the judge accept every answer after the last attempt?"),
                "Correct": st.column_config.ProgressColumn("Correct", format="percent", min_value=0, max_value=1,
                                                           help="Share of answers the correctness judge marked right "
                                                                "(papers with gold answers only)."),
                "Faithfulness": st.column_config.NumberColumn(format="%.1f%%",
                                                              help="Share of answer claims supported by the cited evidence."),
                "Billed": st.column_config.NumberColumn(format="$%.3f"),
                "Time (s)": st.column_config.NumberColumn(format="%.0f"),
            })
        st.caption("Full results with every answer are on the Results page.")
    with t2:
        feed = runs.events(run, rows)
        for when, kind_, msg in feed[:200]:
            e1, e2 = st.columns([1, 6])
            e1.caption(when)
            e2.markdown(msg)
        if len(feed) > 200:
            st.caption(f"Showing the newest 200 of {len(feed)} events.")
    with t3:
        l1, l2 = st.columns([1, 2])
        n = l1.select_slider("Lines", [50, 100, 200, 500, 1000], value=200, key="lr_lines")
        flt = l2.text_input("Show only lines containing", key="lr_filter", placeholder="e.g. ERROR, Stage 4, orkg_R193920")
        lines, total_lines = runs.log_tail(n, flt)
        st.code("".join(lines) or "The log is empty.", language="log", height=420)
        c1, c2 = st.columns([3, 1])
        c1.caption(f"Last {len(lines)} of {total_lines} lines of logs/pipeline.log (shared by all runs).")
        try:
            with open(runs.LOG_FILE, "rb") as f:
                c2.download_button("Download full log", f.read(), file_name=f"pipeline_{datetime.now():%Y%m%d_%H%M}.log",
                                   mime="text/plain", icon=":material/download:", width="stretch")
        except OSError:
            pass


live_view()
