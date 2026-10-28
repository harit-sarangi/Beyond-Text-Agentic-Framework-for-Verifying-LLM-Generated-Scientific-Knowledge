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
    "running": ("Running", "info", "Working now. This part of the page refreshes itself every 15 seconds."),
    "paused": ("Paused", "unsupported", "Paused from the UI. Resume to continue with the next step."),
    "stopping": ("Stopping…", "contradicted", "Stop was requested. The run ends at the next safe point, after the step "
                                             "it is on (loading a model or finishing the current paper's step)."),
    "finished": ("Finished", "supported", "All papers were processed."),
    "stopped": ("Stopped", "contradicted", "The run was stopped before the end. Finished papers are kept."),
    "interrupted": ("Interrupted", "unsupported", "The run ended without finishing (closed window, crash or restart)."),
    "failed": ("Failed", "contradicted", "The run itself stopped because of an error."),
}


@st.cache_data(ttl=600, show_spinner=False)
def _docs():
    """All papers (one scan of 1,414 paper folders takes ~5 s when the app reads D: from WSL)."""
    return corpus.scan_documents()


@st.cache_data(ttl=600, show_spinner=False)
def _datasets():
    return {d.doc_id: corpus.DATASETS[d.dataset] for d in _docs().values()}


@st.cache_data(ttl=600, show_spinner=False)
def _doc_plan():
    """{doc_id: (dataset, questions, planned s/question)} with the standard questions: the paper's own questions,
    or the general questions for papers without any (as the runner asks them)."""
    n_general = len(corpus.full_query_bank().get("_universal_queries") or []) or 8
    return {d.doc_id: (d.dataset, d.n_benchmark or n_general, corpus.SECONDS_PER_Q[d.dataset])
            for d in _docs().values()}


def _standard_questions(cfg: dict) -> bool:
    """True if the run asked each paper its standard questions (nothing added or replaced), so the number of
    questions per paper is known in advance."""
    src = cfg.get("query_source") or ""
    return not (cfg.get("user_custom_queries") or cfg.get("paper_specific_queries") or cfg.get("custom_queries")
                or cfg.get("question_plan_content") or cfg.get("include_universal_with_benchmark")
                or src.startswith(("Custom", "Add Custom")))


REFRESH_SECONDS = 15        # papers take 1-5 minutes; refreshing more often only made the page dim (Oct 19)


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
def _run_label(run_id):
    """The picker shows only what does not change (it is drawn once per page load); the live status and
    counts are in the card below, which refreshes itself."""
    r = next((r for r in all_runs if r.run_id == run_id), None)
    if r is None:
        return run_id
    when = datetime.fromtimestamp(r.started).strftime("%b %d, %H:%M") if r.started else ""
    return "  ·  ".join(x for x in (r.run_id, r.source, f"started {when}" if when else "") if x)


c1.selectbox("Run", ids, key="lr_run", format_func=_run_label)
c2.page_link("views/new_run.py", label="Start a new run", icon=":material/play_circle:")


def _copy_to_new_run(cfg: dict, run_id: str):
    """Fills New run with a run's papers, questions, settings and models (then opens it at step 4)."""
    from src.pipeline_core import MODEL_ROLES
    docs = _docs()
    ss.nr_selected = [d for d in cfg.get("doc_ids", []) if d in docs]
    for key, rk, default in (("nr_reasoner", "reasoner_mode", "routed"), ("nr_audit", "audit_mode", "agentic"),
                             ("nr_retries", "max_retries", 2), ("nr_see", "see_evidence", True),
                             ("nr_verbalize", "verbalize_figures", True), ("nr_repeat", "repeat", 0),
                             ("nr_universal", "include_universal_with_benchmark", False)):
        ss[key] = cfg.get(rk) if cfg.get(rk) is not None else default
    ss.nr_judge_budget = cfg.get("judge_tool_budget") or 0
    for role in MODEL_ROLES:
        if (cfg.get("models") or {}).get(role):
            ss[f"nr_model_{role}"] = cfg["models"][role]
    plan = cfg.get("question_plan_content") or {}
    if plan:                                                     # command-line run with a UI question plan
        mode, all_q = plan.get("mode", "none"), plan.get("all_papers", [])
        paper_q, only = plan.get("paper_questions", {}), plan.get("only_these", [])
    elif cfg.get("custom_queries"):                              # command-line --custom-queries
        mode, all_q, paper_q, only = cfg.get("custom_mode") or "only", \
            [{"question": q} for q in cfg["custom_queries"]], {}, []
    else:                                                        # UI run
        src = cfg.get("query_source") or ""
        mode = "add" if src.startswith("Add Custom") else "only" if src.startswith("Custom Queries") else "none"
        all_q, paper_q = cfg.get("user_custom_queries") or [], cfg.get("paper_specific_queries") or {}
        only = cfg.get("paper_only_questions") or []
    ss.nr_custom_mode = mode if all_q else "none"
    ss.nr_typed = "\n".join(q.get("question", "") for q in all_q)
    ss.nr_file_questions = []
    ss.nr_paper_questions = {k: list(v) for k, v in paper_q.items() if k in ss.nr_selected}
    ss.nr_paper_only = [d for d in only if d in ss.nr_paper_questions]
    ss.nr_step = 4
    ss.nr_copied_from = run_id
    st.switch_page("views/new_run.py")


def _start_continue(config):
    if not pipeline_runner.start(config):
        st.session_state.lr_msg = "Another run is active or already queued; continue this run afterwards."


def run_actions(run, tot):
    """Continue / retry failed papers / copy into New run, for a run that is not active."""
    from src.utils import run_resume
    if run.status in ("running", "paused", "stopping"):
        return
    st.divider()
    a1, a2 = st.columns([2, 1], vertical_alignment="center")
    left = run.total - tot["done"]
    retry = run.status == "finished" and tot["failed"] > 0
    can_continue = run.status in ("stopped", "interrupted", "failed") or retry
    with a1:
        if not can_continue:
            st.caption("Nothing left to continue: every paper of this run was processed.")
        elif run.source == "command line":
            with st.popover(f"Continue in the terminal ({left} paper{'s' if left != 1 else ''} left)",
                            icon=":material/terminal:"):
                cmd = run.config.get("command") or "python evaluate_multi_papers.py <the original options>"
                if "--run-id" not in cmd:
                    cmd += f" --run-id {run.run_id}"
                st.code(cmd, language="bash")
                st.caption("Runs the same command in the same run folder: finished papers are skipped, the rest are "
                           "processed with the recorded settings. If the settings or the code changed, the command "
                           "refuses and says why.")
        else:
            path_of = lambda d, _all=_docs(): _all[d].path if d in _all else None
            config, problems, n = run_resume.ui_continue_config(run.folder, path_of)
            label = (f"Retry {tot['failed']} failed paper{'s' if tot['failed'] != 1 else ''}" if retry
                     else f"Continue this run ({n} paper{'s' if n != 1 else ''} left)")
            if problems:
                st.button(label, disabled=True, icon=":material/play_arrow:")
                st.caption("Cannot continue: " + "; ".join(problems) + ". Use 'Use in New run' to start it again as a new run.")
            else:
                with st.popover(label, icon=":material/play_arrow:"):
                    st.markdown(f"Process the **{n}** paper{'s' if n != 1 else ''} not done yet, in this run's "
                                "folder, with the run's recorded settings, models and questions. Finished papers "
                                "keep their results, so the run stays one complete result.")
                    st.button("Start", type="primary", on_click=_start_continue, args=(config,), key="lr_continue_go")
            if st.session_state.get("lr_msg"):
                st.warning(st.session_state.pop("lr_msg"))
    if a2.button("Use in New run", icon=":material/content_copy:", width="stretch", key="lr_copy",
                 help="Opens New run with this run's papers, questions, settings and models, to change something "
                      "and start a new run (e.g. a comparison or a repeat)."):
        _copy_to_new_run({**run.config, "doc_ids": run.doc_ids}, run.run_id)   # doc_ids: also older runs


@st.fragment(run_every=REFRESH_SECONDS if active else None)
def live_view():
    run = runs.load_run(next(r.folder for r in all_runs if r.run_id == ss.lr_run), pipeline_runner.get_status())
    now = pipeline_runner.get_status()
    if run.status not in ("running", "paused", "stopping") and now.get("is_running")             and now.get("run_timestamp") not in (None, "", run.run_id):
        ss.lr_run_next = now["run_timestamp"]      # the run that was queued behind this one has started
        st.rerun(scope="app")
    rows = runs.paper_rows(run, _datasets())
    tot = runs.totals(run, rows, _doc_plan() if _standard_questions(run.config) else None)
    label, kind, explanation = STATUS[run.status]
    if run.status == "stopped":
        label = "Stopped by User" if run.stop_kind == "user" else "Stopped: API problem"

    # --- status card -----------------------------------------------------------------------------
    with kit.card("run_status"):
        h1, h2 = st.columns([3, 2], vertical_alignment="center")
        with h1:
            kit.badge(label, kind)
            st.markdown(f"**{run.run_id}** — started from the {run.source}"
                        + (f" on {datetime.fromtimestamp(run.started):%a %d %b, %H:%M}" if run.started else ""))
            st.caption(runs.outcome_text(run, tot))
            if run.status == "stopped" and run.stop_kind == "api" and run.note:
                with st.expander("Technical details", icon=":material/code:"):
                    st.code(run.note, language=None, wrap_lines=True)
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
        m3.metric("Working time", _fmt_secs(tot["working"] or tot["elapsed"]),
                  help="Time spent processing papers, added up over all sessions of this run; pauses between "
                       "sessions (for example waiting for the weekly budget reset) are not counted. "
                       f"Since the first start: {_fmt_secs(tot['elapsed'])}"
                       + (f"; this session ({tot['sessions']} so far): {_fmt_secs(tot['session'])}."
                          if tot["sessions"] > 1 else "."))
        m4.metric("Time left", _fmt_secs(tot["eta"]) if run.status in ("running", "paused") else "–",
                  help="For each dataset: its time per question in this run (once 3 of its papers are done) × "
                       "its questions still to ask. Datasets not reached yet use the planned time, adjusted to how "
                       "fast this run is so far. Runs with your own questions: average time per paper × papers left.")
        m5.metric("Billed so far", f"${tot['billed']:.2f}",
                  help=f"What OpenRouter charged. Without stored answers it would have cost ${tot['nominal']:.2f} "
                       "(nominal); stored answers from earlier runs are free.")
        run_actions(run, tot)

    # --- papers / events / log ------------------------------------------------------------------
    t1, t2, t3 = st.tabs(["Papers", "What happened", "Full log"])
    with t1:
        df = pd.DataFrame(rows)
        states = [s for s in ("in progress", "failed", "done", "waiting", "waiting (redo)", "not run",
                              "not run (failed earlier)") if s in set(df["State"])]
        f1, f2 = st.columns(2)
        pick_state = f1.multiselect("Show", states, default=states, key="lr_states")
        dsets = sorted(x for x in df["Dataset"].unique() if x)
        pick_ds = f2.multiselect("Dataset", dsets, default=dsets, key="lr_ds") if dsets else []
        view = df[df["State"].isin(pick_state) & (df["Dataset"].isin(pick_ds) if pick_ds else True)]
        cols = [c for c in ("No.", "Paper", "Dataset", "State", "Judge", "Questions", "Correct", "Faithfulness",
                            "Time (s)", "Billed", "Note") if c in view.columns]
        st.dataframe(
            view[cols], hide_index=True, placeholder="", width="stretch", height=min(36 * (len(view) + 1) + 2, 560),
            column_config={
                "Paper": st.column_config.TextColumn(width="medium"),
                "Judge": st.column_config.TextColumn(help="After the last attempt: did the judge accept every answer "
                                                          "(all accepted) or reject some (some rejected)?"),
                "Correct": st.column_config.ProgressColumn("Correct", format="percent", min_value=0, max_value=1,
                                                           help="Share of answers right against the gold answer: the "
                                                                "correctness judge's verdicts, or for ORKG EmpiRE the label "
                                                                "accuracy (papers with gold answers only)."),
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
