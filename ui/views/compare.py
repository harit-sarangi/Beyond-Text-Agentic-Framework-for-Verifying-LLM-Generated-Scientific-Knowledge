"""Compare: two runs side by side. What differs in their models and settings, their measures per dataset with the
difference, and the same measures on only the papers both runs did (like for like). Further down, folded away: all
runs from the run history, a run's master evaluation dashboard, and the export of all results (JSON, CSV).
Replaces the classic 'Benchmark Comparison' page (all its functions are here)."""
import glob
import html
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import streamlit as st

from ui import compare_data as cd, corpus, kit, results_data as rd, runs
from src.utils.pipeline_runner import pipeline_runner

ss = st.session_state
REPORTS = os.path.join("reports", "Stage_2_Reports")
esc = lambda x: html.escape(str(x))
UP, DOWN = "#1F8F86", "#C2610F"           # better / worse (always with an arrow and a sign)

kit.header("Compare runs", "Two runs side by side: what differs in how they were run, and how their results differ.",
           eyebrow="See the results")
kit.run_banner()

st.html("""<style>
.cp-tbl { border-collapse: collapse; width: 100%; font-size: 14px; font-variant-numeric: tabular-nums; }
.cp-tbl th { text-align: right; font-size: 11.5px; letter-spacing: .06em; text-transform: uppercase; opacity: .7;
  font-weight: 600; padding: 8px 10px; border-bottom: 1px solid color-mix(in srgb, currentColor 22%, transparent); }
.cp-tbl th.l, .cp-tbl td.l { text-align: left; }
.cp-tbl th.grp { text-align: center; border-bottom: 2px solid currentColor; opacity: .85; }
.cp-tbl td { padding: 9px 10px; text-align: right; border-top: 1px solid color-mix(in srgb, currentColor 10%, transparent); }
.cp-tbl td.gap, .cp-tbl th.gap { width: 14px; padding: 0; border: none; }
.cp-sub { opacity: .6; font-size: 12.5px; }
.cp-d { font-weight: 600; white-space: nowrap; }
.cp-diff td { background: color-mix(in srgb, #E0A019 12%, transparent); }
.cp-same td { opacity: .62; }
.cp-pill { border-radius: 999px; padding: 1px 9px; font-size: 12px; font-weight: 600; background: rgba(224,160,25,.22); }
.cp-mono { font-family: 'IBM Plex Mono', monospace; font-size: 12.5px; }
.cp-scroll { overflow-x: auto; }
</style>""")


# ---------------------------------------------------------------------------------------------- the runs
def _papers(folder):
    try:
        return sum(1 for d in os.listdir(folder) if d.startswith("eval_"))
    except OSError:
        return 0


@st.cache_data(ttl=300, show_spinner=False)
def _dataset_map():
    return {d.doc_id: d.dataset for d in corpus.scan_documents().values()}


@st.cache_data(show_spinner="Reading the run…", max_entries=4)
def _load(folder: str, stamp: tuple):
    return rd.load(folder, _dataset_map())


def _stamp(folder):
    cfg = os.path.join(folder, "run_config.json")
    return (os.path.getmtime(cfg) if os.path.exists(cfg) else 0, len(os.listdir(folder)))


avail = [(r, n) for r in runs.recent_runs(80, pipeline_runner.get_status()) if (n := _papers(r.folder))]
if len(avail) < 2:
    st.info("Comparing needs two runs with results; there is " + ("one" if avail else "none") + " so far.")
    st.stop()
by_folder = {r.folder: (r, n) for r, n in avail}
opts = list(by_folder)


def _label(f):
    r, n = by_folder[f]
    started = f" · started {time.strftime('%d %b %H:%M', time.localtime(r.started))}" if r.started else ""
    return f"{r.run_id} · {n} papers · {r.source}{started}"


c1, c2 = st.columns(2, gap="large")
fa = c1.selectbox("Run A", opts, index=0, format_func=_label, key="cmp_a")
fb = c2.selectbox("Run B", opts, index=1, format_func=_label, key="cmp_b")
if fa == fb:
    st.warning("Pick two different runs.", icon=":material/compare_arrows:")
    st.stop()
A, B = _load(fa, _stamp(fa)), _load(fb, _stamp(fb))
ra, rb = by_folder[fa][0].run_id, by_folder[fb][0].run_id


# ---------------------------------------------------------------------------------------------- helpers
def num(v, d=1, unit=""):
    return "–" if v is None else f"{v:.{d}f}{unit}"


def delta(v, higher_better=True, d=1, unit=""):
    if v is None:
        return '<span class="cp-sub">–</span>'
    if abs(v) < 0.05:
        return '<span class="cp-sub">±0</span>'
    good = (v > 0) == higher_better
    return (f'<span class="cp-d" style="color:{UP if good else DOWN}">{"▲" if v > 0 else "▼"} '
            f'{"+" if v > 0 else "−"}{abs(v):.{d}f}{unit}</span>')


def results_table(rows):
    head = ('<tr><th class="l"></th>' + "".join(f'<th class="gap"></th><th class="grp" colspan="3">{lab}</th>'
                                               for _, lab, _, _ in cd.MEASURES)
            + '<th class="gap"></th><th class="grp" colspan="2">CMCI conflicts</th>'
              '<th class="gap"></th><th class="grp" colspan="2">Cost per question</th></tr>'
            '<tr><th class="l">Dataset</th>' + '<th class="gap"></th><th>A</th><th>B</th><th>B − A</th>' * len(cd.MEASURES)
            + '<th class="gap"></th><th>A</th><th>B</th><th class="gap"></th><th>A</th><th>B</th></tr>')
    body = ""
    for r in rows:
        pa, pb = r["papers"]
        cells = f'<td class="l"><b>{esc(r["label"])}</b><div class="cp-sub">papers {pa or "–"} · {pb or "–"}</div></td>'
        for key, _, _, better in cd.MEASURES:
            va, vb, dv = r[key]
            cells += f'<td class="gap"></td><td>{num(va)}</td><td>{num(vb)}</td><td>{delta(dv, better)}</td>'
        conf = lambda c: "–" if not c or c[1] in (None, 0) else f'{c[0]} <span class="cp-sub">of {c[1]}</span>'
        cells += f'<td class="gap"></td><td>{conf(r["conflicts"][0])}</td><td>{conf(r["conflicts"][1])}</td>'
        money = lambda v: "–" if v is None else f"${v:.4f}"
        cells += f'<td class="gap"></td><td>{money(r["cost_q"][0])}</td><td>{money(r["cost_q"][1])}</td>'
        body += f"<tr>{cells}</tr>"
    return f'<div class="cp-scroll"><table class="cp-tbl">{head}{body}</table></div>'


# ---------------------------------------------------------------------------------------------- what differs
with kit.card("cmp_diff"):
    kit.card_head("How they were run", "What differs")
    groups = [("Models", cd.differences(cd.model_rows(A), cd.model_rows(B))),
              ("Settings", cd.differences(rd.settings(A), rd.settings(B)))]
    changed = [(g, d) for g, rows in groups for d in rows if not d[3]]
    cache = [n for n, data in (("A", A), ("B", B)) if cd.from_cache(data)]
    st.caption(("Differences: " + ", ".join(f"{d[0].lower()} ({g.lower()[:-1]})" for g, d in changed)
                + ". A change in the results below can come from these, from the papers, or from chance.")
               if changed else "Same models and settings: differences in the results come from the papers and from "
               "chance (the models do not answer exactly the same way twice).")
    if cache:
        st.caption(f"Run {' and '.join(cache)} was answered from the cache (billed almost nothing): on papers an "
                   "earlier run already did, it repeats that run's answers, so its results there are the same.")

    def diff_table(rows_by_group):
        trs = ""
        for g, rows in rows_by_group:
            if not rows:
                continue
            trs += f'<tr><td class="l" colspan="4" style="padding-top:14px"><span class="cp-sub">{g.upper()}</span></td></tr>'
            trs += "".join(
                f'<tr class="{"cp-same" if same else "cp-diff"}"><td class="l">{esc(lab)}</td>'
                f'<td class="l cp-mono">{esc(a if a is not None else "not recorded")}</td>'
                f'<td class="l cp-mono">{esc(b if b is not None else "not recorded")}</td>'
                f'<td class="l">{"" if same else "<span class=cp-pill>differs</span>"}</td></tr>' for lab, a, b, same in rows)
        return (f'<table class="cp-tbl"><tr><th class="l">Model or setting</th><th class="l">A · {esc(ra)}</th>'
                f'<th class="l">B · {esc(rb)}</th><th class="l"></th></tr>{trs}</table>')

    if changed:
        st.html(diff_table([(g, [d for gg, d in changed if gg == g]) for g, _ in groups]))
    with st.expander("All models and settings of both runs"):
        st.html(diff_table(groups))

# ---------------------------------------------------------------------------------------------- results
st.write("")
with kit.card("cmp_results"):
    kit.card_head("All papers of each run", "Results per dataset",
                  "The measures of the Results page, per dataset: A, B and the difference B − A (▲ better, ▼ worse; "
                  "for each measure higher is better). Runs on different papers are not like for like: see the next "
                  "card.")
    st.html(results_table(cd.side_by_side(rd.glance(A), rd.glance(B), rd.cost_per_group(A), rd.cost_per_group(B))))

st.write("")
shared = cd.shared_papers(A, B)
with kit.card("cmp_shared"):
    kit.card_head("Like for like", "On the papers both runs did")
    na, nb = len(A["papers"]), len(B["papers"])
    if not shared:
        st.caption("The two runs have no paper in common, so they cannot be compared like for like.")
    elif len(shared) == na == nb:
        st.caption(f"Both runs did the same {len(shared)} papers, so the table above is already like for like.")
    else:
        st.caption(f"{len(shared)} papers are in both runs (A has {na}, B has {nb}). The same measures on only those "
                   "papers: here a difference comes from the settings and from chance, not from different papers.")
        SA, SB = cd.restrict(A, shared), cd.restrict(B, shared)
        st.html(results_table(cd.side_by_side(rd.glance(SA), rd.glance(SB), rd.cost_per_group(SA),
                                              rd.cost_per_group(SB))))

# ---------------------------------------------------------------------------------------------- folded away
st.write("")
with st.expander("All runs, from the run history", icon=":material/table_rows:"):
    st.caption("One row per run: the latest result of each paper counts. Faithfulness, citation F1 and CMCI are "
               "means over the run's papers as recorded then; the measures changed during development, so early and "
               "late runs are not directly comparable. Cost is nominal (without the cache).")
    hist = cd.history_table()
    if hist:
        df = pd.DataFrame(hist)
        df["answering"] = df["answering"].map(cd.short_model)
        df["judge"] = df["judge"].map(cd.short_model)
        st.dataframe(df[["run", "date", "answering", "judge", "papers", "questions", "faithfulness", "citation_f1",
                         "cmci", "cost"]], hide_index=True, width="stretch",
                     column_config={"faithfulness": st.column_config.NumberColumn("Faithfulness", format="%.1f"),
                                    "citation_f1": st.column_config.NumberColumn("Citation F1", format="%.1f"),
                                    "cmci": st.column_config.NumberColumn("CMCI (v1)", format="%.1f"),
                                    "cost": st.column_config.NumberColumn("Cost ($, nominal)", format="%.2f")})
    else:
        st.caption("No run history yet.")

with st.expander("Master evaluation dashboard of a run", icon=":material/dashboard:"):
    dashboards = sorted(glob.glob(os.path.join("reports", "Master_Reports", "**", "master_evaluation_dashboard.html"),
                                  recursive=True), key=os.path.getmtime, reverse=True)
    if not dashboards:
        st.caption("No master dashboards yet: a run writes one when it finishes.")
    else:
        pick = st.selectbox("Dashboard", dashboards, key="cmp_dash",
                            format_func=lambda x: os.path.basename(os.path.dirname(x)) or "all runs")
        run_dir = os.path.join(REPORTS, os.path.basename(os.path.dirname(pick)).replace("Master_Report_",
                                                                                        "Stage_2_Report_"))
        if os.path.isdir(run_dir):
            try:
                from src.utils.static_sync import ensure_single_run_linked
                ensure_single_run_linked(run_dir)          # the dashboard's links to the run's files
            except Exception:
                pass
        with open(pick, encoding="utf-8") as f:
            st.components.v1.html(f.read(), height=880, scrolling=True)

with st.expander("Export all results", icon=":material/download:"):
    st.caption("Every paper of every run: its result summary as JSON, or the main measures as CSV.")
    e1, e2 = st.columns(2)
    if e1.button("Prepare JSON", key="cmp_json", width="stretch"):
        data = []
        for f in glob.glob(os.path.join(REPORTS, "**", "eval_summary.json"), recursive=True):
            try:
                with open(f, encoding="utf-8") as fh:
                    data.append(json.load(fh))
            except (OSError, ValueError):
                pass
        e1.download_button(f"Download JSON ({len(data)} papers)", json.dumps(data, indent=2),
                           "evaluation_results_export.json", "application/json", width="stretch")
    if e2.button("Prepare CSV", key="cmp_csv", width="stretch"):
        rows = []
        for f in glob.glob(os.path.join(REPORTS, "**", "eval_summary.json"), recursive=True):
            try:
                with open(f, encoding="utf-8") as fh:
                    d = json.load(fh)
            except (OSError, ValueError):
                continue
            sp, mv, rf = (d.get("spatial_localization", {}), d.get("modality_verification", {}),
                          d.get("reference_free_evaluation", {}))
            rows.append({"run": os.path.basename(os.path.dirname(os.path.dirname(f))), "doc_id": d.get("doc_id"),
                         "mode": d.get("mode"), "retrieval_precision": sp.get("retrieval_precision"),
                         "modality_accuracy": mv.get("accuracy_rate"),
                         "evidence_alignment": rf.get("avg_evidence_alignment"),
                         "faithfulness": rf.get("avg_faithfulness"), "citation_f1": rf.get("avg_citation_f1"),
                         "cmci": rf.get("avg_cmci"), "grounded_citations": sp.get("grounded_citations"),
                         "total_citations": sp.get("total_citations")})
        e2.download_button(f"Download CSV ({len(rows)} papers)", pd.DataFrame(rows).to_csv(index=False),
                           "evaluation_results_export.csv", "text/csv", width="stretch")
