"""Compare: two runs side by side. What differs in their models and settings, their measures per dataset with the
difference, and the same measures on only the papers both runs did (like for like). Further down, folded away: all
runs from the run history and the export of all results (JSON, CSV). Replaces the classic 'Benchmark Comparison'
page; its view of the older 'master evaluation dashboard' (an HTML summary with the measures of September) was left
out on purpose (Oct 28)."""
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
MD_DOLLAR = "\\$"                         # a dollar sign in Markdown text (not maths)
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
.cp-eff td { vertical-align: top; }
.cp-c { text-align: left !important; min-width: 190px; }
.cp-chance { opacity: .7; }
.cp-tag, .cp-tag-clear { border-radius: 999px; padding: 0 7px; font-size: 11.5px; font-weight: 600; margin-left: 4px; }
.cp-tag { background: color-mix(in srgb, currentColor 10%, transparent); opacity: .75; }
.cp-tag-clear { background: color-mix(in srgb, currentColor 18%, transparent); }
.cp-verdict { font-family: 'Source Serif 4', serif; font-size: 1.15rem; line-height: 1.45; margin: 4px 0 14px 0; }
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


# the two runs can come from the address (/compare?a=final_A2&b=final_A), so a comparison can be linked to
qp = st.query_params
pos = lambda rid, default: next((i for i, f in enumerate(opts) if by_folder[f][0].run_id == rid), default)
if "cmp_a" in ss:                  # after the first visit the pickers decide, not the address (it lags one step)
    qp = {}
c1, c2 = st.columns(2, gap="large")
fa = c1.selectbox("A · the baseline (for K1–K5: the default run)", opts, index=pos(qp.get("a"), 0),
                  format_func=_label, key="cmp_a")
fb = c2.selectbox("B · the run compared with it", opts, index=pos(qp.get("b"), 1), format_func=_label, key="cmp_b")
st.query_params.update(a=by_folder[fa][0].run_id, b=by_folder[fb][0].run_id)
if fa == fb:
    st.warning("Pick two different runs.", icon=":material/compare_arrows:")
    st.stop()
A, B = _load(fa, _stamp(fa)), _load(fb, _stamp(fb))
ra, rb = by_folder[fa][0].run_id, by_folder[fb][0].run_id
cmp = cd.comparability(A, B)
mode, shared = cmp["mode"], cmp["shared"]
na, nb = cmp["papers"]


# ---------------------------------------------------------------------------------------------- helpers
def num(v, d=1):
    return "–" if v is None else f"{v:.{d}f}"


def signed(v, d=1):
    return f'{"+" if v > 0 else "−" if v < 0 else "±"}{abs(v):.{d}f}'


def diff_table(rows_by_group, follows=(), repeat=()):
    """follows: labels of differences that only follow from another one; repeat: the repeat number (both marked, not
    counted)."""
    trs = ""
    for g, rows in rows_by_group:
        if not rows:
            continue
        trs += f'<tr><td class="l" colspan="4" style="padding-top:14px"><span class="cp-sub">{g.upper()}</span></td></tr>'
        trs += "".join(
            f'<tr class="{"cp-same" if same else "cp-diff"}"><td class="l">{esc(lab)}</td>'
            f'<td class="l cp-mono">{esc(a if a is not None else "not recorded")}</td>'
            f'<td class="l cp-mono">{esc(b if b is not None else "not recorded")}</td>'
            f'<td class="l">{"" if same else ("<span class=cp-tag>follows from it</span>" if (g, lab) in follows else "<span class=cp-tag>repeat</span>" if (g, lab) in repeat else "<span class=cp-pill>differs</span>")}</td></tr>'
            for lab, a, b, same in rows)
    return (f'<table class="cp-tbl"><tr><th class="l">Model or setting</th><th class="l">A · {esc(ra)}</th>'
            f'<th class="l">B · {esc(rb)}</th><th class="l"></th></tr>{trs}</table>')


@st.cache_data(show_spinner="Comparing…", max_entries=8)
def _effects(fa, sa, fb, sb, mode):
    """Per dataset: every measure's difference B − A with its 95% range, McNemar for right/wrong answers, CMCI
    conflicts; paired on the shared papers (effect, repeat) or unpaired on all papers (replication, none)."""
    A, B = _load(fa, sa), _load(fb, sb)
    paired = mode in ("effect", "repeat")
    if paired:
        docs = cd.shared_papers(A, B)
        A, B = cd.restrict(A, docs), cd.restrict(B, docs)
    groups = [g for g in rd.groups_in(A) if g in set(rd.groups_in(B))]
    out = []
    for g in groups:
        qa = [q for q in A["questions"] if q["group"] == g]
        qb = [q for q in B["questions"] if q["group"] == g]
        eff = {k: (cd.paired_effect if paired else cd.unpaired_effect)(qa, qb, get) for k, _, get, _ in cd.EFFECTS}
        conf = lambda qs: (sum(1 for q in qs if q["cmci"] is not None and q["cmci"] > 0),
                           sum(1 for q in qs if q["cmci"] is not None))
        per_paper = {k: ([v / n for v, n in cd._sums(qa, get).values()], [v / n for v, n in cd._sums(qb, get).values()])
                     for k, _, get, _ in cd.EFFECTS}
        out.append({"label": rd.label_of(g), "effects": eff, "mcnemar": cd.mcnemar(qa, qb) if paired else None,
                    "per_paper": per_paper,
                    "cmci": (conf(qa), conf(qb)),
                    "papers": (len({q["doc"] for q in qa}), len({q["doc"] for q in qb}))})
    return out, cd.per_question_cost(A), cd.per_question_cost(B)


def cell(e, better):
    if not e:
        return '<td class="cp-c"><span class="cp-sub">–</span></td>'
    d, sure = e["diff"], cd.clear(e)
    good = (d > 0) == better
    head = (f'<span class="cp-d" style="color:{UP if good else DOWN}">{"▲" if d > 0 else "▼"} {signed(d)}</span>'
            if sure else f'<span class="cp-d cp-chance">{signed(d)}</span>')
    rng = f'range {signed(e["lo"])} to {signed(e["hi"])}' if e["lo"] is not None else "too few papers for a range"
    tag = '<span class="cp-tag-clear">clear</span>' if sure else '<span class="cp-tag">within chance</span>'
    return (f'<td class="cp-c">{head} {tag}<div class="cp-sub">{num(e["a"])} → {num(e["b"])}</div>'
            f'<div class="cp-sub">{rng}</div></td>')


def forest(rows):
    """Forest plot: every measure and dataset as a dot at B − A with its 95% range; the line at 0 is 'no change'.
    Coloured when the range excludes 0 (teal better, orange worse), grey within chance."""
    import altair as alt
    import pandas as pd
    data = []
    for r in rows:
        for key, label, _, better in cd.EFFECTS:
            e = r["effects"][key]
            if not e or e["lo"] is None:
                continue
            sure = cd.clear(e)
            data.append({"row": f"{label} · {r['label']}", "measure": label, "dataset": r["label"], "diff": e["diff"],
                         "lo": e["lo"], "hi": e["hi"], "A": e["a"], "B": e["b"],
                         "verdict": ("better" if (e["diff"] > 0) == better else "worse") if sure else "within chance"})
    if not data:
        return
    df = pd.DataFrame(data)
    order = list(dict.fromkeys(df["row"]))
    colour = alt.Color("verdict:N", scale=alt.Scale(domain=["better", "worse", "within chance"],
                                                    range=[UP, DOWN, "#8C8F95"]), legend=alt.Legend(title=None, orient="top"))
    y = alt.Y("row:N", sort=order, title=None, axis=alt.Axis(labelLimit=320, labelOverlap=False))
    tip = [alt.Tooltip("measure:N"), alt.Tooltip("dataset:N"), alt.Tooltip("diff:Q", title="B − A", format="+.1f"),
           alt.Tooltip("lo:Q", title="range from", format="+.1f"), alt.Tooltip("hi:Q", title="range to", format="+.1f"),
           alt.Tooltip("A:Q", format=".1f"), alt.Tooltip("B:Q", format=".1f"), alt.Tooltip("verdict:N")]
    base = alt.Chart(df).encode(y=y, color=colour, tooltip=tip)
    bars = base.mark_rule(strokeWidth=3).encode(x=alt.X("lo:Q", title="B − A (points out of 100)"), x2="hi:Q")
    dots = base.mark_circle(size=90, opacity=1).encode(x="diff:Q")
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 3], color="#8C8F95").encode(x="x:Q")
    st.altair_chart((zero + bars + dots).properties(height=max(120, 26 * len(order))), width="stretch")
    st.caption("Each row: the difference B − A as a dot, its 95% range as a bar; the dashed line is no change. A bar "
               "that does not cross the line is a clear difference.")


def hills(rows):
    """How one measure is spread over the papers in A and B, as two hills (density over the papers)."""
    import altair as alt
    import pandas as pd
    with st.expander("How the papers are spread: one measure as two hills", icon=":material/area_chart:"):
        h1, h2 = st.columns(2)
        labels = {k: lab for k, lab, _, _ in cd.EFFECTS}
        key = h1.selectbox("Measure", [k for k, _, _, _ in cd.EFFECTS if k != "decline_prec"], format_func=labels.get,
                           key="cmp_hill_m")
        ds = h2.selectbox("Dataset", [r["label"] for r in rows], key="cmp_hill_d")
        r = next(x for x in rows if x["label"] == ds)
        va, vb = r["per_paper"][key]
        if len(va) < 3 or len(vb) < 3:
            st.caption("Too few papers with this measure for a hill.")
            return
        df = pd.DataFrame([{"run": f"A · {ra}", "value": v} for v in va] + [{"run": f"B · {rb}", "value": v} for v in vb])
        chart = alt.Chart(df).transform_density("value", groupby=["run"], as_=["value", "density"], extent=[0, 100],
                                                bandwidth=6).mark_area(opacity=.42, line=True).encode(
            x=alt.X("value:Q", title=f"{labels[key]} per paper (out of 100)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("density:Q", title=None, axis=alt.Axis(labels=False, ticks=False)),
            color=alt.Color("run:N", scale=alt.Scale(range=["#2a78d6", "#eb6834"]), legend=alt.Legend(title=None, orient="top")))
        st.altair_chart(chart.properties(height=220), width="stretch")
        st.caption(f"Each hill is one run: how its papers' {labels[key].lower()} values are spread ({len(va)} and "
                   f"{len(vb)} papers). A whole hill moving means most papers changed; a changed tail means a few did.")


def effects_table(rows):
    head = '<tr><th class="l">Measure</th>' + "".join(
        f'<th class="l">{esc(r["label"])}<div class="cp-sub" style="text-transform:none;letter-spacing:0">'
        f'papers {r["papers"][0]} · {r["papers"][1]}</div></th>' for r in rows) + "</tr>"
    body = ""
    for key, label, _, better in cd.EFFECTS:
        if not any(r["effects"][key] for r in rows):
            continue
        body += (f'<tr><td class="l"><b>{label}</b><div class="cp-sub">{"higher is better" if better else "lower is better"}'
                 f'</div></td>' + "".join(cell(r["effects"][key], better) for r in rows) + "</tr>")
    if any(r["mcnemar"] for r in rows):
        def mc(m):
            if not m:
                return '<td class="cp-c"><span class="cp-sub">–</span></td>'
            sure = m["p"] < 0.05
            return (f'<td class="cp-c">{m["became_right"]} became right, {m["became_wrong"]} became wrong '
                    f'{"<span class=cp-tag-clear>clear</span>" if sure else "<span class=cp-tag>within chance</span>"}'
                    f'<div class="cp-sub">of {m["questions"]} questions · McNemar p = {m["p"]:.3f}</div></td>')
        body += ('<tr><td class="l"><b>Right and wrong answers</b><div class="cp-sub">the same questions, answer by '
                 'answer</div></td>' + "".join(mc(r["mcnemar"]) for r in rows) + "</tr>")
    body += ('<tr><td class="l"><b>CMCI conflicts</b><div class="cp-sub">confirmed, of the answers compared</div></td>'
             + "".join(f'<td class="cp-c">{r["cmci"][0][0]} of {r["cmci"][0][1]} → {r["cmci"][1][0]} of '
                       f'{r["cmci"][1][1]}<div class="cp-sub">too rare for a range</div></td>' for r in rows) + "</tr>")
    return f'<div class="cp-scroll"><table class="cp-tbl cp-eff">{head}{body}</table></div>'


# ---------------------------------------------------------------------------------------------- step 1
TITLE = {"effect": "Yes: the same papers, run differently",
         "repeat": "Yes: the same setup on the same papers (a repeat)",
         "replication": "Yes, as a replication: the same setup on different papers",
         "none": "Not like for like",
         "cached": "No: one run reused the other's stored answers"}
with kit.card("cmp_diff"):
    kit.card_head("Step 1 · Can these runs be compared?", TITLE[mode])
    changed, follows, repeat = cmp["changed"], cmp.get("follows", []), cmp.get("repeat", [])
    what = ", ".join(dict.fromkeys(f"{d[0].lower()}" for _, d in changed))
    then = (" The rows marked \"follows from it\" are a result of that difference, not another one." if follows else "")
    if mode == "effect":
        st.caption(f"{len(shared)} papers are in both runs (A has {na}, B has {nb}); only these are compared, question "
                   f"by question. What differs: {what}.{then} "
                   + ("One difference, so a change in the results below can be put down to it (or to chance)."
                      if len(changed) == 1 else "Several things differ, so a change below cannot be put down to one "
                      "of them alone."))
    elif mode == "repeat":
        st.caption(("The same setup was run again (only the repeat number differs: the models were asked anew)"
                    if repeat else "Nothing differs")
                   + f", and {len(shared)} papers are in both runs. The differences below show chance: how "
                   "much the results vary when nothing changes (the models do not answer exactly the same way twice). "
                   "A change between other runs smaller than this is not interpreted.")
    elif mode == "replication":
        st.caption(f"Nothing differs, but the runs share only {len(shared)} papers (A has {na}, B has {nb}). Compared as a "
                   "replication, like half A against half B: do the results agree? Each run's papers are resampled on "
                   "their own; the halves agree when the range of a difference includes 0.")
    elif mode == "cached":
        st.caption(f"Nothing differs, and {len(shared)} papers are in both runs, but one of them was answered from the "
                   "cache: on these papers it reused the stored answers of the other, so their results are identical "
                   "by construction. This is not a repeat; a repeat asks the models again (New run: Repeat 1, 2, 3).")
    else:
        st.caption(f"These runs differ in {what} and share only {len(shared)} papers (A has {na}, B has {nb}), so a "
                   "difference in their results cannot be put down to anything. Look at each run on the Results page.")
    cache = [n for n, data in (("A", A), ("B", B)) if cd.from_cache(data)]
    if cache and mode != "cached":
        st.caption(f"Run {' and '.join(cache)} was answered from the cache (billed almost nothing): on papers an earlier "
                   "run already did, it repeats that run's answers, so its results there are the same.")
    if changed or follows or repeat:
        shown = changed + follows + repeat
        st.html(diff_table([(g, [d for gg, d in shown if gg == g]) for g, _ in cmp["groups"]],
                           follows={(g, d[0]) for g, d in follows}, repeat={(g, d[0]) for g, d in repeat}))
    with st.expander("All models, settings and the code version of both runs"):
        st.html(diff_table(cmp["groups"]))

# ---------------------------------------------------------------------------------------------- step 2
st.write("")


def results_card():
    rows, cost_a, cost_b = _effects(fa, _stamp(fa), fb, _stamp(fb), mode)
    if not rows:
        st.caption("The two runs have no dataset in common.")
        return
    clear_ = [(r["label"], label, r["effects"][key]) for r in rows for key, label, _, _ in cd.EFFECTS
              if cd.clear(r["effects"][key])]
    if clear_:
        st.html('<div class="cp-verdict">Clear differences: ' + "; ".join(
            f'{esc(label.lower())} {signed(e["diff"])} on {esc(ds)}' for ds, label, e in clear_)
            + ". Everything else is within chance.</div>")
    else:
        st.html('<div class="cp-verdict">No clear difference: every change is within chance.</div>')
    forest(rows)
    st.html(effects_table(rows))
    hills(rows)
    money = lambda c: "–" if c["cost"] is None else MD_DOLLAR + f"{c['cost']:.4f}"
    secs = lambda c: "–" if c["secs"] is None else f"{c['secs']:.0f} s"
    rel = (f" ({signed(100 * (cost_b['cost'] / cost_a['cost'] - 1), 0)} %)"
           if cost_a["cost"] and cost_b["cost"] else "")
    st.caption(f"Cost per question, nominal (without the cache, so runs compare): A {money(cost_a)}, B {money(cost_b)}"
               f"{rel}. Time per question: A {secs(cost_a)}, B {secs(cost_b)}.")
    st.caption("How to read: B − A in points out of 100, with its 95% range (bootstrap over papers, 2,000 resamples, "
               "as in the analysis plan). A difference is clear when its range does not include 0; right and wrong "
               "answers use the exact McNemar test (clear when p < 0.05).")


with kit.card("cmp_results"):
    if mode in ("none", "cached"):
        kit.card_head("Step 2 · The results", "Not compared")
        st.caption("A difference between these runs would mix several causes." if mode == "none" else
                   "The answers are the same, so every difference is zero.")
        with st.expander("Show the numbers anyway" + (" (unpaired, not like for like)" if mode == "none" else "")):
            results_card()
    else:
        kit.card_head("Step 2 · The results", {"effect": "What the change did", "repeat": "How much chance moves the results",
                                               "replication": "Do the results agree?"}[mode],
                      "Paired: the same questions on the papers both runs did." if mode in ("effect", "repeat")
                      else "Unpaired: all papers of each run.")
        results_card()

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
