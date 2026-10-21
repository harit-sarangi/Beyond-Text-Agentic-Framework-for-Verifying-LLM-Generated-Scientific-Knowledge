"""Results: one run at a time (several runs side by side: Compare). Summary first (run banner, results at a
glance, how it ran), then the detail: measures, papers, one paper with its evidence on the page, cost and time.
Reads the run folder only; works for every kind of run (datasets, own files, old runs that recorded less)."""
import html
import json
import os
import re

import pandas as pd
import streamlit as st

from ui import corpus, kit, results_data as rd

ss = st.session_state
REPORTS = os.path.join("reports", "Stage_2_Reports")

kit.header("Results", "One run at a time. Several runs side by side are on the Compare page.",
           eyebrow="See the results")

st.html("""<style>
.st-key-res_band { background: #1B1E23; color: #F2F1EC; border-radius: 12px; padding: 20px 24px; border: 1px solid #33373D; }
.st-key-res_band p, .st-key-res_band span, .st-key-res_band div { color: inherit; }
.st-key-res_band button { background: transparent !important; color: #C9CCD1 !important; border: 1px solid #3A3F46 !important; }
.bt-k { font-size: 11.5px; letter-spacing: .08em; text-transform: uppercase; color: #A7AAB0; }
.bt-v { font-size: 26px; font-weight: 600; line-height: 1.25; }
.bt-s { font-size: 12.5px; color: #B8BBC1; }
.bt-tbl { border-collapse: collapse; width: 100%; font-size: 14px; }
.bt-tbl th { text-align: left; font-size: 11.5px; letter-spacing: .07em; text-transform: uppercase; opacity: .7; font-weight: 600;
  padding: 8px 10px; border-bottom: 1px solid rgba(128,128,128,.35); }
.bt-tbl td { padding: 11px 10px; border-top: 1px solid rgba(128,128,128,.18); vertical-align: top; }
.bt-tbl tr.bt-total td { border-top: 2px solid rgba(128,128,128,.4); font-weight: 600; }
.bt-mut { opacity: .62; font-size: 13.5px; }
.bt-sub { opacity: .65; font-size: 12.5px; }
.bt-bar { height: 5px; background: rgba(128,128,128,.22); border-radius: 3px; margin-top: 5px; width: 120px; }
.bt-bar > div { height: 5px; border-radius: 3px; }
.bt-i { display: inline-flex; width: 15px; height: 15px; border-radius: 50%; border: 1px solid currentColor; opacity: .7;
  font-size: 10px; text-transform: none; letter-spacing: 0; align-items: center; justify-content: center; cursor: help; margin-left: 3px; }
.bt-red { color: #B42335; font-weight: 600; }
.bt-chip { font-family: 'IBM Plex Mono', monospace; font-size: 12px; border-radius: 4px; padding: 1px 5px; }
.st-key-res_mini { position: sticky; top: 3.7rem; z-index: 99; height: 0; overflow: visible; }
.st-key-res_mini .bt-mini { background: #1B1E23; color: #F2F1EC; border-radius: 0 0 10px 10px; padding: 8px 16px;
  box-shadow: 0 2px 8px rgba(0,0,0,.2); font-size: 13px; display: flex; flex-wrap: wrap; gap: 4px 18px; align-items: center;
  opacity: 0; transform: translateY(-10px); pointer-events: none; }
[data-testid="stMain"], [data-testid="stAppScrollToBottomContainer"] { timeline-scope: --bt-summary; }
.st-key-res_summary { view-timeline-name: --bt-summary; }
@supports (animation-timeline: view()) {
  .st-key-res_mini .bt-mini { animation: bt-mini-in linear both; animation-timeline: --bt-summary; animation-range: exit 55% exit 100%; }
}
@keyframes bt-mini-in { to { opacity: 1; transform: none; pointer-events: auto; } }
@media (prefers-reduced-motion: reduce) { .st-key-res_mini .bt-mini { transform: none; } }
</style>""")

TIPS = {
    "correct": "Share of answers that match the dataset's gold answer.",
    "faith": "Share of an answer's statements that its cited evidence supports.",
    "cit_f1": "How well the cited evidence fits what the answer says (0–100).",
    "cmci": "Whether the paper's text, tables and figures disagree. Applies: answers it could check. Conflicts: disagreements found.",
    "decline": "Of the questions the paper cannot answer, the share the system correctly declined.",
}


def tip(key):
    return f'<span class="bt-i" title="{html.escape(TIPS[key])}">i</span>'


def esc(x):
    return html.escape(str(x))


def fmt_secs(s):
    if not s:
        return "–"
    s = float(s)
    return f"{s:.0f} s" if s < 90 else (f"{s / 60:.1f} min" if s < 5400 else f"{s / 3600:.1f} h")


def bar(value, color):
    v = max(0.0, min(100.0, value or 0))
    return f'<div class="bt-bar"><div style="width:{v:.1f}%;background:{color}"></div></div>'


# ------------------------------------------------------------------------------------- load the run
@st.cache_data(ttl=300, show_spinner=False)
def _dataset_map():
    return {d.doc_id: d.dataset for d in corpus.scan_documents().values()}


@st.cache_data(show_spinner="Reading the run…", max_entries=4)
def _load(folder: str, stamp: tuple):
    return rd.load(folder, _dataset_map())


def _stamp(folder):
    cfg = os.path.join(folder, "run_config.json")
    return (os.path.getmtime(cfg) if os.path.exists(cfg) else 0, len(os.listdir(folder)))


def _runs():
    out = []
    for f in sorted((os.path.join(REPORTS, d) for d in os.listdir(REPORTS) if d.startswith("Stage_2_Report_")),
                    key=os.path.getmtime, reverse=True) if os.path.isdir(REPORTS) else []:
        cfg = rd._load(os.path.join(f, "run_config.json"), {}) or {}
        src = "command line" if cfg.get("query_source") == "CLI Benchmark Execution" else "UI"
        out.append((f, os.path.basename(f)[len("Stage_2_Report_"):], src, cfg.get("start_time") or ""))
    return out


all_runs = _runs()
if not all_runs:
    st.info("No runs yet.")
    st.page_link("views/new_run.py", label="Start a new run", icon=":material/play_circle:")
    st.stop()
labels = {f: f"{rid}  ·  {src}" + (f"  ·  started {start[5:16]}" if start else "") for f, rid, src, start in all_runs}
if ss.get("res_run") not in labels:
    ss.res_run = all_runs[0][0]
c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
folder = c1.selectbox("Run", list(labels), key="res_run", format_func=labels.get)
data = _load(folder, _stamp(folder))
run, papers, qs = data["run"], data["papers"], data["questions"]
summ = rd.run_summary(data)
rows = rd.glance(data)
per_paper = rd.per_paper_mode(data)
active = run.status in ("running", "paused", "stopping")

with c2:
    d1, d2 = st.columns(2)
    with d1.popover("Download data", icon=":material/download:", width="stretch"):
        pdf = pd.DataFrame([{k: v for k, v in p.items() if k not in ("by_stage", "by_model", "models_used")} for p in papers])
        qdf = pd.DataFrame([{k: v for k, v in q.items() if k not in ("cited", "visual", "cmci_details", "tools")} for q in qs])
        st.download_button("Papers (CSV)", pdf.to_csv(index=False), f"{run.run_id}_papers.csv", "text/csv", width="stretch")
        st.download_button("Questions (CSV)", qdf.to_csv(index=False), f"{run.run_id}_questions.csv", "text/csv", width="stretch")
        st.download_button("Everything (JSON)", json.dumps({"run": run.run_id, "settings": rd.settings(data),
                           "models": rd.models(data), "summary": {k: v for k, v in summ.items() if k != "failed"},
                           "papers": pdf.to_dict("records"), "questions": qdf.to_dict("records")}, default=str),
                           f"{run.run_id}.json", "application/json", width="stretch")
        st.caption("Excel follows after the final runs (it needs a library not installed yet).")
    d2.button("One-page report (PDF)", icon=":material/description:", disabled=True, width="stretch",
              help="Follows after the final runs (it needs a PDF library not installed yet).")

if not papers:
    st.info("No paper of this run has finished yet." + (" It is still running: see Live run." if active else ""))
    st.stop()
if active:
    st.caption(":material/info: This run is still going: these are the results of the papers finished so far. "
               "Reload the page for newer ones.")


# ----------------------------------------------------------------------------------------- summary
def _correct_cell(r):
    c = r["correct"]
    if not c:
        why = "no gold answers" if not any(q["origin"] == "dataset" for q in qs) else "no gold answers"
        return f'<span class="bt-mut">not available: {why}</span>'
    kind = {"label": "label accuracy", "judge": "correctness judge"}.get(r["correct_kind"], "")
    return f'<b>{c["mean"]:.1f}%</b>{bar(c["mean"], "#0E6B66")}<div class="bt-sub">{kind}</div>'


def _num_cell(ci, color):
    return f'<span class="bt-mut">–</span>' if not ci else f'<b>{ci["mean"]:.1f}</b>{bar(ci["mean"], color)}'


def _cmci_cell(r):
    if not r["cmci_applies_n"]:
        return '<span class="bt-mut">does not apply</span>'
    conf = (f'<span class="bt-red">{r["conflicts"]} conflict{"s" if r["conflicts"] != 1 else ""}</span>'
            if r["conflicts"] else f'<span class="bt-sub">0 conflicts</span>')
    return f'applies {100 * r["cmci_applies"]:.0f}%<div style="font-size:13px">{conf}</div>'


def _decline_cell(r):
    if r["decline_caught"] is None:
        return '<span class="bt-mut">no such questions</span>'
    p = r["decline_precision"]
    return (f'<b>{100 * r["decline_caught"]:.1f}%</b>'
            + (f'<div class="bt-sub">precision {100 * p:.1f}%</div>' if p is not None else ""))


status_label = {"finished": ("Finished", "#1E4A3C", "#9FE0C2"), "running": ("Running", "#1D3A5C", "#A9CBF2"),
                "paused": ("Paused", "#4A3B12", "#F0C27A"), "stopping": ("Stopping", "#4A3B12", "#F0C27A"),
                "interrupted": ("Interrupted", "#4A3B12", "#F0C27A"), "failed": ("Failed", "#4E1C24", "#F2A9B4"),
                "stopped": ("Stopped by User" if run.stop_kind == "user" else "Stopped: API problem", "#4E1C24", "#F2A9B4")}
slabel, sbg, sfg = status_label.get(run.status, (run.status, "#33373D", "#E7E5DF"))
when = ""
if run.started:
    from datetime import datetime
    a = datetime.fromtimestamp(run.started)
    b = datetime.fromtimestamp(run.ended) if run.ended else None
    when = a.strftime("%b %d, %H:%M") + (" → " + (b.strftime("%H:%M") if b and b.date() == a.date() else b.strftime("%b %d, %H:%M")) if b else "")
nsess = len(summ["sessions"])
glance_short = " · ".join(f'{r["label"].split(" ")[0]} {r["correct"]["mean"]:.1f}%' for r in rows if r["correct"] and not r.get("total"))
faiths = [r["faith"]["mean"] for r in rows if r["faith"] and not r.get("total")]

with st.container(key="res_mini"):
    st.html(f'<div class="bt-mini"><span style="font-family:\'IBM Plex Mono\',monospace">{esc(run.run_id)}</span>'
            f'<span style="background:{sbg};color:{sfg};border-radius:5px;padding:1px 8px;font-size:12px;font-weight:600">{slabel}</span>'
            f'<span style="color:#B8BBC1">{summ["papers"]} papers · {summ["questions"]:,} questions</span>'
            f'<span style="color:#F0C27A">${summ["billed"]:.2f}</span>'
            + (f'<span style="color:#B8BBC1">Correct: {glance_short}</span>' if glance_short else "")
            + (f'<span style="color:#B8BBC1">Faithfulness {min(faiths):.0f}–{max(faiths):.0f}</span>' if faiths else "")
            + '</div>')

with st.container(key="res_summary"):
    st.subheader("Summary", anchor=False)
    with st.container(key="res_band"):
        origins = summ["origins"]
        qsub = " · ".join(f"{n:,} {k}" for k, n in (("dataset", origins.get("dataset", 0)), ("general", origins.get("general", 0)),
                                                       ("yours", origins.get("own", 0))) if n)
        split = rd.cost_split(data)
        tot = sum(v for _, v in split) or 1
        colors = {"Judge": "#F0C27A", "Answering": "#7FB8F0", "Evaluation": "#9FE0C2", "Figure descriptions": "#D9C8F2", "Other": "#9A9DA3"}
        stack = "".join(f'<span style="width:{100 * v / tot:.1f}%;background:{colors.get(b, "#9A9DA3")}"></span>' for b, v in split)
        problems = (f'{len(summ["failed"])} failed' if summ["failed"] else "0 failed")
        st.html(f"""
<div style="display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;margin-bottom:16px">
<span style="font-family:'IBM Plex Mono',monospace;font-size:19px;font-weight:500">{esc(run.run_id)}</span>
<span style="background:{sbg};color:{sfg};border-radius:6px;padding:3px 10px;font-size:13px;font-weight:600">{slabel}</span>
<span class="bt-s" style="font-size:14px">{run.source} · {when}{f" · {nsess} sessions" if nsess > 1 else ""}</span>
</div>
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:18px">
<div><div class="bt-k">Papers</div><div class="bt-v">{summ["papers"]:,}{f'<span class="bt-s"> of {summ["total"]}</span>' if summ["total"] and summ["total"] != summ["papers"] else ""}</div><div class="bt-s">{"one row each below" if per_paper else f'{summ["groups"]} group{"s" if summ["groups"] != 1 else ""}'}</div></div>
<div><div class="bt-k">Questions</div><div class="bt-v">{summ["questions"]:,}</div><div class="bt-s">{qsub}</div></div>
<div><div class="bt-k">Processing</div><div class="bt-v">{fmt_secs(summ["processing"])}</div><div class="bt-s">{f'{summ["per_question_s"]:.0f} s per question' if summ["per_question_s"] else ""}</div></div>
<div><div class="bt-k">Billed</div><div class="bt-v" style="color:#F0C27A">${summ["billed"]:.2f}</div>
<div style="display:flex;width:150px;height:6px;border-radius:3px;overflow:hidden;margin:4px 0">{stack}</div>
<div class="bt-s">nominal ${summ["nominal"]:.2f} · {summ["tokens"] / 1e6:.1f} M tokens</div></div>
<div><div class="bt-k">Problems</div><div class="bt-v" style="color:{"#F2A9B4" if summ["failed"] else "#9FE0C2"}">{problems}</div>
<div class="bt-s">{summ["rejected"]} answers still rejected{f' ({100 * summ["rejected"] / max(summ["questions"], 1):.1f}%)' if summ["rejected"] else ""}</div></div>
</div>""")
        with st.popover("Cost split", icon=":material/payments:"):
            st.caption("Where the money went (nominal, before stored answers)")
            st.dataframe(pd.DataFrame([{"Stage": b, "Cost ($)": round(v, 4), "Share": f"{100 * v / tot:.0f}%"} for b, v in split]),
                         hide_index=True, width="stretch")
            st.caption("By model and per paper: Cost and time, further down.")
    if summ["failed"]:
        with st.expander(f"{len(summ['failed'])} paper(s) failed", icon=":material/error:"):
            for r in summ["failed"]:
                st.markdown(f"`{r['Paper']}` — {r.get('Note', '')}")
    if any(m is None for _, m in rd.models(data)) or any(v is None for _, v in rd.settings(data)):
        st.caption(":material/info: This run did not record everything (runs before Oct 18 recorded less). "
                   "What it did not record is shown as \"not recorded\", never guessed.")

    with st.container(border=True):
        h1, h2 = st.columns([3, 2])
        h1.markdown("**Results at a glance**")
        h2.caption("Your own files: one row per paper, the total at the bottom" if per_paper
                   else "Averages over the answered questions of each group")
        head = (f'<tr><th>{"Paper" if per_paper else "Group"}</th><th>Correct{tip("correct")}</th><th>Faithfulness{tip("faith")}</th>'
                f'<th>Citation F1{tip("cit_f1")}</th><th>CMCI{tip("cmci")}</th><th>Not in the paper{tip("decline")}</th></tr>')
        body = ""
        for r in rows:
            sub = f'{r["papers"]} paper{"s" if r["papers"] != 1 else ""} · {r["questions"]:,} questions'
            name = (f'<span style="font-family:\'IBM Plex Mono\',monospace;font-size:13.5px">{esc(r["label"])}</span>'
                    if per_paper and not r.get("total") else f'<b>{esc(r["label"])}</b>')
            body += (f'<tr class="{"bt-total" if r.get("total") else ""}"><td>{name}<div class="bt-sub">{sub}</div></td>'
                     f'<td>{_correct_cell(r)}</td><td>{_num_cell(r["faith"], "#1F5FAD")}</td><td>{_num_cell(r["cit_f1"], "#1F5FAD")}</td>'
                     f'<td>{_cmci_cell(r)}</td><td>{_decline_cell(r)}</td></tr>')
        st.html(f'<div style="overflow-x:auto"><table class="bt-tbl" style="min-width:860px"><thead>{head}</thead><tbody>{body}</tbody></table></div>'
                '<div class="bt-sub" style="margin-top:8px"><span style="display:inline-block;width:10px;height:10px;background:#0E6B66;'
                'border-radius:2px;margin-right:6px"></span>against the gold answer &nbsp;&nbsp;<span style="display:inline-block;'
                'width:10px;height:10px;background:#1F5FAD;border-radius:2px;margin-right:6px"></span>against the paper\'s own evidence</div>')

    with st.container(border=True):
        st.markdown("**How it ran**")
        s1, s2 = st.columns(2)
        nr = ":gray[not recorded]"
        s1.caption("SETTINGS")
        for k, v in rd.settings(data):
            s1.markdown(f"{k}: {v if v else nr}")
        s2.caption("MODELS")
        for k, v in rd.models(data):
            used = v or (":gray[not used (no gold answers)]" if k == "Correctness judge" and not any(r["correct"] for r in rows) else nr)
            s2.markdown(f"{k}: `{v}`" if v else f"{k}: {used}")


# ----------------------------------------------------------------------------------------- measures
st.subheader("Measures", anchor=False)
t_gold, t_ev, t_decl, t_sys = st.tabs(["Against the gold answers", "Against the paper's evidence",
                                       "\"Not in the paper\"", "How the system worked"])
with t_gold:
    st.caption("Are the answers right? Each group as its dataset defines \"right\", with the 95% range over papers.")
    gold_groups = [g for g in rd.groups_in(data) if rd.breakdown(data, g)]
    if not gold_groups:
        st.info("No question of this run has a gold answer, so nothing can be checked against one. "
                "The measures against the paper's own evidence are in the next tab.", icon=":material/info:")
    cols = st.columns(min(3, max(1, len(gold_groups)))) if gold_groups else []
    for i, g in enumerate(gold_groups):
        r = next(x for x in rows if x["key"] == g) if not per_paper else rd.glance_row([q for q in qs if q["group"] == g])
        c = r["correct"]
        rng = f' [{c["lo"]:.1f}, {c["hi"]:.1f}]' if c and c["lo"] is not None else ""
        lines = "".join(f'<div style="display:grid;grid-template-columns:130px 1fr 52px{" 40px" if extra is not None else ""};gap:8px;'
                        f'align-items:center;font-size:13.5px;margin:4px 0"><span>{esc(k)}</span>{bar(v, "#0E6B66").replace("width:120px", "")}'
                        f'<span>{v:.1f}%</span>{f"<span class=bt-sub>{extra:.0f}</span>" if extra is not None else ""}</div>'
                        for k, v, n, extra in rd.breakdown(data, g))
        with cols[i % len(cols)].container(border=True):
            st.html(f'<div style="display:flex;justify-content:space-between"><b>{esc(rd.label_of(g))}</b>'
                    f'<span style="font-size:13px">{c["mean"]:.1f}%<span class="bt-sub">{rng}</span></span></div>{lines}')
with t_ev:
    st.caption("Are the answers backed by the paper? No gold answers needed, so every group has these.")
    em = rd.evidence_measures(data)

    def _rng(ci):
        return "" if not ci or ci["lo"] is None else "[{:.1f}, {:.1f}]".format(ci["lo"], ci["hi"])

    body = "".join(
        f'<tr><td><b>{esc(m["label"])}</b></td><td>{(m["valid"] or 0):.1f}%</td>'
        f'<td><b>{m["faith"]["mean"]:.1f}</b> <span class="bt-sub">{_rng(m["faith"])}</span></td>'
        f'<td>{(m["cit_p"] or 0):.1f} · {(m["cit_r"] or 0):.1f} · <b>{m["cit_f1"]["mean"]:.1f}</b></td></tr>'
        for m in em if m["faith"] and m["cit_f1"])
    st.html(f'<div style="overflow-x:auto"><table class="bt-tbl" style="min-width:760px"><thead><tr><th>{"Paper" if per_paper else "Group"}</th>'
            f'<th>Valid citations</th><th>Faithfulness{tip("faith")}</th><th>Citation precision · recall · F1</th></tr></thead><tbody>{body}</tbody></table></div>')
    with st.expander("Faithfulness variants: text only · NLI only · lenient"):
        st.dataframe(pd.DataFrame([{"": m["label"], "Text only": m["faith_text"], "NLI only": m["faith_nli"],
                                    "Lenient": m["faith_lenient"]} for m in em]).round(1), hide_index=True, width="stretch")
        st.caption("Text only = without checking figure and table images. Lenient also counts statements that are close to, "
                   "but not entailed by, the evidence.")
    conf = rd.conflicts(data)
    marks = rd.load_marks(run.run_id)
    st.markdown(f"**CMCI conflicts: {len(conf)} answer{'s' if len(conf) != 1 else ''}** · marked {sum(1 for c in conf if marks.get(c['doc'] + '|' + c['qid']))} of {len(conf)}")
    if not conf:
        st.caption("No disagreement between the cited text, tables and figures was found in this run.")
    for i, c in enumerate(conf):
        with st.container(border=True):
            a1, a2 = st.columns([4, 1], vertical_alignment="center")
            a1.markdown(f"`{c['doc']}` · {c['pair'] or ''}")
            if a2.button("Show on page", key=f"res_conf_show_{i}", width="stretch"):
                ss.res_paper, ss.res_q = c["doc"], c["qid"]
                st.toast("Opened in Paper detail, below.")
            b1, b2 = st.columns(2)
            b1.info(c["a"] or "–")
            b2.info(c["b"] or "–")
            key = f"{c['doc']}|{c['qid']}"
            pick = st.segmented_control("Your check", ["Real conflict in the paper", "False alarm"],
                                        default={"real": "Real conflict in the paper", "false": "False alarm"}.get(marks.get(key)),
                                        key=f"res_mark_{run.run_id}_{i}", label_visibility="collapsed")
            new = {"Real conflict in the paper": "real", "False alarm": "false"}.get(pick)
            if new != marks.get(key):
                rd.save_mark(run.run_id, c["doc"], c["qid"], new)
            if c["why"]:
                st.caption(c["why"])
with t_decl:
    st.caption("Does the system know when the paper has no answer? Only where the gold says when that is.")
    dl = rd.declines(data)
    drows = [r for r in rows if r["decline_caught"] is not None]
    if not drows:
        st.info("No question of this run has a gold answer saying \"not in the paper\".", icon=":material/info:")
    else:
        st.dataframe(pd.DataFrame([{"Group": r["label"], "Gold says not in the paper": r["gold_none"],
                                    "Caught": f'{100 * r["decline_caught"]:.1f}%',
                                    "Precision": f'{100 * r["decline_precision"]:.1f}%' if r["decline_precision"] is not None else "–"}
                                   for r in drows]), hide_index=True, width="stretch")
    for k, label in (("wrongly_declined", "Wrongly declined"), ("wrongly_answered", "Wrongly answered"), ("rightly_declined", "Rightly declined")):
        items = dl[k]
        with st.expander(f"{label} · {len(items)}"):
            st.dataframe(pd.DataFrame([{"Paper": q["doc"], "Question": q["question"][:140], "Answer": q["answer"][:140]} for q in items[:500]]),
                         hide_index=True, width="stretch")
with t_sys:
    st.caption("The agentic part: how often the judge stepped in, when the agent was used, what was cited and looked at.")
    sysd = rd.system(data)
    s1, s2 = st.columns(2)
    with s1.container(border=True):
        st.markdown("**The judge**")
        st.dataframe(pd.DataFrame([{"Group": rd.label_of(g), "Sent back": f'{100 * v["sent_back"]:.1f}%',
                                    "Still rejected": f'{100 * v["still_rejected"]:.1f}%',
                                    "Correct after 2nd try": f'{v["retry_correct"]:.1f}%' if v["retry_correct"] is not None else "–",
                                    "Correct otherwise": f'{v["rest_correct"]:.1f}%' if v["rest_correct"] is not None else "–"}
                                   for g, v in sysd.items()]), hide_index=True, width="stretch")
    with s2.container(border=True):
        st.markdown("**How answers were made**")
        rc = {"batch": "#B9C2CC", "agent": "#0E6B66", "escalated": "#1F5FAD", "retry": "#C2610F"}
        html_rows = ""
        for g, v in sysd.items():
            segs = "".join(f'<span title="{k}: {n}" style="width:{100 * n / v["n"]:.1f}%;background:{rc.get(k, "#9A9DA3")}"></span>'
                           for k, n in v["routes"].most_common())
            html_rows += (f'<div style="margin:6px 0"><div style="display:flex;justify-content:space-between;font-size:13.5px">'
                          f'<span>{esc(rd.label_of(g))}</span><span class="bt-sub">{v["n"]:,}</span></div>'
                          f'<div style="display:flex;height:10px;border-radius:5px;overflow:hidden;margin-top:3px">{segs}</div></div>')
        st.html(html_rows + '<div class="bt-sub" style="margin-top:6px">grey: one batch prompt · teal: agent (by wording) · '
                'blue: agent after "not found" · orange: agent after the judge</div>')
    with st.container(border=True):
        st.markdown("**What was cited and seen**")
        st.dataframe(pd.DataFrame([{"Group": rd.label_of(g), "Text": v["cited"].get("text", 0), "Tables": v["cited"].get("table", 0),
                                    "Figures": v["cited"].get("image", 0), "Pages looked at": v["looked_pages"],
                                    "Figures/tables looked at": v["looked_items"], "Image checks (evaluation)": v["image_checks"]}
                                   for g, v in sysd.items()]), hide_index=True, width="stretch")


# ------------------------------------------------------------------------------------------- papers
st.subheader("Papers", anchor=False)
f1, f2 = st.columns([3, 1], vertical_alignment="bottom")
filters = {"All": lambda p: True, "Has a conflict": lambda p: p["conflicts"] > 0,
           "Judge rejected answers": lambda p: p["judge"] == "some rejected", "Faithfulness 0": lambda p: p["faith"] == 0}
counts = {k: sum(1 for p in papers if f(p)) for k, f in filters.items()}
pick = f1.pills("Show", [f"{k} · {n}" for k, n in counts.items()], default=f"All · {counts['All']}", key="res_filter",
                label_visibility="collapsed") or f"All · {counts['All']}"
find = f2.text_input("Find a paper", key="res_find", placeholder="Paper ID")
flt = filters[pick.split(" · ")[0]]
shown = [p for p in papers if flt(p) and (not find or find.lower() in p["doc"].lower())]
pdf_view = pd.DataFrame([{"Paper": p["doc"], "Group": rd.label_of(p["group"]), "Questions": p["questions"],
                          "Correct": p["correct"], "Faithfulness": p["faith"], "Citation F1": p["cit_f1"], "Judge": p["judge"],
                          "Conflicts": p["conflicts"] or None, "Billed ($)": p["billed"],
                          "Time (min)": (p["seconds"] / 60) if p["seconds"] else None} for p in shown])
ev = st.dataframe(pdf_view, hide_index=True, width="stretch", placeholder="", height=min(36 * (len(shown) + 1) + 2, 420),
                  on_select="rerun", selection_mode="single-row", key="res_table",
                  column_config={"Correct": st.column_config.NumberColumn(format="%.1f%%"),
                                 "Faithfulness": st.column_config.NumberColumn(format="%.1f"),
                                 "Citation F1": st.column_config.NumberColumn(format="%.1f"),
                                 "Billed ($)": st.column_config.NumberColumn(format="$%.3f"),
                                 "Time (min)": st.column_config.NumberColumn(format="%.1f")})
st.caption(f"{len(shown)} of {len(papers)} papers · click a row to open it below")
sel = (ev.selection.rows if ev and hasattr(ev, "selection") else [])
if sel:
    ss.res_paper = shown[sel[0]]["doc"]
    ss.res_q = None


# -------------------------------------------------------------------------------------- paper detail
doc = ss.get("res_paper") if ss.get("res_paper") in {p["doc"] for p in papers} else \
    next((p["doc"] for p in papers if p["conflicts"]), papers[0]["doc"])
pq = [q for q in qs if q["doc"] == doc]
st.subheader("Paper detail", anchor=False)
st.caption(f"`{doc}` · {rd.label_of(next(p['group'] for p in papers if p['doc'] == doc))} · {len(pq)} questions")


def _verdict_word(q):
    if q["abstained"]:
        return "declined"
    if q["correct"] == 1:
        return "correct"
    if q["correct"] == 0:
        return "wrong"
    return "no gold"


left, right = st.columns([1, 2.4])
qids = [q["qid"] for q in pq]
default_q = ss.get("res_q") if ss.get("res_q") in qids else qids[0]
qi = left.radio("Questions", range(len(pq)), index=qids.index(default_q), key=f"res_qpick_{doc}",
                format_func=lambda i: f"Q{i + 1} · {pq[i]['question'][:60]}  —  {_verdict_word(pq[i])}"
                + ("  · conflict" if pq[i]["cmci"] and pq[i]["cmci"] > 0 else ""))
q = pq[qi]
verdicts = rd.citation_verdicts(q)
vcol = {"supports": ("#DCF0E6", "#0A5C40"), "not supported": ("#FBE7D4", "#8F4407"), "contradicts": ("#F7DCE0", "#8E1A28"),
        "cited": ("rgba(128,128,128,.18)", "inherit")}


def _answer_html(text):
    def chip(m):
        ids = [x.strip() for x in m.group(1).split(",")]
        return " ".join(f'<span class="bt-chip" style="background:{vcol[verdicts.get(i, "cited")][0]};color:{vcol[verdicts.get(i, "cited")][1]}">{esc(i)}</span>'
                        for i in ids)
    return re.sub(r"\[((?:txt|tbl|img|docx)_[^\]]+)\]", chip, esc(text))


with right:
    with st.container(border=True):
        st.caption("QUESTION")
        st.markdown(f"**{q['question']}**")
        a, g = st.columns([3, 2])
        a.caption("ANSWER")
        a.html(f'<div style="font-size:14.5px">{_answer_html(q["answer"])}</div>')
        g.caption("GOLD ANSWER")
        g.markdown(q["gold"] if q["gold"] else ":gray[no gold answer]")
        chips = st.container(horizontal=True)
        with chips:
            if q["correct"] is not None:
                kit.badge(f"Correct: {'yes' if q['correct'] == 1 else 'no'}", "supported" if q["correct"] == 1 else "unsupported")
            elif q["abstained"]:
                kit.badge("Declined: not in the paper", "na")
            if q["faith"] is not None:
                kit.badge(f"Faithfulness {q['faith']:.0f}", "supported" if q["faith"] >= 60 else "unsupported")
            if q["cmci"] and q["cmci"] > 0:
                kit.badge("CMCI: conflict", "contradicted")
            kit.badge({"PASS": "Judge accepted", "FAIL": "Judge rejected", "AUDIT_ERROR": "Judge error"}.get(q["audit"], "No judge"), "na")
            kit.badge({"batch": "Answered in the batch prompt", "agent": "Agent (by wording)", "escalated": "Agent after \"not found\"",
                       "retry": "Agent after the judge"}.get(q["route"], q["route"] or ""), "na")
        cd = next((d for d in q["cmci_details"] if d.get("status") == "CONFLICT"), None)
        if cd and (cd.get("adjudication") or {}).get("rationale"):
            st.caption("Why CMCI flagged it: " + cd["adjudication"]["rationale"])
        if q["feedback"]:
            with st.expander("Judge's feedback"):
                st.write(q["feedback"])
        if q["tools"]:
            st.caption("Agent steps: " + " → ".join(q["tools"]))

    with st.container(border=True):
        st.markdown("**Show on page**")
        pages = sorted({c.get("page") for c in q["cited"] if c.get("page")})
        if not pages:
            st.caption("This answer cites no located evidence.")
        else:
            pg = st.segmented_control("Page", pages, default=pages[0], key=f"res_page_{doc}_{qi}",
                                      format_func=lambda p: f"Page {p} · {sum(1 for c in q['cited'] if c.get('page') == p)}")
            pdf_path = rd.source_pdf(doc)
            boxes = [(c.get("bbox"), verdicts.get(c.get("asset_id"), "cited"), c.get("asset_id")) for c in q["cited"] if c.get("page") == pg]
            png = rd.page_png(pdf_path, pg, boxes) if pdf_path and pg else None
            if png:
                st.image(png, width=520)
            else:
                st.caption("The page could not be drawn (paper file not found on this computer).")
            st.caption("Green supports · orange does not support · red contradicts · grey cited (not checked one by one in "
                       "this run). Verdicts come from the run's image checks and CMCI comparisons.")

    t1, t2, t3 = st.tabs(["Evidence of this paper", "Full trace", "Raw data"])
    with t1:
        man = rd._load(os.path.join(corpus.EXTRACTED_DIR, doc, "extracted_manifest.json"), {}) or {}
        mods = man.get("modalities", {})
        st.caption(f"{len(mods.get('text', []))} text blocks · {len(mods.get('tables', []))} tables · {len(mods.get('images', []))} figures")
        kind = st.segmented_control("Show", ["Tables", "Figures", "Text"], default="Tables", key=f"res_evkind_{doc}")
        if kind == "Tables":
            for t in mods.get("tables", []):
                with st.expander(f"{t.get('caption') or t['id']} · page {t.get('page')}"):
                    st.markdown(t.get("markdown") or t.get("content") or "")
        elif kind == "Figures":
            from src.utils.vision import _path
            for im in mods.get("images", []):
                with st.expander(f"{im.get('caption') or im['id']} · page {im.get('page')}"):
                    p = _path(im.get("image_path"), os.path.join(corpus.EXTRACTED_DIR, doc))
                    if p:
                        st.image(p, width=480)
                    pv = im.get("parsed_vision") or {}
                    if pv.get("key_trend"):
                        st.caption("Description: " + str(pv["key_trend"]))
        else:
            pages_t = sorted({b.get("page", 1) for b in mods.get("text", [])})
            if pages_t:
                pt = st.selectbox("Page", pages_t, key=f"res_evpage_{doc}")
                for b in mods.get("text", []):
                    if b.get("page") == pt:
                        st.markdown(f"`{b['id']}` {b.get('content', '')}")
    with t2:
        rep = os.path.join(folder, f"eval_{doc}", "report.html")
        if os.path.exists(rep) and st.toggle("Show the full trace here (large)", key=f"res_trace_{doc}"):
            st.components.v1.html(open(rep, encoding="utf-8").read(), height=900, scrolling=True)
        elif not os.path.exists(rep):
            st.caption("No full trace was written for this paper.")
    with t3:
        sp = os.path.join(folder, f"eval_{doc}", "eval_summary.json")
        tp = os.path.join(folder, f"eval_{doc}", "pipeline_trace.json")
        r1, r2 = st.columns(2)
        if os.path.exists(sp):
            r1.download_button("eval_summary.json", open(sp, "rb").read(), f"{doc}_eval_summary.json", width="stretch")
        if os.path.exists(tp):
            r2.download_button("pipeline_trace.json", open(tp, "rb").read(), f"{doc}_pipeline_trace.json", width="stretch")
        st.json(rd._load(sp, {}), expanded=False)


# ----------------------------------------------------------------------------------------- cost
st.subheader("Cost and time", anchor=False)
k1, k2, k3 = st.columns(3)
with k1.container(border=True):
    st.markdown("**By model** :gray[(nominal)]")
    bm = rd.cost_by_model(data)
    tot_m = sum(v for _, v in bm) or 1
    st.html("".join(f'<div style="display:grid;grid-template-columns:160px 1fr 60px;gap:8px;align-items:center;font-size:13.5px;margin:5px 0">'
                    f'<span style="font-family:\'IBM Plex Mono\',monospace;font-size:12.5px">{esc(m.split("/")[-1])}</span>'
                    f'{bar(100 * v / tot_m, "#C2610F").replace("width:120px", "")}<span>${v:.2f}</span></div>' for m, v in bm))
with k2.container(border=True):
    st.markdown("**Per question**")
    st.dataframe(pd.DataFrame([{"": c["label"], "Billed": f'${c["billed_q"]:.4f}',
                                "Time": f'{c["seconds_q"]:.0f} s' if c["seconds_q"] else "–",
                                "Correct": f'{c["correct"]["mean"]:.1f}%' if c["correct"] else "–"} for c in rd.cost_per_group(data)]),
                 hide_index=True, width="stretch")
    st.caption("Cost and accuracy side by side.")
with k3.container(border=True):
    st.markdown("**Outliers**")
    top_c = sorted(papers, key=lambda p: -p["billed"])[:10]
    top_t = sorted([p for p in papers if p["seconds"]], key=lambda p: -p["seconds"])[:10]
    st.caption("MOST EXPENSIVE")
    st.dataframe(pd.DataFrame([{"Paper": p["doc"], "Billed": f'${p["billed"]:.3f}'} for p in top_c]), hide_index=True, width="stretch", height=180)
    st.caption("SLOWEST")
    st.dataframe(pd.DataFrame([{"Paper": p["doc"], "Time": fmt_secs(p["seconds"])} for p in top_t]), hide_index=True, width="stretch", height=180)
