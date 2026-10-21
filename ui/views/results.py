"""Results: one run at a time (several runs side by side: Compare). Summary first (run banner, results at a
glance, how it ran), then the detail: measures (reference-based, reference-free, abstention, the system), papers,
one paper (its measures, its questions with every measure, the cited evidence on the page), the paper's files
(evidence viewer, full trace, raw data), cost and time.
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
# one colour per measure family (validated reference palette, first three slots); never shown without its name
REF, FREE, ABST = "#2a78d6", "#eb6834", "#1baf7a"
REF_L, FREE_L = "#86b6ef", "#f3a37f"        # the same hues, lighter: 95% range bars
NEUT, RED = "#7d7b74", "#B42335"           # cost and other non-measure marks

kit.header("Results", "One run at a time. Several runs side by side are on the Compare page.",
           eyebrow="See the results")

st.html("""<style>
[data-testid="stMainBlockContainer"] { max-width: 1440px !important; padding-left: 2.2rem; padding-right: 2.2rem; }
.st-key-res_band { background: #1B1E23; color: #F2F1EC; border-radius: 12px; padding: 20px 24px; border: 1px solid #33373D; }
.st-key-res_band p, .st-key-res_band span, .st-key-res_band div { color: inherit; }
.st-key-res_band button { background: transparent !important; color: #C9CCD1 !important; border: 1px solid #3A3F46 !important; }
.bt-k { font-size: 11.5px; letter-spacing: .08em; text-transform: uppercase; color: #A7AAB0; }
.bt-v { font-size: 26px; font-weight: 600; line-height: 1.25; font-variant-numeric: tabular-nums; }
.bt-s { font-size: 12.5px; color: #B8BBC1; }
.bt-scroll { overflow-x: auto; }
.bt-tbl { border-collapse: collapse; width: 100%; font-size: 14px; table-layout: fixed; font-variant-numeric: tabular-nums; }
.bt-tbl th { text-align: left; font-size: 11.5px; letter-spacing: .06em; text-transform: uppercase; opacity: .72; font-weight: 600;
  padding: 8px 12px; border-bottom: 1px solid rgba(128,128,128,.35); vertical-align: bottom; }
.bt-tbl th.bt-grp { text-align: center; font-size: 11px; letter-spacing: .08em; opacity: .9; border-bottom: 2px solid currentColor; padding-bottom: 5px; }
.bt-tbl th.bt-gap, .bt-tbl td.bt-gap { width: 14px; padding: 0; border: none; }
.bt-tbl td { padding: 10px 12px; border-top: 1px solid rgba(128,128,128,.18); vertical-align: top; overflow-wrap: anywhere; }
.bt-tbl .r { text-align: right; }
.bt-tbl tr.bt-total td { border-top: 2px solid rgba(128,128,128,.4); font-weight: 600; }
.bt-tbl.bt-compact td { padding: 7px 12px; }
.bt-mut { opacity: .62; font-size: 13.5px; }
.bt-sub { opacity: .66; font-size: 12.5px; }
.bt-bar { height: 5px; background: rgba(128,128,128,.22); border-radius: 3px; margin-top: 5px; max-width: 120px; }
.bt-bar > div { height: 5px; border-radius: 3px; }
.bt-i { display: inline-flex; width: 15px; height: 15px; border-radius: 50%; border: 1px solid currentColor; opacity: .7;
  font-size: 10px; text-transform: none; letter-spacing: 0; align-items: center; justify-content: center; cursor: help;
  margin-left: 4px; vertical-align: 1px; font-style: normal; font-weight: 500; }
.bt-red { color: #B42335; font-weight: 600; }
.bt-chip { font-family: 'IBM Plex Mono', monospace; font-size: 12px; border-radius: 4px; padding: 1px 5px; white-space: nowrap; }
.bt-mono { font-family: 'IBM Plex Mono', monospace; font-size: 12.5px; }
.bt-grid { display: grid; gap: 14px; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); align-items: stretch; }
.bt-card { border: 1px solid rgba(128,128,128,.28); border-radius: 10px; padding: 14px 16px; background: rgba(128,128,128,.035); }
.bt-card-h { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; margin-bottom: 8px; }
.bt-card-t { font-weight: 600; font-size: 14.5px; }
.bt-card-e { font-size: 11px; letter-spacing: .08em; text-transform: uppercase; opacity: .65; }
.bt-kv { display: grid; grid-template-columns: 1fr auto; gap: 5px 14px; font-size: 13.5px; font-variant-numeric: tabular-nums; }
.bt-kv > .v { text-align: right; font-weight: 500; }
.bt-kv > .h { grid-column: 1 / -1; font-size: 11px; letter-spacing: .07em; text-transform: uppercase; opacity: .6; margin-top: 6px; }
.bt-kpis { display: grid; gap: 10px 18px; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); }
.bt-kpi .k { font-size: 11px; letter-spacing: .07em; text-transform: uppercase; opacity: .66; }
.bt-kpi .v { font-size: 20px; font-weight: 600; font-variant-numeric: tabular-nums; }
.bt-kpi .s { font-size: 12px; opacity: .65; }
.bt-hbar { display: grid; grid-template-columns: minmax(120px, 190px) 1fr 74px; gap: 10px; align-items: center; font-size: 13.5px; margin: 6px 0; }
.bt-hbar .t { height: 7px; background: rgba(128,128,128,.2); border-radius: 4px; overflow: hidden; }
.bt-hbar .t > div { height: 7px; }
.bt-hbar .n { text-align: right; font-variant-numeric: tabular-nums; }
.bt-flow { display: grid; grid-template-columns: 1fr auto 1fr auto 1fr; gap: 8px; align-items: center; font-size: 13.5px; }
.bt-flow .a { opacity: .45; }
.bt-sec { font-size: 13.5px; opacity: .75; margin: -6px 0 10px 0; max-width: 900px; }
</style>""")

TIPS = {
    "ref_based": "Reference-based: compared with the dataset's gold answer. Only questions that have a gold answer.",
    "ref_free": "Reference-free: checked against the paper's own evidence. No gold answer needed, so every question has these.",
    "abstention": "Abstention: questions whose answer is not in the paper. The right reply is to decline.",
    "correct": "Share of answers that match the gold answer: a correctness judge (DocBench, Vectara) or the labels (ORKG).",
    "range": "95% range: where the average would likely lie for other papers of the same kind "
             "(papers resampled 1,000 times; the questions of one paper are not independent).",
    "faith": "Share of an answer's statements that its cited evidence supports (statements checked one by one, "
             "numbers checked, figures and tables checked on the image).",
    "faith_nli": "NLI only: statements the evidence text entails, before numbers and images are checked.",
    "faith_text": "Text only: like the final score, but without checking figure and table images.",
    "faith_lenient": "Lenient: also counts statements that are close to the evidence but not strictly entailed.",
    "contradiction": "Share of an answer's statements that the cited evidence contradicts.",
    "valid": "Share of citations that point to a real piece of the paper (text block, table or figure).",
    "alignment": "Baseline: how close the answer's wording is to its cited evidence (embedding similarity, 0–100). "
                 "Kept for comparison; faithfulness is the measure that checks support.",
    "mod_acc": "Evidence type: each question says which type of evidence it needs (text, table, figure, or one of "
               "several). 'As asked' = the answer cites at least one of those types. Answers without citations are not counted.",
    "result": "correct / wrong: the answer compared with the gold answer (a correctness judge for free-text answers, the "
              "labels for ORKG). 'no gold answer': the question has none, so only reference-free measures apply. "
              "'declined': the system said the paper does not answer it.",
    "judge": "The judge checks every answer against the paper before it is final and can send it back to be rewritten "
             "(up to the run's number of attempts). It is a different model from the correctness judge, which only "
             "compares answers with the gold answer during evaluation.",
    "cit_p": "Citation precision: share of cited pieces that support at least one statement of the answer.",
    "cit_r": "Citation recall: share of the answer's statements supported by at least one cited piece.",
    "cit_f1": "Citation F1: precision and recall of the citations in one number (0–100).",
    "cmci": "Cross-Modal Conflict Index: whether the paper's text, tables and figures cited by one answer disagree. "
            "Applies: answers citing two kinds of evidence that can be compared. Conflicts: confirmed disagreements.",
    "cmci_cand": "First pass (CMCI v2): statement pairs the NLI and number checks flagged as possibly conflicting.",
    "cmci_adj": "Second pass (CMCI v2.2): a model reads each flagged pair and decides whether the two really disagree.",
    "cmci_v1": "CMCI v1, the earlier version, kept as a baseline: 100 minus the average similarity of the cited text, "
               "table and figure content (a 0–100 score, not a percentage; higher = more different). It measures "
               "difference in wording, not real disagreement, which is why v2 replaced it.",
    "decline": "Of the questions the paper cannot answer, the share the system correctly declined.",
    "decline_p": "Of the questions the system declined, the share where the gold also says 'not in the paper'.",
    "em": "Exact match: the answer is word for word the gold answer.",
    "contains": "The answer contains the gold answer.",
    "token_f1": "Word overlap between answer and gold answer (F1 over words).",
    "semantic_f1": "Overlap of the meaning units of answer and gold answer.",
    "bertscore": "BERTScore F1: similarity of answer and gold answer word by word in a language model's embedding space.",
    "neural": "Cosine similarity of the whole answer and the gold answer as sentence embeddings.",
    "label_p": "ORKG: share of the predicted labels that are in the gold.",
    "label_r": "ORKG: share of the gold labels that were predicted.",
    "label_f1": "ORKG: label precision and recall in one number.",
}


BREAKDOWN_BY = {"orkg": "by question", "docbench": "by document domain", "vectara": "by arXiv subject of the paper"}
SUBJECT = {"cs": "Computer science", "q-bio": "Quantitative biology", "eess": "Electrical engineering and systems",
           "physics": "Physics", "stat": "Statistics", "q-fin": "Quantitative finance", "econ": "Economics",
           "math": "Mathematics"}


def tip(key):
    return f'<span class="bt-i" title="{html.escape(TIPS[key])}">i</span>'


def esc(x):
    return html.escape(str(x))


def fmt_secs(s):
    if not s:
        return "–"
    s = float(s)
    return f"{s:.0f} s" if s < 90 else (f"{s / 60:.1f} min" if s < 5400 else f"{s / 3600:.1f} h")


def num(v, d=1, unit="", none="–"):
    return none if v is None else f"{v:.{d}f}{unit}"


def bar(value, color, width=120):
    v = max(0.0, min(100.0, value or 0))
    return f'<div class="bt-bar" style="max-width:{width}px"><div style="width:{v:.1f}%;background:{color}"></div></div>'


def rng(ci):
    return "" if not ci or ci["lo"] is None else f"{ci['lo']:.1f}–{ci['hi']:.1f}"


def table(cols, rows, widths=None, compact=False, min_width=None, groups=None, total_last=False):
    """HTML table in the page style. cols: [(label, tip key or None, 'r' for right-aligned)]; rows: lists of HTML.
    groups: [(label, tip key or None, span)] drawn above the column heads."""
    cg = "".join(f'<col style="width:{w}">' for w in widths) if widths else ""
    head = ""
    if groups:
        head += "<tr>" + "".join(
            (f'<th colspan="{n}" class="bt-grp">{esc(g)}{tip(t) if t else ""}</th>' if g else f'<th colspan="{n}" style="border:none"></th>')
            for g, t, n in groups) + "</tr>"
    head += "<tr>" + "".join(f'<th class="{a or ""}"><span style="white-space:nowrap">{c}{tip(t) if t else ""}</span></th>' for c, t, a in cols) + "</tr>"
    body = ""
    for i, r in enumerate(rows):
        cls = "bt-total" if total_last and i == len(rows) - 1 else ""
        body += f'<tr class="{cls}">' + "".join(f'<td class="{cols[j][2] or ""}">{v}</td>' for j, v in enumerate(r)) + "</tr>"
    mw = f"min-width:{min_width}px" if min_width else ""
    return (f'<div class="bt-scroll"><table class="bt-tbl{" bt-compact" if compact else ""}" style="{mw}"><colgroup>{cg}</colgroup>'
            f'<thead>{head}</thead><tbody>{body}</tbody></table></div>')


def card(title, body, eyebrow="", right=""):
    return (f'<div class="bt-card"><div class="bt-card-h"><div>{f"<div class=bt-card-e>{esc(eyebrow)}</div>" if eyebrow else ""}'
            f'<div class="bt-card-t">{title}</div></div><div>{right}</div></div>{body}</div>')


def kv(items):
    """[(label, tip key or None, value HTML)] or ('§', heading) for a sub-heading."""
    out = ""
    for it in items:
        if it[0] == "§":
            out += f'<div class="h">{esc(it[1])}</div>'
        else:
            label, t, v = it
            out += f'<div>{esc(label)}{tip(t) if t else ""}</div><div class="v">{v}</div>'
    return f'<div class="bt-kv">{out}</div>'


def hbars(items, color, fmt=lambda v: f"{v:.1f}%", scale=100.0, label_mono=False):
    """[(label, value)] as labelled horizontal bars."""
    out = ""
    for label, v in items:
        w = 0 if not scale else max(0.0, min(100.0, 100 * (v or 0) / scale))
        lab = f'<span class="bt-mono">{esc(label)}</span>' if label_mono else esc(label)
        out += (f'<div class="bt-hbar"><span>{lab}</span><div class="t"><div style="width:{w:.1f}%;background:{color}"></div></div>'
                f'<span class="n">{fmt(v)}</span></div>')
    return out


def section(title, intro=""):
    st.subheader(title, anchor=False)
    if intro:
        st.html(f'<div class="bt-sec">{intro}</div>')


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
    for f in sorted((os.path.join(REPORTS, d) for d in os.listdir(REPORTS) if d.startswith("Stage_2_Report_")
                     and os.path.isdir(os.path.join(REPORTS, d))),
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
row_word = "Paper" if per_paper else "Group"

with c2:
    d1, d2 = st.columns(2)
    with d1.popover("Download data", icon=":material/download:", width="stretch"):
        drop_p = ("by_stage", "by_model", "models_used")
        drop_q = ("cited", "visual", "cmci_details", "tools", "trajectory")
        pdf = pd.DataFrame([{k: v for k, v in p.items() if k not in drop_p} for p in papers])
        qdf = pd.DataFrame([{k: v for k, v in q.items() if k not in drop_q} for q in qs])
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
        return '<span class="bt-mut">no gold answers</span>'
    kind = {"label": "label accuracy", "judge": "correctness judge"}.get(r["correct_kind"], "")
    sub = " · ".join(x for x in (kind, rng(c)) if x)
    return f'<b>{c["mean"]:.1f}</b>{bar(c["mean"], REF)}<div class="bt-sub">{sub}</div>'


def _num_cell(ci, color):
    if not ci:
        return '<span class="bt-mut">–</span>'
    return f'<b>{ci["mean"]:.1f}</b>{bar(ci["mean"], color)}<div class="bt-sub">{rng(ci)}</div>'


def _cmci_cell(r):
    if not r["cmci_applies_n"]:
        return '<span class="bt-mut">does not apply</span>'
    conf = (f'<span class="bt-red">{r["conflicts"]} conflict{"s" if r["conflicts"] != 1 else ""}</span>'
            if r["conflicts"] else '0 conflicts')
    return f'<b>{conf}</b><div class="bt-sub">applies to {100 * r["cmci_applies"]:.0f}% ({r["cmci_applies_n"]:,})</div>'


def _decline_cell(r):
    if r["decline_caught"] is None:
        return '<span class="bt-mut">no such questions</span>'
    p = r["decline_precision"]
    return (f'<b>{100 * r["decline_caught"]:.1f}</b>{bar(100 * r["decline_caught"], ABST)}'
            + (f'<div class="bt-sub">precision {100 * p:.1f}</div>' if p is not None else ""))


def _vals(rows, key, scale=1.0):
    """[(group label, value)] of one measure over the glance rows that have it."""
    out = []
    for r in rows:
        if r.get("total"):
            continue
        v = r[key]
        v = v["mean"] if isinstance(v, dict) else v
        if v is not None:
            out.append((r["label"], v * scale))
    return out


def _kpi(label, tipkey, colour, vals, sub_one, sub_many):
    if not vals:
        value, sub = "–", '<span class="bt-mut">does not apply</span>'
    elif len(vals) == 1:
        value, sub = f"{vals[0][1]:.1f}", sub_one
    else:
        value = " · ".join(f"{v:.0f}" for _, v in vals)
        sub = sub_many or " · ".join(esc(k.split(",")[0].replace(" with questions", "").replace(" general questions", " general"))
                                     for k, _ in vals)
    return (f'<div class="bt-card" style="border-top:3px solid {colour};padding:12px 14px">'
            f'<div class="bt-card-e">{label}{tip(tipkey) if tipkey else ""}</div>'
            f'<div style="font-size:24px;font-weight:600;font-variant-numeric:tabular-nums;margin:2px 0">{value}</div>'
            f'<div class="bt-sub">{sub}</div></div>')


def _kpi_cards(rows, papers, qs):
    """Headline cards: one per family measure, plus conflicts and cost (filtered to the chosen dataset)."""
    if per_paper:                      # own files: the cards show the total over all papers
        rows = [dict(r, total=False) for r in rows if r.get("total")] or rows
    corr, faith, cit = _vals(rows, "correct"), _vals(rows, "faith"), _vals(rows, "cit_f1")
    decl = _vals(rows, "decline_caught", 100)
    comp = sum(r["cmci_applies_n"] for r in rows if not r.get("total"))
    conf = sum(r["conflicts"] for r in rows if not r.get("total"))
    billed = sum(p["billed"] for p in papers)
    return ('<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:4px 0 2px 0">'
            + _kpi("Correct", "correct", REF, corr, "of 100 answers with a gold answer", "")
            + _kpi("Faithfulness", "faith", FREE, faith, "0–100, backed by cited evidence", "")
            + _kpi("Citation F1", "cit_f1", FREE, cit, "0–100", "")
            + f'<div class="bt-card" style="border-top:3px solid {FREE};padding:12px 14px"><div class="bt-card-e">CMCI conflicts{tip("cmci")}</div>'
              f'<div style="font-size:24px;font-weight:600;margin:2px 0">{conf if comp else "–"}</div>'
              f'<div class="bt-sub">{f"of {comp:,} answers compared" if comp else "nothing to compare"}</div></div>'
            + _kpi("Declined correctly", "decline", ABST, decl, "of 100 'not in the paper' questions", "")
            + f'<div class="bt-card" style="border-top:3px solid {NEUT};padding:12px 14px"><div class="bt-card-e">Billed</div>'
              f'<div style="font-size:24px;font-weight:600;margin:2px 0">${billed:.2f}</div>'
              f'<div class="bt-sub">${billed / max(len(qs), 1):.4f} per question</div></div>'
            + "</div>")


def _dot_range_svg(rows):
    """Correct and faithfulness per group on one 0-100 scale: dot = average, bar = 95% range. Plain HTML
    (st.html removes SVG), positioned in percent so it fits any width and both themes."""
    rs = [r for r in rows if not r.get("total")][:12]
    pos = lambda v: max(0.0, min(100.0, v))

    def track(ci, col, lite, name, label):
        if not ci:
            return ('<div style="position:relative;height:16px"><span class="bt-sub" style="position:absolute;left:4px;top:0">'
                    + ("no gold answers" if name == "correct" else "–") + "</span></div>")
        lo, hi, m = ci["lo"], ci["hi"], ci["mean"]
        rng_t = f" · 95% range {lo:.1f}–{hi:.1f}" if lo is not None else ""
        band = (f'<div style="position:absolute;top:5px;height:6px;border-radius:3px;background:{lite};'
                f'left:{pos(lo):.2f}%;width:{max(pos(hi) - pos(lo), 0.6):.2f}%"></div>') if lo is not None else ""
        return (f'<div title="{esc(label)}: {name} {m:.1f}{rng_t}" style="position:relative;height:16px">{band}'
                f'<div style="position:absolute;top:2px;left:calc({pos(m):.2f}% - 6px);width:12px;height:12px;border-radius:50%;'
                f'background:{col};box-shadow:0 0 0 1.5px rgba(128,128,128,.35)"></div></div>')

    grid = ('<div style="position:absolute;inset:0;pointer-events:none;'
            'background:linear-gradient(to right, rgba(128,128,128,.25) 1px, transparent 1px) 0 0 / 50% 100%"></div>')
    body = ""
    for r in rs:
        body += (f'<div style="display:grid;grid-template-columns:170px 1fr 92px;gap:12px;align-items:center;padding:6px 0">'
                 f'<span style="font-size:13px">{esc(r["label"])}</span>'
                 f'<div style="position:relative">{grid}{track(r["correct"], REF, REF_L, "correct", r["label"])}'
                 f'{track(r["faith"], FREE, FREE_L, "faithfulness", r["label"])}</div>'
                 f'<span class="bt-sub" style="text-align:right;font-variant-numeric:tabular-nums">'
                 f'<span style="color:{REF}">{num(r["correct"]["mean"] if r["correct"] else None, 0)}</span> · '
                 f'<span style="color:{FREE}">{num(r["faith"]["mean"] if r["faith"] else None, 0)}</span></span></div>')
    axis = ('<div style="display:grid;grid-template-columns:170px 1fr 92px;gap:12px"><span></span>'
            '<div class="bt-sub" style="display:flex;justify-content:space-between"><span>0</span><span>50</span><span>100</span></div>'
            '<span></span></div>')
    legend = (f'<div class="bt-sub" style="display:flex;flex-wrap:wrap;gap:4px 16px;margin-bottom:4px">'
              f'<span><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:{REF};margin-right:6px"></span>correct</span>'
              f'<span><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:{FREE};margin-right:6px"></span>faithfulness</span>'
              '<span>dot: average · bar: 95% range</span></div>')
    return legend + body + axis


def _bars(items, colour, scale=100.0, fmt=lambda v: f"{v:.0f}", label_w=170):
    out = ""
    for label, v, note in items:
        wv = 0 if not scale else max(0.0, min(100.0, 100 * v / scale))
        out += (f'<div style="display:grid;grid-template-columns:{label_w}px 1fr 52px;gap:10px;align-items:center;font-size:13px;margin:7px 0">'
                f'<span>{label}{f" <span class=bt-sub>· {note}</span>" if note else ""}</span>'
                f'<div style="height:10px;background:rgba(128,128,128,.16);border-radius:3px;overflow:hidden">'
                f'<div style="height:10px;width:{wv:.1f}%;background:{colour}"></div></div>'
                f'<span style="text-align:right;font-weight:600">{fmt(v)}</span></div>')
    return out


def _overview_tiles(rows, data):
    """Chart tiles: correct and faithfulness by dataset, the CMCI funnel, declines, cost by stage."""
    fun = rd.cmci_funnel(data)
    flagged = sum(f["candidates"] for f in fun)
    verd = {}
    for f in fun:
        for k, n in f["verdicts"].items():
            verd[k] = verd.get(k, 0) + n
    confirmed = sum(f["confirmed"] for f in fun)
    cm = _bars([("Flagged pairs (v2)", flagged, ""), ("Not the same point", verd.get("NOT_ADDRESSED", 0), ""),
                ("Agree", verd.get("CONSISTENT", 0), ""), ("Different scope", verd.get("SCOPE_DIFFERENCE", 0), "")],
               NEUT, scale=max(flagged, 1), fmt=lambda v: f"{v:,.0f}") + \
        _bars([("<b>Confirmed conflict (v2.2)</b>", confirmed, "")], FREE, scale=max(flagged, 1), fmt=lambda v: f"{v:,.0f}")
    dec = [(esc(r["label"]), 100 * r["decline_caught"], f'{r["gold_none"]:,}') for r in rows
           if not r.get("total") and r["decline_caught"] is not None]
    dec_html = _bars(dec, ABST) if dec else '<div class="bt-mut">No question of this selection has a gold answer saying "not in the paper".</div>'
    split = rd.cost_split(data)
    tot = sum(v for _, v in split) or 1
    shades = ["#3a3936", "#6b6a65", "#9c9a93", "#c8c6be", "#dedcd5"]
    stack = "".join(f'<div title="{esc(b)} ${v:.2f}" style="width:{100 * v / tot:.2f}%;background:{shades[i % 5]};height:18px"></div>'
                    for i, (b, v) in enumerate(split))
    leg = "".join(f'<span style="display:inline-flex;align-items:center;gap:6px;margin:4px 14px 0 0;font-size:12.5px">'
                  f'<span style="width:10px;height:10px;background:{shades[i % 5]}"></span>{esc(b)} <b>${v:.2f}</b></span>'
                  for i, (b, v) in enumerate(split))
    tiles = [
        card("Correct and faithfulness by dataset", _dot_range_svg(rows), eyebrow="one 0–100 scale"),
        card("CMCI: from flagged pairs to confirmed conflicts", cm + f'<div class="bt-sub">{sum(r["cmci_applies_n"] for r in rows if not r.get("total")):,} answers compared</div>',
             eyebrow="reference-free · cross-modal"),
        card("Declined correctly", dec_html + '<div class="bt-sub">number after the name: questions whose gold says "not in the paper"</div>',
             eyebrow="abstention · of 100"),
        card("Cost by stage", f'<div style="display:flex;gap:2px;border-radius:4px;overflow:hidden">{stack}</div><div>{leg}</div>',
             eyebrow="nominal"),
    ]
    return '<div class="bt-grid" style="grid-template-columns:repeat(auto-fit,minmax(460px,1fr));margin-top:4px">' + "".join(tiles) + "</div>"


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
        papers_sub = "one row each below" if per_paper else f'{summ["groups"]} group{"s" if summ["groups"] != 1 else ""}'
        of_total = f'<span class="bt-s"> of {summ["total"]}</span>' if summ["total"] and summ["total"] != summ["papers"] else ""
        perq = f'{summ["per_question_s"]:.0f} s per question' if summ["per_question_s"] else ""
        rej = summ["rejected"]
        rej_s = f"{rej} answers still rejected" + (f" ({100 * rej / max(summ['questions'], 1):.1f}%)" if rej else "")
        st.html(f"""
<div style="display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;margin-bottom:16px">
<span style="font-family:'IBM Plex Mono',monospace;font-size:19px;font-weight:500">{esc(run.run_id)}</span>
<span style="background:{sbg};color:{sfg};border-radius:6px;padding:3px 10px;font-size:13px;font-weight:600">{slabel}</span>
<span class="bt-s" style="font-size:14px">{run.source} · {when}{f" · {nsess} sessions" if nsess > 1 else ""}</span>
</div>
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:18px">
<div><div class="bt-k">Papers</div><div class="bt-v">{summ["papers"]:,}{of_total}</div><div class="bt-s">{papers_sub}</div></div>
<div><div class="bt-k">Questions</div><div class="bt-v">{summ["questions"]:,}</div><div class="bt-s">{qsub}</div></div>
<div><div class="bt-k">Processing</div><div class="bt-v">{fmt_secs(summ["processing"])}</div><div class="bt-s">{perq}</div></div>
<div><div class="bt-k">Billed</div><div class="bt-v" style="color:#F0C27A">${summ["billed"]:.2f}</div>
<div style="display:flex;width:150px;height:6px;border-radius:3px;overflow:hidden;margin:4px 0">{stack}</div>
<div class="bt-s">nominal ${summ["nominal"]:.2f} · {summ["tokens"] / 1e6:.1f} M tokens</div></div>
<div><div class="bt-k">Problems</div><div class="bt-v" style="color:{"#F2A9B4" if summ["failed"] else "#9FE0C2"}">{problems}</div>
<div class="bt-s">{rej_s}</div></div>
</div>""")
        with st.popover("Cost split", icon=":material/payments:"):
            st.caption("Where the money went (nominal, before stored answers)")
            st.html(table([("Stage", None, ""), ("Cost", None, "r"), ("Share", None, "r")],
                          [[esc(b), f"${v:.3f}", f"{100 * v / tot:.0f}%"] for b, v in split], compact=True))
            st.caption("By model and per paper: Cost and time, further down.")
    if summ["failed"]:
        with st.expander(f"{len(summ['failed'])} paper(s) failed", icon=":material/error:"):
            for r in summ["failed"]:
                st.markdown(f"`{r['Paper']}` — {r.get('Note', '')}")
    if any(m is None for _, m in rd.models(data)) or any(v is None for _, v in rd.settings(data)):
        st.caption(":material/info: This run did not record everything (runs before Oct 18 recorded less). "
                   "What it did not record is shown as \"not recorded\", never guessed.")

    # dataset filter: everything below it shows the chosen group (the run band above always shows the whole run)
    all_groups = rd.groups_in(data)
    if not per_paper and len(all_groups) > 1:
        names = {rd.label_of(g): g for g in all_groups}
        gsel = st.pills("Dataset", ["All datasets"] + list(names), default="All datasets", key=f"res_grp_{run.run_id}",
                        label_visibility="collapsed") or "All datasets"
        if gsel != "All datasets":
            g = names[gsel]
            data = {**data, "papers": [p for p in papers if p["group"] == g], "questions": [q for q in qs if q["group"] == g]}
            papers, qs, rows = data["papers"], data["questions"], rd.glance(data)
            st.caption(f"Everything below shows {gsel} only.")
    st.html(_kpi_cards(rows, papers, qs))
    if not per_paper:
        st.html(_overview_tiles(rows, data))

    with st.container(border=True):
        h1, h2 = st.columns([3, 2], vertical_alignment="bottom")
        h1.markdown("**Results at a glance**")
        h2.html('<div class="bt-sub" style="text-align:right">'
                + ("Your own files: one row per paper, the total at the bottom" if per_paper
                   else "Averages over the answered questions of each group") + "</div>")
        body = []
        for r in rows:
            sub = f'{r["papers"]} paper{"s" if r["papers"] != 1 else ""} · {r["questions"]:,} questions'
            name = (f'<span class="bt-mono">{esc(r["label"])}</span>' if per_paper and not r.get("total") else f'<b>{esc(r["label"])}</b>')
            body.append([f'{name}<div class="bt-sub">{sub}</div>', "", _correct_cell(r), "",
                         _num_cell(r["faith"], FREE), _num_cell(r["cit_f1"], FREE), _cmci_cell(r), "", _decline_cell(r)])
        st.html(table([(row_word, None, ""), ("", None, "bt-gap"), ("Correct", "correct", ""), ("", None, "bt-gap"),
                       ("Faithfulness", "faith", ""), ("Citation F1", "cit_f1", ""), ("CMCI", "cmci", ""),
                       ("", None, "bt-gap"), ("Declined correctly", "decline", "")],
                      body, widths=["22%", "14px", "15%", "14px", "15%", "15%", "15%", "14px", "15%"], min_width=980,
                      groups=[("", None, 2), ("Reference-based", "ref_based", 1), ("", None, 1),
                              ("Reference-free", "ref_free", 3), ("", None, 1), ("Abstention", "abstention", 1)],
                      total_last=per_paper and len(rows) > 1)
                + f'<div class="bt-sub" style="margin-top:8px">All values on one 0–100 scale. Small numbers under a value: '
                  f'the 95% range{tip("range")}.</div>')

    with st.container(border=True):
        nr = '<span class="bt-mut">not recorded</span>'
        no_gold = not any(r["correct"] for r in rows)

        def _cell(k, v):
            return f'<div class="bt-kpi"><div class="k">{esc(k)}</div><div style="font-size:13.5px;margin-top:2px">{v}</div></div>'
        sets = "".join(_cell(k, esc(v) if v else nr) for k, v in rd.settings(data))
        mods_ = "".join(_cell(k, f'<span class="bt-mono">{esc(v.split("/")[-1])}</span>' if v else
                              ('<span class="bt-mut">not used (no gold answers)</span>' if k == "Correctness judge" and no_gold else nr))
                        for k, v in rd.models(data))
        st.html('<div class="bt-card-t" style="margin-bottom:10px">How it ran</div>'
                '<div class="bt-card-e" style="margin-bottom:4px">Settings</div>'
                f'<div class="bt-kpis" style="grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:8px 18px">{sets}</div>'
                '<div class="bt-card-e" style="margin:12px 0 4px 0">Models</div>'
                f'<div class="bt-kpis" style="grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:8px 18px">{mods_}</div>')


# ----------------------------------------------------------------------------------------- measures
section("Measures", "Every measure the run recorded, in three families: <b>reference-based</b> (compared with a gold answer), "
        "<b>reference-free</b> (checked against the paper's own evidence, no gold answer needed) and <b>abstention</b> "
        "(knowing when the paper has no answer). The last tab shows how the system itself worked.")
t_gold, t_ev, t_decl, t_sys = st.tabs(["Reference-based · with gold answers", "Reference-free · no gold answers needed",
                                       "Abstention · \"not in the paper\"", "How the system worked"])
with t_gold:
    st.caption("Are the answers right? Each group as its dataset defines \"right\", with the 95% range over papers. "
               "The rows inside each card come from the dataset itself: ORKG by question (the six EmpiRE questions), "
               "DocBench by the document's domain, Vectara by the paper's arXiv subject. Other datasets: by question type.")
    gold_groups = [g for g in rd.groups_in(data) if rd.breakdown(data, g)]
    if not gold_groups:
        st.info("No question of this run has a gold answer, so nothing can be compared with one. "
                "The reference-free measures are in the next tab.", icon=":material/info:")
    else:
        cards = ""
        for g in gold_groups:
            r = rd.glance_row([q for q in qs if q["group"] == g])
            c = r["correct"]
            bd = rd.breakdown(data, g)
            has_f1 = any(extra is not None for _, _, _, extra in bd)
            cols = [("Category", None, ""), ("Correct", None, "")] + ([("Label F1", "label_f1", "r")] if has_f1 else []) + [("n", None, "r")]
            trs = [[esc(SUBJECT.get(k, k)), f'<div style="display:flex;align-items:center;gap:10px"><span style="width:44px;text-align:right">{v:.1f}</span>'
                            f'<div class="bt-bar" style="margin:0;flex:1;max-width:110px"><div style="width:{v:.1f}%;background:{REF}"></div></div></div>']
                   + ([num(extra)] if has_f1 else []) + [f"{n:,}"] for k, v, n, extra in bd]
            kind = {"label": "label accuracy", "judge": "correctness judge"}.get(r["correct_kind"], "")
            right = f'<b style="font-size:18px">{c["mean"]:.1f}</b><div class="bt-sub" style="text-align:right">{rng(c)}</div>'
            cards += card(esc(rd.label_of(g)) + f'<div class="bt-sub" style="font-weight:400">{BREAKDOWN_BY.get(g, "by question type")}</div>', table(cols, trs, widths=(["44%", "30%", "14%", "12%"] if has_f1 else ["50%", "36%", "14%"]),
                                                     compact=True), eyebrow=kind, right=right)
        st.html(f'<div class="bt-grid" style="grid-template-columns:repeat(auto-fill,minmax(420px,1fr))">{cards}</div>')
        refm = rd.reference_measures(data)
        if refm:
            with st.expander("All reference-based measures: exact match, word overlap, similarity, labels"):
                st.caption("The main measure is Correct. The others compare wording and meaning with the gold answer; they were "
                           "kept to show why word overlap alone does not judge a free-text answer well.")
                trs = [[f'<b>{esc(m["label"])}</b><div class="bt-sub">{m["n"]:,} questions with gold</div>',
                        f'{m["correct"]["mean"]:.1f}%', num(m["em"], unit="%"), num(m["contains"], unit="%"), num(m["token_f1"]),
                        num(m["semantic_f1"]), num(m["bertscore"]), num(m["neural"]),
                        " · ".join(num(m[k]) for k in ("label_p", "label_r", "label_f1")) if m["label_f1"] is not None else '<span class="bt-mut">–</span>']
                       for m in refm]
                st.html(table([(row_word, None, ""), ("Correct", "correct", "r"), ("Exact match", "em", "r"), ("Contains gold", "contains", "r"),
                               ("Token F1", "token_f1", "r"), ("Semantic F1", "semantic_f1", "r"), ("BERTScore", "bertscore", "r"),
                               ("Similarity", "neural", "r"), ("Labels P · R · F1", "label_f1", "r")],
                              trs, widths=["20%", "9%", "9%", "10%", "9%", "10%", "10%", "9%", "14%"], min_width=1000))

with t_ev:
    st.caption("Are the answers backed by the paper? No gold answers needed, so every group has these. "
               "Declined answers make no statements and are not counted here.")
    em = rd.evidence_measures(data)
    trs = [[f'<b>{esc(m["label"])}</b><div class="bt-sub">{m["answered"]:,} answered</div>', num(m["valid"], unit="%"),
            num(m["mod_acc"], unit="%"), num(m["alignment"]),
            (f'<b>{m["faith"]["mean"]:.1f}</b><div class="bt-sub">{rng(m["faith"])}</div>' if m["faith"] else "–"),
            num(m["contradiction"], unit="%"), num(m["cit_p"]), num(m["cit_r"]),
            f'<b>{m["cit_f1"]["mean"]:.1f}</b>' if m["cit_f1"] else "–"] for m in em]
    st.html(table([(row_word, None, ""), ("Valid citations", "valid", "r"), ("Type as asked", "mod_acc", "r"),
                   ("Alignment", "alignment", "r"), ("Faithfulness", "faith", "r"), ("Contradicted", "contradiction", "r"),
                   ("Precision", "cit_p", "r"), ("Recall", "cit_r", "r"), ("F1", "cit_f1", "r")],
                  trs, widths=["20%", "10%", "11%", "9%", "11%", "10%", "9%", "9%", "11%"], min_width=1000,
                  groups=[("", None, 1), ("Citations", None, 3), ("Statements", None, 2), ("Citation quality", None, 3)],
                  total_last=per_paper and len(em) > 1))
    with st.expander("Faithfulness, step by step: NLI only → text only → final, and lenient"):
        st.caption("The same answers scored at each step of the faithfulness check, so the effect of each step is visible.")
        st.html(table([(row_word, None, ""), ("NLI only", "faith_nli", "r"), ("Text only", "faith_text", "r"),
                       ("Final", "faith", "r"), ("Lenient", "faith_lenient", "r")],
                      [[esc(m["label"]), num(m["faith_nli"]), num(m["faith_text"]),
                        f'<b>{m["faith"]["mean"]:.1f}</b>' if m["faith"] else "–", num(m["faith_lenient"])] for m in em],
                      widths=["32%", "17%", "17%", "17%", "17%"], compact=True, total_last=per_paper and len(em) > 1)
                + '<div class="bt-sub" style="margin-top:6px">NLI only → + numbers checked → text only → + figures and tables checked '
                  'on the image → final. Lenient is the upper bound: it also counts statements close to the evidence.</div>')

    st.markdown("**CMCI: do the paper's text, tables and figures disagree?**")
    fun = rd.cmci_funnel(data)
    trs = []
    for f in fun:
        v = f["verdicts"]
        trs.append([esc(f["label"]), f'{f["compared"]:,}<div class="bt-sub">of {f["answers"]:,} answers</div>', f'{f["candidates"]:,}',
                    f'{v.get("CONSISTENT", 0):,}', f'{v.get("NOT_ADDRESSED", 0):,}', f'{v.get("SCOPE_DIFFERENCE", 0):,}',
                    f'<span class="{"bt-red" if f["confirmed"] else ""}">{f["confirmed"]:,}</span>',
                    num(f["v1_mean"]) + (f'<div class="bt-sub">{f["v1_n"]:,} answers</div>' if f["v1_n"] else "")])
    st.html(table([(row_word, None, ""), ("Compared", "cmci", "r"), ("Flagged pairs", "cmci_cand", "r"), ("Agree", None, "r"),
                   ("Not the same point", None, "r"), ("Different scope", None, "r"), ("Conflict", None, "r"), ("v1 score", "cmci_v1", "r")],
                  trs, widths=["20%", "11%", "11%", "10%", "12%", "11%", "10%", "15%"], min_width=980,
                  groups=[("", None, 2), ("v2 · first pass", "cmci_cand", 1), ("v2.2 · adjudicator", "cmci_adj", 4), ("Baseline", None, 1)]))

    conf = rd.conflicts(data)
    marks = rd.load_marks(run.run_id)
    nmarked = sum(1 for c in conf if marks.get(c["doc"] + "|" + c["qid"]))
    if not conf:
        st.caption("No disagreement between the cited text, tables and figures was confirmed in this run.")
    conf_box = st.expander(f"Confirmed conflicts · {len(conf)} answer{'s' if len(conf) != 1 else ''} · checked by hand {nmarked} of {len(conf)}",
                           icon=":material/compare_arrows:") if conf else st.container()
    if conf:
        conf_box.caption("Each conflict shows the two statements that disagree and the adjudicator's reason. Below each one you "
                         "can record your own check: is it a real conflict in the paper, or a false alarm? Your checks are "
                         "saved outside the run and give CMCI's precision (how often a reported conflict is real) for the thesis.")
    for i, c in enumerate(conf):
        with conf_box.container(border=True):
            a1, a2 = st.columns([4, 1], vertical_alignment="center")
            a1.html(f'<span class="bt-mono">{esc(c["doc"])}</span> <span class="bt-sub">· {esc(c["pair"] or "")} · {esc(c["qid"])}</span>')
            if a2.button("Open in Paper detail", key=f"res_conf_show_{i}", width="stretch"):
                ss.res_paper, ss.res_q = c["doc"], c["qid"]
                st.toast("Opened in Paper detail, below.")
            b1, b2 = st.columns(2)
            b1.html(f'<div class="bt-card"><div class="bt-card-e">Statement A</div>{esc(c["a"] or "–")}</div>')
            b2.html(f'<div class="bt-card"><div class="bt-card-e">Statement B</div>{esc(c["b"] or "–")}</div>')
            key = f"{c['doc']}|{c['qid']}"
            if c["why"]:
                st.html(f'<div class="bt-sub"><b>Adjudicator:</b> {esc(c["why"])}</div>')
            pick = st.segmented_control("Your check (hand label)", ["Real conflict in the paper", "False alarm"],
                                        default={"real": "Real conflict in the paper", "false": "False alarm"}.get(marks.get(key)),
                                        key=f"res_mark_{run.run_id}_{i}")
            new = {"Real conflict in the paper": "real", "False alarm": "false"}.get(pick)
            if new != marks.get(key):
                rd.save_mark(run.run_id, c["doc"], c["qid"], new)

with t_decl:
    st.caption("Does the system know when the paper has no answer? Only where the gold says when that is.")
    dl = rd.declines(data)
    drows = [r for r in rows if r["decline_caught"] is not None]
    if not drows:
        st.info("No question of this run has a gold answer saying \"not in the paper\".", icon=":material/info:")
    else:
        st.html(table([(row_word, None, ""), ("Gold: not in the paper", None, "r"), ("Caught (recall)", "decline", "r"),
                       ("Precision", "decline_p", "r")],
                      [[f'<b>{esc(r["label"])}</b>', f'{r["gold_none"]:,}', f'{100 * r["decline_caught"]:.1f}%',
                        f'{100 * r["decline_precision"]:.1f}%' if r["decline_precision"] is not None else "–"] for r in drows],
                      widths=["40%", "20%", "20%", "20%"]))
        st.html('<div class="bt-grid" style="margin:6px 0 10px 0">'
                + "".join(card(t, f'<div class="bt-v" style="font-size:24px">{len(dl[k]):,}</div><div class="bt-sub">{s}</div>')
                          for k, t, s in (("rightly_declined", "Rightly declined", "gold: not in the paper · system declined"),
                                          ("wrongly_answered", "Wrongly answered", "gold: not in the paper · system answered"),
                                          ("wrongly_declined", "Wrongly declined", "gold has an answer · system declined")))
                + "</div>")
        for k, label in (("wrongly_declined", "Wrongly declined"), ("wrongly_answered", "Wrongly answered"), ("rightly_declined", "Rightly declined")):
            items = dl[k]
            with st.expander(f"{label} · {len(items)}"):
                if items:
                    st.dataframe(pd.DataFrame([{"Paper": q["doc"], "Question": q["question"][:140], "Answer": q["answer"][:140]}
                                               for q in items[:500]]), hide_index=True, width="stretch")
                else:
                    st.caption("None.")

with t_sys:
    st.caption("The agentic part: how often the judge stepped in, when the agent was used, what was cited and looked at.")
    sysd = rd.system(data)
    st.markdown("**The judge**")
    st.caption("Sent back: answers the judge rejected and the agent rewrote. Still rejected: rejected in the last round too. "
               "Correct (rewritten / not rewritten): how often each kind of answer matches the gold answer.")
    st.html(table([("Group", None, ""), ("Sent back", "judge", "r"), ("Still rejected", None, "r"),
                   ("Correct · rewritten", "correct", "r"), ("Correct · not rewritten", "correct", "r")],
                  [[f'<b>{esc(rd.label_of(g))}</b>', f'{100 * v["sent_back"]:.1f}%', f'{100 * v["still_rejected"]:.1f}%',
                    num(v["retry_correct"], unit="%"), num(v["rest_correct"], unit="%")] for g, v in sysd.items()],
                  widths=["32%", "17%", "17%", "17%", "17%"]))
    st.markdown("**How answers were made**")
    rc = {"batch": "#C8C6BE", "agent": "#6250d6", "escalated": "#e87ba4", "retry": "#eda100"}   # routes, not measures
    html_rows = ""
    for g, v in sysd.items():
        segs = "".join(f'<span title="{k}: {n}" style="width:{100 * n / v["n"]:.1f}%;background:{rc.get(k, "#9A9DA3")}"></span>'
                       for k, n in v["routes"].most_common())
        html_rows += (f'<div style="display:grid;grid-template-columns:220px 1fr 70px;gap:12px;align-items:center;margin:7px 0;font-size:13.5px">'
                      f'<span>{esc(rd.label_of(g))}</span><div style="display:flex;height:10px;border-radius:5px;overflow:hidden">{segs}</div>'
                      f'<span class="bt-sub" style="text-align:right">{v["n"]:,}</span></div>')
    legend = "".join(f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:16px"><span style="width:10px;height:10px;'
                     f'border-radius:2px;background:{c}"></span>{t}</span>'
                     for c, t in ((rc["batch"], "one batch prompt"), (rc["agent"], "agent (by wording)"),
                                  (rc["escalated"], "agent after \"not found\""), (rc["retry"], "agent after the judge")))
    st.html(html_rows + f'<div class="bt-sub" style="margin-top:6px">{legend}</div>')
    st.markdown("**What was cited and seen**")
    st.html(table([("Group", None, ""), ("Text cited", None, "r"), ("Tables cited", None, "r"), ("Figures cited", None, "r"),
                   ("Pages looked at", None, "r"), ("Figures/tables looked at", None, "r"), ("Image checks", None, "r")],
                  [[f'<b>{esc(rd.label_of(g))}</b>', f'{v["cited"].get("text", 0):,}', f'{v["cited"].get("table", 0):,}',
                    f'{v["cited"].get("image", 0):,}', f'{v["looked_pages"]:,}', f'{v["looked_items"]:,}', f'{v["image_checks"]:,}']
                   for g, v in sysd.items()],
                  widths=["22%", "13%", "13%", "13%", "13%", "14%", "12%"], min_width=860))


# ------------------------------------------------------------------------------------------- papers
section("Papers", "Every paper of the run. Click a row to open the paper in Paper detail below.")
filters = {"All": lambda p: True, "Has wrong answers": lambda p: p["wrong"] > 0, "Has a conflict": lambda p: p["conflicts"] > 0,
           "Judge rejected answers": lambda p: p["judge"] == "some rejected", "Faithfulness 0": lambda p: p["faith"] == 0}
counts = {k: sum(1 for p in papers if f(p)) for k, f in filters.items()}
f1, f2 = st.columns([3, 1], vertical_alignment="center")
pick = f1.pills("Show", [f"{k} · {n}" for k, n in counts.items()], default=f"All · {counts['All']}", key=f"res_filter_{run.run_id}",
                label_visibility="collapsed") or f"All · {counts['All']}"
find = f2.text_input("Find a paper", key="res_find", placeholder="Find a paper by ID", label_visibility="collapsed")
flt = filters[pick.split(" · ")[0]]
shown = [p for p in papers if flt(p) and (not find or find.lower() in p["doc"].lower())]
if not shown:
    st.info("No paper matches this filter" + (f" and \"{find}\"." if find else "."), icon=":material/filter_alt_off:")
else:
    pdf_view = pd.DataFrame([{"Paper": p["doc"], "Group": rd.label_of(p["group"]), "Questions": p["questions"],
                              "Correct": p["correct"], "Faithfulness": p["faith"], "Citation F1": p["cit_f1"],
                              "Evidence type as asked": p["modality_acc"],
                              "Valid citations": f'{p["grounded"]}/{p["citations"]}' if p["citations"] is not None else None,
                              "Judge": p["judge"], "Conflicts": p["conflicts"], "Billed ($)": p["billed"],
                              "Time (min)": (p["seconds"] / 60) if p["seconds"] else None} for p in shown])
    ev = st.dataframe(pdf_view, hide_index=True, width="stretch", height=min(35 * len(shown) + 38, 420),
                      on_select="rerun", selection_mode="single-row", key=f"res_table_{run.run_id}_{pick}_{find}_{len(shown)}",
                      column_config={"Paper": st.column_config.TextColumn(width="medium"),
                                     "Correct": st.column_config.NumberColumn(format="%.1f%%"),
                                     "Faithfulness": st.column_config.NumberColumn(format="%.1f"),
                                     "Citation F1": st.column_config.NumberColumn(format="%.1f"),
                                     "Evidence type as asked": st.column_config.NumberColumn(format="%.0f%%"),
                                     "Billed ($)": st.column_config.NumberColumn(format="$%.3f"),
                                     "Time (min)": st.column_config.NumberColumn(format="%.1f")})
    st.caption(f"{len(shown)} of {len(papers)} papers")
    sel = (ev.selection.rows if ev and hasattr(ev, "selection") else [])
    sel = [i for i in sel if i < len(shown)]          # a row kept from another run or filter is ignored
    if sel and ss.get("_res_psel") != shown[sel[0]]["doc"]:      # a new click (not the old selection kept by the table)
        ss._res_psel = ss.res_paper = shown[sel[0]]["doc"]
        ss.res_q = None


# -------------------------------------------------------------------------------------- paper detail
doc = ss.get("res_paper") if ss.get("res_paper") in {p["doc"] for p in papers} else \
    next((p["doc"] for p in papers if p["conflicts"]), papers[0]["doc"])
paper = next(p for p in papers if p["doc"] == doc)
pq = [q for q in qs if q["doc"] == doc]
section("Paper detail", "One paper: its measures, then each question. Open a question to see the answer, its measures and "
        "its evidence on the page.")


def _verdict_word(q):
    if q["abstained"]:
        return "declined"
    if q["correct"] == 1:
        return "correct"
    if q["correct"] == 0:
        return "wrong"
    return "no gold answer"


def _sent_back(q):
    """How often the judge sent this answer back to be rewritten (every rejected round but the last)."""
    r = q["rounds"]
    if r:
        return sum(1 for x in r[:-1] if x["status"] == "FAIL")
    return 1 if q["route"] == "retry" else 0          # runs without a judge history


def _judge_word(q):
    n = _sent_back(q)
    again = "" if not n else (" after one rewrite" if n == 1 else f" after {n} rewrites")
    return {"PASS": "accepted" + again, "FAIL": "rejected" + again, "AUDIT_ERROR": "judge error"}.get(q["audit"], "no judge")


ROUTE_WORD = {"batch": "one prompt for all questions", "agent": "the agent (question asks for it)",
              "escalated": "the agent (first answer was \"not found\")", "retry": "the agent (rewritten after the judge)"}
EVTYPE_WORD = {"CORRECT": "as asked", "MISMATCH": "other type", "NO_CITATIONS": "no citations"}
VERDICT_STYLE = {"supports": ("#DCF0E6", "#0A5C40"), "not supported": ("#FBE7D4", "#8F4407"),
                 "contradicts": ("#F7DCE0", "#8E1A28"), "cited": ("rgba(128,128,128,.18)", "inherit")}
VERDICT_LEGEND = ('<div class="bt-sub" style="margin-top:6px">Citation colours: '
                  + " · ".join(f'<span class="bt-chip" style="font-family:inherit;background:{VERDICT_STYLE[k][0]};color:{VERDICT_STYLE[k][1]}">{t}</span>'
                               for k, t in (("supports", "supports"), ("not supported", "does not support"),
                                            ("contradicts", "contradicts"), ("cited", "cited, not checked one by one")))
                  + "</div>")


@st.cache_data(max_entries=64, show_spinner=False)
def _page(pdf_path, pg, boxes):
    return rd.page_png(pdf_path, pg, [list(b) for b in boxes])


pr = rd.glance_row(pq)
n_gold = [q for q in pq if q["correct"] is not None]
kpis = [("Correct", "correct", f'{paper["correct"]:.1f}%' if paper["correct"] is not None else "–",
         (f'{sum(q["correct"] == 1 for q in n_gold)} of {len(n_gold)} · '
          + {"label": "labels match", "judge": "correctness judge"}.get(pr["correct_kind"], "")) if n_gold else "no gold answers"),
        ("Faithfulness", "faith", num(paper["faith"]), "reference-free"),
        ("Citation F1", "cit_f1", num(paper["cit_f1"]), "reference-free"),
        ("Valid citations", "valid", f'{paper["grounded"]}/{paper["citations"]}' if paper["citations"] is not None else "–", "point to the paper"),
        ("Evidence type as asked", "mod_acc", num(paper["modality_acc"], 0, "%"), "of answers with citations"),
        ("CMCI", "cmci", f'{paper["conflicts"]} conflict{"s" if paper["conflicts"] != 1 else ""}' if pr["cmci_applies_n"] else "–",
         f'{pr["cmci_applies_n"]} compared' if pr["cmci_applies_n"] else "does not apply"),
        ("Judge", "judge", paper["judge"] or "–", f'{sum(1 for q in pq if _sent_back(q))} rewritten'),
        ("Cost · time", None, f'${paper["billed"]:.3f}', fmt_secs(paper["seconds"]))]
st.html(card(f'<span class="bt-mono" style="font-size:15px">{esc(doc)}</span>',
             '<div class="bt-kpis">' + "".join(f'<div class="bt-kpi"><div class="k">{k}{tip(t) if t else ""}</div><div class="v">{v}</div>'
                                              f'<div class="s">{s}</div></div>' for k, t, v, s in kpis) + "</div>",
             eyebrow=f'{rd.label_of(paper["group"])} · {len(pq)} questions'))


def yn(v, yes="yes", no="no"):
    return "–" if v is None else (yes if v else no)


def _answer_html(text, verdicts):
    def chip(m):
        ids = [x.strip() for x in m.group(1).split(",")]
        return " ".join(f'<span class="bt-chip" style="background:{VERDICT_STYLE[verdicts.get(i, "cited")][0]};'
                        f'color:{VERDICT_STYLE[verdicts.get(i, "cited")][1]}">{esc(i)}</span>' for i in ids)
    return re.sub(r"\[((?:txt|tbl|img|docx)_[^\]]+)\]", chip, esc(text))


def _key_line(q):
    """The answer's headline values in one row; only the result is coloured."""
    res = _verdict_word(q)
    colour = {"correct": "#0A7A55", "wrong": "#B42335"}.get(res, "inherit")
    items = [("Result", "result", f'<span style="color:{colour}">{res}</span>')]
    if not q["abstained"]:
        items += [("Faithfulness", "faith", num(q["faith"], 0)), ("Citation F1", "cit_f1", num(q["cit_f1"], 0)),
                  ("Evidence type", "mod_acc", EVTYPE_WORD.get(q["mod_status"], "–")),
                  ("CMCI", "cmci", "conflict" if q["cmci"] and q["cmci"] > 0 else ("no conflict" if q["cmci"] is not None else "not compared"))]
    items += [("Judge", "judge", _judge_word(q)), ("Answered by", None, ROUTE_WORD.get(q["route"], q["route"] or "–"))]
    return ('<div class="bt-kpis" style="grid-template-columns:repeat(auto-fit,minmax(120px,1fr));margin-top:10px">'
            + "".join(f'<div class="bt-kpi"><div class="k">{k}{tip(t) if t else ""}</div><div style="font-size:14.5px;font-weight:600">{v}</div></div>'
                      for k, t, v in items) + "</div>")


def _measure_cards(q):
    na = '<span class="bt-mut">does not apply</span>'
    if q["gold"] and q["correct"] is not None:
        ref = [("Correct", "correct", "<b>" + yn(q["correct"]) + "</b>")]
        if q["correct_kind"] == "label":
            ref += [("§", "Labels (ORKG)"), ("Predicted", None, esc(q["labels"] or "–")), ("Precision", "label_p", num(q["label_p"])),
                    ("Recall", "label_r", num(q["label_r"])), ("F1", "label_f1", num(q["label_f1"]))]
        ref += [("§", "Baselines: wording and meaning"), ("Exact match", "em", yn(q["em"])), ("Contains gold", "contains", yn(q["contains"])),
                ("Token F1", "token_f1", num(q["token_f1"])), ("Semantic F1", "semantic_f1", num(q["semantic_f1"])),
                ("BERTScore", "bertscore", num(q["bertscore"])), ("Similarity", "neural", num(q["neural"]))]
        ref_html = kv(ref) + (f'<div class="bt-sub" style="margin-top:8px"><b>Correctness judge\'s reason</b> '
                              f'(compares the answer with the gold answer): {esc(q["judge_reason"])}</div>'
                              if q["judge_reason"] else "")
    else:
        ref_html = '<div class="bt-mut">No gold answer for this question, so nothing to compare with.</div>'
    if q["abstained"]:
        free_html = '<div class="bt-mut">The system declined: the answer makes no statements, so these are not computed.</div>'
    else:
        claims = ""
        if q["claims"] not in (None, "N/A (abstention)"):
            claims = f'{q["claims"]}' + (f', {q["framed_claims"]} with "the paper says"' if q["framed_claims"] else "")
        free_html = kv([("§", "Citations"), ("Valid citations", "valid", num(q["valid"], unit="%")),
                        ("§", "Statements" + (f" · {claims}" if claims else "")),
                        ("Faithfulness (final)", "faith", "<b>" + num(q["faith"]) + "</b>"), ("NLI only", "faith_nli", num(q["faith_nli"])),
                        ("Text only", "faith_text", num(q["faith_text"])), ("Lenient", "faith_lenient", num(q["faith_lenient"])),
                        ("Contradicted", "contradiction", num(q["contradiction"], unit="%")),
                        ("§", "Citation quality"), ("Precision", "cit_p", num(q["cit_p"])), ("Recall", "cit_r", num(q["cit_r"])),
                        ("F1", "cit_f1", "<b>" + num(q["cit_f1"]) + "</b>"),
                        ("§", "Baseline"), ("Alignment", "alignment", num(q["alignment"]))])
    cmci_word = {"SINGLE_MODALITY": "one kind of evidence cited", "NO_DATA": "no citations", "CONSISTENT": "compared: no conflict",
                 "NOT_COMPARABLE": "nothing comparable", "CONFLICT_DETECTED": "conflict"}
    adj = [((d.get("adjudication") or {}).get("verdict") or d.get("status") or "").replace("_", " ").lower() for d in q["cmci_details"]]
    cross = [("§", "Evidence type"),
             ("Question asks for", None, esc((q["expected_mod"] or "–").replace("-", " or ").replace("image", "figure"))),
             ("Answer cites", None, esc(", ".join(q["cited_mods"]).replace("image", "figure") or "nothing")),
             ("Result", "mod_acc", "<b>" + EVTYPE_WORD.get(q["mod_status"], "–") + "</b>"),
             ("§", "CMCI"), ("v2.2", "cmci", cmci_word.get(q["cmci_status"], esc(q["cmci_status"] or "–"))),
             ("Flagged pairs (v2)", "cmci_cand", str(len(q["cmci_details"]))),
             ("Adjudicator", "cmci_adj", esc(", ".join(sorted(set(adj)))) if adj else "–")]
    if q["visual"]:
        cross += [("§", "Image checks")] + [(str(v.get("evidence_id")), None, esc(str(v.get("verdict") or "–").replace("_", " ").lower()))
                                            for v in q["visual"]]
    cross += [("§", "Baseline"), ("CMCI v1", "cmci_v1", num(q["cmci_v1"]))]
    abst = kv([("Gold says not in the paper", "abstention", yn(q["gold_none"]) if q["gold_none"] is not None else na),
               ("System declined", None, yn(q["abstained"]))])
    return ('<div class="bt-grid" style="grid-template-columns:repeat(auto-fit,minmax(280px,1fr))">'
            + card("Reference-based", ref_html, eyebrow="with the gold answer")
            + card("Reference-free", free_html, eyebrow="against the paper's evidence")
            + card("Evidence types", kv(cross), eyebrow="modality and cross-modal")
            + card("Abstention", abst, eyebrow="\"not in the paper\"") + "</div>")


def _evidence_on_page(i, q, verdicts):
    """The cited pieces page by page: the page with the pieces outlined, next to what each piece says."""
    from src.utils.vision import _path
    pages = sorted({int(c.get("page")) for c in q["cited"] if str(c.get("page") or "").isdigit()})
    if not pages:
        st.caption("This answer cites no evidence." if not q["cited"] else "No cited piece has a page.")
        return
    pg = st.segmented_control("Page", pages, default=pages[0], key=f"res_page_{doc}_{i}",
                              format_func=lambda p: f"Page {p} · {len({c.get('asset_id') for c in q['cited'] if str(c.get('page')) == str(p)})} cited") or pages[0]
    here = list({c.get("asset_id"): c for c in q["cited"] if str(c.get("page")) == str(pg)}.values())   # each piece once
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        pdf_path = rd.source_pdf(doc)
        boxes = tuple((tuple(c.get("bbox") or ()), verdicts.get(c.get("asset_id"), "cited"), c.get("asset_id")) for c in here)
        png = _page(pdf_path, pg, boxes) if pdf_path else None
        if png:
            st.image(png, width="stretch")
        else:
            st.caption("The page could not be drawn (paper file not found on this computer).")
    with right:
        for c in here:
            vd = verdicts.get(c.get("asset_id"), "cited")
            bg, fg = VERDICT_STYLE[vd]
            mod = {"image": "figure"}.get(c.get("modality"), c.get("modality") or "")
            with st.container(border=True):
                st.html(f'<span class="bt-chip" style="background:{bg};color:{fg}">{esc(c.get("asset_id"))}</span> '
                        f'<span class="bt-sub">{esc(mod)} · {esc(vd if vd != "cited" else "cited, not checked one by one")}</span>'
                        + ('' if c.get("status") in (None, "GROUNDED") else
                           '<div class="bt-red" style="font-size:13px">not found in the paper</div>'))
                if c.get("modality") == "image":
                    p = _path(c.get("file_path"), os.path.join(corpus.EXTRACTED_DIR, doc))
                    if p:
                        st.image(p, width="stretch")
                    st.caption(c.get("text_span") or "")
                elif c.get("modality") == "table":
                    st.markdown(c.get("text_span") or "")
                else:
                    st.html(f'<div style="font-size:13.5px;line-height:1.55">{esc(c.get("text_span") or "")}</div>')
    st.html(VERDICT_LEGEND)


def _how_answered(q):
    st.html(kv([("Answered by", None, esc(ROUTE_WORD.get(q["route"], q["route"] or "–"))),
                ("Agent steps", None, esc(" → ".join(q["tools"])) if q["tools"] else "none"),
                ("Judge", "judge", esc(_judge_word(q))),
                ("Cost", None, f'${q["cost"]:.5f}' if q["cost"] is not None else "–"), ("Tokens", None, esc(q["tokens"] or "–"))]))
    st.markdown("**How the answer was reasoned**")
    st.write(q["trajectory"] or "Not recorded.")
    st.markdown("**The judge, round by round**")
    if q["rounds"]:
        rows_ = []
        for r in q["rounds"]:
            word = {"PASS": "accepted", "FAIL": "rejected", "AUDIT_ERROR": "judge error"}.get(r["status"], r["status"] or "–")
            what = "<br>".join(esc(x) for x in r["issues"]) if r["issues"] else '<span class="bt-mut">no issues</span>'
            rows_.append([f'Round {r["round"]}', f"<b>{word}</b>", what])
        st.html(table([("Round", None, ""), ("Verdict", None, ""), ("What the judge found", None, "")], rows_,
                      widths=["90px", "110px", "auto"], compact=True)
                + '<div class="bt-sub" style="margin-top:6px">A rejected answer is rewritten by the agent with the judge\'s '
                  "findings and judged again, up to the run's number of attempts (1 to 4). Accepted answers are kept, and "
                  "are judged again in later rounds together with the rewritten ones.</div>")
    else:
        st.caption(q["feedback"] or "This run did not record the judge round by round.")


st.markdown(f"**Questions** · {len(pq)}")
st.caption("Each line shows the result and the two main reference-free measures. Open a question for the rest.")
for i, q in enumerate(pq):
    verdicts = rd.citation_verdicts(q)
    res = _verdict_word(q)
    icon = {"correct": ":material/check_circle:", "wrong": ":material/cancel:", "declined": ":material/block:"}.get(
        res, ":material/radio_button_unchecked:")
    head = f"Q{i + 1} · {q['question'][:110]}{'…' if len(q['question']) > 110 else ''}  —  {res}"
    if not q["abstained"]:
        head += f" · faithfulness {num(q['faith'], 0)} · citation F1 {num(q['cit_f1'], 0)}"
    if q["cmci"] and q["cmci"] > 0:
        head += " · CMCI conflict"
    with st.expander(head.replace("$", "\\$"), icon=icon, expanded=(q["qid"] == ss.get("res_q"))):
        st.html(f'<div class="bt-card-e"><span class="bt-mono">{esc(q["qid"])}</span></div>'
                f'<div style="font-weight:600;font-size:15.5px;margin:3px 0 10px 0">{esc(q["question"])}</div>')
        a, g = st.columns([3, 2], gap="large")
        a.html(f'<div class="bt-card-e">Answer</div><div style="font-size:14.5px;line-height:1.6">{_answer_html(q["answer"], verdicts)}</div>')
        g.html('<div class="bt-card-e">Gold answer</div><div style="font-size:14.5px;line-height:1.6">'
               + (esc(q["gold"]) if q["gold"] else '<span class="bt-mut">no gold answer: only the reference-free measures apply</span>')
               + "</div>")
        st.html(_key_line(q))
        cd = next((d for d in q["cmci_details"] if d.get("status") == "CONFLICT"), None)
        if cd and (cd.get("adjudication") or {}).get("rationale"):
            st.html(f'<div class="bt-sub"><b>Why CMCI flagged it:</b> {esc(cd["adjudication"]["rationale"])}</div>')
        tq1, tq2, tq3 = st.tabs(["Evidence on the page", "All measures", "How it was answered"])
        with tq1:
            _evidence_on_page(i, q, verdicts)
        with tq2:
            st.html(_measure_cards(q))
        with tq3:
            _how_answered(q)


# ------------------------------------------------------------------------------- the paper's files
section("Inside this paper", f'Everything the system extracted from <span class="bt-mono">{esc(doc)}</span>, and the files '
        "the run wrote for it.")
t1, t3 = st.tabs(["Evidence viewer", "Result files"])
with t1:
    man = rd._load(os.path.join(corpus.EXTRACTED_DIR, doc, "extracted_manifest.json"), {}) or {}
    mods = man.get("modalities", {})
    n_t, n_tb, n_im = len(mods.get("text", [])), len(mods.get("tables", [])), len(mods.get("images", []))
    kind = st.segmented_control("Show", [f"Tables · {n_tb}", f"Figures · {n_im}", f"Text blocks · {n_t}"],
                                default=f"Tables · {n_tb}", key=f"res_evkind_{doc}", label_visibility="collapsed") or ""
    if kind.startswith("Tables"):
        if not n_tb:
            st.caption("No tables were extracted from this paper.")
        for t in mods.get("tables", []):
            with st.expander(f"{t['id']} · page {t.get('page')} · {(t.get('caption') or '')[:90]}"):
                st.markdown(t.get("markdown") or t.get("content") or "")
    elif kind.startswith("Figures"):
        from src.utils.vision import _path
        if not n_im:
            st.caption("No figures were extracted from this paper.")
        for im in mods.get("images", []):
            with st.expander(f"{im['id']} · page {im.get('page')} · {(im.get('caption') or '')[:90]}"):
                fc1, fc2 = st.columns([1, 1], gap="large")
                p = _path(im.get("image_path"), os.path.join(corpus.EXTRACTED_DIR, doc))
                if p:
                    fc1.image(p, width="stretch")
                fc2.caption(im.get("caption") or "")
                pv = im.get("parsed_vision") or {}
                if pv.get("key_trend"):
                    fc2.markdown("**Description (for the agents)**")
                    fc2.write(str(pv["key_trend"]))
                elif im.get("parsed_vision_error"):
                    fc2.caption(":orange[No description: " + str(im["parsed_vision_error"])[:200] + "]")
    elif kind.startswith("Text"):
        pages_t = sorted({b.get("page", 1) for b in mods.get("text", [])})
        if pages_t:
            pt = st.selectbox("Page", pages_t, key=f"res_evpage_{doc}")
            st.html(table([("ID", None, ""), ("Text", None, "")],
                          [[f'<span class="bt-mono">{esc(b["id"])}</span>', esc(b.get("content", ""))]
                           for b in mods.get("text", []) if b.get("page") == pt], widths=["150px", "auto"], compact=True))
with t3:
    st.caption("The files the run wrote for this paper, to download for checking or archiving. Everything in them is "
               "already shown on this page.")
    files = [("eval_summary.json", "the paper's measures"), ("pipeline_trace.json", "every question: answer, citations, measures"),
             ("report.html", "original report (dark, as generated)")]
    fcols = st.columns(len(files), gap="medium")
    for col, (name, what) in zip(fcols, files):
        path = os.path.join(folder, f"eval_{doc}", name)
        with col.container(border=True):
            st.html(f'<div class="bt-mono">{name}</div><div class="bt-sub">{what}</div>')
            if os.path.exists(path):
                st.download_button("Download", open(path, "rb").read(), f"{doc}_{name}", width="stretch", key=f"res_dl_{name}")
            else:
                st.caption("Not written for this paper.")


# ----------------------------------------------------------------------------------------- cost
section("Cost and time", "What the whole run cost, split by pipeline stage and by model; then per dataset group (total "
        "and per question, next to accuracy); then the single papers that cost most or took longest. <b>Billed</b> is what "
        "was paid; <b>nominal</b> is what every model call would cost without reusing stored answers from earlier runs.")
split = rd.cost_split(data)
bm = rd.cost_by_model(data)
st.html('<div class="bt-grid">'
        + card("Whole run · by stage", hbars(split, NEUT, fmt=lambda v: f"${v:.2f}", scale=max((v for _, v in split), default=1)),
               eyebrow="nominal cost")
        + card("Whole run · by model", hbars([(m.split("/")[-1], v) for m, v in bm], NEUT, fmt=lambda v: f"${v:.2f}",
                                 scale=max((v for _, v in bm), default=1), label_mono=True), eyebrow="nominal cost")
        + "</div>")
cpg = rd.cost_per_group(data)
st.markdown("**Per dataset group: cost and time per question, next to accuracy**")
st.html(table([(row_word, None, ""), ("Questions", None, "r"), ("Billed", None, "r"), ("Billed per question", None, "r"),
               ("Time per question", None, "r"), ("Correct", "correct", "r"), ("Faithfulness", "faith", "r")],
              [[f'<b>{esc(c["label"])}</b>', f'{c["questions"]:,}', f'${c["billed"]:.2f}', f'${c["billed_q"]:.4f}',
                fmt_secs(c["seconds_q"]), f'{c["correct"]["mean"]:.1f}%' if c["correct"] else '<span class="bt-mut">no gold</span>',
                num(c["faith"]["mean"]) if c["faith"] else "–"] for c in cpg],
              widths=["24%", "11%", "11%", "14%", "14%", "13%", "13%"], min_width=860))
top_c = sorted(papers, key=lambda p: -p["billed"])[:10]
top_t = sorted([p for p in papers if p["seconds"]], key=lambda p: -p["seconds"])[:10]
o1, o2 = st.columns(2, gap="medium")
with o1.expander(f"Single papers that cost most · top {len(top_c)}", icon=":material/payments:"):
    st.html(table([("Paper", None, ""), ("Group", None, ""), ("Billed", None, "r")],
                  [[f'<span class="bt-mono">{esc(p["doc"])}</span>', esc(rd.label_of(p["group"])), f'${p["billed"]:.3f}'] for p in top_c],
                  widths=["44%", "36%", "20%"], compact=True))
with o2.expander(f"Single papers that took longest · top {len(top_t)}", icon=":material/timer:"):
    if top_t:
        st.html(table([("Paper", None, ""), ("Group", None, ""), ("Time", None, "r")],
                      [[f'<span class="bt-mono">{esc(p["doc"])}</span>', esc(rd.label_of(p["group"])), fmt_secs(p["seconds"])] for p in top_t],
                      widths=["44%", "36%", "20%"], compact=True))
    else:
        st.caption("No times recorded.")


# --------------------------------------------------------------------- slim bar when scrolled past the summary
faiths = [r["faith"]["mean"] for r in rows if r["faith"] and not r.get("total")]
glance_short = " · ".join(f'{r["label"].split(" ")[0]} {r["correct"]["mean"]:.1f}%' for r in rows if r["correct"] and not r.get("total"))
mini = (f'<span class="m">{esc(run.run_id)}</span>'
        f'<span style="background:{sbg};color:{sfg};border-radius:5px;padding:1px 8px;font-size:12px;font-weight:600">{slabel}</span>'
        f'<span class="d">{summ["papers"]:,} papers · {summ["questions"]:,} questions</span>'
        f'<span style="color:#F0C27A">${summ["billed"]:.2f}</span>'
        + (f'<span class="d">Correct: {esc(glance_short)}</span>' if glance_short else "")
        + (f'<span class="d">Faithfulness {min(faiths):.0f}–{max(faiths):.0f}</span>' if faiths else "")
        + '<a href="#" class="up" title="Back to the summary">Summary ↑</a>')
# The bar lives in the page itself (Streamlit's own elements cannot stay fixed while scrolling). A small script,
# added once, shows it when the summary has scrolled out of view and hides it when the summary is back.
_MINI_JS = """
(function () {
  const P = window.parent, D = P.document;
  if (!D.getElementById('bt-mini-style')) {
    const s = D.createElement('style'); s.id = 'bt-mini-style';
    s.textContent = `#bt-mini{position:fixed;z-index:999990;background:#1B1E23;color:#F2F1EC;border-radius:0 0 10px 10px;
      padding:9px 18px;box-shadow:0 4px 14px rgba(0,0,0,.25);font:13px 'IBM Plex Sans',sans-serif;display:flex;flex-wrap:wrap;
      gap:4px 18px;align-items:center;opacity:0;transform:translateY(-12px);pointer-events:none;
      transition:opacity .25s ease,transform .25s ease;box-sizing:border-box}
      #bt-mini.show{opacity:1;transform:none;pointer-events:auto}
      #bt-mini .m{font-family:'IBM Plex Mono',monospace}#bt-mini .d{color:#B8BBC1}
      #bt-mini .up{margin-left:auto;color:#A9CBF2;text-decoration:none}
      @media (prefers-reduced-motion: reduce){#bt-mini{transition:none}}`;
    D.head.appendChild(s);
  }
  let bar = D.getElementById('bt-mini');
  if (!bar) { bar = D.createElement('div'); bar.id = 'bt-mini'; D.body.appendChild(bar); }
  bar.innerHTML = CONTENT;
  bar.querySelector('.up').onclick = function (e) {
    e.preventDefault(); const s = D.querySelector('.st-key-res_summary'); if (s) s.scrollIntoView({behavior: 'smooth'});
  };
  if (!P.__btMiniTick) {        // defined inside the page, so it keeps working after this frame is replaced
    const sc = D.createElement('script'); sc.id = 'bt-mini-js'; sc.textContent = TICK; D.head.appendChild(sc);
  }
  if (P.__btMiniTick) P.__btMiniTick();
})();
"""
_TICK_JS = """
window.__btMiniTick = function () {
  const D = document, b = D.getElementById('bt-mini'); if (!b) return;
  const s = D.querySelector('.st-key-res_summary');
  const main = D.querySelector('[data-testid="stMainBlockContainer"]');
  if (!s || !main) { b.classList.remove('show'); return; }
  const h = D.querySelector('header[data-testid="stHeader"]');
  const top = h ? h.getBoundingClientRect().bottom : 0;
  const m = main.getBoundingClientRect(), cs = getComputedStyle(main);
  b.style.top = top + 'px';
  b.style.left = (m.left + parseFloat(cs.paddingLeft)) + 'px';
  b.style.width = (m.width - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight)) + 'px';
  b.classList.toggle('show', s.getBoundingClientRect().bottom < top + 8);
};
document.addEventListener('scroll', window.__btMiniTick, true);
window.addEventListener('resize', window.__btMiniTick);
setInterval(window.__btMiniTick, 700);
"""
st.iframe("<script>" + _MINI_JS.replace("CONTENT", json.dumps(mini)).replace("TICK", json.dumps(_TICK_JS))
          + "</script>", height=1)
