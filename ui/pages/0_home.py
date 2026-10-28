"""
Beyond Text: Agentic Framework for Verifying LLM-Generated Scientific Knowledge

Home page, a dashboard: the thesis and the four stages, the headline numbers of the latest run, that run's status,
the API budget (weekly limit and monthly cap), where its questions end up, and a few results across runs.
Each run is read once and kept in a cache on disk until its folder changes. Entry point: ui/app.py
"""
import html
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st

from ui import corpus, home_data, kit, results_data as rd, runs
from src.utils.pipeline_runner import pipeline_runner

ss = st.session_state
ACROSS = 6                     # runs in "Across runs": the newest ones with at least MIN_PAPERS papers
MIN_PAPERS = 10
# validated reference palette: the first three categorical slots (text, table, figure); the status colours of the
# theme for right and wrong (always with a word); neutral ink for single-series bars
MOD_COLOUR = {"Text": "#2a78d6", "Table": "#eb6834", "Figure": "#1baf7a"}
RIGHT, WRONG, UNKNOWN, INK = "#0ca30c", "#ec835a", "rgba(128,128,128,.45)", "#7d7b74"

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


@st.cache_data(ttl=300, show_spinner=False)
def _dataset_map():
    return {d.doc_id: d.dataset for d in corpus.scan_documents().values()}


@st.cache_data(persist="disk", show_spinner=False)
def _summary(folder: str, stamp: tuple, version: int):
    data = rd.load(folder, _dataset_map())
    return home_data.summarize(data, rd.glance(data))


def _stamp(folder):
    cfg = os.path.join(folder, "run_config.json")
    return (os.path.getmtime(cfg) if os.path.exists(cfg) else 0, len(os.listdir(folder)))


def _papers(folder):
    try:
        return sum(1 for d in os.listdir(folder) if d.startswith("eval_"))
    except OSError:
        return 0


esc = lambda x: html.escape(str(x))

st.html("""<style>
h1 { font-size: 2.15rem !important; line-height: 1.2 !important; }
.hm-strip { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 6px 0 22px 0; }
.hm-step { position: relative; border: 1px solid rgba(128,128,128,.28); border-radius: 10px; padding: 12px 14px;
  background: rgba(128,128,128,.035); }
.hm-step:not(:last-child)::after { content: "→"; position: absolute; right: -10px; top: 50%; transform: translate(50%, -50%);
  opacity: .5; font-size: 15px; }
.hm-no { display: inline-flex; width: 22px; height: 22px; border-radius: 50%; align-items: center; justify-content: center;
  background: #0E6B66; color: #fff; font-size: 12px; font-weight: 600; margin-right: 8px; }
.hm-st { font-weight: 600; font-size: 15px; }
.hm-sd { font-size: 13px; opacity: .72; margin-top: 6px; line-height: 1.4; }
.hm-kpis { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin: 4px 0 6px 0; }
.hm-kpi { border: 1px solid rgba(128,128,128,.28); border-radius: 10px; padding: 12px 14px; }
.hm-kpi .k { font-size: 11px; letter-spacing: .07em; text-transform: uppercase; opacity: .66; }
.hm-kpi .v { font-size: 28px; font-weight: 600; line-height: 1.25; font-variant-numeric: tabular-nums; margin-top: 2px; }
.hm-kpi .s { font-size: 12px; opacity: .65; }
.hm-h { font-size: 13px; letter-spacing: .07em; text-transform: uppercase; opacity: .7; font-weight: 600; margin: 4px 0 8px 0; }
.hm-row { display: grid; grid-template-columns: 92px 1fr; gap: 12px; align-items: center; margin: 8px 0; font-size: 13.5px; }
.hm-bar { display: flex; gap: 2px; height: 30px; }
.hm-seg { border-radius: 4px; display: flex; align-items: center; padding: 0 8px; color: #fff; font-size: 12.5px;
  font-weight: 600; white-space: nowrap; overflow: hidden; min-width: 2px; font-variant-numeric: tabular-nums; }
.hm-seg.lt { color: inherit; }
.hm-leg { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 12.5px; opacity: .85; margin-top: 10px; }
.hm-leg i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
.hm-grid { display: grid; gap: 14px; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); }
.hm-card { border: 1px solid rgba(128,128,128,.28); border-radius: 10px; padding: 14px 16px; background: rgba(128,128,128,.035); }
.hm-ct { font-weight: 600; font-size: 14.5px; }
.hm-cs { font-size: 12.5px; opacity: .65; margin: 2px 0 10px 0; }
.hm-hb { display: grid; grid-template-columns: minmax(110px, 160px) 1fr 54px; gap: 10px; align-items: center; font-size: 13px; margin: 7px 0; }
.hm-hb .l { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; line-height: 1.3; }
.hm-hb .l small { display: block; font-family: 'IBM Plex Mono', monospace; font-size: 11px; opacity: .6; }
.hm-hb .t { height: 10px; background: rgba(128,128,128,.16); border-radius: 4px; overflow: hidden; }
.hm-hb .t > div { height: 10px; border-radius: 0 4px 4px 0; }
.hm-hb .n { text-align: right; font-variant-numeric: tabular-nums; }
.hm-sb { display: flex; gap: 2px; height: 14px; }
.hm-sb > div { border-radius: 3px; }
.hm-mono { font-family: 'IBM Plex Mono', monospace; font-size: 12px; }
@media (max-width: 900px) { .hm-strip, .hm-kpis { grid-template-columns: 1fr 1fr; } .hm-step::after { display: none; } }
</style>""")

kit.header("Beyond Text: An Agentic Framework for Verifying LLM-Generated Scientific Knowledge Using Multimodal "
           "Evidence",
           "Ask questions about scientific papers. Every answer cites the text, tables and figures it rests on, and "
           "is checked against them.", eyebrow="Master's thesis")
kit.run_banner()

STAGES = [("Extraction", "Each paper becomes text blocks, tables and figure descriptions, each with an ID."),
          ("Answering", "A model answers each question and cites the evidence for every sentence."),
          ("Judge", "A second model checks every claim against its evidence and sends weak answers back."),
          ("Evaluation", "Correctness, how well the evidence supports the answer, and text–table–figure "
                         "conflicts (CMCI).")]
st.html('<div class="hm-strip">' + "".join(
    f'<div class="hm-step"><span class="hm-no">{i}</span><span class="hm-st">{t}</span><div class="hm-sd">{d}</div></div>'
    for i, (t, d) in enumerate(STAGES, 1)) + "</div>")

# ---------------------------------------------------------------- the latest run with results
all_runs = runs.recent_runs(15, pipeline_runner.get_status())
latest = next((r for r in all_runs if _papers(r.folder)), None)
with st.spinner("Reading the latest run…"):
    summ = _summary(latest.folder, _stamp(latest.folder), home_data.SUMMARY_VERSION) if latest else None


def _kpi(label, value, sub, hover=""):
    return (f'<div class="hm-kpi" title="{esc(hover)}"><div class="k">{label}</div>'
            f'<div class="v">{value if value is not None else "–"}</div><div class="s">{sub}</div></div>')


if summ:
    g = summ["groups"]
    per = lambda key: " · ".join(f'{x["label"]} {x[key]:.0f} %' for x in g if x[key] is not None)
    corr, faith, cf1 = (home_data.spread([x[k] for x in g]) for k in ("correct", "faith", "cit_f1"))
    st.html(f'<div class="hm-h">Latest run: <span class="hm-mono">{esc(latest.run_id)}</span></div><div class="hm-kpis">'
            + _kpi("Correct", corr and corr + " %", "of answers with a gold answer",
                   "Per dataset: " + per("correct") + ". Measured differently per dataset (matching labels or a "
                   "correctness judge), so not averaged.")
            + _kpi("Faithfulness", faith and faith + " %", "of claims supported by the cited evidence",
                   "Per dataset: " + per("faith"))
            + _kpi("Citation F1", cf1 and cf1 + " %", "right evidence cited", "Per dataset: " + per("cit_f1"))
            + _kpi("Conflicts (CMCI)", f'{summ["conflicts"]:,}',
                   f'in {summ["cmci_checks"]:,} answers that cite text and a table or figure',
                   "Answers where the cited text and the cited table or figure state different values.")
            + _kpi("Cost per question", None if summ["cost_q"] is None else f'${summ["cost_q"]:.4f}',
                   f'billed; ${summ["billed"]:.2f} for {summ["questions"]:,} questions')
            + "</div>")

# ---------------------------------------------------------------- where the questions end up
def _flow(f):
    a, d = f["answered"], f["declined"]
    na, nd = sum(a.values()), sum(d.values())
    n = na + nd
    if not n:
        return ""
    pct = lambda x: 100 * x / n

    def seg(x, colour, label, light=False):
        if not x:
            return ""
        text = f"{label} {x:,}" if pct(x) >= 14 else (f"{x:,}" if pct(x) >= 4 else "")
        return (f'<div class="hm-seg{" lt" if light else ""}" style="flex:{x} 1 0;background:{colour}" '
                f'title="{esc(label)}: {x:,} of {n:,} questions ({pct(x):.0f} %)">{esc(text)}</div>')

    top = (seg(na, "#2a78d6", "Answered") + seg(nd, INK, "Declined"))
    bottom = (seg(a["right"], RIGHT, "Correct") + seg(a["wrong"], WRONG, "Not correct")
              + seg(a["unknown"], UNKNOWN, "No gold answer", light=True)
              + seg(d["right"], RIGHT, "Rightly") + seg(d["wrong"], WRONG, "Wrongly")
              + seg(d["unknown"], UNKNOWN, "No gold answer", light=True))
    leg = [("#2a78d6", f"Answered {na:,}"), (INK, f"Declined {nd:,}"),
           (RIGHT, f"Correct answer or rightly declined {a['right'] + d['right']:,}"),
           (WRONG, f"Not correct or wrongly declined {a['wrong'] + d['wrong']:,}"),
           (UNKNOWN, f"No gold answer to compare with {a['unknown'] + d['unknown']:,}")]
    return (f'<div class="hm-row"><div>{n:,} questions</div><div class="hm-bar">{top}</div></div>'
            f'<div class="hm-row"><div>outcome</div><div class="hm-bar">{bottom}</div></div>'
            '<div class="hm-leg">' + "".join(f'<span><i style="background:{c}"></i>{t}</span>' for c, t in leg)
            + "</div>")


st.write("")
left, right = st.columns([3, 2], gap="large")

with left:
    if latest:
        line = home_data.run_line(latest, {latest.run_id: {"questions": summ and summ["questions"]}})
        with st.container(border=True):
            c1, c2 = st.columns([4, 1.3], vertical_alignment="center")
            color, icon = kit.VERDICTS.get(line["kind"], kit.VERDICTS["na"])
            c1.markdown(f"**{line['run_id']}** &nbsp; :{color}-badge[{icon} {line['status']}]")
            if c2.button("Results", icon=":material/insights:", use_container_width=True,
                         help="Open this run on the Results page"):
                ss.res_open = line["folder"]
                st.switch_page("views/results.py")
            total = max(line["total"], line["done"], 1)
            st.progress(min(line["done"] / total, 1.0),
                        text=f"{line['done']} of {line['total']} papers"
                        + (f" · {line['questions']:,} questions" if line["questions"] else "")
                        + f" · {line['source']}" + (f" · started {line['started']}" if line["started"] else ""))
    else:
        st.info("No runs yet. Start one under New run.")
    if summ:
        st.html('<div class="hm-card"><div class="hm-ct">Where the questions end up</div>'
                '<div class="hm-cs">Each question of the latest run is answered or declined; the gold answer then '
                'says whether that was right. Hover a band for its share.</div>' + _flow(summ["flow"]) + "</div>")

with right:
    b = home_data.budget_view(_budget(), home_data.monthly_cap())
    with st.container(border=True):
        if not b["ok"]:
            st.caption(b["text"])
        else:
            c1, c2 = st.columns(2)
            wl, wlim = b["week_left"], b["week_limit"]
            c1.metric("Budget left this week", "no limit" if wl is None else f"${wl:.2f}",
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

# ---------------------------------------------------------------- across runs
picked = [r for r in all_runs if _papers(r.folder) >= MIN_PAPERS][:ACROSS]
if len(picked) >= 2:
    with st.spinner("Reading the latest runs…"):
        across = [(r.run_id, _summary(r.folder, _stamp(r.folder), home_data.SUMMARY_VERSION)) for r in picked]

    def hbars(items, fmt, scale):
        """items: (label, run or "", value); with a run, the label is the dataset and the run goes below it."""
        return "".join(
            f'<div class="hm-hb"><div class="l{"" if run else " hm-mono"}" title="{esc(lab)} {esc(run)}">{esc(lab)}'
            + (f'<small>{esc(run)}</small>' if run else "") + '</div><div class="t">'
            f'<div style="width:{100 * v / scale:.1f}%;background:{INK}"></div></div><div class="n">{fmt(v)}</div></div>'
            for lab, run, v in items)

    corr_items = [(g["label"], rid, g["correct"]) for rid, s in across for g in s["groups"] if g["correct"] is not None]
    cost_items = [(rid, "", s["nominal_q"] * 100) for rid, s in across if s.get("nominal_q")]

    def mix(rid, s):
        tot = sum(s["cited"].values())
        if not tot:
            return ""
        parts = "".join(f'<div style="flex:{s["cited"].get(m, 0)} 1 0;background:{c}" '
                        f'title="{m}: {s["cited"].get(m, 0):,} of {tot:,} citations '
                        f'({100 * s["cited"].get(m, 0) / tot:.0f} %)"></div>'
                        for m, c in MOD_COLOUR.items() if s["cited"].get(m))
        return (f'<div class="hm-hb"><div class="l hm-mono" title="{esc(rid)}">{esc(rid)}</div>'
                f'<div class="hm-sb">{parts}</div><div class="n">{tot:,}</div></div>')

    cards = [
        ("Correct answers", "Share of answers that match the gold answer, per run and dataset.",
         hbars(corr_items, lambda v: f"{v:.0f} %", 100) or '<div class="hm-cs">No gold answers in these runs.</div>'),
        ("What the answers cite", "Citations by kind of evidence; the number is all citations of the run.",
         "".join(mix(rid, s) for rid, s in across) + '<div class="hm-leg">' + "".join(
             f'<span><i style="background:{c}"></i>{m}</span>' for m, c in MOD_COLOUR.items()) + "</div>"),
        ("Cost per question", "In US cents, without the cache, so that runs compare (a run answered from the "
         "cache is billed almost nothing).",
         hbars(cost_items, lambda v: f"{v:.2f} ¢", max([v for *_, v in cost_items] or [1]))),
    ]
    st.write("")
    st.html(f'<div class="hm-h">Across runs: the {len(across)} latest runs with at least {MIN_PAPERS} papers</div>'
            '<div class="hm-grid">' + "".join(
                f'<div class="hm-card"><div class="hm-ct">{t}</div><div class="hm-cs">{s}</div>{body}</div>'
                for t, s, body in cards) + "</div>")

st.write("")
kit.models_status_caption()
