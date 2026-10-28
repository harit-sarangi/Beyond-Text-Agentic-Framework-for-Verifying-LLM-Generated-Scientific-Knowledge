"""
Beyond Text: Agentic Framework for Verifying LLM-Generated Scientific Knowledge

Home page, told from top to bottom: a dark hero band (the thesis, what the app does, a drawing of an answer whose
citations are traced to a paper's text, table and figure), the headline measures of the latest run in large numbers,
how it works (the four stages), where the questions end up, what the answers cite across runs, and the workspace
(the latest run and the API budget). Each run is read once and kept in a cache on disk until its folder changes.
Entry point: ui/app.py
"""
import base64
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
MD_DOLLAR = "\\$"              # a dollar sign in Markdown text (Markdown would read "$...$" as maths)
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

kit.style()
st.html("""<style>
[data-testid="stMain"] { overflow-x: hidden; }
.block-container { padding-top: 0 !important; }
/* ---- hero: a full-width dark band (the same in light and dark mode) ---- */
.st-key-hm_hero { width: 100vw !important; max-width: none !important; margin-left: calc(50% - 50vw); margin-top: 3.4rem;
  padding: 76px max(24px, calc(50vw - 590px)) 84px; background-color: #15161A; color: #F2F1EC;
  background-image: radial-gradient(rgba(255,255,255,.07) 1px, transparent 1px); background-size: 22px 22px;
  border-bottom: 1px solid #2A2D33; }
.st-key-hm_hero p, .st-key-hm_hero span, .st-key-hm_hero div { color: inherit; }
.hm-eyebrow { font-family: 'IBM Plex Mono', monospace; font-size: 12px; letter-spacing: .14em; text-transform: uppercase;
  color: #9AD9D2 !important; }
.hm-title { font-family: 'Source Serif 4', serif; font-weight: 600; font-size: clamp(3rem, 6.4vw, 5.2rem); line-height: 1.02;
  letter-spacing: -0.02em; margin: 14px 0 18px 0; }
.hm-full { font-family: 'Source Serif 4', serif; font-size: 1.22rem; line-height: 1.45; color: #C9C7C0 !important; max-width: 560px; }
.hm-lead { font-size: 1.04rem; line-height: 1.6; color: #A9ABB0 !important; max-width: 520px; margin-top: 16px; }
.hm-facts { font-family: 'IBM Plex Mono', monospace; font-size: 12.5px; color: #8C8F95 !important; margin-top: 26px; }
.hm-facts b { color: #F2F1EC; font-weight: 500; }
.st-key-hm_ctas { margin-top: 26px; gap: 12px; }
.st-key-hm_ctas [data-testid="stPageLink"] a { border-radius: 999px; padding: 9px 20px; border: 1px solid #4A4E55; }
.st-key-hm_ctas [data-testid="stPageLink"] a p { color: #F2F1EC !important; font-weight: 500; }
.st-key-hm_ctas [data-testid="stPageLink"]:first-child a { background: #F2F1EC; border-color: #F2F1EC; }
.st-key-hm_ctas [data-testid="stPageLink"]:first-child a p,
.st-key-hm_ctas [data-testid="stPageLink"]:first-child a span { color: #15161A !important; }
.st-key-hm_ctas [data-testid="stPageLink"] a:hover { border-color: #9AD9D2; }
.hm-draw { width: 100%; height: auto; display: block; }
.hm-rise { animation: hmRise .7s ease-out both; }
@keyframes hmRise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) { .hm-rise { opacity: 1; animation: none; } }
/* ---- sections ---- */
.hm-sec { margin: 84px 0 0 0; }
.hm-kick { font-family: 'IBM Plex Mono', monospace; font-size: 12px; letter-spacing: .14em; text-transform: uppercase; opacity: .6; }
.hm-h2 { font-family: 'Source Serif 4', serif; font-weight: 600; font-size: clamp(1.8rem, 3.2vw, 2.5rem); line-height: 1.15;
  letter-spacing: -0.01em; margin: 8px 0 10px 0; max-width: 820px; }
.hm-p { font-size: 1.02rem; opacity: .72; max-width: 680px; line-height: 1.6; margin-bottom: 30px; }
.hm-big { display: grid; grid-template-columns: repeat(4, 1fr); border-top: 1px solid rgba(128,128,128,.3); }
.hm-big > div { padding: 22px 22px 6px 0; }
.hm-big > div + div { padding-left: 22px; border-left: 1px solid rgba(128,128,128,.22); }
.hm-big .n { font-size: clamp(2.4rem, 4.4vw, 3.6rem); font-weight: 600; letter-spacing: -0.02em; line-height: 1.05;
  font-variant-numeric: tabular-nums; }
.hm-big .n small { font-size: .45em; font-weight: 500; opacity: .7; margin-left: 4px; }
.hm-big .k { font-weight: 600; margin-top: 10px; }
.hm-big .s { font-size: 13px; opacity: .65; margin-top: 4px; line-height: 1.45; }
.hm-stages { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0; }
.hm-stage { position: relative; padding-right: 26px; }
.hm-stage .ic i { width: 22px; height: 22px; background: currentColor; -webkit-mask: var(--m) center / contain no-repeat;
  mask: var(--m) center / contain no-repeat; }
.hm-stage .ic { width: 46px; height: 46px; border-radius: 50%; border: 1.5px solid currentColor; display: flex;
  align-items: center; justify-content: center; position: relative; z-index: 1; background: var(--hm-bg, transparent); }
.hm-stage:not(:last-child)::before { content: ""; position: absolute; left: 46px; right: 0; top: 23px;
  border-top: 1.5px dashed rgba(128,128,128,.55); }
.hm-stage .no { font-family: 'IBM Plex Mono', monospace; font-size: 12px; opacity: .55; margin-top: 16px; }
.hm-stage .t { font-family: 'Source Serif 4', serif; font-size: 1.3rem; font-weight: 600; margin-top: 2px; }
.hm-stage .d { font-size: 13.5px; opacity: .7; line-height: 1.5; margin-top: 6px; }
.hm-row { display: grid; grid-template-columns: 110px 1fr; gap: 14px; align-items: center; margin: 10px 0; font-size: 13.5px; }
.hm-bar { display: flex; gap: 2px; height: 40px; }
.hm-seg { border-radius: 4px; display: flex; align-items: center; padding: 0 10px; color: #fff; font-size: 13px;
  font-weight: 600; white-space: nowrap; overflow: hidden; min-width: 2px; font-variant-numeric: tabular-nums; }
.hm-seg.lt { color: inherit; }
.hm-leg { display: flex; flex-wrap: wrap; gap: 6px 22px; font-size: 13px; opacity: .85; margin-top: 14px; }
.hm-leg i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
.hm-mix { display: grid; grid-template-columns: minmax(130px, 200px) 1fr 70px; gap: 14px; align-items: center; margin: 12px 0; font-size: 13.5px; }
.hm-mix .b { display: flex; gap: 2px; height: 26px; }
.hm-mix .b > div { border-radius: 4px; color: #fff; font-size: 12px; font-weight: 600; display: flex; align-items: center;
  padding: 0 7px; overflow: hidden; white-space: nowrap; }
.hm-mix .n { text-align: right; font-variant-numeric: tabular-nums; opacity: .7; }
.hm-grid { display: grid; gap: 40px; grid-template-columns: 1fr 1fr; margin-top: 46px; }
.hm-ct { font-weight: 600; font-size: 15px; }
.hm-cs { font-size: 13px; opacity: .65; margin: 2px 0 12px 0; }
.hm-hb { display: grid; grid-template-columns: minmax(110px, 170px) 1fr 58px; gap: 12px; align-items: center; font-size: 13px; margin: 9px 0; }
.hm-hb .l { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; line-height: 1.3; }
.hm-hb .l small { display: block; font-family: 'IBM Plex Mono', monospace; font-size: 11px; opacity: .6; }
.hm-hb .t { height: 10px; background: rgba(128,128,128,.16); border-radius: 4px; overflow: hidden; }
.hm-hb .t > div { height: 10px; border-radius: 0 4px 4px 0; }
.hm-hb .n { text-align: right; font-variant-numeric: tabular-nums; }
.hm-mono { font-family: 'IBM Plex Mono', monospace; font-size: 12px; }
.hm-foot { margin-top: 70px; padding-top: 18px; border-top: 1px solid rgba(128,128,128,.25); font-size: 12.5px; opacity: .6; }
@media (max-width: 900px) { .hm-big, .hm-stages, .hm-grid { grid-template-columns: 1fr 1fr; }
  .hm-stage::before { display: none; } }
@media (max-width: 560px) { .hm-big, .hm-stages, .hm-grid { grid-template-columns: 1fr; }
  .hm-big > div + div { border-left: none; padding-left: 0; } }
</style>""")

# ---------------------------------------------------------------- data of the latest run with results
all_runs = runs.recent_runs(15, pipeline_runner.get_status())
latest = next((r for r in all_runs if _papers(r.folder)), None)
summ = _summary(latest.folder, _stamp(latest.folder), home_data.SUMMARY_VERSION) if latest else None

# ---------------------------------------------------------------- hero
# An answer (left) with three claims; each citation is traced to the paper (right): a text block, a table cell
# and a figure. The judge's verdict sits at the end of each line: two supported, one not.
DRAWING = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 400">
  <style>
  path.c { fill: none; stroke-width: 1.6; stroke-dasharray: 1; stroke-dashoffset: 1; animation: d 1.1s ease-out forwards; }
  path.c2 { animation-delay: .35s; } path.c3 { animation-delay: .7s; }
  .v { opacity: 0; animation: f .5s ease-out forwards; }
  .v1 { animation-delay: 1.1s; } .v2 { animation-delay: 1.45s; } .v3 { animation-delay: 1.8s; }
  @keyframes d { to { stroke-dashoffset: 0; } } @keyframes f { to { opacity: 1; } }
  @media (prefers-reduced-motion: reduce) { path.c { stroke-dashoffset: 0; animation: none; } .v { opacity: 1; animation: none; } }
  </style>
  <rect x="1" y="66" width="228" height="268" rx="12" fill="#1F2227" stroke="#3A3F46"/>
  <text x="20" y="96" fill="#8C8F95" font-family="IBM Plex Mono, monospace" font-size="11" letter-spacing="1.5">ANSWER</text>
  <rect x="20" y="114" width="150" height="7" rx="3.5" fill="#5A5E66"/><rect x="20" y="129" width="118" height="7" rx="3.5" fill="#5A5E66"/>
  <rect x="146" y="124" width="66" height="18" rx="4" fill="#2a78d6" opacity=".22" stroke="#2a78d6"/>
  <text x="152" y="137" fill="#BBD5F5" font-family="IBM Plex Mono, monospace" font-size="10.5">txt_12</text>
  <rect x="20" y="176" width="160" height="7" rx="3.5" fill="#5A5E66"/><rect x="20" y="191" width="104" height="7" rx="3.5" fill="#5A5E66"/>
  <rect x="146" y="186" width="66" height="18" rx="4" fill="#eb6834" opacity=".22" stroke="#eb6834"/>
  <text x="152" y="199" fill="#F7C7B2" font-family="IBM Plex Mono, monospace" font-size="10.5">tbl_3</text>
  <rect x="20" y="238" width="140" height="7" rx="3.5" fill="#5A5E66"/><rect x="20" y="253" width="96" height="7" rx="3.5" fill="#5A5E66"/>
  <rect x="146" y="248" width="66" height="18" rx="4" fill="#1baf7a" opacity=".22" stroke="#1baf7a"/>
  <text x="152" y="261" fill="#A9E6CD" font-family="IBM Plex Mono, monospace" font-size="10.5">img_2</text>
  <rect x="330" y="8" width="226" height="384" rx="6" fill="#F2F1EC"/>
  <rect x="352" y="32" width="140" height="8" rx="3" fill="#1B1E23" opacity=".75"/>
  <rect x="352" y="56" width="182" height="5" rx="2.5" fill="#B9B6AD"/><rect x="352" y="67" width="170" height="5" rx="2.5" fill="#B9B6AD"/>
  <rect x="346" y="82" width="194" height="40" rx="5" fill="#2a78d6" opacity=".12" stroke="#2a78d6" stroke-width="1.4"/>
  <rect x="352" y="90" width="176" height="5" rx="2.5" fill="#8E8B83"/><rect x="352" y="101" width="180" height="5" rx="2.5" fill="#8E8B83"/>
  <rect x="352" y="112" width="120" height="5" rx="2.5" fill="#8E8B83"/>
  <rect x="352" y="134" width="182" height="5" rx="2.5" fill="#B9B6AD"/><rect x="352" y="145" width="150" height="5" rx="2.5" fill="#B9B6AD"/>
  <g stroke="#B9B6AD" stroke-width="1"><rect x="352" y="166" width="182" height="66" fill="none"/>
    <line x1="352" y1="188" x2="534" y2="188"/><line x1="352" y1="210" x2="534" y2="210"/>
    <line x1="412" y1="166" x2="412" y2="232"/><line x1="472" y1="166" x2="472" y2="232"/></g>
  <rect x="352" y="166" width="182" height="22" fill="#B9B6AD" opacity=".35"/>
  <rect x="473" y="189" width="60" height="20" fill="#eb6834" opacity=".16" stroke="#eb6834" stroke-width="1.6"/>
  <rect x="352" y="246" width="182" height="5" rx="2.5" fill="#B9B6AD"/><rect x="352" y="257" width="130" height="5" rx="2.5" fill="#B9B6AD"/>
  <rect x="346" y="272" width="194" height="96" rx="5" fill="#1baf7a" opacity=".08" stroke="#1baf7a" stroke-width="1.4"/>
  <g fill="#7d7b74"><rect x="368" y="330" width="18" height="28"/><rect x="394" y="312" width="18" height="46"/>
    <rect x="420" y="296" width="18" height="62"/><rect x="446" y="320" width="18" height="38"/><rect x="472" y="304" width="18" height="54"/></g>
  <line x1="360" y1="358.5" x2="524" y2="358.5" stroke="#5A5E66"/>
  <path class="c" pathLength="1" d="M212 133 C 270 133, 290 102, 346 102" stroke="#2a78d6"/>
  <path class="c c2" pathLength="1" d="M212 195 C 280 195, 300 199, 473 199" stroke="#eb6834"/>
  <path class="c c3" pathLength="1" d="M212 257 C 270 257, 290 320, 346 320" stroke="#1baf7a"/>
  <g class="v v1"><rect x="236" y="88" width="78" height="22" rx="11" fill="#163D2C" stroke="#2E8A5E"/>
    <text x="249" y="103" fill="#9FE0C2" font-family="IBM Plex Sans, sans-serif" font-size="11.5" font-weight="600">✓ supports</text></g>
  <g class="v v2"><rect x="236" y="160" width="78" height="22" rx="11" fill="#163D2C" stroke="#2E8A5E"/>
    <text x="249" y="175" fill="#9FE0C2" font-family="IBM Plex Sans, sans-serif" font-size="11.5" font-weight="600">✓ supports</text></g>
  <g class="v v3"><rect x="232" y="296" width="86" height="22" rx="11" fill="#4A2A18" stroke="#C2610F"/>
    <text x="243" y="311" fill="#F7C7B2" font-family="IBM Plex Sans, sans-serif" font-size="11.5" font-weight="600">× does not</text></g>
</svg>"""

with st.container(key="hm_hero"):
    c1, c2 = st.columns([1.05, 1], gap="large", vertical_alignment="center")
    with c1:
        st.html('<div class="hm-rise"><div class="hm-eyebrow">Master\'s thesis · 2026</div>'
                '<div class="hm-title">Beyond Text.</div>'
                '<div class="hm-full">An Agentic Framework for Verifying LLM-Generated Scientific Knowledge Using '
                'Multimodal Evidence</div>'
                '<div class="hm-lead">Ask a question about a scientific paper. The answer cites the text, tables and '
                'figures it rests on, and a judge checks every citation against the page.</div></div>')
        with st.container(key="hm_ctas", horizontal=True):
            st.page_link("views/new_run.py", label="Start a run", icon=":material/arrow_forward:")
            st.page_link("views/results.py", label="See the results")
        if summ:
            st.html(f'<div class="hm-facts">Latest run <b>{esc(latest.run_id)}</b> · <b>{summ["papers"]:,}</b> papers · '
                    f'<b>{summ["questions"]:,}</b> questions · <b>{sum(summ["cited"].values()):,}</b> citations</div>')
    c2.html('<img class="hm-draw" alt="An answer with three cited claims, each traced to a text block, a table cell '
            'and a figure of a paper; two are supported, one is not" src="data:image/svg+xml;base64,'
            + base64.b64encode(DRAWING.encode()).decode() + '">')

kit.run_banner()

# ---------------------------------------------------------------- the latest run in four numbers
if summ:
    g = summ["groups"]
    per = lambda key: " · ".join(f'{x["label"]} {x[key]:.0f} %' for x in g if x[key] is not None)
    corr, faith, cf1 = (home_data.spread([x[k] for x in g]) for k in ("correct", "faith", "cit_f1"))

    def big(value, unit, label, sub, hover):
        return (f'<div title="{esc(hover)}"><div class="n">{value or "–"}<small>{unit if value else ""}</small></div>'
                f'<div class="k">{label}</div><div class="s">{sub}</div></div>')

    st.html('<div class="hm-sec"><div class="hm-kick">The latest run</div>'
            '<div class="hm-h2">How well the answers hold up</div>'
            f'<div class="hm-p">{summ["questions"]:,} questions on {summ["papers"]:,} papers of run '
            f'<span class="hm-mono">{esc(latest.run_id)}</span>. A range is the lowest and highest dataset; '
            'hover a number for each dataset.</div><div class="hm-big">'
            + big(corr, "%", "Correct", "answers that match the gold answer",
                  "Per dataset: " + per("correct") + ". Measured differently per dataset (matching labels or a "
                  "correctness judge), so not averaged.")
            + big(faith, "%", "Faithfulness", "claims supported by the evidence they cite", "Per dataset: " + per("faith"))
            + big(cf1, "%", "Citation F1", "the right evidence cited", "Per dataset: " + per("cit_f1"))
            + big(f'{summ["conflicts"]:,}', "", "Conflicts (CMCI)",
                  f'where text and a table or figure disagree, in {summ["cmci_checks"]:,} answers citing both',
                  "Answers where the cited text and the cited table or figure state different values.")
            + "</div></div>")

# ---------------------------------------------------------------- how it works
ICONS = {   # thin-line icons, 22 px
    "Extraction": '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4"/><path d="M9 12h6M9 15h6M9 18h4"/>',
    "Answering": '<path d="M4 5h16v11H9l-5 4z"/><path d="M8 9h8M8 12h5"/>',
    "Judge": '<path d="M12 3l7 3v5c0 4.5-3 8-7 10-4-2-7-5.5-7-10V6z"/><path d="M8.5 12l2.5 2.5 4.5-5"/>',
    "Evaluation": '<path d="M4 20V4"/><path d="M4 20h16"/><path d="M8 16v-5M12 16V8M16 16v-3"/>',
}


def _icon(paths):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="1.5" '
           f'stroke-linecap="round" stroke-linejoin="round">{paths}</svg>')
    return base64.b64encode(svg.encode()).decode()


STAGES = [("Extraction", "Each paper becomes text blocks, tables and figure descriptions, each with an ID."),
          ("Answering", "A model answers each question and cites the evidence for every sentence."),
          ("Judge", "A second model checks every claim against its evidence and sends weak answers back."),
          ("Evaluation", "Correctness, support by the evidence, and text–table–figure conflicts (CMCI).")]
st.html('<div class="hm-sec"><div class="hm-kick">How it works</div>'
        '<div class="hm-h2">Four stages from a PDF to a checked answer</div>'
        '<div class="hm-p">Each stage uses a model from a different company, so no model checks the work of its own '
        'family.</div><div class="hm-stages">' + "".join(
            f'<div class="hm-stage"><div class="ic"><i style="--m:url(data:image/svg+xml;base64,{_icon(ICONS[t])})">'
            f'</i></div><div class="no">0{i}</div><div class="t">{t}</div><div class="d">{d}</div></div>'
            for i, (t, d) in enumerate(STAGES, 1)) + "</div></div>")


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
        full = f"{label} {x:,}"           # the full label only where it fits (about 1 % of the width per letter)
        text = full if pct(x) >= len(full) * 0.95 else (f"{x:,}" if pct(x) >= 4 else "")
        return (f'<div class="hm-seg{" lt" if light else ""}" style="flex:{x} 1 0;background:{colour}" '
                f'title="{esc(label)}: {x:,} of {n:,} questions ({pct(x):.0f} %)">{esc(text)}</div>')

    top = seg(na, "#2a78d6", "Answered") + seg(nd, INK, "Declined")
    bottom = (seg(a["right"], RIGHT, "Correct") + seg(a["wrong"], WRONG, "Not correct")
              + seg(a["unknown"], UNKNOWN, "No gold answer", light=True)
              + seg(d["right"], RIGHT, "Rightly declined") + seg(d["wrong"], WRONG, "Wrongly declined")
              + seg(d["unknown"], UNKNOWN, "No gold answer", light=True))
    leg = [("#2a78d6", f"Answered {na:,}"), (INK, f"Declined {nd:,}"),
           (RIGHT, f"Correct answer or rightly declined {a['right'] + d['right']:,}"),
           (WRONG, f"Not correct or wrongly declined {a['wrong'] + d['wrong']:,}"),
           (UNKNOWN, f"No gold answer to compare with {a['unknown'] + d['unknown']:,}")]
    return (f'<div class="hm-row"><div>{n:,} questions</div><div class="hm-bar">{top}</div></div>'
            f'<div class="hm-row"><div>outcome</div><div class="hm-bar">{bottom}</div></div>'
            '<div class="hm-leg">' + "".join(f'<span><i style="background:{c}"></i>{t}</span>' for c, t in leg)
            + "</div>")


if summ:
    st.html('<div class="hm-sec"><div class="hm-kick">Every question</div>'
            '<div class="hm-h2">Where the questions end up</div>'
            '<div class="hm-p">The system answers a question or declines it when the paper does not hold the answer. '
            'The gold answer then says whether that was right. Hover a band for its share.</div>'
            + _flow(summ["flow"]) + "</div>")

# ---------------------------------------------------------------- across runs
picked = [r for r in all_runs if _papers(r.folder) >= MIN_PAPERS][:ACROSS]
if len(picked) >= 2:
    across = [(r.run_id, _summary(r.folder, _stamp(r.folder), home_data.SUMMARY_VERSION)) for r in picked]

    def hbars(items, fmt, scale):
        """items: (label, run or "", value); with a run, the label is the dataset and the run goes below it."""
        return "".join(
            f'<div class="hm-hb"><div class="l{"" if run else " hm-mono"}" title="{esc(lab)} {esc(run)}">{esc(lab)}'
            + (f'<small>{esc(run)}</small>' if run else "") + '</div><div class="t">'
            f'<div style="width:{100 * v / scale:.1f}%;background:{INK}"></div></div><div class="n">{fmt(v)}</div></div>'
            for lab, run, v in items)

    def mix(rid, s):
        tot = sum(s["cited"].values())
        if not tot:
            return ""
        parts = "".join(
            f'<div style="flex:{s["cited"].get(m, 0)} 1 0;background:{c}" title="{m}: {s["cited"].get(m, 0):,} of '
            f'{tot:,} citations ({100 * s["cited"].get(m, 0) / tot:.0f} %)">'
            + (f'{100 * s["cited"].get(m, 0) / tot:.0f} %' if s["cited"].get(m, 0) / tot >= .09 else "") + "</div>"
            for m, c in MOD_COLOUR.items() if s["cited"].get(m))
        return (f'<div class="hm-mix"><div class="hm-mono" title="{esc(rid)}">{esc(rid)}</div>'
                f'<div class="b">{parts}</div><div class="n">{tot:,}</div></div>')

    corr_items = [(g["label"], rid, g["correct"]) for rid, s in across for g in s["groups"] if g["correct"] is not None]
    cost_items = [(rid, "", s["nominal_q"] * 100) for rid, s in across if s.get("nominal_q")]
    st.html('<div class="hm-sec"><div class="hm-kick">Across runs</div>'
            '<div class="hm-h2">Answers cite tables and figures, not only text</div>'
            f'<div class="hm-p">What the answers of the {len(across)} latest runs with at least {MIN_PAPERS} papers '
            'cite, by kind of evidence; the number on the right is all citations of the run.</div>'
            + "".join(mix(rid, s) for rid, s in across)
            + '<div class="hm-leg">' + "".join(f'<span><i style="background:{c}"></i>{m}</span>'
                                               for m, c in MOD_COLOUR.items()) + "</div>"
            + '<div class="hm-grid"><div><div class="hm-ct">Correct answers</div>'
              '<div class="hm-cs">Share of answers that match the gold answer, per dataset and run.</div>'
            + (hbars(corr_items, lambda v: f"{v:.0f} %", 100) or '<div class="hm-cs">No gold answers.</div>')
            + '</div><div><div class="hm-ct">Cost per question</div>'
              '<div class="hm-cs">In US cents, without the cache, so that runs compare (a run answered from the cache '
              'is billed almost nothing).</div>'
            + hbars(cost_items, lambda v: f"{v:.2f} ¢", max([v for *_, v in cost_items] or [1]))
            + "</div></div></div>")

# ---------------------------------------------------------------- workspace
st.html('<div class="hm-sec"><div class="hm-kick">Your workspace</div>'
        '<div class="hm-h2" style="font-size:1.8rem">The latest run and the budget</div></div>')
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
            if summ and summ["cost_q"] is not None:
                st.caption(f"Billed {MD_DOLLAR}{summ['billed']:.2f}, {MD_DOLLAR}{summ['cost_q']:.4f} per question.")
    else:
        st.info("No runs yet. Start one under New run.")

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

st.html('<div class="hm-foot">Beyond Text · Master\'s thesis, 2026 · The definitions of every measure are in the '
        'Glossary.</div>')
kit.models_status_caption()
