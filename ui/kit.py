"""Shared building blocks for the redesigned pages: page header, numbered steps, the run banner,
verdict badges and the few style rules the theme in .streamlit/config.toml cannot express.
Colours come from the theme (light and dark), so nothing here hard-codes a colour."""
import streamlit as st

_CSS = """
<style>
.block-container { max-width: 1180px; padding-top: 2.4rem; padding-bottom: 4rem; }
h1 { letter-spacing: -0.012em; }
.bt-eyebrow { font-size: 0.76rem; letter-spacing: 0.07em; text-transform: uppercase; opacity: 0.72; margin: 0 0 0.15rem 0; }
.bt-intro { font-size: 1.04rem; opacity: 0.85; max-width: 760px; margin: 0.1rem 0 0.6rem 0; }
.bt-step-no { font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; opacity: 0.7; letter-spacing: 0.04em; }
.bt-muted { opacity: 0.75; font-size: 0.9rem; }
/* calm, quick transitions on interactive elements */
button, [data-baseweb="select"] > div, [data-baseweb="input"], details, [data-testid="stTab"] {
  transition: background-color .16s ease, border-color .16s ease, box-shadow .16s ease, opacity .16s ease;
}
[data-testid="stVerticalBlockBorderWrapper"] { transition: box-shadow .2s ease; }
[data-testid="stVerticalBlockBorderWrapper"]:hover { box-shadow: 0 1px 10px rgba(0,0,0,0.05); }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
</style>
"""


def style():
    st.html(_CSS)


def header(title: str, intro: str = "", eyebrow: str = ""):
    style()
    if eyebrow:
        st.markdown(f'<p class="bt-eyebrow">{eyebrow}</p>', unsafe_allow_html=True)
    st.title(title, anchor=False)
    if intro:
        st.markdown(f'<p class="bt-intro">{intro}</p>', unsafe_allow_html=True)


def step(number: int, title: str, intro: str = ""):
    """A bordered section with a step number; use as `with step(1, "Documents"):`."""
    box = st.container(border=True)
    with box:
        st.markdown(f'<span class="bt-step-no">STEP {number}</span>', unsafe_allow_html=True)
        st.subheader(title, anchor=False)
        if intro:
            st.caption(intro)
    return box


VERDICTS = {   # kind -> (theme colour, icon)
    "supported": ("green", ":material/check:"),
    "unsupported": ("orange", ":material/close:"),
    "contradicted": ("red", ":material/priority_high:"),
    "na": ("gray", ":material/remove:"),
    "info": ("blue", ":material/info:"),
}


def badge(label: str, kind: str = "na"):
    color, icon = VERDICTS.get(kind, VERDICTS["na"])
    st.badge(label, color=color, icon=icon)


def run_banner():
    """Shown on every page while a run is active, with a link to the live view."""
    from src.utils.pipeline_runner import pipeline_runner
    if not pipeline_runner.is_running():
        return
    s = pipeline_runner.get_status()
    paused = pipeline_runner.is_paused()
    with st.container(border=True):
        c1, c2 = st.columns([4, 1], vertical_alignment="center")
        c1.markdown(f"**{'Run paused' if paused else 'A run is in progress'}** — paper "
                    f"{s.get('current_index', 0)} of {s.get('total_docs', 0)} "
                    f"(`{s.get('current_doc', '')}`), {s.get('current_step', '')}")
        c2.page_link("views/live_run.py", label="Open live run", icon=":material/monitoring:")


def models_status_caption():
    """One line on the scoring models the app preloads (ready, loading, or loaded by the first run)."""
    from src.stage2_evaluation.evaluation_metrics import get_warmup_status
    w = get_warmup_status()
    p = w.get("preload", {})
    if w["is_ready"]:
        st.caption(":material/check_circle: Scoring models loaded — a run starts right away"
                   + (f" (loaded in {p['seconds']:.0f} s when the app opened)." if p.get("seconds") else "."))
    elif w["is_warming"]:
        st.caption(":material/hourglass_top: Scoring models are loading in the background (about 20–40 s after the "
                   "app opens). A run started now waits for them, then begins.")
    elif p.get("state") == "failed":
        st.caption(":material/info: Preloading the scoring models failed; the first run loads them itself "
                   f"({p.get('error', '')[:120]}).")
    else:
        st.caption(":material/info: Scoring models load when the first run starts.")
