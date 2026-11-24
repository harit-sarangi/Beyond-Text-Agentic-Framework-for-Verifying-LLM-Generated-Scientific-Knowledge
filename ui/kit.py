"""Shared building blocks for the redesigned pages: page header, numbered steps, the run banner,
verdict badges and the few style rules the theme in .streamlit/config.toml cannot express.
Colours come from the theme (light and dark), so nothing here hard-codes a colour."""
import base64
import os

import streamlit as st

BRAND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "brand")

_CSS = """
<style>
/* one width for every page (the Results layout): wide enough for tables, no empty sides on large screens */
.block-container, [data-testid="stMainBlockContainer"] { max-width: 1440px !important; padding-left: 2.2rem !important;
  padding-right: 2.2rem !important; padding-top: 5rem; padding-bottom: 4rem; }   /* 5rem: below the top menu bar */
/* one page header for every page, as on Home: small mono label, serif title, one short line */
h1 { font-family: 'Source Serif 4', serif !important; font-weight: 600 !important; letter-spacing: -0.015em; }
.bt-eyebrow { font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem; letter-spacing: 0.14em; text-transform: uppercase;
  opacity: 0.62; margin: 0 0 0.1rem 0; }
.bt-intro { font-size: 1.02rem; opacity: 0.72; max-width: 760px; line-height: 1.6; margin: 0.1rem 0 0.8rem 0; }
.bt-step-no { font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; opacity: 0.7; letter-spacing: 0.04em; }
.bt-muted { opacity: 0.75; font-size: 0.9rem; }
/* one card style for every page (kit.card): a quiet panel mixed from the page's own text colour, so it is a
   slightly lighter panel in dark mode and a slightly deeper one in light mode; hairline border, no shadow */
[class*="st-key-card_"] { background: color-mix(in srgb, currentColor 3.2%, transparent);
  border: 1px solid color-mix(in srgb, currentColor 13%, transparent); border-radius: 14px; padding: 22px 26px; }
[class*="st-key-card_"] [class*="st-key-card_"] { background: color-mix(in srgb, currentColor 2.5%, transparent);
  padding: 16px 18px; border-radius: 10px; }
/* figures of st.metric on every page: bold, tight and with even digits, like the large numbers on Home */
[data-testid="stMetricValue"] { font-weight: 600; letter-spacing: -0.02em; font-variant-numeric: tabular-nums;
  -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale; }
.bt-kick { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
  opacity: 0.58; margin: 0; }
.bt-card-title { font-family: 'Source Serif 4', serif; font-weight: 600; font-size: 1.55rem; line-height: 1.2; margin: 2px 0 4px 0; }
/* a list of steps (New run): plain rows, the current one marked by a teal bar and tint, not a filled button */
.st-key-card_steps button { justify-content: flex-start !important; text-align: left; border: none !important;
  border-left: 2px solid transparent !important; border-radius: 0 8px 8px 0 !important; background: transparent !important;
  min-height: 2.6rem; padding-left: 14px !important; box-shadow: none !important; }
.st-key-card_steps button > div, .st-key-card_steps button [data-testid="stMarkdownContainer"] {
  justify-content: flex-start !important; text-align: left !important; width: 100%; }
.st-key-card_steps button p { font-size: 0.93rem; text-align: left; }
.st-key-card_steps button:hover { background: color-mix(in srgb, currentColor 6%, transparent) !important; }
.st-key-card_steps [data-testid="stBaseButton-primary"] { border-left-color: #2A9D93 !important;
  background: color-mix(in srgb, #2A9D93 14%, transparent) !important; }
.st-key-card_steps [data-testid="stBaseButton-primary"], .st-key-card_steps [data-testid="stBaseButton-primary"] * {
  color: #1F8F86 !important; font-weight: 600; }   /* a mid teal: readable on the light and the dark page */
/* calm, quick transitions on interactive elements */
button, [data-baseweb="select"] > div, [data-baseweb="input"], details, [data-testid="stTab"] {
  transition: background-color .16s ease, border-color .16s ease, box-shadow .16s ease, opacity .16s ease;
}
[data-testid="stVerticalBlockBorderWrapper"] { transition: box-shadow .2s ease; }
[data-testid="stVerticalBlockBorderWrapper"]:hover { box-shadow: 0 1px 10px rgba(0,0,0,0.05); }
/* motion, calm and short: a page eases in when it opens (the first blocks one after another); buttons lift a
   little on hover and press in on click; cards firm up their border on hover; an opened expander fades in */
@keyframes btIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > * { animation: btIn .5s cubic-bezier(.2,.7,.2,1) both; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :nth-child(2) { animation-delay: .04s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :nth-child(3) { animation-delay: .08s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :nth-child(4) { animation-delay: .12s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :nth-child(5) { animation-delay: .16s; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :nth-child(n+6) { animation-delay: .2s; }
button { transition: background-color .16s ease, border-color .16s ease, box-shadow .16s ease, opacity .16s ease,
  transform .16s ease !important; }
button:hover:not(:disabled) { transform: translateY(-1px); }
button:active:not(:disabled) { transform: translateY(0) scale(.98); }
[class*="st-key-card_"] { transition: border-color .2s ease, background-color .2s ease; }
[class*="st-key-card_"]:hover { border-color: color-mix(in srgb, currentColor 22%, transparent); }
details[open] > div { animation: btIn .28s ease-out both; }
/* a tab's content fades in when the tab is opened (its panel is shown again, so the animation runs again) */
[data-baseweb="tab-panel"] > div { animation: btFade .35s ease-out both; }
@keyframes btFade { from { opacity: 0; } to { opacity: 1; } }
/* images (page crops, figures) and the large figures of st.metric */
[data-testid="stImage"] img { animation: btFade .6s ease-out both; }
[data-testid="stMetricValue"] { animation: btIn .5s cubic-bezier(.2,.7,.2,1) both; }
/* bars fill from the left (Results' measure, cost and progress bars, Questions' type bars) */
.bt-bar > div, .bt-hbar .t > div, .ql-bar > div, [data-testid="stProgress"] [role="progressbar"] > div > div {
  transform-origin: left center; animation: btGrow .9s cubic-bezier(.2,.7,.2,1) both; }
@keyframes btGrow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
/* while scrolling: cards and list items rise in as they come into view (browsers without scroll-driven
   animations simply show them) */
@supports (animation-timeline: view()) {
  [class*="st-key-card_"], .bt-card, .ql-card, .gd-term, .cp-tbl tr, .ev-text, .gd-steps > div {
    animation: btReveal linear both; animation-timeline: view(); animation-range: entry 0% entry 35%; }
}
@keyframes btReveal { from { opacity: .15; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
</style>
"""


def _menu_logo_css():
    """The logo, with its letters painted in the page's text colour through a mask (ink in light mode, off-white in
    dark mode) and the dots drawn on top: for the top menu (st.logo, app.py: the image holds the dots) and for any
    page (logo_html)."""
    try:
        u = lambda f: "data:image/svg+xml;base64," + base64.b64encode(open(os.path.join(BRAND, f), "rb").read()).decode()
        letters, rest = u("menu_letters.svg"), u("logo.svg")
    except OSError:
        return ""
    m = f'url("{letters}") 0 0 / 100% 100% no-repeat, url("{rest}") 0 0 / 100% 100% no-repeat'
    mask = f'-webkit-mask: {m}; mask: {m}; -webkit-mask-composite: source-over; mask-composite: add;'
    return (f'<style>img[data-testid="stHeaderLogo"] {{ background: currentColor; {mask} }}\n'
            f'.bt-logo {{ display: inline-block; aspect-ratio: 1693 / 704; vertical-align: middle; '
            f'background: url("{rest}") 0 0 / 100% 100% no-repeat, currentColor; {mask} }}</style>')


def logo_html(height: str = "64px") -> str:
    """The logo for a page, as tall as given; follows light and dark mode."""
    return f'<span class="bt-logo" role="img" aria-label="Beyond Text logo" style="height:{height}"></span>'


def style():
    st.html(_CSS + _menu_logo_css())


def header(title: str, intro: str = "", eyebrow: str = ""):
    style()
    if eyebrow:
        st.markdown(f'<p class="bt-eyebrow">{eyebrow}</p>', unsafe_allow_html=True)
    st.title(title, anchor=False)
    if intro:
        st.markdown(f'<p class="bt-intro">{intro}</p>', unsafe_allow_html=True)


def card(key: str):
    """A card in the one style of the app; use as `with kit.card("name"):`. Keys must be unique on a page."""
    return st.container(key=f"card_{key}")


def card_head(kicker: str, title: str, intro: str = ""):
    """The head of a card or section: small mono label, serif title, one short line."""
    st.html(f'<p class="bt-kick">{kicker}</p><div class="bt-card-title">{title}</div>')
    if intro:
        st.caption(intro)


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
