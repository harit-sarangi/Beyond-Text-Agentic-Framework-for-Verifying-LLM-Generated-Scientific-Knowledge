"""The evidence viewer, one for the whole app: Results shows it for a paper of a run (with that run's citations),
the Evidence page for any extracted paper (with the citations of all runs). A paper as the system sees it after
extraction: page by page with every piece outlined in its colour, the tables, the figures with their descriptions,
the text blocks; what to look at (doubtful pieces, figures without a description); for every piece how often it was
cited and whether it took part in a CMCI conflict."""
import html
import os

import streamlit as st

from ui import evidence_data as ed, results_data as rd

COLOUR = {"Text": "#2a78d6", "Table": "#eb6834", "Figure": "#1baf7a"}
esc = lambda x: html.escape(str(x))

_CSS = """<style>
.ev-chip { font-family: 'IBM Plex Mono', monospace; font-size: 12px; border-radius: 4px; padding: 1px 6px; white-space: nowrap; }
.ev-kind { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 6px; vertical-align: 0; }
.ev-sub { opacity: .65; font-size: 12.5px; }
.ev-conf { border-radius: 999px; padding: 1px 8px; font-size: 12px; font-weight: 600; background: #F7DCE0; color: #8E1A28; }
.ev-used { border-radius: 999px; padding: 1px 8px; font-size: 12px; background: color-mix(in srgb, currentColor 10%, transparent); }
.ev-legend { display: flex; gap: 16px; font-size: 12.5px; opacity: .85; margin: 4px 0 8px 0; }
.ev-text { font-size: 14px; line-height: 1.6; }
</style>"""


@st.cache_data(max_entries=32, show_spinner=False)
def _manifest(doc, stamp):
    return ed.manifest(doc)


def _stamp(doc):
    p = os.path.join(ed.EXTRACTED_DIR, doc, "extracted_manifest.json")
    return os.path.getmtime(p) if os.path.exists(p) else 0


@st.cache_data(max_entries=64, show_spinner=False)
def _page(pdf_path, pg, boxes):
    return rd.page_png(pdf_path, pg, [list(b) for b in boxes], zoom=1.6)


def _badges(pid, marks, scope):
    m = marks.get(pid)
    if not m:
        return ""
    out = f' <span class="ev-used">cited {m["cited"]}× {scope}</span>' if m["cited"] else ""
    return out + (' <span class="ev-conf">CMCI conflict</span>' if m["conflict"] else "")


def _detail(doc, p, marks, scope):
    """One piece: its content as the agents read it."""
    raw = p["raw"]
    st.html(f'<span class="ev-kind" style="background:{COLOUR[p["kind"]]}"></span>'
            f'<span class="ev-chip" style="background:color-mix(in srgb,{COLOUR[p["kind"]]} 16%,transparent)">'
            f'{esc(p["id"])}</span> <span class="ev-sub">{p["kind"].lower()} · page {p["page"] or "–"}</span>'
            + _badges(p["id"], marks, scope))
    if ed._val(raw.get("doubtful")) is True:
        st.caption(":orange[The extraction doubted this piece: "
                   + esc(", ".join(map(str, ed._val(raw.get("doubt_reasons")) or [])) or "no reason recorded") + "]")
    if p["kind"] == "Table":
        if raw.get("caption"):
            st.caption(raw["caption"])
        st.markdown(raw.get("markdown") or raw.get("content") or "_No table content._")
        st.caption(f"{raw.get('row_count', '?')} rows × {raw.get('col_count', '?')} columns · "
                   f"read by {raw.get('extraction_method') or 'unknown method'}")
    elif p["kind"] == "Figure":
        from src.utils.vision import _path
        path = _path(raw.get("image_path") or raw.get("path"), os.path.join(ed.EXTRACTED_DIR, doc))
        if path:
            st.image(path, width="stretch")
        if raw.get("caption"):
            st.caption(raw["caption"])
        desc = ed.description(raw)
        if desc:
            st.markdown("**Description (what the agents read)**")
            st.write(str(desc))
        elif raw.get("extraction_method") in ("docx_native_chart", "docx_shape_drawing"):
            st.caption("Read from the Word document itself (no image file):")
            st.json(ed._val(raw.get("parsed_vision")) or {})
        else:
            st.caption(":orange[No description: the agents see only the caption"
                       + (f" ({esc(str(raw['parsed_vision_error'])[:160])})" if raw.get("parsed_vision_error") else "")
                       + ".]")
    else:
        st.html(f'<div class="ev-text">{esc(raw.get("content", ""))}</div>')


def render(doc, key, marks=None, scope="in this run", pdf_path=None):
    """The viewer for one paper. marks: piece id -> {"cited": n, "conflict": bool} (from a run or from all runs)."""
    marks = marks or {}
    st.html(_CSS)
    man = _manifest(doc, _stamp(doc))
    ps = ed.pieces(man)
    if not ps:
        st.caption("This paper has not been extracted yet: its pieces appear here after its first run "
                   "(or after extraction under New run).")
        return
    n = {k: sum(1 for p in ps if p["kind"] == k) for k in COLOUR}
    warn = ed.warnings(ps)
    conf = [p for p in ps if marks.get(p["id"], {}).get("conflict")]
    st.html(f'<div class="ev-sub" style="font-size:13.5px">{n["Text"]} text blocks · {n["Table"]} tables · '
            f'{n["Figure"]} figures on {len({p["page"] for p in ps})} pages'
            + (f' · <span class="ev-conf">{len(conf)} piece{"s" if len(conf) != 1 else ""} in a CMCI conflict</span>'
               if conf else "") + "</div>")
    if warn:
        with st.expander(f"{len(warn)} thing{'s' if len(warn) != 1 else ''} to look at in the extraction",
                         icon=":material/report:"):
            st.html("".join(f'<div style="margin:3px 0"><span class="ev-chip">{esc(i)}</span> '
                            f'<span class="ev-sub">{esc(k.lower())} · {esc(r)}</span></div>' for i, k, r in warn))

    t_page, t_tab, t_fig, t_txt = st.tabs(["Page by page", f"Tables · {n['Table']}", f"Figures · {n['Figure']}",
                                          f"Text blocks · {n['Text']}"])
    with t_page:
        pages = sorted({p["page"] for p in ps if p["page"]})
        first = next((p for p in ps if marks.get(p["id"], {}).get("conflict") and p["page"]), None)  # open on a conflict
        pick = (st.select_slider("Page", pages, value=first["page"] if first else pages[0], key=f"{key}_pg")
                if len(pages) > 1 else pages[0]) if pages else None
        here = [p for p in ps if p["page"] == pick]
        st.html('<div class="ev-legend">' + "".join(
            f'<span><span class="ev-kind" style="background:{c}"></span>{k}</span>' for k, c in COLOUR.items())
            + '<span><span class="ev-kind" style="background:#B42335"></span>in a CMCI conflict</span></div>')
        left, right = st.columns([1.1, 1], gap="large")
        with right:
            opts = [p["id"] for p in here]
            start = next((i for i, x in enumerate(opts) if marks.get(x, {}).get("conflict")), 0)
            sel = st.selectbox("Piece on this page", opts, index=start, key=f"{key}_piece_{pick}",
                               format_func=lambda i: next(f'{p["kind"]} · {i}' for p in here if p["id"] == i)
                               + (" · conflict" if marks.get(i, {}).get("conflict") else "")) if opts else None
            chosen = next((p for p in here if p["id"] == sel), None)
            if chosen:
                _detail(doc, chosen, marks, scope)
        with left:
            pdf = pdf_path or rd.source_pdf(doc)
            boxes = tuple(
                (tuple(p["bbox"]), "conflict" if marks.get(p["id"], {}).get("conflict") else p["kind"],
                 p["id"] if chosen and p["id"] == chosen["id"] else "", 5 if chosen and p["id"] == chosen["id"] else 2)
                for p in here if p["bbox"])
            png = _page(pdf, pick, boxes) if pdf and pick else None
            if png:
                st.image(png, width="stretch")
            else:
                st.caption("The page could not be drawn (the paper's file is not on this computer).")
    with t_tab:
        tabs = [p for p in ps if p["kind"] == "Table"]
        if not tabs:
            st.caption("No tables were extracted from this paper.")
        for p in tabs:
            flag = " · CMCI conflict" if marks.get(p["id"], {}).get("conflict") else ""
            with st.expander(f"{p['id']} · page {p['page']} · {(p['raw'].get('caption') or '')[:80]}{flag}"):
                _detail(doc, p, marks, scope)
    with t_fig:
        figs = [p for p in ps if p["kind"] == "Figure"]
        if not figs:
            st.caption("No figures were extracted from this paper.")
        for p in figs:
            flag = (" · CMCI conflict" if marks.get(p["id"], {}).get("conflict") else "") + (
                "" if ed.description(p["raw"]) else " · no description")
            with st.expander(f"{p['id']} · page {p['page']} · {(p['raw'].get('caption') or '')[:80]}{flag}"):
                _detail(doc, p, marks, scope)
    with t_txt:
        txt = [p for p in ps if p["kind"] == "Text"]
        tp = sorted({p["page"] for p in txt if p["page"]})
        if not tp:
            st.caption("No text blocks were extracted from this paper.")
        else:
            pg = st.selectbox("Page", tp, key=f"{key}_txtpg")
            st.html("".join(
                f'<div style="display:grid;grid-template-columns:150px 1fr;gap:12px;padding:8px 0;'
                f'border-top:1px solid color-mix(in srgb,currentColor 10%,transparent)">'
                f'<div><span class="ev-chip">{esc(p["id"])}</span>{_badges(p["id"], marks, scope)}</div>'
                f'<div class="ev-text">{esc(p["raw"].get("content", ""))}</div></div>'
                for p in txt if p["page"] == pg))
