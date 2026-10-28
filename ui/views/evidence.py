"""Evidence: any extracted paper as the system sees it, also papers no run has done yet. The paper picker, the runs
that did the paper (open one in Results; its questions with their citations), and the evidence viewer that Results
uses too (ui/evidence_view.py), here with the citations and CMCI conflicts of all runs.
Replaces the classic 'Evidence Viewer' page (all its functions are here: tables, figures, text blocks, the cited
evidence per question)."""
import html
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st

from ui import corpus, evidence_data as ed, evidence_view, kit, results_data as rd

ss = st.session_state
esc = lambda x: html.escape(str(x))

kit.header("Evidence", "Any paper as the system sees it after extraction: its text blocks, tables and figures with "
           "their IDs, where each sits on its page, and where runs cited them.", eyebrow="Look inside a paper")
kit.run_banner()


@st.cache_data(ttl=120, show_spinner=False)
def _papers():
    """Extracted papers: id -> dataset label (papers outside the datasets count as own files)."""
    docs = {d.doc_id: d.dataset for d in corpus.scan_documents().values()}
    out = {}
    if os.path.isdir(ed.EXTRACTED_DIR):
        for d in os.listdir(ed.EXTRACTED_DIR):
            if os.path.exists(os.path.join(ed.EXTRACTED_DIR, d, "extracted_manifest.json")):
                out[d] = rd.label_of(docs.get(d, "own"))
    return out


@st.cache_data(ttl=60, show_spinner=False)
def _usage(doc):
    return ed.usage(doc)


papers = _papers()
if not papers:
    st.info("No paper has been extracted yet. Start a run under New run; its papers appear here.")
    st.stop()

# a paper handed over from another page, or, on the first visit only, the one in the address (?doc=...); read on
# every run, the address (which still names the previous paper) would undo each new choice in the picker
opened = ss.pop("ev_open", None) or (st.query_params.get("doc") if "ev_doc" not in ss else None)
if opened in papers:
    ss.ev_doc = opened

c1, c2 = st.columns([1, 2], gap="large")
groups = ["All"] + sorted(set(papers.values()))
grp = c1.selectbox("Dataset", groups, key="ev_group")
shown = sorted(d for d, g in papers.items() if grp == "All" or g == grp)
if ss.get("ev_doc") not in shown:
    ss.ev_doc = shown[0]
doc = c2.selectbox(f"Paper ({len(shown):,} extracted)", shown, key="ev_doc",
                   format_func=lambda d: f"{d} · {papers[d]}")

st.query_params.update(doc=doc)
runs_here = _usage(doc)
with kit.card("ev_runs"):
    kit.card_head("Used in runs", f"{len(runs_here)} run{'s' if len(runs_here) != 1 else ''} did this paper"
                  if runs_here else "No run has done this paper yet")
    for i, r in enumerate(runs_here[:8]):
        a, b = st.columns([5, 1.3], vertical_alignment="center")
        nconf = len(r["conflict"])
        a.html(f'<span style="font-family:\'IBM Plex Mono\',monospace;font-size:13px">{esc(r["run_id"])}</span> '
               f'<span style="opacity:.65;font-size:13px">· {len(r["questions"])} questions · '
               f'{sum(r["cited"].values())} citations of {len(r["cited"])} pieces</span>'
               + (f' <span style="border-radius:999px;padding:1px 8px;font-size:12px;font-weight:600;'
                  f'background:#F7DCE0;color:#8E1A28">{nconf} piece{"s" if nconf != 1 else ""} in a CMCI conflict</span>'
                  if nconf else ""))
        if b.button("Open in Results", key=f"ev_open_{i}", width="stretch",
                    help="Open this paper of this run on the Results page"):
            ss.res_open, ss.res_paper = r["folder"], doc
            st.switch_page("views/results.py")
    if len(runs_here) > 8:
        st.caption(f"... and {len(runs_here) - 8} older runs.")
    if runs_here:
        with st.expander("The questions of a run and what their answers cite"):
            r = runs_here[st.selectbox("Run", range(len(runs_here)), key="ev_qrun",
                                       format_func=lambda i: runs_here[i]["run_id"])]
            for q in r["questions"]:
                st.html(f'<div style="margin:12px 0 2px 0;font-weight:600">{esc(q["question"])}</div>'
                        f'<div style="font-size:14px;line-height:1.55">{esc(q["answer"][:600])}'
                        f'{"…" if len(q["answer"]) > 600 else ""}</div>'
                        '<div style="margin-top:4px">' + " ".join(
                            f'<span style="font-family:\'IBM Plex Mono\',monospace;font-size:12px;border-radius:4px;'
                            f'padding:1px 6px;background:color-mix(in srgb,currentColor 10%,transparent)">{esc(c)}</span>'
                            for c in dict.fromkeys(q["cited"])) + "</div>")

st.write("")
with kit.card("ev_viewer"):
    kit.card_head("The paper", doc, "Every piece outlined in its colour on its page; pick a piece to read it as the "
                  "agents do. Citations and CMCI conflicts are counted over all runs above.")
    evidence_view.render(doc, "ev", ed.marks(runs_here), scope="in all runs")
