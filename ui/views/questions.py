"""Questions: the question library. The dataset questions (ORKG EmpiRE, DocBench, Vectara) with their gold answers
and the general questions, both fixed for the thesis and read-only here, as a readable list with search and filters,
an overview, every question's answers in the runs that asked it, and '+ to a set'; your question sets (with optional
gold answers), kept between runs and used in New run (step 2, parts B and C), with where they were used and what
New run would skip; and the stress-test generator (paid) that writes questions with false premises into a set.
Replaces the classic 'Benchmark Query Bank & Stress-Testing' page (ui/old_pages/6_query_bank.py): its editor
changed data/benchmark_queries.json directly, which holds the general questions of the thesis runs; that file is now
shown, not edited, and everything editable lives in the sets."""
import html
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import streamlit as st

from src import pipeline_core as core
from ui import corpus, evidence_data as ed, kit, question_library as ql, question_sets as qsets, results_data as rd

ss = st.session_state
esc = lambda x: html.escape(str(x))
PAGE = 20                                   # questions per page of the list
TYPE_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]

kit.header("Questions", "Every question the system can ask: the dataset questions with their gold answers, the general "
           "questions, and your own question sets for New run.", eyebrow="The question library")
kit.run_banner()

st.html("""<style>
.ql-card { border: 1px solid color-mix(in srgb, currentColor 13%, transparent); border-radius: 12px; padding: 14px 18px;
  background: color-mix(in srgb, currentColor 2.5%, transparent); margin: 0; }
.ql-meta { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 8px; font-size: 12.5px; }
.ql-chip { border-radius: 999px; padding: 1px 9px; font-size: 12px; font-weight: 600; cursor: help;
  background: color-mix(in srgb, currentColor 9%, transparent); }
.ql-none { border-radius: 999px; padding: 1px 9px; font-size: 12px; font-weight: 600; background: #FBE7D4; color: #8F4407; }
.ql-id { font-family: 'IBM Plex Mono', monospace; font-size: 11.5px; opacity: .55; }
.ql-q { font-size: 15px; line-height: 1.55; }
.ql-gold { font-size: 14px; line-height: 1.5; margin-top: 8px; padding-left: 10px;
  border-left: 3px solid color-mix(in srgb, currentColor 22%, transparent); }
.ql-gold b { font-size: 11px; letter-spacing: .07em; text-transform: uppercase; opacity: .6; margin-right: 6px; }
.ql-label { font-family: 'IBM Plex Mono', monospace; font-size: 12px; border-radius: 4px; padding: 1px 6px; margin-right: 4px;
  background: color-mix(in srgb, currentColor 10%, transparent); }
.ql-paper { margin: 22px 0 8px 0; }
.ql-paper .t { font-family: 'Source Serif 4', serif; font-size: 1.15rem; font-weight: 600; }
.ql-paper .i { font-family: 'IBM Plex Mono', monospace; font-size: 12px; opacity: .6; }
.ql-ov { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 4px 0 16px 0; }
.ql-ov > div { border: 1px solid color-mix(in srgb, currentColor 13%, transparent); border-radius: 12px; padding: 12px 16px; }
.ql-ov .k { font-family: 'IBM Plex Mono', monospace; font-size: 11px; letter-spacing: .12em; text-transform: uppercase; opacity: .6; }
.ql-ov .n { font-size: 1.6rem; font-weight: 600; letter-spacing: -.02em; }
.ql-ov .s { font-size: 12.5px; opacity: .7; }
.ql-bar { display: flex; height: 8px; gap: 2px; margin: 8px 0 4px 0; }
.ql-bar > div { border-radius: 3px; }
.ql-ans { border-top: 1px solid color-mix(in srgb, currentColor 10%, transparent); padding: 10px 0; }
.ql-ok { color: #0E7A55; font-weight: 600; } .ql-bad { color: #B42335; font-weight: 600; } .ql-mut { opacity: .65; }
@media (max-width: 900px) { .ql-ov { grid-template-columns: 1fr; } }
</style>""")


# ---------------------------------------------------------------------------------------------- data
@st.cache_data(ttl=300, show_spinner=False)
def _banks():
    return corpus.question_banks()


@st.cache_data(ttl=300, show_spinner=False)
def _rows():
    return ql.flatten(_banks())


@st.cache_data(ttl=300, show_spinner=False)
def _general():
    bank = corpus._load_json("data/benchmark_queries.json", {})
    return bank.get("_universal_queries") or core.DEFAULT_UNIVERSAL_QUERIES


@st.cache_data(max_entries=512, show_spinner=False)
def _title(doc):
    return ql.title(doc)


@st.cache_data(ttl=60, show_spinner=False)
def _answers(doc, qid, question):
    return ql.answers(doc, qid, question)


@st.cache_data(ttl=300, show_spinner=False)
def _all_papers():
    """Every paper on this computer (data/raw_inputs) and every extracted paper."""
    found = set(corpus.scan_documents())
    if os.path.isdir(ed.EXTRACTED_DIR):
        found |= {d for d in os.listdir(ed.EXTRACTED_DIR)
                  if os.path.exists(os.path.join(ed.EXTRACTED_DIR, d, "extracted_manifest.json"))}
    return sorted(found)


@st.cache_data(ttl=120, show_spinner=False)
def _used_in(name, updated):
    s = next((x for x in qsets.load() if x["name"] == name), None)
    return qsets.used_in(s) if s else []


def _csv(rows):
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def _add_to_set(questions, set_name):
    """Adds questions (each with its paper) to a set for chosen papers; makes the set if it does not exist."""
    sets = qsets.load()
    old = next((x for x in sets if x["name"] == set_name.strip()), None)
    qsets.save(qsets.upsert(sets, set_name, "papers", (old["questions"] if old else []) + questions))


banks, general, rows = _banks(), _general(), _rows()
ss.setdefault("qs_draft", [])
t_data, t_gen, t_sets, t_stress = st.tabs([
    f"Dataset questions · {len(rows):,}", f"General questions · {len(general)}",
    f"Your question sets · {len(qsets.load())}", "Stress-test questions"])


def card(r, i, actions=True):
    """One question as a card: type (hover: what it means), expected evidence, the full question, the gold answer."""
    tlabel = ql.type_label(r["dataset"], r["type"])
    texplain = ql.TYPES.get(r["dataset"], {}).get(r["type"], ("", ""))[1]
    gold = ""
    if r["none_gold"]:
        gold = '<span class="ql-none">gold: not in the paper</span> <span class="ql-mut">(the right answer is to decline)</span>'
    elif r["labels"]:
        gold = "".join(f'<span class="ql-label">{esc(x)}</span>' for x in r["labels"])
    elif r["gold"]:
        gold = esc(r["gold"])
    st.html(f'<div class="ql-card"><div class="ql-meta"><span class="ql-chip" title="{esc(texplain)}">{esc(tlabel)}</span>'
            + (f'<span class="ql-chip" title="The kind of evidence the answer is expected to cite">expects '
               f'{esc(r["expected"])}</span>' if r["expected"] else "")
            + f'<span class="ql-id">{esc(r["qid"])}</span></div><div class="ql-q">{esc(r["question"])}</div>'
            + (f'<div class="ql-gold"><b>Gold</b>{gold}</div>' if gold else "") + "</div>")
    if not actions:
        return
    a1, a2, _ = st.columns([1.2, 1, 3])
    is_open = ss.get("qs_open") == (r["doc"], r["qid"])
    if a1.button("Hide the answers" if is_open else "Answers in runs", key=f"qs_ans_{i}", icon=":material/history:",
                 width="stretch"):
        ss.qs_open = None if is_open else (r["doc"], r["qid"])
        st.rerun()
    with a2.popover("+ to a set", icon=":material/bookmark_add:", width="stretch"):
        _to_set_form([{"question": r["question"], "doc_id": r["doc"],
                       **({"ground_truth": r["gold"]} if r["gold"] and not r["none_gold"] else {})}], f"one_{i}")
    if is_open:
        answers_panel(r)


def _to_set_form(questions, key):
    pp = [x["name"] for x in qsets.load() if x["scope"] == "papers"]
    target = st.selectbox("Set (for chosen papers)", pp + ["A new set…"], key=f"qs_to_{key}",
                          index=0 if pp else None, placeholder="A new set…")
    name = st.text_input("Name of the new set", key=f"qs_to_new_{key}") if (target in (None, "A new set…")) else target
    st.caption(f"{len(questions)} question{'s' if len(questions) != 1 else ''}, each for its paper, with its gold answer.")
    if st.button("Add", key=f"qs_to_go_{key}", type="primary", disabled=not (name or "").strip()):
        _add_to_set(questions, name)
        st.toast(f"Added to the set '{name.strip()}'.")


def answers_panel(r):
    found = _answers(r["doc"], r["qid"], r["question"])
    with st.container(border=True):
        if not found:
            st.caption("No run has asked this question yet.")
            return
        st.caption(f"{len(found)} run{'s' if len(found) != 1 else ''} asked this question, newest first.")
        for j, a in enumerate(found[:8]):
            verdict = ('<span class="ql-mut">declined</span>' if a["declined"] else
                       '<span class="ql-ok">correct</span>' if a["correct"] == 1 else
                       '<span class="ql-bad">not correct</span>' if a["correct"] == 0 else
                       '<span class="ql-mut">no gold answer to compare</span>')
            faith = "" if a["faith"] is None else f' · faithfulness {a["faith"]:.0f}'
            judge = {"PASS": " · judge accepted", "FAIL": " · judge rejected"}.get(a.get("audit"), "")
            c1, c2 = st.columns([5, 1.2], vertical_alignment="top")
            c1.html(f'<div class="ql-ans"><span class="ql-id">{esc(a["run_id"])}</span> · {verdict}{faith}{judge}'
                    f'<div style="font-size:14px;line-height:1.55;margin-top:4px">{esc(a["answer"][:700])}'
                    f'{"…" if len(a["answer"]) > 700 else ""}</div><div style="margin-top:4px">'
                    + "".join(f'<span class="ql-label">{esc(c)}</span>' for c in dict.fromkeys(a["cited"])) + "</div></div>")
            if c2.button("Open in Results", key=f"qs_res_{r['qid']}_{j}", width="stretch"):
                ss.res_open, ss.res_paper, ss.res_q = a["folder"], r["doc"], r["qid"]
                st.switch_page("views/results.py")
        if len(found) > 8:
            st.caption(f"... and {len(found) - 8} older runs.")


# ---------------------------------------------------------------------------------------------- dataset questions
with t_data:
    ov = ql.overview(rows)
    tiles = ""
    for ds, o in ov.items():
        types = sorted(o["types"].items(), key=lambda x: -x[1])
        bar = "".join(f'<div style="flex:{n} 1 0;background:{TYPE_COLOURS[k % len(TYPE_COLOURS)]}" '
                      f'title="{esc(ql.type_label(ds, t))}: {n:,}"></div>' for k, (t, n) in enumerate(types))
        tiles += (f'<div><div class="k">{esc(rd.label_of(ds))}</div><div class="n">{o["questions"]:,}</div>'
                  f'<div class="s">questions on {o["papers"]:,} papers'
                  + (f' · {o["none_gold"]:,} with "not in the paper" as gold' if o["none_gold"] else "")
                  + f'</div><div class="ql-bar">{bar}</div><div class="s">' + " · ".join(
                      f'{esc(ql.type_label(ds, t))} {n:,}' for t, n in types) + "</div></div>")
    st.html(f'<div class="ql-ov">{tiles}</div>')
    st.caption("Fixed for the thesis (the evaluation set of Oct 16) and read-only. A paper of a dataset gets its "
               "questions automatically in New run. Hover a type to see what it means.")

    f1, f2, f3, f4 = st.columns([2.2, 1, 1.2, 1.2])
    text = f1.text_input("Search", key="qs_find", placeholder="words in the question, the gold answer or the paper ID")
    ds = f2.selectbox("Dataset", [None] + list(banks), key="qs_ds",
                      format_func=lambda k: "All datasets" if k is None else rd.label_of(k))
    types = list(ql.TYPES.get(ds, {})) if ds else []
    qtype = f3.selectbox("Type", [None] + types, key=f"qs_type_{ds}", disabled=not ds,
                         format_func=lambda t: "All types" if t is None else ql.type_label(ds, t))
    gold = f4.selectbox("Gold answer", ["any", "answer", "none"], key="qs_gold",
                        format_func={"any": "Any", "answer": "Has a gold answer", "none": "Gold: not in the paper"}.get)
    papers = sorted(banks[ds]) if ds else []
    doc = st.selectbox("Paper", [None] + papers, key=f"qs_doc_{ds}", disabled=not ds,
                       format_func=lambda d: "All papers" if d is None else d) if ds else None
    found = ql.search(rows, text, dataset=ds, qtype=qtype, gold=gold, doc=doc)
    pages = max(1, -(-len(found) // PAGE))
    key = (text, ds, qtype, gold, doc)
    if ss.get("qs_filter_key") != key:
        ss.qs_filter_key, ss.qs_page = key, 1
    head = st.columns([3, 1], vertical_alignment="center")
    head[0].caption(f"{len(found):,} question{'s' if len(found) != 1 else ''}"
                    + (f" · page {ss.qs_page} of {pages}" if pages > 1 else ""))
    if found:
        head[1].download_button("These questions (CSV)", _csv([{k: r[k] for k in ("dataset", "doc", "qid", "question",
                                                                                  "gold", "type")} for r in found]),
                                "questions.csv", "text/csv", width="stretch", icon=":material/download:")
    show = found[(ss.qs_page - 1) * PAGE: ss.qs_page * PAGE]
    last_doc = None
    for i, r in enumerate(show):
        if r["doc"] != last_doc:
            last_doc = r["doc"]
            t = _title(r["doc"])
            h1, h2, h3 = st.columns([4, 1.1, 1.1], vertical_alignment="bottom")
            h1.html(f'<div class="ql-paper"><div class="t">{esc(t) if t else "<span class=ql-mut>title not extracted</span>"}'
                    f'</div><div class="i">{esc(r["doc"])} · {esc(rd.label_of(r["dataset"]))}'
                    f'{" · title as extracted" if t else ""}</div></div>')
            if h2.button("Open in Evidence", key=f"qs_ev_{i}", icon=":material/plagiarism:", width="stretch"):
                ss.ev_open = r["doc"]
                st.switch_page("views/evidence.py")
            with h3.popover("All to a set", icon=":material/bookmark_add:", width="stretch"):
                mine = [x for x in rows if x["doc"] == r["doc"] and x["dataset"] == r["dataset"]]
                _to_set_form([{"question": x["question"], "doc_id": x["doc"],
                               **({"ground_truth": x["gold"]} if x["gold"] and not x["none_gold"] else {})} for x in mine],
                             f"paper_{i}")
        card(r, i)
    if pages > 1:
        p1, p2, p3 = st.columns([1, 2, 1])
        if p1.button("Previous", disabled=ss.qs_page <= 1, key="qs_prev", icon=":material/arrow_back:", width="stretch"):
            ss.qs_page -= 1
            st.rerun()
        p2.caption(f"Page {ss.qs_page} of {pages}")
        if p3.button("Next", disabled=ss.qs_page >= pages, key="qs_next", icon=":material/arrow_forward:",
                     icon_position="right", width="stretch"):
            ss.qs_page += 1
            st.rerun()

# ---------------------------------------------------------------------------------------------- general questions
with t_gen:
    st.caption("Asked on papers without dataset questions (and, if switched on in New run, on the others too). "
               "Fixed by the analysis plan (general questions v2) and read-only here, because every run uses them; "
               "they are stored in data/benchmark_queries.json.")
    for i, q in enumerate(general):
        st.html(f'<div class="ql-card" style="margin-bottom:10px"><div class="ql-meta">'
                f'<span class="ql-chip">{"answered by the agent" if q.get("route") == "agent" else "answered in the batch prompt"}'
                f'</span>' + (f'<span class="ql-chip">expects {esc(q.get("expected_modality"))}</span>'
                              if q.get("expected_modality") else "")
                + f'<span class="ql-id">{esc(q.get("query_id", ""))}</span></div>'
                f'<div class="ql-q">{esc(q.get("question", ""))}</div></div>')

# ---------------------------------------------------------------------------------------------- your sets
with t_sets:
    sets = qsets.load()
    st.caption("Questions you keep between runs. In New run (step 2), a set for all papers is used in part B, a set "
               "for chosen papers in part C; New run can also save the questions you typed there as a set.")
    with kit.card("qs_new"):
        kit.card_head("New set", "Create a set")
        n1, n2 = st.columns([2, 1], gap="large")
        new_name = n1.text_input("Name", key=f"qs_new_name_{ss.get('qs_n', 0)}", placeholder="for example: MCP case study")
        scope = n2.segmented_control("For", ["all", "papers"], default="all", key="qs_new_scope", required=True,
                                     format_func={"all": "all papers", "papers": "chosen papers"}.get)
        draft = ss.qs_draft
        if scope == "papers":
            p1, p2 = st.columns([1, 1.4], gap="large")
            targets = p1.multiselect("Paper(s)", _all_papers(), key=f"qs_pp_docs_{ss.get('qs_n', 0)}",
                                     placeholder="Choose one or more papers")
            p1.caption("Repeat for other papers as often as needed; the questions collect below.")
        else:
            p2, targets = st.container(), [""]
        pp_text = p2.text_area("Question(s), one per line" + (" for these papers" if scope == "papers" else ""),
                               height=110, key=f"qs_pp_text_{ss.get('qs_pp_n', 0)}")
        if p2.button("Add", key="qs_pp_add", icon=":material/add:",
                     disabled=not (pp_text.strip() and (targets if scope == "papers" else True))):
            for did in targets:
                draft += [{"question": q["question"], "ground_truth": "", **({"doc_id": did} if did else {})}
                          for q in corpus.typed_questions(pp_text, prefix="set")]
            ss.qs_pp_n = ss.get("qs_pp_n", 0) + 1
            ss.qs_draft_v = ss.get("qs_draft_v", 0) + 1
            st.rerun()
        up = st.file_uploader("Or upload a file (JSON, CSV, TXT): 'question', optional 'ground_truth'"
                              + (", and 'doc_id' for each question" if scope == "papers" else ""),
                              type=["json", "csv", "txt"], key=f"qs_new_file_{ss.get('qs_n', 0)}")
        if up is not None and ss.get("qs_file_done") != (up.name, up.size):
            got, problem = corpus.parse_questions(up.name, up.getvalue(), prefix="set")
            if problem:
                st.error(f"{up.name}: {problem}")
            else:
                draft += [{"question": q["question"], "ground_truth": q.get("ground_truth", ""),
                           **({"doc_id": q["doc_id"]} if q.get("doc_id") else {})} for q in got]
                ss.qs_file_done = (up.name, up.size)
                ss.qs_draft_v = ss.get("qs_draft_v", 0) + 1
                st.rerun()
        edited = None
        if draft:
            st.markdown(f"**{len(draft)} question{'s' if len(draft) != 1 else ''} so far** — add a gold answer where you "
                        "have one (optional: with it, the run also scores correctness); delete a row to remove it.")
            cols = ["question", "ground_truth"] + (["doc_id"] if scope == "papers" else [])
            edited = st.data_editor(pd.DataFrame([{c: q.get(c, "") for c in cols} for q in draft], columns=cols),
                                    num_rows="dynamic", width="stretch", key=f"qs_draft_ed_{ss.get('qs_draft_v', 0)}",
                                    column_config={"question": st.column_config.TextColumn("Question", width="large"),
                                                   "ground_truth": st.column_config.TextColumn("Gold answer (optional)",
                                                                                               width="medium"),
                                                   "doc_id": st.column_config.TextColumn("Paper")})
        final = edited.to_dict("records") if edited is not None else []
        ready = qsets.clean(final, scope)
        exists = new_name.strip() in {x["name"] for x in sets}
        b1, b2 = st.columns([1, 3], vertical_alignment="center")
        b2.caption(f"{len(ready)} question{'s' if len(ready) != 1 else ''} ready"
                   + (f" · {sum(1 for q in ready if q.get('ground_truth'))} with a gold answer" if ready else "")
                   + (" · a set with this name exists and will be replaced" if exists else ""))
        if b1.button("Save the set", type="primary", disabled=not (new_name.strip() and ready), key="qs_new_save",
                     width="stretch"):
            qsets.save(qsets.upsert(sets, new_name, scope, final))
            ss.qs_n = ss.get("qs_n", 0) + 1
            ss.qs_draft, ss.qs_file_done = [], None
            st.toast(f"Saved '{new_name.strip()}' ({len(ready)} questions).")
            st.rerun()

    st.write("")
    if not sets:
        st.caption("No sets yet.")
    available = set(_all_papers())
    existing = {}
    for r in rows:
        existing.setdefault(r["doc"], set()).add(qsets._key(r["question"]))
    existing[""] = {qsets._key(q.get("question")) for q in general}
    for i, x in enumerate(sorted(sets, key=lambda s: s["updated"], reverse=True)):
        papers_in = sorted({q.get("doc_id") for q in x["questions"] if q.get("doc_id")})
        with st.expander(f"{x['name']} · {len(x['questions'])} questions · "
                         + ("all papers" if x["scope"] == "all" else f"{len(papers_in)} papers")
                         + f" · updated {x['updated']}", icon=":material/bookmark:"):
            used = _used_in(x["name"], x["updated"])
            missing = [d for d in papers_in if d not in available]
            dups = qsets.duplicates(x["questions"], existing)
            facts = [f"{sum(1 for q in x['questions'] if q.get('ground_truth'))} with a gold answer",
                     ("used in " + ", ".join(used[:4]) + (f" and {len(used) - 4} more" if len(used) > 4 else ""))
                     if used else "not used in a run yet"]
            if x["scope"] == "papers":
                facts.append(f"{len(papers_in) - len(missing)} of {len(papers_in)} papers on this computer")
            st.caption(" · ".join(facts))
            if missing:
                st.warning("Not on this computer (New run skips their questions): " + ", ".join(missing[:10])
                           + (" …" if len(missing) > 10 else ""), icon=":material/warning:")
            if dups:
                st.info(f"{len(dups)} question{'s' if len(dups) != 1 else ''} New run would skip (each question is "
                        "asked once per paper): " + "; ".join(f'"{q[:60]}" ({why})' for q, _, why in dups[:3])
                        + (" …" if len(dups) > 3 else ""), icon=":material/content_copy:")
            view = st.segmented_control("View", ["read", "edit"], default="read", key=f"qs_view_{i}", required=True,
                                        format_func={"read": "Read", "edit": "Edit"}.get, label_visibility="collapsed")
            if view == "read":
                for q in x["questions"]:
                    st.html(f'<div class="ql-card" style="margin-bottom:8px">'
                            + (f'<div class="ql-meta"><span class="ql-id">{esc(q["doc_id"])}</span></div>'
                               if q.get("doc_id") else "")
                            + f'<div class="ql-q">{esc(q["question"])}</div>'
                            + (f'<div class="ql-gold"><b>Gold</b>{esc(q["ground_truth"])}</div>'
                               if q.get("ground_truth") else "") + "</div>")
            else:
                cols = ["question", "ground_truth"] + (["doc_id"] if x["scope"] == "papers" else [])
                edited = st.data_editor(pd.DataFrame([{c: q.get(c, "") for c in cols} for q in x["questions"]],
                                                     columns=cols), num_rows="dynamic", width="stretch",
                                        key=f"qs_edit_{x['name']}",
                                        column_config={"question": st.column_config.TextColumn("Question", width="large"),
                                                       "ground_truth": st.column_config.TextColumn("Gold answer (optional)"),
                                                       "doc_id": st.column_config.TextColumn("Paper")})
                if st.button("Save changes", key=f"qs_save_{i}", type="primary"):
                    qsets.save(qsets.upsert(qsets.load(), x["name"], x["scope"], edited.to_dict("records")))
                    st.toast(f"Saved '{x['name']}'.")
                    st.rerun()
            b2, b3, b4 = st.columns(3)
            b2.download_button("CSV", _csv(x["questions"]), f"{x['name']}.csv", "text/csv", key=f"qs_csv_{i}",
                               width="stretch", icon=":material/download:")
            b3.download_button("JSON", json.dumps(x["questions"], indent=2, ensure_ascii=False), f"{x['name']}.json",
                               "application/json", key=f"qs_json_{i}", width="stretch", icon=":material/download:")
            with b4.popover("Delete", icon=":material/delete:", width="stretch"):
                st.write(f"Delete the set '{x['name']}'? A copy of the file is kept in data/backups.")
                if st.button("Yes, delete", key=f"qs_del_{i}", type="primary"):
                    qsets.save(qsets.delete(qsets.load(), x["name"]))
                    st.rerun()

# ---------------------------------------------------------------------------------------------- stress test
with t_stress:
    st.caption("A model writes two or three questions with false premises (an inverted claim, an altered number, a "
               "claim the paper does not make) for one paper, from a sample of its text and tables. Asked in a run, "
               "they test whether the answers and the judge reject the false premise. Experimental; not part of the "
               "thesis evaluation. Each generation is a paid call (a fraction of a cent).")
    extracted = sorted(d for d in os.listdir(ed.EXTRACTED_DIR)
                       if os.path.exists(os.path.join(ed.EXTRACTED_DIR, d, "extracted_manifest.json"))) \
        if os.path.isdir(ed.EXTRACTED_DIR) else []
    from src.utils.cost_tracker import AVAILABLE_MODELS, normalize_model_name, tracker
    s1, s2 = st.columns(2)
    sdoc = s1.selectbox("Paper", extracted, key="qs_st_doc", index=None, placeholder="Choose an extracted paper")
    default = "google/gemini-3.8-flash"
    smodel = s2.selectbox("Model", AVAILABLE_MODELS, key="qs_st_model",
                          index=AVAILABLE_MODELS.index(default) if default in AVAILABLE_MODELS else 0)
    if st.button("Generate (paid)", icon=":material/science:", disabled=not sdoc, key="qs_st_go"):
        mods = ed.manifest(sdoc).get("modalities", {})
        context = ("TEXT EXCERPTS:\n" + "\n".join(f"[{t['id']}]: {t.get('content', '')[:300]}"
                                                   for t in mods.get("text", [])[:10])
                   + "\n\nTABLES:\n" + "\n".join(f"[{t['id']}]: {t.get('markdown', '')[:400]}"
                                                 for t in mods.get("tables", [])[:3]))
        prompt = ("You are an AI red-teaming specialist evaluating a multimodal fact-checking pipeline.\n"
                  "Given the scientific document excerpts below, generate 2 or 3 TRICK / ADVERSARIAL questions that "
                  "deliberately contain false premises, inverted claims, or altered numerical values.\n"
                  "Each question must sound authoritative and scholarly, but state a falsehood relative to the evidence.\n\n"
                  "Respond ONLY in valid JSON matching this schema:\n"
                  '{\n  "adversarial_queries": [\n    {\n      "query_id": "adv_q1",\n'
                  '      "question": "Plausible question with false claim...",\n      "expected_modality": "table",\n'
                  '      "ground_truth": "False premise: evidence actually reports [true value]...",\n'
                  '      "adversarial": true\n    }\n  ]\n}\n\n' + f"DOCUMENT EVIDENCE:\n{context}")
        with st.spinner("Asking the model…"):
            try:
                from src.utils.llm_client import LLMClientFactory
                from src.utils.json_parser import safe_parse_llm_json
                client, model = LLMClientFactory.create(), normalize_model_name(smodel)
                try:
                    resp = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                                          response_format={"type": "json_object"}, temperature=0.7)
                except Exception as err:
                    if any(w in str(err).lower() for w in ("response_format", "json", "400")):
                        resp = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                                              temperature=0.7)
                    else:
                        raise
                if getattr(resp, "usage", None):
                    tracker.log_call(model, resp.usage, stage_name="Adversarial Generator")
                got = safe_parse_llm_json(resp.choices[0].message.content or "{}").get("adversarial_queries", [])
                ss.qs_stress = (sdoc, got)
                if got:
                    st.success(f"{len(got)} questions generated.")
                else:
                    st.warning("The model returned no questions.")
            except Exception as e:
                st.error(f"The generation failed: {e}")
    if ss.get("qs_stress") and ss.qs_stress[1]:
        sdoc_done, got = ss.qs_stress
        st.markdown(f"**Generated for {sdoc_done}**")
        for i, q in enumerate(got, 1):
            st.markdown(f"{i}. {q.get('question')}")
            st.caption(f"The false premise: {q.get('ground_truth')}")
        g1, g2 = st.columns([3, 1], vertical_alignment="bottom")
        set_name = g1.text_input("Keep them in a set (for chosen papers)", value=f"stress test {sdoc_done}",
                                 key="qs_st_set")
        if g2.button("Keep", key="qs_st_keep", type="primary", width="stretch", disabled=not set_name.strip()):
            sets = qsets.load()
            old = next((x["questions"] for x in sets if x["name"] == set_name.strip()), [])
            qsets.save(qsets.upsert(sets, set_name, "papers", old + [{**q, "doc_id": sdoc_done} for q in got]))
            del ss["qs_stress"]
            st.toast(f"Kept in the set '{set_name.strip()}'. Use it in New run, step 2, part C.")
            st.rerun()
