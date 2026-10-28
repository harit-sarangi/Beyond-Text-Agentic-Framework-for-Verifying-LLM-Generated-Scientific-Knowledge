"""Questions: the question library. The dataset questions (ORKG EmpiRE, DocBench, Vectara) with their gold answers
and the general questions, both fixed for the thesis and read-only here; your question sets, kept between runs and
used in New run (step 2, parts B and C); and the stress-test generator (paid) that writes questions with false
premises into a set. Replaces the classic 'Benchmark Query Bank & Stress-Testing' page (ui/old_pages/6_query_bank.py):
its editor changed data/benchmark_queries.json directly, which holds the general questions of the thesis runs; that
file is now shown, not edited, and everything editable lives in the sets."""
import html
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import streamlit as st

from src import pipeline_core as core
from ui import corpus, evidence_data as ed, kit, question_sets as qsets, results_data as rd

ss = st.session_state
esc = lambda x: html.escape(str(x))

kit.header("Questions", "Every question the system can ask: the dataset questions with their gold answers, the general "
           "questions, and your own question sets for New run.", eyebrow="The question library")
kit.run_banner()


@st.cache_data(ttl=300, show_spinner=False)
def _banks():
    return corpus.question_banks()


@st.cache_data(ttl=300, show_spinner=False)
def _general():
    bank = corpus._load_json("data/benchmark_queries.json", {})
    return bank.get("_universal_queries") or core.DEFAULT_UNIVERSAL_QUERIES


@st.cache_data(ttl=300, show_spinner=False)
def _all_papers():
    """Every paper on this computer (data/raw_inputs) and every extracted paper."""
    found = set(corpus.scan_documents())
    if os.path.isdir(ed.EXTRACTED_DIR):
        found |= {d for d in os.listdir(ed.EXTRACTED_DIR)
                  if os.path.exists(os.path.join(ed.EXTRACTED_DIR, d, "extracted_manifest.json"))}
    return sorted(found)


def _csv(rows):
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


banks, general = _banks(), _general()
t_data, t_gen, t_sets, t_stress = st.tabs([
    f"Dataset questions · {sum(len(q) for b in banks.values() for q in b.values()):,}",
    f"General questions · {len(general)}", f"Your question sets · {len(qsets.load())}", "Stress-test questions"])

# ---------------------------------------------------------------------------------------------- dataset questions
with t_data:
    st.caption("The questions of the three datasets, with their gold answers. They are fixed for the thesis "
               "(the evaluation set of Oct 16) and cannot be changed here. A paper of a dataset gets its questions "
               "automatically in New run.")
    c1, c2 = st.columns([1, 2], gap="large")
    ds = c1.selectbox("Dataset", list(banks), format_func=lambda k: f"{rd.label_of(k)} · {len(banks[k]):,} papers",
                      key="qs_ds")
    papers = sorted(banks[ds])
    doc = c2.selectbox("Paper", papers, key=f"qs_doc_{ds}",
                       format_func=lambda d: f"{d} · {len(banks[ds][d])} questions")
    rows = [{"Question": q.get("question", ""), "Gold answer": q.get("ground_truth") or q.get("answer") or "",
             "Type": q.get("question_type") or q.get("docbench_type") or q.get("type")
             or (str(q.get("query_id", "")).split("_")[-1] if ds == "orkg" else ""),
             "ID": q.get("query_id", "")} for q in banks[ds].get(doc, [])]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Question": st.column_config.TextColumn(width="large"),
                                "Gold answer": st.column_config.TextColumn(width="large")})
    d1, d2, d3 = st.columns(3)
    d1.download_button("This paper's questions (CSV)", _csv(rows), f"{doc}_questions.csv", "text/csv",
                       width="stretch", icon=":material/download:")
    all_rows = [{"doc_id": d, "query_id": q.get("query_id", ""), "question": q.get("question", ""),
                 "ground_truth": q.get("ground_truth") or ""} for d, qs in banks[ds].items() for q in qs]
    d2.download_button(f"All {rd.label_of(ds)} questions (CSV)", _csv(all_rows), f"{ds}_questions.csv",
                       "text/csv", width="stretch", icon=":material/download:")
    if d3.button("Open this paper in Evidence", icon=":material/plagiarism:", key="qs_to_ev", width="stretch"):
        ss.ev_open = doc
        st.switch_page("views/evidence.py")

# ---------------------------------------------------------------------------------------------- general questions
with t_gen:
    st.caption("Asked on papers without dataset questions (and, if switched on in New run, on the others too). "
               "Fixed by the analysis plan (general questions v2) and read-only here, because every run uses them; "
               "they are stored in data/benchmark_queries.json.")
    st.dataframe(pd.DataFrame([{"Question": q.get("question", ""), "Evidence it expects": q.get("expected_modality", ""),
                                "Answered by": "the agent" if q.get("route") == "agent" else "the batch prompt",
                                "ID": q.get("query_id", "")} for q in general]),
                 hide_index=True, width="stretch", column_config={"Question": st.column_config.TextColumn(width="large")})

# ---------------------------------------------------------------------------------------------- your sets
with t_sets:
    sets = qsets.load()
    st.caption("Questions you keep between runs. In New run (step 2), a set for all papers is used in part B, a set "
               "for chosen papers in part C; New run can also save the questions you typed there as a set.")
    with kit.card("qs_new"):
        kit.card_head("New set", "Create a set")
        n1, n2 = st.columns([2, 1], gap="large")
        new_name = n1.text_input("Name", key="qs_new_name", placeholder="for example: MCP case study")
        scope = n2.segmented_control("For", ["all", "papers"], default="all", key="qs_new_scope", required=True,
                                     format_func={"all": "all papers", "papers": "chosen papers"}.get)
        draft = ss.setdefault("qs_draft", [])           # questions for chosen papers, collected before saving
        typed = ""
        if scope == "all":
            typed = st.text_area("Questions, one per line", key=f"qs_new_text_{ss.get('qs_n', 0)}", height=110)
        else:
            p1, p2 = st.columns([1, 1.4], gap="large")
            targets = p1.multiselect("Paper(s)", _all_papers(), key=f"qs_pp_docs_{ss.get('qs_n', 0)}",
                                     placeholder="Choose one or more papers")
            pp_text = p2.text_area("Question(s) for these papers, one per line", height=110,
                                   key=f"qs_pp_text_{ss.get('qs_pp_n', 0)}")
            if p2.button("Add to the set", key="qs_pp_add", disabled=not (targets and pp_text.strip()),
                         icon=":material/add:"):
                for did in targets:
                    draft += [{"question": q["question"], "doc_id": did}
                              for q in corpus.typed_questions(pp_text, prefix="set")]
                ss.qs_pp_n = ss.get("qs_pp_n", 0) + 1            # empties the box; the papers stay chosen
                st.rerun()
            p1.caption("Repeat for other papers as often as needed; the questions collect below.")
        up = st.file_uploader("Or upload a file (JSON, CSV, TXT): 'question', optional 'ground_truth'"
                              + (", and 'doc_id' for each question" if scope == "papers" else ""),
                              type=["json", "csv", "txt"], key=f"qs_new_file_{ss.get('qs_n', 0)}")
        qs_new, problem = [], None
        if up is not None:
            qs_new, problem = corpus.parse_questions(up.name, up.getvalue(), prefix="set")
        if typed.strip():
            qs_new = corpus.typed_questions(typed, prefix="set") + list(qs_new)
        if scope == "papers":
            qs_new = list(draft) + list(qs_new)
            if draft:
                st.markdown(f"**{len(draft)} question{'s' if len(draft) != 1 else ''} added so far**")
                for i, q in enumerate(draft):
                    r1, r2 = st.columns([12, 1], vertical_alignment="center")
                    r1.html(f'<span style="font-family:\'IBM Plex Mono\',monospace;font-size:12px;opacity:.7">'
                            f'{esc(q["doc_id"])}</span> &nbsp; {esc(q["question"])}')
                    if r2.button("", icon=":material/close:", key=f"qs_pp_del_{i}", help="Remove this question"):
                        draft.pop(i)
                        st.rerun()
        if problem:
            st.error(f"{up.name}: {problem}")
        exists = new_name.strip() in {x["name"] for x in sets}
        ready = qsets.clean(qs_new, scope)
        st.caption(f"{len(ready)} question{'s' if len(ready) != 1 else ''} ready"
                   + (" · a set with this name exists and will be replaced" if exists else ""))
        if st.button("Save the set", type="primary", disabled=not (new_name.strip() and ready), key="qs_new_save"):
            qsets.save(qsets.upsert(sets, new_name, scope, qs_new))
            ss.qs_n = ss.get("qs_n", 0) + 1                    # empties the form
            ss.qs_draft = []
            st.toast(f"Saved '{new_name.strip()}' ({len(ready)} questions).")
            st.rerun()

    st.write("")
    if not sets:
        st.caption("No sets yet.")
    for i, x in enumerate(sorted(sets, key=lambda s: s["updated"], reverse=True)):
        papers_in = sorted({q.get("doc_id") for q in x["questions"] if q.get("doc_id")})
        with st.expander(f"{x['name']} · {len(x['questions'])} questions · "
                         + ("all papers" if x["scope"] == "all" else f"{len(papers_in)} papers")
                         + f" · updated {x['updated']}", icon=":material/bookmark:"):
            cols = ["question", "ground_truth"] + (["doc_id"] if x["scope"] == "papers" else [])
            edited = st.data_editor(pd.DataFrame([{c: q.get(c, "") for c in cols} for q in x["questions"]], columns=cols),
                                    num_rows="dynamic", width="stretch", key=f"qs_edit_{x['name']}",
                                    column_config={"question": st.column_config.TextColumn("Question", width="large"),
                                                   "ground_truth": st.column_config.TextColumn("Gold answer (optional)"),
                                                   "doc_id": st.column_config.TextColumn("Paper")})
            b1, b2, b3, b4 = st.columns(4)
            if b1.button("Save changes", key=f"qs_save_{i}", type="primary", width="stretch"):
                qsets.save(qsets.upsert(qsets.load(), x["name"], x["scope"], edited.to_dict("records")))
                st.toast(f"Saved '{x['name']}'.")
                st.rerun()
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
