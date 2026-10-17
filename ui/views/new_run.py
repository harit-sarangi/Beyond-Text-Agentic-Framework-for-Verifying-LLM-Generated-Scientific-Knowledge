"""New run: choose papers, choose questions, check the settings, start.

Replaces the classic 'Upload & Process' page (all its functions are here: upload, Vectara download,
scope, questions for all papers / one paper, settings, models, forecast, start/pause/stop)."""
import random

import pandas as pd
import streamlit as st

from src import pipeline_core as core
from src.utils.cost_tracker import AVAILABLE_MODELS, normalize_model_name
from src.utils.pipeline_runner import CUSTOM_ADD, CUSTOM_ONLY, compose_doc_queries, pipeline_runner
from ui import corpus, kit
from ui.glossary import GLOSSARY, help_text, short

ss = st.session_state
for key, value in {"nr_selected": [], "nr_upload_report": None, "nr_uploader_n": 0, "nr_qfile_n": 0,
                   "nr_custom_mode": "none", "nr_file_questions": [], "nr_paper_questions": {},
                   "nr_reasoner": core.DEFAULT_REASONER_MODE, "nr_audit": core.DEFAULT_AUDIT_MODE,
                   "nr_judge_budget": core.DEFAULT_JUDGE_TOOL_BUDGET, "nr_retries": core.DEFAULT_MAX_RETRIES,
                   "nr_see": core.DEFAULT_SEE_EVIDENCE, "nr_verbalize": core.DEFAULT_VERBALIZE_FIGURES,
                   "nr_universal": False, "nr_repeat": 0}.items():
    ss.setdefault(key, value)
DEFAULT_MODELS = core.default_models()
for role, model in DEFAULT_MODELS.items():
    ss.setdefault(f"nr_model_{role}", model)


@st.cache_data(ttl=120, show_spinner=False)
def _docs():
    return corpus.scan_documents()


@st.cache_data(ttl=3600, show_spinner=False)
def _catalog():
    return corpus.model_catalog()


@st.cache_data(ttl=120, show_spinner=False)
def _budget():
    return corpus.budget()


@st.cache_data(ttl=600, show_spinner=False)
def _general_questions():
    bank = corpus._load_json("data/benchmark_queries.json", {})
    return bank.get("_universal_queries") or core.DEFAULT_UNIVERSAL_QUERIES


@st.cache_data(ttl=600, show_spinner=False)
def _bank():
    return corpus.full_query_bank()


def _add(ids):
    known = set(ss.nr_selected)
    ss.nr_selected += [i for i in ids if i not in known]


docs = _docs()
general = _general_questions()

kit.header("New run", "Choose the papers, choose the questions, check the settings, and start. "
           "The defaults are the settings used for the thesis results.", eyebrow="Run the framework")
kit.run_banner()

# ================================================================================================
# STEP 1 - DOCUMENTS
# ================================================================================================
with kit.step(1, "Documents", "Add papers from a dataset, your own files, or a search. Everything you add "
                              "from any source goes into one selection, so dataset papers and your own papers can be "
                              "run together."):
    source = st.segmented_control("Where do the papers come from?",
                                  ["From a dataset", "Upload files", "Search all papers"],
                                  default="From a dataset", key="nr_source", required=True)

    if source == "From a dataset":
        counts = {k: sum(1 for d in docs.values() if d.dataset == k) for k in corpus.DATASETS}
        c1, c2 = st.columns([1, 1])
        ds = c1.selectbox("Dataset", [k for k in corpus.DATASETS if counts[k] or k == "vectara"],
                          format_func=lambda k: f"{corpus.DATASETS[k]}  ({counts[k]} on this computer)",
                          help="\n\n".join(f"**{GLOSSARY[k]['term']}**: {GLOSSARY[k]['short']}" for k in corpus.DATASETS))
        how = c2.segmented_control("Which papers", ["A number", "Evaluation set", "Pick by ID"],
                                   default="A number", key="nr_how", required=True)
        pool = sorted(d.doc_id for d in docs.values() if d.dataset == ds)
        chosen = []
        if how == "A number":
            c3, c4 = st.columns([1, 2])
            n = c3.number_input("How many", 1, max(len(pool), 1), min(5, max(len(pool), 1)), key="nr_n")
            order = c4.radio("Order", ["Random (same papers every time)", "First in the list"], horizontal=True,
                             help="Random uses a fixed seed (2026), so the same choice gives the same papers.")
            chosen = random.Random(2026).sample(pool, min(n, len(pool))) if order.startswith("Random") else pool[:n]
        elif how == "Evaluation set":
            evs = corpus.evaluation_set().get(ds, {})
            half = st.segmented_control("Half", ["A", "B"], default="A", key="nr_half", required=True,
                                        help="The pre-registered evaluation set (seed 2026) has two balanced halves.")
            want = evs.get(half, [])
            chosen = [i for i in want if i in docs]
            if want and len(chosen) < len(want):
                st.caption(f"{len(want) - len(chosen)} of {len(want)} papers of this half are not on this computer.")
            if not want:
                st.caption("This dataset is not part of the evaluation set.")
        else:
            chosen = st.multiselect("Papers", pool, key="nr_pick", placeholder="Type to search IDs")
        b1, b2, _ = st.columns([1, 1, 2])
        if b1.button(f"Add {len(chosen)} paper{'s' if len(chosen) != 1 else ''}", type="primary",
                     disabled=not chosen, width="stretch"):
            _add(chosen)
            st.rerun()
        if b2.button("Replace selection", disabled=not chosen, width="stretch"):
            ss.nr_selected = []
            _add(chosen)
            st.rerun()

        if ds == "vectara":
            with st.expander("Download more Vectara papers from arXiv"):
                st.caption("Vectara papers are open arXiv papers and can be downloaded with their questions. "
                           "ORKG and DocBench papers cannot be downloaded here (publisher access / dataset bundle).")
                n_dl = st.number_input("Papers to download", 1, 50, 5, key="nr_dl_n")
                if st.button("Download", key="nr_dl"):
                    with st.status("Downloading from arXiv ...", expanded=True) as status:
                        try:
                            from src.datasets.vectara_adapter import VectaraAdapter
                            ad = VectaraAdapter()
                            ad.load_metadata()
                            new = [d["doc_id"] for d in ad.get_multimodal_documents(min_queries=5) if d["doc_id"] not in docs][:n_dl]
                            got = []
                            for did in new:
                                st.write(f"{did} ...")
                                if ad.download_paper_pdf(did, output_dir="data/raw_inputs/vectara"):
                                    got.append(did)
                            if got:
                                ad.export_benchmark_queries(doc_ids=got)   # merges into the question file
                            _docs.clear()
                            _add(got)
                            status.update(label=f"Downloaded {len(got)} of {len(new)} papers and added them to the selection",
                                          state="complete")
                        except Exception as e:
                            status.update(label=f"Download failed: {str(e)[:200]}", state="error")

    elif source == "Upload files":
        files = st.file_uploader("PDF, Word (.docx) or a ZIP file with PDF/Word files", type=["pdf", "docx", "zip"],
                                 accept_multiple_files=True, key=f"nr_uploader_{ss.nr_uploader_n}",
                                 help="Every file is checked. Files that are not real PDF or Word documents are skipped "
                                      "and listed; the others are kept.")
        if files:
            saved, skipped = corpus.save_uploads([(f.name, f.getvalue()) for f in files])
            ids = [corpus.doc_id_of(p) for p in saved]
            _docs.clear()
            _add(ids)
            ss.nr_upload_report = (ids, skipped)
            ss.nr_uploader_n += 1
            st.rerun()
        if ss.nr_upload_report:
            ids, skipped = ss.nr_upload_report
            if ids:
                st.success(f"{len(ids)} file{'s' if len(ids) != 1 else ''} added to the selection.")
            if skipped:
                st.warning(f"{len(skipped)} file{'s were' if len(skipped) != 1 else ' was'} skipped:")
                st.dataframe(pd.DataFrame(skipped, columns=["File", "Reason"]), hide_index=True, width="stretch")

    else:
        everything = sorted(docs)
        picked = st.multiselect("Search by paper ID", everything, key="nr_search",
                                format_func=lambda i: f"{i}  ·  {corpus.DATASETS[docs[i].dataset]}",
                                placeholder="Type part of an ID, e.g. 2402 or docbench_3")
        if st.button("Add to selection", disabled=not picked, type="primary"):
            _add(picked)
            st.rerun()

    # --- current selection ---------------------------------------------------------------------
    ss.nr_selected = [i for i in ss.nr_selected if i in docs]
    sel = [docs[i] for i in ss.nr_selected]
    st.divider()
    if not sel:
        st.markdown("**No papers selected yet.**")
    else:
        by_ds = pd.Series([corpus.DATASETS[d.dataset] for d in sel]).value_counts()
        st.markdown(f"**{len(sel)} paper{'s' if len(sel) != 1 else ''} selected** — "
                    + ", ".join(f"{k} {v}" for k, v in by_ds.items()))
        table = pd.DataFrame([{"Paper": d.doc_id, "Dataset": corpus.DATASETS[d.dataset],
                               "Dataset questions": str(d.n_benchmark) if d.n_benchmark else "none (general questions)",
                               "Read before": "yes" if d.extracted else "no (first reading adds about a minute)"}
                              for d in sel])
        event = st.dataframe(table, hide_index=True, width="stretch", on_select="rerun",
                             selection_mode="multi-row", key="nr_table", height=min(38 + 35 * len(sel), 320))
        rows = event.selection.rows if event and event.selection else []
        r1, r2, _ = st.columns([1, 1, 2])
        if r1.button(f"Remove {len(rows)} marked" if rows else "Remove marked", disabled=not rows, width="stretch"):
            drop = {table.iloc[r]["Paper"] for r in rows}
            ss.nr_selected = [i for i in ss.nr_selected if i not in drop]
            st.rerun()
        if r2.button("Clear selection", width="stretch"):
            ss.nr_selected = []
            st.rerun()
        st.caption("Click rows to mark them for removal.")


# ================================================================================================
# STEP 2 - QUESTIONS
# ================================================================================================
ss.setdefault("nr_paper_only", [])
ss.setdefault("nr_pq_n", 0)
any_benchmark = any(d.n_benchmark for d in sel)
with kit.step(2, "Questions", "Three kinds of questions, combined per paper. Open a section to change it; "
                              "the full list per paper is shown in step 4."):
    # --- A. standard questions ------------------------------------------------------------------
    with st.expander("A. Standard questions"):
        st.caption(f"Each paper gets its dataset questions if it has any; otherwise the {len(general)} general questions.")
        st.toggle(f"Also ask the {len(general)} general questions on papers that have dataset questions",
                  key="nr_universal", help=help_text("include_universal"), disabled=not any_benchmark)
        if sel and not any_benchmark:
            st.caption("Not applicable: none of the selected papers has dataset questions, so all of them get the "
                       "general questions anyway.")
        st.markdown(f"**The {len(general)} general questions**")
        for q in general:
            st.markdown(f"- {q['question']}")

    # --- B. questions for all selected papers ---------------------------------------------------
    with st.expander("B. Your questions for all selected papers"):
        mode = st.segmented_control("Use", ["none", "add", "only"], key="nr_custom_mode", required=True,
                                    format_func={"none": "None", "add": "Add to the standard questions",
                                                 "only": "Instead of the standard questions"}.get)
        st.caption({"none": "Greyed out: choose 'Add' or 'Instead' to ask your own questions on every paper.",
                    "add": "Every paper gets its standard questions plus the questions below.",
                    "only": "Every paper gets only the questions below: dataset questions and general questions are "
                            "skipped, so there are no gold answers to compare with (reference-free scores only)."}[mode])
        off = mode == "none"
        c1, c2 = st.columns(2)
        c1.text_area("Type questions, one per line", key="nr_typed", height=130, disabled=off,
                     placeholder="What is the main result of the paper?\nWhich dataset is used in the experiments?",
                     help="Click outside the box (or press Ctrl+Enter) to apply what you typed.")
        qf = c2.file_uploader("And/or upload a file (JSON, CSV, TXT)", type=["json", "csv", "txt"],
                              key=f"nr_qfile_{ss.nr_qfile_n}", disabled=off,
                              help="JSON: a list of questions or of {\"question\": ...}. CSV: a 'question' column "
                                   "(optional 'query_id', 'ground_truth'). TXT: one question per line. "
                                   "Typed questions and file questions are both used.")
        if qf is not None and not off:
            qs, problem = corpus.parse_questions(qf.name, qf.getvalue(), prefix="file")
            if problem:
                c2.error(f"{qf.name}: {problem}")
            else:
                ss.nr_file_questions = [q for q in qs if not q.get("doc_id")]
        if ss.nr_file_questions:
            c2.caption(f"{len(ss.nr_file_questions)} questions from the file are used.")
            if c2.button("Remove file questions", disabled=off):
                ss.nr_file_questions = []
                ss.nr_qfile_n += 1
                st.rerun()
        custom_all = [] if off else (corpus.typed_questions(ss.get("nr_typed", ""), prefix="own")
                                     + list(ss.nr_file_questions))
        if not off:
            st.markdown(f"**{len(custom_all)} question{'s' if len(custom_all) != 1 else ''} for every paper**"
                        + (": " + "; ".join(q["question"] for q in custom_all[:4]) + (" ..." if len(custom_all) > 4 else "")
                           if custom_all else ""))
        if mode == "only" and not custom_all:
            st.warning("'Instead of the standard questions' needs at least one question here.")

    # --- C. questions for specific papers -------------------------------------------------------
    with st.expander("C. Questions for specific papers"):
        st.caption("Only the chosen papers get these questions. Pick one paper or several.")
        no_sel = not sel
        c1, c2 = st.columns(2)
        targets = c1.multiselect("Paper(s)", [d.doc_id for d in sel], key="nr_pq_docs", disabled=no_sel,
                                 placeholder="Choose papers" if sel else "Select papers in step 1 first")
        only_these = c1.checkbox("Ask only these questions on these papers (skip all their other questions)",
                                 key="nr_pq_only", disabled=no_sel)
        text = c2.text_area("Question(s), one per line", key=f"nr_pq_text_{ss.nr_pq_n}", height=110, disabled=no_sel)
        if c2.button("Add to the chosen papers", type="primary", disabled=no_sel or not targets or not text.strip()):
            for did in targets:
                lst = ss.nr_paper_questions.setdefault(did, [])
                for q in corpus.typed_questions(text, prefix="target"):
                    lst.append({**q, "query_id": f"target_q{len(lst) + 1}"})
                if only_these and did not in ss.nr_paper_only:
                    ss.nr_paper_only.append(did)
            ss.nr_pq_n += 1          # empties the text box
            st.rerun()
        pf = st.file_uploader("Or upload a file that assigns questions to papers (CSV or JSON with 'doc_id' and 'question')",
                              type=["csv", "json"], key=f"nr_pqfile_{ss.nr_pq_n}", disabled=no_sel,
                              help="CSV columns: doc_id, question (optional query_id, ground_truth). JSON: a list of "
                                   "{\"doc_id\": ..., \"question\": ...}. Rows for papers that are not selected are "
                                   "listed and skipped.")
        if pf is not None and sel:
            qs, problem = corpus.parse_questions(pf.name, pf.getvalue(), prefix="target")
            n_ok, unknown = 0, set()
            for q in qs:
                if q.get("doc_id") in ss.nr_selected:
                    lst = ss.nr_paper_questions.setdefault(q["doc_id"], [])
                    lst.append({**{k: v for k, v in q.items() if k != "doc_id"}, "query_id": f"target_q{len(lst) + 1}"})
                    n_ok += 1
                else:
                    unknown.add(q.get("doc_id") or "(row without doc_id)")
            ss.nr_pq_report = (problem, n_ok, sorted(unknown))
            ss.nr_pq_n += 1
            st.rerun()
        if ss.get("nr_pq_report"):
            problem, n_ok, unknown = ss.nr_pq_report
            if problem:
                st.error(problem)
            if n_ok:
                st.success(f"{n_ok} question{'s' if n_ok != 1 else ''} assigned from the file.")
            if unknown:
                st.warning("Skipped rows for papers that are not selected: " + ", ".join(unknown[:15])
                           + (" ..." if len(unknown) > 15 else ""))

        assigned = [(did, lst) for did, lst in ss.nr_paper_questions.items() if lst and did in ss.nr_selected]
        if assigned:
            st.markdown(f"**{sum(len(l) for _, l in assigned)} question(s) for {len(assigned)} paper(s)**")
        for did, lst in assigned:
            with st.container(border=True):
                h1, h2, h3 = st.columns([3, 2, 1], vertical_alignment="center")
                h1.markdown(f"`{did}`")
                only = h2.checkbox("Only these questions", value=did in ss.nr_paper_only, key=f"nr_only_{did}",
                                   help="On: this paper gets only these questions. Off: they are added to its other questions.")
                if only and did not in ss.nr_paper_only:
                    ss.nr_paper_only.append(did)
                elif not only and did in ss.nr_paper_only:
                    ss.nr_paper_only.remove(did)
                if h3.button("Remove all", key=f"nr_pq_clear_{did}", type="tertiary"):
                    ss.nr_paper_questions[did] = []
                    st.rerun()
                for k, q in enumerate(list(lst)):
                    q1, q2 = st.columns([12, 1], vertical_alignment="center")
                    q1.markdown(q["question"])
                    if q2.button("Remove", key=f"nr_pq_del_{did}_{k}", type="tertiary", help="Remove this question"):
                        lst.pop(k)
                        st.rerun()

# The question plan: exactly what the runner will ask each paper (same function as the runner)
QUERY_SOURCE = {"none": "Default Benchmark Queries (Standard)", "add": CUSTOM_ADD, "only": CUSTOM_ONLY}[mode]
bank = _bank()
plan = {d.doc_id: compose_doc_queries(
            d.doc_id, core.resolve_doc_queries(d.doc_id, bank, general, include_universal_with_benchmark=ss.nr_universal),
            QUERY_SOURCE, custom_all, ss.nr_paper_questions, ss.nr_paper_only)
        for d in sel}
has_gold_judging = any(q.get("judge_correctness") and q.get("ground_truth") for p in plan.values() for q, _ in p)
any_unread = any(not d.extracted for d in sel)


# ================================================================================================
# STEP 3 - SETTINGS AND MODELS
# ================================================================================================
reasoner_labels = {"routed": "Routed — agent for whole-paper and figure questions (default)",
                   "batch": "Batch — all questions in one request", "agentic": "Agentic — every question with the agent",
                   "hybrid": "Hybrid — agent only for 'not found' answers"}
judge_labels = {"agentic": "Agentic judge — one check per answer (default)",
                "llm": "One-shot judge — one check for all answers (original)", "none": "No judge"}
with kit.step(3, "Settings", "Already set to the evaluated defaults. Hover over the (?) for what each setting does."):
    c1, c2 = st.columns(2)
    c1.selectbox("Answering", list(reasoner_labels), format_func=reasoner_labels.get, key="nr_reasoner",
                 help=help_text("answering"))
    c2.selectbox("Judge", list(judge_labels), format_func=judge_labels.get, key="nr_audit", help=help_text("judge"))
    c1.select_slider("Attempts per paper", [1, 2, 3, 4], key="nr_retries", help=help_text("max_retries"),
                     disabled=ss.nr_audit == "none")
    c2.select_slider("Judge searches per answer", [0, 1, 2, 3, 4], key="nr_judge_budget",
                     help=help_text("judge_searches"), disabled=ss.nr_audit != "agentic")
    c1.toggle("Agents see figures and tables", key="nr_see", help=help_text("see_evidence"))
    c2.toggle("Describe figures", key="nr_verbalize", help=help_text("verbalize_figures"))
    c1.selectbox("Repeat number", [0, 1, 2, 3], key="nr_repeat", help=help_text("repeat"),
                 format_func=lambda r: "0 — normal run" if r == 0 else f"{r} — repeat {r} (fresh answers)")

    st.markdown("**Models**")
    st.caption("Any OpenRouter model can be used for any role: pick one or type its ID. Prices are per million "
               "input / output tokens.")
    cat = _catalog()
    need_image = corpus.image_roles(ss.nr_see)
    model_problems = []

    def _fmt(role):
        def f(m):
            info = cat.get(m)
            price = f"  ·  ${info['prompt'] * 1e6:.2f} / ${info['completion'] * 1e6:.2f}" if info else ""
            return f"{m}{'  (default)' if m == DEFAULT_MODELS[role] else ''}{price}"
        return f

    for role in core.MODEL_ROLES:
        used, why = corpus.role_used(role, has_gold_judging, ss.nr_audit, ss.nr_verbalize, any_unread)
        options = list(dict.fromkeys([DEFAULT_MODELS[role], *AVAILABLE_MODELS, ss[f"nr_model_{role}"],
                                      *sorted(m for m in cat if cat[m].get("image") or role not in need_image)]))
        c1, c2 = st.columns([1, 2], vertical_alignment="center")
        c1.markdown(f"**{GLOSSARY[role]['term']}**", help=short(role))
        choice = c2.selectbox(GLOSSARY[role]["term"], options, key=f"nr_model_{role}", label_visibility="collapsed",
                              format_func=_fmt(role), accept_new_options=True, disabled=not used)
        if not used:
            c2.caption(f"Not used in this run: {why}.")
            continue
        info = cat.get(normalize_model_name(choice)) or cat.get(choice)
        if role in need_image and info is not None and not info.get("image"):
            c2.error("This model cannot read images, but this role needs to. Choose another model.")
            model_problems.append(role)
        elif cat and info is None:
            c2.warning("Unknown model ID on OpenRouter — check the spelling; the run fails if it does not exist.")
    if st.button("Reset all models to the defaults"):
        for role, model in DEFAULT_MODELS.items():
            ss[f"nr_model_{role}"] = model
        st.rerun()

models = {role: normalize_model_name(ss[f"nr_model_{role}"]) for role in core.MODEL_ROLES}

# ================================================================================================
# STEP 4 - CHECK AND START
# ================================================================================================
with kit.step(4, "Check and start"):
    factor = corpus.price_factor(models, DEFAULT_MODELS)
    rows, tot_sec, tot_lo, tot_hi, tot_q = [], 0.0, 0.0, 0.0, 0
    for d in sel:
        nq = len(plan[d.doc_id])
        sec, lo, hi = corpus.estimate(d, nq, factor, ss.nr_retries)
        tot_sec, tot_lo, tot_hi, tot_q = tot_sec + sec, tot_lo + lo, tot_hi + hi, tot_q + nq
        rows.append({"Paper": d.doc_id, "Dataset": corpus.DATASETS[d.dataset], "Questions": nq,
                     "Time": corpus.fmt_seconds(sec), "Cost": f"${lo:.3f} – ${hi:.3f}"})
    bud = _budget()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Papers", len(sel))
    m2.metric("Questions", tot_q)
    m3.metric("Estimated cost", f"${(tot_lo + tot_hi) / 2:.2f}", help=help_text("estimate"),
              delta=f"range ${tot_lo:.2f} – ${tot_hi:.2f}", delta_color="off", delta_arrow="off")
    m4.metric("Estimated time", corpus.fmt_seconds(tot_sec) if sel else "–", help=help_text("estimate"))
    if bud.get("left") is not None:
        m5.metric("Budget left this week", f"${bud['left']:.2f}", help=f"OpenRouter key limit. Resets {bud.get('reset')}.")
    else:
        m5.metric("Budget left this week", "unknown", help="The key status could not be read (offline or no key).")
    if rows:
        with st.expander("Cost and time per paper"):
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        SRC = {"standard": "Standard", "all": "Yours, all papers", "paper": "Yours, this paper"}
        plan_rows = [{"Paper": did, "No.": i, "Question": q.get("question", ""), "From": SRC[src],
                      "Dataset": corpus.DATASETS[docs[did].dataset]}
                     for did, p in plan.items() for i, (q, src) in enumerate(p, 1)]
        with st.expander("Questions per paper (exactly what will be asked)"):
            st.caption("Built by the same code the run uses, so this is the final list.")
            pick = st.selectbox("Paper", list(plan), key="nr_plan_doc",
                                format_func=lambda i: f"{i}  ·  {len(plan[i])} questions")
            for i, (q, src) in enumerate(plan.get(pick, []), 1):
                c1, c2 = st.columns([10, 2], vertical_alignment="center")
                c1.markdown(f"{i}. {q.get('question', '')}")
                with c2:
                    kit.badge(SRC[src], {"standard": "na", "all": "info", "paper": "supported"}[src])
            st.download_button("Download all questions (CSV)", pd.DataFrame(plan_rows).to_csv(index=False),
                               file_name="question_plan.csv", mime="text/csv", icon=":material/download:")

    changed = [GLOSSARY[r]["term"] for r in models if models[r] != DEFAULT_MODELS[r]]
    settings_changed = [lbl for key, lbl, dflt in (
        ("nr_reasoner", "answering", core.DEFAULT_REASONER_MODE), ("nr_audit", "judge", core.DEFAULT_AUDIT_MODE),
        ("nr_retries", "attempts", core.DEFAULT_MAX_RETRIES), ("nr_judge_budget", "judge searches", core.DEFAULT_JUDGE_TOOL_BUDGET),
        ("nr_see", "seeing", core.DEFAULT_SEE_EVIDENCE), ("nr_verbalize", "figure descriptions", core.DEFAULT_VERBALIZE_FIGURES),
        ("nr_universal", "general questions", False), ("nr_repeat", "repeat", 0)) if ss[key] != dflt]
    st.caption("Settings: " + ("all defaults." if not (changed or settings_changed)
                               else "changed from default — " + ", ".join(settings_changed + [f"{c} model" for c in changed]) + "."))

    blockers = []
    if not sel:
        blockers.append("Select at least one paper (step 1).")
    if model_problems:
        blockers.append("A model that cannot read images is chosen for an image role (step 3).")
    if mode == "only" and not custom_all:
        blockers.append("'Use only my questions' is chosen but no questions are entered (step 2).")
    if pipeline_runner.is_running():
        blockers.append("Another run is in progress. Wait for it, or stop it on the live run page.")
    for b in blockers:
        st.error(b)
    if not blockers and bud.get("left") is not None and tot_hi > bud["left"]:
        st.warning(f"The estimate (up to ${tot_hi:.2f}) may exceed the budget left this week (${bud['left']:.2f}). "
                   "If the budget runs out, the run stops; finished papers are kept.")

    c1, c2 = st.columns([1, 3], vertical_alignment="center")
    start = c1.button("Start run", type="primary", disabled=bool(blockers), width="stretch",
                      icon=":material/play_arrow:")
    with c2.popover("Command for the terminal", icon=":material/terminal:"):
        flags = [f"--reasoner {ss.nr_reasoner}", f"--audit {ss.nr_audit}", f"--max-retries {ss.nr_retries}",
                 f"--judge-tool-budget {ss.nr_judge_budget}",
                 "--see-evidence" if ss.nr_see else "--no-see-evidence",
                 "--verbalize-figures" if ss.nr_verbalize else "--no-verbalize-figures"]
        if ss.nr_universal:
            flags.append("--include-universal")
        if ss.nr_repeat:
            flags.append(f"--repeat {ss.nr_repeat}")
        flags += [f"{core.MODEL_ROLES[r]['flag']} {models[r]}" for r in models if models[r] != DEFAULT_MODELS[r]]
        ids = " ".join(d.doc_id for d in sel[:60])
        st.code("python evaluate_multi_papers.py " + " ".join(flags) + (f" --doc-ids {ids}" if ids else ""), language="bash")
        st.caption("The same run from the command line." + (" Only the first 60 paper IDs are listed." if len(sel) > 60 else "")
                   + (" Your own questions are not included: save them as a file and add --queries-file." if mode != "none" else ""))

    if start:
        user_q = custom_all if mode != "none" else []
        cfg = {
            "files_to_run": [d.path for d in sel],
            "query_source": {"none": "Default Benchmark Queries (Standard)",
                             "add": "Add Custom Queries (Combine with Benchmark)",
                             "only": "Custom Queries Only (Override Benchmark)"}[mode],
            "user_custom_queries": user_q,
            "paper_specific_queries": {k: v for k, v in ss.nr_paper_questions.items() if k in ss.nr_selected and v},
            "paper_only_questions": [k for k in ss.nr_paper_only if ss.nr_paper_questions.get(k)],
            **models,
            "max_retries": ss.nr_retries, "verbalize_figures": ss.nr_verbalize, "include_universal": ss.nr_universal,
            "audit_mode": ss.nr_audit, "reasoner_mode": ss.nr_reasoner, "judge_tool_budget": ss.nr_judge_budget,
            "see_evidence": ss.nr_see, "repeat": ss.nr_repeat,
        }
        if pipeline_runner.start(cfg):
            st.switch_page("pages/2_pipeline.py")
        else:
            st.error("A run is already in progress.")
