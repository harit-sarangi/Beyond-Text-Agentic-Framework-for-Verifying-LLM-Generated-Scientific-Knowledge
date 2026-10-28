"""New run: choose papers, choose questions, check the settings, start.

Four steps; the step boxes on the left open one step at a time (Back / Next at the bottom of each).
Replaces the classic 'Upload & Process' page (all its functions are here: upload, Vectara download,
scope, questions for all papers / for specific papers, settings, models, forecast, start)."""
import random

import pandas as pd
import streamlit as st

from src import pipeline_core as core
from src.utils.cost_tracker import AVAILABLE_MODELS, normalize_model_name
from src.utils.pipeline_runner import CUSTOM_ADD, CUSTOM_ONLY, compose_doc_queries, pipeline_runner
from ui import corpus, home_data, kit, question_sets as qsets
from ui.glossary import GLOSSARY, help_text, short

ss = st.session_state
DEFAULT_MODELS = core.default_models()
STEPS = {1: "Documents", 2: "Questions", 3: "Settings", 4: "Check and start"}

for key, value in {"nr_step": 1, "nr_table_n": 0, "nr_dl_report": None, "nr_selected": [], "nr_upload_report": None, "nr_uploader_n": 0, "nr_qfile_n": 0,
                   "nr_pq_n": 0, "nr_file_questions": [], "nr_paper_questions": {}, "nr_paper_only": [],
                   "nr_source": "From a dataset", "nr_how": "A number", "nr_half": "A", "nr_n": 5,
                   "nr_order": "Random (same papers every time)", "nr_custom_mode": "none", "nr_typed": "",
                   "nr_universal": False, "nr_reasoner": core.DEFAULT_REASONER_MODE, "nr_audit": core.DEFAULT_AUDIT_MODE,
                   "nr_judge_budget": core.DEFAULT_JUDGE_TOOL_BUDGET, "nr_retries": core.DEFAULT_MAX_RETRIES,
                   "nr_see": core.DEFAULT_SEE_EVIDENCE, "nr_verbalize": core.DEFAULT_VERBALIZE_FIGURES,
                   "nr_repeat": 0, **{f"nr_model_{r}": m for r, m in DEFAULT_MODELS.items()}}.items():
    ss.setdefault(key, value)
# Streamlit forgets the value of a widget that is not shown in a run; only one step is shown at a time,
# so every setting is re-stored on each run to keep it while the user switches steps.
for key in [k for k in list(ss.keys()) if isinstance(k, str) and k.startswith("nr_")
            and not k.startswith(("nr_uploader_", "nr_qfile_", "nr_pqfile_", "nr_table", "nr_go_", "nr_nav_",
                                  "nr_pq_del_", "nr_pq_clear_", "nr_dl", "nr_only_", "nr_universal_na",
                                  "nr_copied_dismiss", "nr_set_all_use", "nr_set_all_save", "nr_set_pp_use",
                                  "nr_set_pp_save"))]:
    ss[key] = ss[key]


@st.cache_data(ttl=600, show_spinner=False)
def _docs():
    """All papers; cleared at once after an upload (one scan takes ~5 s when the app reads D: from WSL)."""
    return corpus.scan_documents()


@st.cache_data(ttl=3600, show_spinner=False)
def _catalog():
    return corpus.model_catalog()


@st.cache_data(ttl=120, show_spinner=False)
def _budget():
    return corpus.budget()


@st.cache_data(ttl=600, show_spinner=False)
def _bank():
    return corpus.full_query_bank()


INLINE_IDS = 60          # longer selections go into a file the command reads (a terminal line stays short)
MD_DOLLAR = "\\$"        # a dollar sign in Markdown text (two of them would start maths formatting)


def _add(ids):
    known = set(ss.nr_selected)
    ss.nr_selected += [i for i in ids if i not in known]


def _go(step):
    ss.nr_step = step


def _reset_models():
    for role, model in DEFAULT_MODELS.items():
        ss[f"nr_model_{role}"] = model


docs = _docs()
bank = _bank()
general = bank.get("_universal_queries") or core.DEFAULT_UNIVERSAL_QUERIES
GENERAL_KEYS = {core.question_key(q.get("question")) for q in general}
cat = _catalog()

# ================================================================================================
# Everything the steps depend on, computed from the stored settings (not from what is on screen)
# ================================================================================================
ss.nr_selected = [i for i in ss.nr_selected if i in docs]
sel = [docs[i] for i in ss.nr_selected]
mode = ss.nr_custom_mode
custom_all = [] if mode == "none" else (corpus.typed_questions(ss.nr_typed, prefix="own") + list(ss.nr_file_questions))
QUERY_SOURCE = {"none": "Default Benchmark Queries (Standard)", "add": CUSTOM_ADD, "only": CUSTOM_ONLY}[mode]
plan, repeats = {}, {}
for d in sel:
    repeats[d.doc_id] = []
    plan[d.doc_id] = compose_doc_queries(
        d.doc_id, core.resolve_doc_queries(d.doc_id, bank, general, include_universal_with_benchmark=ss.nr_universal),
        QUERY_SOURCE, custom_all, ss.nr_paper_questions, ss.nr_paper_only, skipped=repeats[d.doc_id])
n_repeats = sum(len(v) for v in repeats.values())


def repeat_note(source: str):
    """Tells which of your questions are skipped because the paper already gets them."""
    hits = [(did, q, where) for did, lst in repeats.items() for q, src, where in lst if src == source]
    if not hits:
        return
    papers = {did for did, _, _ in hits}
    with st.container(border=True):
        st.markdown(f":material/content_copy: **{len(hits)} repeated question{'s' if len(hits) != 1 else ''} "
                    f"will be skipped** on {len(papers)} paper{'s' if len(papers) != 1 else ''} — each question is "
                    "asked once per paper.")
        for did, q, where in hits[:8]:
            st.caption(f"`{did}`: \"{q.get('question', '')}\" is already in {core.SOURCE_LABEL[where]}.")
        if len(hits) > 8:
            st.caption(f"... and {len(hits) - 8} more (see step 4).")
has_gold_judging = any(q.get("judge_correctness") and q.get("ground_truth") for p in plan.values() for q, _ in p)
any_unread = any(not d.extracted or corpus.figures_to_describe(d) for d in sel)   # figures to describe
models = {role: normalize_model_name(ss[f"nr_model_{role}"]) for role in core.MODEL_ROLES}
need_image = corpus.image_roles(ss.nr_see)
gold_replaced = any(d.dataset in ("docbench", "vectara") for d in sel) and not has_gold_judging
role_state = {r: corpus.role_used(r, has_gold_judging, ss.nr_audit, ss.nr_verbalize, any_unread, gold_replaced)
              for r in core.MODEL_ROLES}


def _info(m):
    return cat.get(m)


model_problems = [r for r in core.MODEL_ROLES if role_state[r][0] and r in need_image
                  and _info(models[r]) is not None and not _info(models[r]).get("image")]
est_settings = {"reasoner": ss.nr_reasoner, "audit": ss.nr_audit, "judge_budget": ss.nr_judge_budget,
                "attempts": ss.nr_retries, "verbalize": ss.nr_verbalize}
estimates = {d.doc_id: corpus.estimate_doc(d, [q for q, _ in plan[d.doc_id]], models, DEFAULT_MODELS, est_settings)
             for d in sel}
tot_q = sum(len(p) for p in plan.values())
tot_sec = sum(e["seconds"] for e in estimates.values())
tot_lo, tot_hi = sum(e["low"] for e in estimates.values()), sum(e["high"] for e in estimates.values())
changed_models = [GLOSSARY[r]["term"] for r in models if models[r] != DEFAULT_MODELS[r]]
changed_settings = [lbl for key, lbl, dflt in (
    ("nr_reasoner", "answering", core.DEFAULT_REASONER_MODE), ("nr_audit", "judge", core.DEFAULT_AUDIT_MODE),
    ("nr_retries", "attempts", core.DEFAULT_MAX_RETRIES), ("nr_judge_budget", "judge searches", core.DEFAULT_JUDGE_TOOL_BUDGET),
    ("nr_see", "seeing", core.DEFAULT_SEE_EVIDENCE), ("nr_verbalize", "figure descriptions", core.DEFAULT_VERBALIZE_FIGURES),
    ("nr_repeat", "repeat", 0)) if ss[key] != dflt]
blockers = []
if not sel:
    blockers.append((1, "Select at least one paper."))
if mode == "only" and not custom_all:
    blockers.append((2, "'Instead of the dataset/general questions' is chosen, but no questions are entered."))
if model_problems:
    blockers.append((3, "A model that cannot read images is chosen for a role that needs images."))
if pipeline_runner.queued():
    blockers.append((4, "A run is already queued: it starts as soon as the stopped run has finished."))
elif pipeline_runner.is_running():
    blockers.append((4, "Another run is in progress. Wait for it, or stop it on the live run page."))

summaries = {
    1: f"{len(sel)} paper{'s' if len(sel) != 1 else ''}" if sel else "none yet",
    2: (f"{tot_q} question{'s' if tot_q != 1 else ''}" + (f", {n_repeats} repeat{'s' if n_repeats != 1 else ''} skipped"
                                                            if n_repeats else "")) if sel else "–",
    3: "defaults" if not (changed_models or changed_settings) else f"{len(changed_models) + len(changed_settings)} changed",
    4: "ready" if not blockers else f"{len(blockers)} to fix",
}

# ================================================================================================
# Layout: step boxes on the left, the open step on the right
# ================================================================================================
kit.header("New run", "Choose the papers, choose the questions, check the settings, and start. "
           "The defaults are the settings used for the thesis results.", eyebrow="Run the framework")
kit.run_banner()
if ss.get("nr_copied_from"):
    c1, c2 = st.columns([6, 1], vertical_alignment="center")
    c1.info(f"Filled in from run {ss.nr_copied_from}: its papers, questions, settings and models. Change what you "
            "need, then start — this becomes a new run.", icon=":material/content_copy:")
    if c2.button("Dismiss", key="nr_copied_dismiss"):
        del ss["nr_copied_from"]
        st.rerun()

nav, main = st.columns([1, 3.3], gap="large")
with nav, kit.card("steps"):
    st.html('<p class="bt-kick">Steps</p>')
    for n, name in STEPS.items():
        flag = any(s == n for s, _ in blockers) and n != 4
        st.button(f"{n}   {name}   ·   {summaries[n]}", key=f"nr_nav_{n}", on_click=_go, args=(n,),
                  type="primary" if ss.nr_step == n else "secondary", width="stretch",
                  icon=":material/error:" if flag else None)
    st.caption(f"{len(sel)} papers · {tot_q} questions" + (f" · about ${(tot_lo + tot_hi) / 2:.2f}" if sel else ""))


def nav_buttons(step):
    st.divider()
    c1, _, c3 = st.columns([1, 2, 1])
    if step > 1:
        c1.button("Back", key=f"nr_go_back_{step}", on_click=_go, args=(step - 1,), icon=":material/arrow_back:",
                  width="stretch")
    if step < 4:
        c3.button(f"Next: {STEPS[step + 1]}", key=f"nr_go_next_{step}", on_click=_go, args=(step + 1,),
                  type="primary", icon=":material/arrow_forward:", icon_position="right", width="stretch")


# ------------------------------------------------------------------------------------------------
# STEP 1 - DOCUMENTS
# ------------------------------------------------------------------------------------------------
def step_documents():
    kit.card_head("Step 1 of 4", "Documents")
    st.caption("Add papers from a dataset, your own files, or a search. Everything you add from any source goes "
               "into one selection, so dataset papers and your own papers can be run together.")
    source = st.segmented_control("Where do the papers come from?", ["From a dataset", "Upload files", "Search all papers"],
                                  key="nr_source", required=True)
    if source == "From a dataset":
        counts = {k: sum(1 for d in docs.values() if d.dataset == k) for k in corpus.DATASETS}
        options = [k for k in corpus.DATASETS if counts[k] or k == "vectara"]
        if ss.get("nr_ds") not in options:
            ss.nr_ds = options[0]
        c1, c2 = st.columns(2)
        ds = c1.selectbox("Dataset", options, key="nr_ds",
                          format_func=lambda k: f"{corpus.DATASETS[k]}  ({counts[k]} on this computer)",
                          help="\n\n".join(f"**{GLOSSARY[k]['term']}**: {GLOSSARY[k]['short']}" for k in corpus.DATASETS))
        how = c2.segmented_control("Which papers", ["A number", "Evaluation set", "Pick by ID"], key="nr_how", required=True)
        pool = sorted(d.doc_id for d in docs.values() if d.dataset == ds)
        chosen = []
        if how == "A number" and pool:
            ss.nr_n = max(1, min(ss.nr_n, len(pool)))
            c3, c4 = st.columns([1, 2])
            n = c3.number_input("How many", 1, len(pool), key="nr_n")
            order = c4.radio("Order", ["Random (same papers every time)", "First in the list"], horizontal=True,
                             key="nr_order", help="Random uses a fixed seed (2026), so the same choice gives the same papers.")
            chosen = random.Random(2026).sample(pool, n) if order.startswith("Random") else pool[:n]
        elif how == "Evaluation set":
            st.caption("The evaluation set is the fixed list of papers for the final thesis runs (decided on Oct 16, "
                       "before any result): 1,162 papers from all four datasets, the 23 development papers left out, "
                       "split into two balanced halves A and B of 581 papers each. Choosing a half adds this "
                       "dataset's part of that half.")
            half = st.segmented_control("Half", ["A", "B"], key="nr_half", required=True)
            want = corpus.evaluation_set().get(ds, {}).get(half, [])
            chosen = [i for i in want if i in docs]
            if want and len(chosen) < len(want):
                st.caption(f"{len(want) - len(chosen)} of {len(want)} papers of this half are not on this computer.")
            if not want:
                st.caption("This dataset is not part of the evaluation set.")
        elif how == "Pick by ID":
            ss.nr_pick = [i for i in ss.get("nr_pick", []) if i in pool]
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
                            _bank.clear()
                            _add(got)
                            ss.nr_dl_report = ("ok", f"Downloaded {len(got)} of {len(new)} papers to data/raw_inputs/vectara "
                                                     f"(questions added to data/benchmark_queries_vectara.json) and added "
                                                     f"them to the selection: {', '.join(got)}")
                        except Exception as e:
                            ss.nr_dl_report = ("error", f"Download failed: {str(e)[:200]}")
                    st.rerun()
                if ss.nr_dl_report:
                    (st.success if ss.nr_dl_report[0] == "ok" else st.error)(ss.nr_dl_report[1])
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
        picked = st.multiselect("Search by paper ID", sorted(docs), key="nr_search",
                                format_func=lambda i: f"{i}  ·  {corpus.DATASETS[docs[i].dataset]}",
                                placeholder="Type part of an ID, e.g. 2402 or docbench_3")
        if st.button("Add to selection", disabled=not picked, type="primary"):
            _add(picked)
            st.rerun()

    st.divider()
    if not sel:
        st.markdown("**No papers selected yet.**")
        return
    by_ds = pd.Series([corpus.DATASETS[d.dataset] for d in sel]).value_counts()
    st.markdown(f"**{len(sel)} paper{'s' if len(sel) != 1 else ''} selected** — "
                + ", ".join(f"{k} {v}" for k, v in by_ds.items()))
    table = pd.DataFrame([{"Paper": d.doc_id, "Dataset": corpus.DATASETS[d.dataset],
                           "Dataset questions": str(d.n_benchmark) if d.n_benchmark else "none (general)",
                           "Read before": "yes" if d.extracted else "no"}
                          for d in sel])
    event = st.dataframe(
        table, hide_index=True, width="stretch", on_select="rerun", selection_mode="multi-row",
        key=f"nr_table_{ss.nr_table_n}", height=min(36 * (len(sel) + 1) + 2, 600),
        column_config={
            "Paper": st.column_config.TextColumn("Paper", width="large", help="Hover a long name to see all of it."),
            "Dataset": st.column_config.TextColumn("Dataset", width="medium"),
            "Dataset questions": st.column_config.TextColumn("Dataset questions", width="small"),
            "Read before": st.column_config.TextColumn("Read before", width="small",
                                                       help="'no': the paper is read first (text, tables, figures); "
                                                            "this adds about a minute and the figure descriptions."),
        })
    rows = event.selection.rows if event and event.selection else []
    r1, r2, _ = st.columns([1, 1, 2])
    if r1.button(f"Remove {len(rows)} marked" if rows else "Remove marked", disabled=not rows, width="stretch"):
        drop = {table.iloc[r]["Paper"] for r in rows}
        ss.nr_selected = [i for i in ss.nr_selected if i not in drop]
        ss.nr_table_n += 1          # a new table: no rows marked any more
        st.rerun()
    if r2.button("Clear selection", width="stretch"):
        ss.nr_selected = []
        ss.nr_table_n += 1
        st.rerun()
    st.caption("Click rows to mark them for removal.")


# ------------------------------------------------------------------------------------------------
# STEP 2 - QUESTIONS
# ------------------------------------------------------------------------------------------------
def step_questions():
    kit.card_head("Step 2 of 4", "Questions")
    st.caption("Three kinds of questions, combined per paper. Parts that do not apply are greyed out. "
               "The exact list per paper is shown in step 4.")
    any_benchmark = any(d.n_benchmark for d in sel)

    st.markdown("**A. Dataset questions and general questions**")
    st.caption(f"A paper from ORKG, DocBench or Vectara gets the questions of its dataset (with gold answers). "
               f"A paper without dataset questions (your own files, Vectara without questions) gets the "
               f"{len(general)} general questions. Nothing else needs to be set for this.")
    if sel:
        groups = {}
        for d in sel:
            n_gen = sum(1 for q, src in plan[d.doc_id] if src == "standard" and core.question_key(q.get("question")) in GENERAL_KEYS)
            n_ds = sum(1 for q, src in plan[d.doc_id] if src == "standard") - n_gen
            what = ", ".join(x for x in (f"{n_ds} dataset questions" if n_ds else "",
                                         f"{n_gen} general questions" if n_gen else "") if x) or "none (replaced in B or C)"
            groups.setdefault((corpus.DATASETS[d.dataset], what), []).append(d.doc_id)
        st.dataframe(pd.DataFrame([{"Papers": ds, "Count": len(ids), "Get from A (per paper)": what}
                                   for (ds, what), ids in groups.items()]),
                     hide_index=True, width="stretch")
    replaced = ss.nr_custom_mode == "only"
    label = f"Also ask the {len(general)} general questions on papers that have dataset questions"
    if replaced or not any_benchmark:
        st.toggle(label, value=False, disabled=True, key="nr_universal_na", help=help_text("include_universal"))
    else:
        st.toggle(label, key="nr_universal", help=help_text("include_universal"))
    if replaced:
        st.caption("Not applicable: in B, 'Instead of the dataset/general questions' is chosen, so none of them "
                   "are asked.")
    elif sel and not any_benchmark:
        st.caption("Not applicable: none of the selected papers has dataset questions, so all of them get the "
                   "general questions anyway.")
    with st.popover(f"Show the {len(general)} general questions"):
        for q in general:
            st.markdown(f"- {q['question']}")

    st.divider()
    st.markdown("**B. Your questions for all selected papers**")
    m = st.segmented_control("Use", ["none", "add", "only"], key="nr_custom_mode", required=True,
                             format_func={"none": "None", "add": "Add to the dataset/general questions",
                                          "only": "Instead of the dataset/general questions"}.get)
    st.caption({"none": "Greyed out: choose 'Add' or 'Instead' to ask your own questions on every paper.",
                "add": "Every paper gets its dataset or general questions (A) plus the questions below.",
                "only": "Every paper gets only the questions below: dataset and general questions are skipped, so "
                        "there are no gold answers to compare with (reference-free scores only)."}[m])
    off = m == "none"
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
            ss.nr_qfile_n += 1
            st.rerun()
    if ss.nr_file_questions:
        c2.caption(f"{len(ss.nr_file_questions)} questions from the file are used.")
        if c2.button("Remove file questions", disabled=off):
            ss.nr_file_questions = []
            st.rerun()
    saved_all = [x for x in qsets.load() if x["scope"] == "all"]

    def _use_set_all():
        chosen = next((x for x in saved_all if x["name"] == ss.get("nr_set_all")), None)
        if chosen:
            ss.nr_file_questions = list(ss.nr_file_questions) + qsets.for_all_papers(chosen)
            if ss.nr_custom_mode == "none":
                ss.nr_custom_mode = "add"

    with st.expander("Saved question sets (Questions page)", icon=":material/bookmarks:"):
        u1, u2 = st.columns([3, 1], vertical_alignment="bottom")
        u1.selectbox("Use a saved set", [x["name"] for x in saved_all], key="nr_set_all",
                     format_func=lambda n: f"{n} · {len(next(x for x in saved_all if x['name'] == n)['questions'])} questions",
                     placeholder="No sets for all papers yet" if not saved_all else "Choose a set", index=None,
                     disabled=not saved_all)
        u2.button("Use it", key="nr_set_all_use", on_click=_use_set_all, disabled=not ss.get("nr_set_all"),
                  width="stretch", help="Adds the set's questions to the questions below (switches B to 'Add').")
        v1, v2 = st.columns([3, 1], vertical_alignment="bottom")
        name = v1.text_input("Save the questions below as a set", key="nr_set_all_name", disabled=not custom_all,
                             placeholder="Name of the set" if custom_all else "Enter or upload questions first")
        if v2.button("Save", key="nr_set_all_save", disabled=not (custom_all and name.strip()), width="stretch"):
            qsets.save(qsets.upsert(qsets.load(), name, "all", custom_all))
            st.toast(f"Saved the set '{name.strip()}' ({len(custom_all)} questions).")
    if not off and custom_all:
        st.markdown(f"**{len(custom_all)} question{'s' if len(custom_all) != 1 else ''} for every paper**")
        with st.container(border=True):
            for i, q in enumerate(custom_all, 1):
                st.markdown(f"{i}. {q['question']}")
        repeat_note("all")
    if m == "only" and not custom_all:
        st.warning("'Instead of the dataset/general questions' needs at least one question here.")

    st.divider()
    st.markdown("**C. Questions for specific papers**")
    st.caption("Only the chosen papers get these questions. Pick one paper or several.")
    ids = [d.doc_id for d in sel]
    ss.nr_pq_docs = [i for i in ss.get("nr_pq_docs", []) if i in ids]
    no_sel = not sel
    c1, c2 = st.columns(2)
    targets = c1.multiselect("Paper(s)", ids, key="nr_pq_docs", disabled=no_sel,
                             placeholder="Choose papers" if sel else "Select papers in step 1 first")
    c1.caption("After adding, each paper's questions are listed below; switch on 'Only these questions' there if a "
               "paper should get nothing else.")
    text = c2.text_area("Question(s), one per line", key=f"nr_pq_text_{ss.nr_pq_n}", height=110, disabled=no_sel)
    if c2.button("Add to the chosen papers", type="primary", disabled=no_sel or not targets or not text.strip()):
        for did in targets:
            lst = ss.nr_paper_questions.setdefault(did, [])
            for q in corpus.typed_questions(text, prefix="target"):
                lst.append({**q, "query_id": f"target_q{len(lst) + 1}"})
        ss.nr_pq_n += 1          # empties the text box
        st.rerun()
    saved_pp = [x for x in qsets.load() if x["scope"] == "papers"]
    with st.expander("Saved question sets for chosen papers (Questions page)", icon=":material/bookmarks:"):
        u1, u2 = st.columns([3, 1], vertical_alignment="bottom")
        pick_pp = u1.selectbox("Use a saved set", [x["name"] for x in saved_pp], key="nr_set_pp", index=None,
                               placeholder="No sets for chosen papers yet" if not saved_pp else "Choose a set",
                               disabled=not saved_pp or no_sel,
                               format_func=lambda n: f"{n} · {len(next(x for x in saved_pp if x['name'] == n)['questions'])} questions")
        if u2.button("Use it", key="nr_set_pp_use", disabled=not pick_pp, width="stretch",
                     help="Each question goes to its paper; papers of the set that are not selected are skipped."):
            chosen = next(x for x in saved_pp if x["name"] == pick_pp)
            got, skipped = qsets.for_papers(chosen, ss.nr_selected)
            for did, qs in got.items():
                lst = ss.nr_paper_questions.setdefault(did, [])
                for q in qs:
                    lst.append({**q, "query_id": f"target_q{len(lst) + 1}"})
            ss.nr_pq_report = (None, sum(len(v) for v in got.values()), skipped)
            st.rerun()
        have_pp = any(ss.nr_paper_questions.get(d) for d in ss.nr_selected)
        v1, v2 = st.columns([3, 1], vertical_alignment="bottom")
        name_pp = v1.text_input("Save the questions of the chosen papers as a set", key="nr_set_pp_name",
                                disabled=not have_pp,
                                placeholder="Name of the set" if have_pp else "Add questions for papers first")
        if v2.button("Save", key="nr_set_pp_save", disabled=not (have_pp and name_pp.strip()), width="stretch"):
            rows = [{**q, "doc_id": d} for d in ss.nr_selected for q in ss.nr_paper_questions.get(d, [])]
            qsets.save(qsets.upsert(qsets.load(), name_pp, "papers", rows))
            st.toast(f"Saved the set '{name_pp.strip()}' ({len(rows)} questions).")
    pf = st.file_uploader("Or upload a file that assigns questions to papers (CSV or JSON with 'doc_id' and 'question')",
                          type=["csv", "json"], key=f"nr_pqfile_{ss.nr_pq_n}", disabled=no_sel,
                          help="CSV columns: doc_id, question (optional query_id, ground_truth). JSON: a list of "
                               "{\"doc_id\": ..., \"question\": ...}. Rows for papers that are not selected are listed "
                               "and skipped.")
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
    repeat_note("paper")
    assigned = [(did, lst) for did, lst in ss.nr_paper_questions.items() if lst and did in ss.nr_selected]
    if assigned:
        st.markdown(f"**{sum(len(l) for _, l in assigned)} question(s) for {len(assigned)} paper(s)**")
    for did, lst in assigned:
        with st.container(border=True):
            h1, h2, h3 = st.columns([3, 2, 1], vertical_alignment="center")
            h1.markdown(f"`{did}`")
            only = h2.checkbox("Only these questions", value=did in ss.nr_paper_only, key=f"nr_only_{did}",
                               help="On: this paper gets only these questions. Off: they are added to its other questions.")
            if only != (did in ss.nr_paper_only):
                if only:
                    ss.nr_paper_only.append(did)
                else:
                    ss.nr_paper_only.remove(did)
                st.rerun()
            if h3.button("Remove all", key=f"nr_pq_clear_{did}", type="tertiary"):
                ss.nr_paper_questions[did] = []
                st.rerun()
            for k, q in enumerate(list(lst)):
                q1, q2 = st.columns([12, 1], vertical_alignment="center")
                q1.markdown(q["question"])
                if q2.button("Remove", key=f"nr_pq_del_{did}_{k}", type="tertiary", help="Remove this question"):
                    lst.pop(k)
                    st.rerun()


# ------------------------------------------------------------------------------------------------
# STEP 3 - SETTINGS AND MODELS
# ------------------------------------------------------------------------------------------------
REASONER_LABELS = {"routed": "Routed — agent for whole-paper and figure questions (default)",
                   "batch": "Batch — all questions in one request", "agentic": "Agentic — every question with the agent",
                   "hybrid": "Hybrid — agent only for 'not found' answers"}
JUDGE_LABELS = {"agentic": "Agentic judge — one check per answer (default)",
                "llm": "One-shot judge — one check for all answers (original)", "none": "No judge"}


def step_settings():
    kit.card_head("Step 3 of 4", "Settings")
    st.caption("Already set to the evaluated defaults. Hover over the (?) for what each setting does.")
    c1, c2 = st.columns(2)
    c1.selectbox("Answering", list(REASONER_LABELS), format_func=REASONER_LABELS.get, key="nr_reasoner",
                 help=help_text("answering"))
    c2.selectbox("Judge", list(JUDGE_LABELS), format_func=JUDGE_LABELS.get, key="nr_audit", help=help_text("judge"))
    c1.select_slider("Attempts per paper", [1, 2, 3, 4], key="nr_retries", help=help_text("max_retries"),
                     disabled=ss.nr_audit == "none")
    c2.select_slider("Judge searches per answer", [0, 1, 2, 3, 4], key="nr_judge_budget",
                     help=help_text("judge_searches"), disabled=ss.nr_audit != "agentic")
    c1.toggle("Agents see figures and tables", key="nr_see", help=help_text("see_evidence"))
    c2.toggle("Describe figures", key="nr_verbalize", help=help_text("verbalize_figures"))
    c1.selectbox("Repeat number", [0, 1, 2, 3], key="nr_repeat", help=help_text("repeat"),
                 format_func=lambda r: "0 — normal run" if r == 0 else f"{r} — repeat {r} (fresh answers)")

    st.divider()
    st.markdown("**Models**")
    st.caption("Any OpenRouter model can be used for any role: pick one or type its ID. Prices are per million "
               "input / output tokens.")

    def fmt(role):
        def f(m):
            info = _info(m)
            price = f"  ·  ${info['prompt'] * 1e6:.2f} / ${info['completion'] * 1e6:.2f}" if info else ""
            return f"{m}{'  (default)' if m == DEFAULT_MODELS[role] else ''}{price}"
        return f

    for role in core.MODEL_ROLES:
        used, why = role_state[role]
        options = list(dict.fromkeys([DEFAULT_MODELS[role], *AVAILABLE_MODELS, ss[f"nr_model_{role}"],
                                      *sorted(m for m in cat if cat[m].get("image") or role not in need_image)]))
        c1, c2 = st.columns([1, 2], vertical_alignment="center")
        c1.markdown(f"**{GLOSSARY[role]['term']}**", help=short(role))
        c2.selectbox(GLOSSARY[role]["term"], options, key=f"nr_model_{role}", label_visibility="collapsed",
                     format_func=fmt(role), accept_new_options=True, disabled=not used)
        if not used:
            c2.caption(f"Not used in this run: {why}.")
        elif role in model_problems:
            c2.error("This model cannot read images, but this role needs to. Choose another model.")
        elif cat and _info(models[role]) is None:
            c2.warning("Unknown model ID on OpenRouter — check the spelling; the run fails if it does not exist.")
    st.button("Reset all models to the defaults", on_click=_reset_models)


# ------------------------------------------------------------------------------------------------
# STEP 4 - CHECK AND START
# ------------------------------------------------------------------------------------------------
SRC = {"dataset": "Dataset", "general": "General", "all": "Yours · all papers", "paper": "Yours · this paper"}
SRC_KIND = {"dataset": "na", "general": "na", "all": "info", "paper": "supported"}


def tag(q, src):
    """'standard' questions are shown as Dataset or General questions."""
    if src != "standard":
        return src
    return "general" if core.question_key(q.get("question")) in GENERAL_KEYS else "dataset"
STAGE_ROLE_OF = corpus.STAGE_ROLE
STAGE_LABEL = {"answering": "Answering", "judge": "Judge", "image_check": "Image check", "cmci": "Conflict check",
               "correctness": "Correctness judge", "figures": "Figure descriptions"}


def step_start():
    kit.card_head("Step 4 of 4", "Check and start")
    # both limits: the key's weekly limit and the monthly cap of the organisation behind the key (as on Home)
    bud = home_data.budget_view(_budget(), home_data.monthly_cap())
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Papers", len(sel))
    m2.metric("Questions", tot_q)
    m3.metric("Estimated cost", f"${(tot_lo + tot_hi) / 2:.2f}", help=help_text("estimate"),
              delta=f"range {MD_DOLLAR}{tot_lo:.2f} – {MD_DOLLAR}{tot_hi:.2f}", delta_color="off", delta_arrow="off")
    m4.metric("Estimated time", corpus.fmt_seconds(tot_sec) if sel else "–", help=help_text("estimate"))
    if bud["ok"] and bud["usable"] is not None:
        parts = [f"weekly limit of the key: {MD_DOLLAR}{bud['week_left']:.2f} left"
                 + (f", resets {bud['week_reset']}" if bud.get("week_reset") else "")
                 if bud["week_left"] is not None else "no weekly limit on the key"]
        if bud["month_left"] is not None:
            parts.append(f"monthly cap of the organisation: {MD_DOLLAR}{bud['month_left']:.2f} left of "
                         f"{MD_DOLLAR}{bud['month_cap']:.2f}" + (f", resets {bud['month_reset']}" if bud.get("month_reset")
                                                                  else ""))
        m5.metric("Budget you can spend now", f"${bud['usable']:.2f}",
                  help="The smaller of the two limits: " + "; ".join(parts) + ". The organisation's own count of the "
                       "month can be slightly higher than the key's.")
    else:
        m5.metric("Budget you can spend now", "unknown" if not bud["ok"] else "no limit",
                  help=bud["text"] if not bud["ok"] else "No spending limit is set on the key.")

    if sel:
        st.markdown("**Questions per paper** — exactly what will be asked (built by the same code the run uses)")
        ss.nr_plan_doc = ss.get("nr_plan_doc") if ss.get("nr_plan_doc") in plan else next(iter(plan))
        pick = st.selectbox("Paper", list(plan), key="nr_plan_doc", label_visibility="collapsed",
                            format_func=lambda i: f"{i}  ·  {corpus.DATASETS[docs[i].dataset]}  ·  {len(plan[i])} questions")
        with st.container(border=True, height=min(60 + 44 * len(plan[pick]), 360)):
            for i, (q, src) in enumerate(plan[pick], 1):
                c1, c2 = st.columns([7, 3], vertical_alignment="center")
                c1.markdown(f"{i}. {q.get('question', '')}")
                with c2:
                    kit.badge(SRC[tag(q, src)], SRC_KIND[tag(q, src)])
        if repeats.get(pick):
            st.caption(f"Skipped on this paper as repeats ({len(repeats[pick])}): "
                       + "; ".join(f"\"{q.get('question', '')}\" (already in {core.SOURCE_LABEL[w]})"
                                   for q, _, w in repeats[pick]))
        plan_rows = [{"Paper": did, "No.": i, "Question": q.get("question", ""), "From": SRC[tag(q, src)],
                      "Dataset": corpus.DATASETS[docs[did].dataset]}
                     for did, p in plan.items() for i, (q, src) in enumerate(p, 1)]
        st.download_button("Download all questions (CSV)", pd.DataFrame(plan_rows).to_csv(index=False),
                           file_name="question_plan.csv", mime="text/csv", icon=":material/download:")

        st.markdown("**Cost and time per paper**")
        rows = [{"Paper": d.doc_id, "Dataset": corpus.DATASETS[d.dataset], "Questions": len(plan[d.doc_id]),
                 "Read before": "yes" if d.extracted else "no",
                 "Time": corpus.fmt_seconds(estimates[d.doc_id]["seconds"]),
                 "Cost (estimate)": f"${estimates[d.doc_id]['mid']:.3f}",
                 "Range": f"${estimates[d.doc_id]['low']:.3f} – ${estimates[d.doc_id]['high']:.3f}"} for d in sel]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=min(38 + 35 * len(rows), 420))
        stage_tot = {k: sum(e["stages"][k] for e in estimates.values()) for k in STAGE_LABEL}
        total = sum(stage_tot.values()) or 1.0
        h1, h2 = st.columns([3, 1], vertical_alignment="bottom")
        h1.markdown("**Where the cost goes**")
        with h2.popover("How is this estimated?", icon=":material/info:", width="stretch"):
            st.markdown(corpus.ESTIMATE_EXPLANATION)
        st.dataframe(
            pd.DataFrame([{"Stage": label, "Model": models[STAGE_ROLE_OF[k]] if role_state[STAGE_ROLE_OF[k]][0] else "not used",
                           "Cost": stage_tot[k], "Share": stage_tot[k] / total} for k, label in STAGE_LABEL.items()]),
            hide_index=True, width="stretch",
            column_config={"Cost": st.column_config.NumberColumn("Cost", format="$%.3f", width="small"),
                           "Share": st.column_config.ProgressColumn("Share", format="percent", min_value=0, max_value=1)})

    st.caption("Settings: " + ("all defaults." if not (changed_models or changed_settings)
                               else "changed from default — " + ", ".join(changed_settings + [f"{c} model" for c in changed_models]) + "."))
    for step_no, msg in blockers:
        c1, c2 = st.columns([5, 1], vertical_alignment="center")
        c1.error(msg)
        if step_no != 4:
            c2.button(f"Go to step {step_no}", key=f"nr_go_fix_{step_no}", on_click=_go, args=(step_no,), width="stretch")
    usable = bud.get("usable") if bud["ok"] else None
    limit = "monthly cap" if bud.get("binding") == "month" else "weekly limit"
    when = (bud.get("month_reset") if bud.get("binding") == "month" else bud.get("week_reset")) or "the next reset"
    if not blockers and usable is not None and usable <= 0:
        st.error(f"No budget left: the {limit} is used up until {when}. Paid calls fail, so the run stops at the first "
                 "one; papers whose answers are all stored from earlier runs still finish (free).",
                 icon=":material/block:")
    elif not blockers and usable is not None and (bud.get("low") or tot_hi > usable):
        st.warning(f"Only {MD_DOLLAR}{usable:.2f} can be spent now (the {limit}, until {when}); the estimate is up to "
                   f"{MD_DOLLAR}{tot_hi:.2f}. If the budget runs out, the run stops; finished papers are kept and the "
                   "same run continues after the reset.", icon=":material/warning:")

    kit.models_status_caption()
    c1, c2 = st.columns([1, 2], vertical_alignment="center")
    start = c1.button("Start run", type="primary", disabled=bool(blockers), width="stretch", icon=":material/play_arrow:")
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
        plan_path = corpus.save_question_plan(mode, custom_all, {k: v for k, v in ss.nr_paper_questions.items()
                                                                 if k in ss.nr_selected and v},
                                              [k for k in ss.nr_paper_only if ss.nr_paper_questions.get(k)])
        if plan_path:
            flags.append(f"--question-plan {plan_path}")
        sel_path = corpus.save_selection([d.doc_id for d in sel]) if len(sel) > INLINE_IDS else None
        ids = f"$(cat {sel_path})" if sel_path else " ".join(d.doc_id for d in sel)
        st.code("python evaluate_multi_papers.py " + " ".join(flags) + (f" --doc-ids {ids}" if ids else ""), language="bash")
        st.caption("The same run from the command line (WSL / Linux shell)."
                   + (f" All {len(sel)} selected paper IDs are saved in {sel_path}, one per line; the shell reads them "
                      "into --doc-ids, so the command runs exactly this selection." if sel_path else "")
                   + (f" Your own questions are saved in {plan_path} and asked exactly as in the UI." if plan_path else ""))
    if start:
        cfg = {
            "files_to_run": [d.path for d in sel],
            "query_source": QUERY_SOURCE,
            "user_custom_queries": custom_all,
            "paper_specific_queries": {k: v for k, v in ss.nr_paper_questions.items() if k in ss.nr_selected and v},
            "paper_only_questions": [k for k in ss.nr_paper_only if ss.nr_paper_questions.get(k)],
            **models,
            "max_retries": ss.nr_retries, "verbalize_figures": ss.nr_verbalize, "include_universal": ss.nr_universal,
            "audit_mode": ss.nr_audit, "reasoner_mode": ss.nr_reasoner, "judge_tool_budget": ss.nr_judge_budget,
            "see_evidence": ss.nr_see, "repeat": ss.nr_repeat,
        }
        stopping = pipeline_runner.get_status().get("should_stop") and pipeline_runner._thread is not None             and pipeline_runner._thread.is_alive()
        if pipeline_runner.start(cfg):
            if stopping:
                st.toast("Queued: the run starts as soon as the stopped run has finished.")
            st.switch_page("views/live_run.py")
        else:
            st.error("A run is already in progress.")


with main, kit.card("step"):
    {1: step_documents, 2: step_questions, 3: step_settings, 4: step_start}[ss.nr_step]()
    nav_buttons(ss.nr_step)
