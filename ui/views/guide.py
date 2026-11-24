"""Guide: About (what the tool is, how a paper is processed, datasets, measures, models, the three ways to run it,
where the files are, and the thesis it belongs to) and the Glossary (every term the pages use, with the same words
as the info icons, ui/glossary.py; how a measure works, an example, where it appears). No personal details."""
import html
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st

from src import pipeline_core as core
from ui import kit, results_data as rd
from ui.glossary import GLOSSARY, WHERE

esc = lambda x: html.escape(str(x))
kit.header("Guide", "What this tool is, how it works, and every term its pages use.", eyebrow="Read me")

st.html("""<style>
.gd-brand { display: flex; align-items: center; gap: 22px; margin: 10px 0 18px 0; flex-wrap: wrap; }
.gd-name { font-family: 'Source Serif 4', serif; font-weight: 600; font-size: clamp(2.4rem, 4.6vw, 3.4rem);
  letter-spacing: -0.02em; line-height: 1; }
.gd-p { font-size: 15px; line-height: 1.7; max-width: 860px; }
.gd-steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 6px 0 4px 0; }
.gd-steps > div { border: 1px solid color-mix(in srgb, currentColor 13%, transparent); border-radius: 12px; padding: 12px 14px; }
.gd-steps .n { font-family: 'IBM Plex Mono', monospace; font-size: 12px; opacity: .55; }
.gd-steps .t { font-family: 'Source Serif 4', serif; font-size: 1.15rem; font-weight: 600; margin: 2px 0 4px 0; }
.gd-steps .d { font-size: 13.5px; line-height: 1.5; opacity: .8; }
.gd-dl { display: grid; grid-template-columns: 200px 1fr; gap: 8px 18px; font-size: 14.5px; line-height: 1.55; max-width: 980px; margin: 0; }
.gd-dl > dt { font-weight: 600; } .gd-dl > dd { margin: 0; }
.gd-mono { font-family: 'IBM Plex Mono', monospace; font-size: 13px; padding: 1px 6px; border-radius: 4px;
  background: color-mix(in srgb, currentColor 9%, transparent); }
.gd-code { font-family: 'IBM Plex Mono', monospace; font-size: 13px; padding: 10px 14px; border-radius: 8px; white-space: pre-wrap;
  background: color-mix(in srgb, currentColor 6%, transparent); margin: 6px 0 10px 0; }
.gd-term { display: grid; grid-template-columns: 260px 1fr; gap: 6px 22px; padding: 14px 0;
  border-top: 1px solid color-mix(in srgb, currentColor 10%, transparent); }
.gd-term .t { font-family: 'Source Serif 4', serif; font-size: 1.1rem; font-weight: 600; }
.gd-term .s { font-size: 14.5px; line-height: 1.6; }
.gd-term .l { font-size: 13.5px; line-height: 1.6; opacity: .78; margin-top: 4px; }
.gd-term .e { font-size: 13.5px; line-height: 1.55; margin-top: 6px; padding-left: 10px;
  border-left: 3px solid color-mix(in srgb, currentColor 22%, transparent); }
.gd-term .e b { font-size: 11px; letter-spacing: .07em; text-transform: uppercase; opacity: .6; margin-right: 6px; }
.gd-group { margin: 30px 0 2px 0; }
.gd-group .k { font-family: 'IBM Plex Mono', monospace; font-size: 11.5px; letter-spacing: .12em; text-transform: uppercase; opacity: .55; }
.gd-group .h { font-family: 'Source Serif 4', serif; font-size: 1.5rem; font-weight: 600; }
@media (max-width: 900px) { .gd-steps, .gd-dl, .gd-term { grid-template-columns: 1fr; } }
</style>""")

t_about, t_terms = st.tabs(["About", f"Glossary · {len(GLOSSARY)} terms"])

# ---------------------------------------------------------------------------------------------- about
with t_about:
    with kit.card("gd_what"):
        st.html('<p class="bt-kick">What it is</p><div class="gd-brand">' + kit.logo_html("clamp(52px, 6vw, 76px)")
                + '<span class="gd-name">Beyond Text</span></div>')
        st.html('<div class="gd-p">A tool that answers questions about scientific papers and checks the answers. Every '
                'sentence of an answer cites the piece of the paper it rests on: a text block, a table or a figure, each '
                'with its own ID. A second model checks every claim against what it cites before the answer is final, '
                'and the evaluation measures how often the answers are right, how well their evidence supports them, '
                'and where the paper\'s text, tables and figures disagree with each other. Papers are read as they '
                'are, including their tables and figures: beyond the text.</div>')
    st.write("")
    with kit.card("gd_how"):
        kit.card_head("How it works", "Four stages from a paper to a checked answer")
        steps = [("Extraction", "The paper becomes text blocks, tables and figures with IDs, pages and positions; a "
                                "vision model describes each figure once."),
                 ("Answering", "Most questions in one prompt; questions about the whole paper or a figure go to an agent "
                               "that can search the paper and look at pages. Every sentence cites its evidence."),
                 ("Judge", "A second model checks every claim against its evidence and the images of cited figures and "
                           "tables; a rejected answer is rewritten and checked again."),
                 ("Evaluation", "Correct (with a gold answer), faithfulness and citation quality (any paper), CMCI "
                                "(text–table–figure conflicts), declines, cost.")]
        st.html('<div class="gd-steps">' + "".join(
            f'<div><div class="n">0{i}</div><div class="t">{t}</div><div class="d">{d}</div></div>'
            for i, (t, d) in enumerate(steps, 1)) + "</div>")
    st.write("")
    c1, c2 = st.columns(2, gap="large")
    with c1, kit.card("gd_data"):
        kit.card_head("What it is tested on", "Datasets")
        st.html('<dl class="gd-dl">' + "".join(
            f'<dt>{esc(GLOSSARY[k]["term"])}</dt><dd>{esc(GLOSSARY[k]["short"])}</dd>'
            for k in ("orkg", "docbench", "vectara", "vectara_noq", "own")) +
            '<dt>Test sets</dt><dd>QASPER, SPIQA and MMLongBench-Doc, 10 documents each: does the system work on data '
            'it was not built with?</dd></dl>')
    with c2, kit.card("gd_models"):
        kit.card_head("Who does what", "Models (the defaults)")
        models = core.default_models()
        st.html('<dl class="gd-dl">' + "".join(
            f'<dt>{esc(label)}</dt><dd><span class="gd-mono">{esc(models.get(role, "–"))}</span></dd>'
            for role, label in rd.ROLE_LABEL) +
            '<dt>On this computer</dt><dd>an NLI model (DeBERTa-v3) and sentence embeddings (MiniLM) for the '
            'measures</dd></dl>')
        st.caption("Every model can be changed under New run, step 3. The models come from four companies, so no "
                   "model checks the work of its own family.")
    st.write("")
    with kit.card("gd_run"):
        kit.card_head("Three ways to run it", "This app, the command line, an MCP client")
        st.html('<dl class="gd-dl"><dt>This app</dt><dd>New run: choose papers, questions and settings, check the cost '
                'estimate, start; follow it under Live run; read it under Results.</dd>'
                '<dt>Command line</dt><dd>For long runs. The same settings as New run, as options (the app shows the '
                'exact command under New run, step 4, "Command for the terminal"):'
                '<div class="gd-code">python evaluate_multi_papers.py --corpus-dir data/raw_inputs/&lt;folder&gt; '
                '--run-id &lt;name&gt;</div>Running the same command again continues a stopped run; finished papers are '
                'reused.</dd>'
                '<dt>MCP client</dt><dd>Two servers for any client that speaks the Model Context Protocol (for example '
                'an AI assistant): a data server, free and read-only (papers, evidence, checking citations), and a '
                'pipeline server that runs the stages and costs money (extract, answer, verify, evaluate). Configured in '
                '<span class="gd-mono">mcp_servers/config.json</span>.</dd></dl>')
        st.caption("All three write the same run folder, so every run appears here under Results, whichever way it was "
                   "started.")
    st.write("")
    c1, c2 = st.columns(2, gap="large")
    with c1, kit.card("gd_files"):
        kit.card_head("Where things are", "Files")
        st.html('<dl class="gd-dl">'
                '<dt>Papers</dt><dd><span class="gd-mono">data/raw_inputs</span></dd>'
                '<dt>Extraction</dt><dd><span class="gd-mono">data/extracted_modalities</span>, one folder per paper</dd>'
                '<dt>Runs</dt><dd><span class="gd-mono">reports/Stage_2_Reports</span>, one folder per run</dd>'
                '<dt>Your question sets</dt><dd><span class="gd-mono">data/question_sets.json</span></dd>'
                '<dt>Cost and budget</dt><dd>stored answers are reused for free; a run stops when a spending limit is '
                'reached and continues after the reset</dd></dl>')
    with c2, kit.card("gd_thesis"):
        kit.card_head("The thesis", "Credits")
        st.html('<dl class="gd-dl">'
                '<dt>Thesis</dt><dd>Beyond Text: An Agentic Framework for Verifying LLM-Generated Scientific Knowledge '
                'Using Multimodal Evidence (Master\'s thesis, 2026)</dd>'
                '<dt>Author</dt><dd>Harit Sarangi</dd>'
                '<dt>Institution</dt><dd>Faculty of Electrical Engineering and Computer Science, Leibniz Universität '
                'Hannover, with the TIB – Leibniz Information Centre for Science and Technology</dd>'
                '<dt>Supervisor</dt><dd>Zahra Amirmahani</dd>'
                '<dt>Examiners</dt><dd>Prof. Dr. Sören Auer, Dr. Oliver Karras</dd>'
                '<dt>AI assistance</dt><dd>Claude (Anthropic) and Gemini (Google) assisted with content creation and '
                'implementation; all of it was checked by the author.</dd>'
                '<dt>Data</dt><dd>ORKG EmpiRE, DocBench, Vectara open RAG benchmark; QASPER, SPIQA, MMLongBench-Doc for '
                'the test sets. Fonts: IBM Plex Sans and Mono, Source Serif 4 (SIL Open Font License).</dd></dl>')

# ---------------------------------------------------------------------------------------------- glossary
with t_terms:
    MODELS = {"vision_model", "reasoning_model", "auditor_model", "answer_judge_model", "visual_support_model", "cmci_model"}
    DATASETS = {"orkg", "docbench", "vectara", "vectara_noq", "own"}
    ORDER = ["How a paper is processed", "Evidence", "Reading the numbers", "Measure families", "Reference-based",
             "Reference-free", "Abstention", "CMCI outcomes", "Comparing runs", "How the system worked",
             "Judge verdicts", "Run states", "Reference-based · baselines", "Reference-free · baselines", "Cost",
             "Run settings", "Models", "Datasets"]

    def group_of(key, entry):
        if entry.get("group"):
            return entry["group"]
        return "Models" if key in MODELS else ("Datasets" if key in DATASETS else "Run settings")

    st.caption("The same words as the info icons on every page. Search, or read a group from top to bottom.")
    f1, f2 = st.columns([2, 1])
    find = f1.text_input("Find a term", placeholder="e.g. faithfulness, CMCI, judge, cache",
                         label_visibility="collapsed").strip().lower()
    groups = {}
    for key, e in GLOSSARY.items():
        text = " ".join([e.get("term", ""), e.get("short", ""), e.get("long", ""), e.get("example", "")]).lower()
        if not find or find in text:
            groups.setdefault(group_of(key, e), []).append(e)
    ordered = sorted(groups, key=lambda x: ORDER.index(x) if x in ORDER else len(ORDER))
    jump = f2.selectbox("Group", [None] + ordered, format_func=lambda g: "All groups" if g is None else g,
                        label_visibility="collapsed")
    if not groups:
        st.info("No term matches.", icon=":material/search_off:")
    for g in ordered:
        if jump and g != jump:
            continue
        st.html(f'<div class="gd-group"><div class="k">{esc(WHERE.get(g, ""))}</div><div class="h">{esc(g)}</div></div>'
                + "".join(
                    f'<div class="gd-term"><div class="t">{esc(e["term"])}</div><div><div class="s">{esc(e.get("short", ""))}</div>'
                    + (f'<div class="l">{esc(e["long"])}</div>' if e.get("long") else "")
                    + (f'<div class="e"><b>Example</b>{esc(e["example"])}</div>' if e.get("example") else "")
                    + "</div></div>" for e in groups[g]))
