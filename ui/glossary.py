"""Plain-language explanations used by every info icon in the UI and by the glossary page.

One place for every explanation, so the same term is never explained two different ways.
Each entry: short = one line for tooltips; long = a few sentences for the glossary page."""

GLOSSARY = {
    # --- Run settings -------------------------------------------------------------------------
    "answering": {
        "term": "Answering mode",
        "short": "How the AI answers the questions about a paper.",
        "long": "Batch: all questions in one request (fast, cheap). Routed (default): simple questions in one "
                "batch, questions about the whole paper or about figures go to an agent that can search the "
                "paper and look at pages. Agentic: every question goes to the agent. Hybrid: the agent only "
                "re-tries questions the batch answered with 'not found'.",
    },
    "judge": {
        "term": "Judge",
        "short": "A second AI that checks each answer against the cited evidence before it is accepted.",
        "long": "Agentic judge (default): checks each answer in one call, looks at cited figures, and at cited "
                "tables when the exact checks cannot settle a claim. One-shot judge: the original version, one "
                "check for all answers. No judge: answers are accepted as they are (used to measure what the "
                "judge adds).",
    },
    "judge_searches": {
        "term": "Judge searches per answer",
        "short": "How often the judge may search the paper for more evidence (0 = decide from the cited evidence).",
        "long": "0 (default) means the judge decides from what the answer cites plus exact checks. This was about "
                "65% cheaper with almost the same catch rate in our tests.",
    },
    "max_retries": {
        "term": "Attempts per paper",
        "short": "How many times an answer may be rewritten after the judge rejects it.",
        "long": "1 = no second chance. 2 (default) = one rewrite with the judge's feedback. More attempts cost "
                "more and rarely help.",
    },
    "see_evidence": {
        "term": "Agents see figures and tables",
        "short": "The AI looks at the actual images of figures and tables, not only at their text.",
        "long": "On (default): the answering agent may open a figure, table or page image; the judge receives the "
                "images of the figures and tables an answer cites. Off = text only.",
    },
    "verbalize_figures": {
        "term": "Describe figures",
        "short": "A vision model writes a description of every figure, so figures can be found and cited.",
        "long": "One call per figure, done once and stored. Without it, figures are only known by their caption.",
    },
    "include_universal": {
        "term": "General questions on benchmark papers",
        "short": "Also ask the 8 general questions on papers that already have dataset questions.",
        "long": "Papers without dataset questions always get the 8 general questions. Off (default) keeps runs "
                "comparable with the thesis results.",
    },
    "repeat": {
        "term": "Repeat number",
        "short": "0 = normal run. 1, 2, 3 = ask the models again to measure how much results vary.",
        "long": "Answers are stored and reused, so running the same settings twice gives the same result. A "
                "repeat number gives fresh answers and judgements while extraction and scoring stay the same.",
    },
    "estimate": {
        "term": "Cost and time estimate",
        "short": "Based on measured runs (cost and seconds per paper, by dataset). Real values can differ by about half.",
        "long": "Measured on Oct 14 (answering, judging and scoring together): ORKG about 33 s and 2 cents per "
                "paper, DocBench about 62 s and 4 cents, Vectara about 59 s and 6 cents. Scaled by the number of "
                "questions and the price of the chosen models. The real billed cost is shown after the run.",
    },
    # --- Model roles ----------------------------------------------------------------------------
    "vision_model": {"term": "Figure descriptions", "short": "Describes every figure once, when a paper is first read. Must accept images."},
    "reasoning_model": {"term": "Answering", "short": "Answers the questions; with seeing on it also looks at figure and table images."},
    "auditor_model": {"term": "Judge", "short": "Checks every answer; looks at the images of cited figures and tables."},
    "answer_judge_model": {"term": "Correctness judge", "short": "Compares answers with the gold answers. Only used for papers that have gold answers (DocBench, Vectara)."},
    "visual_support_model": {"term": "Image check", "short": "Checks claims against the original figure or table image when the text cannot confirm them. Must accept images."},
    "cmci_model": {"term": "Conflict check (CMCI)", "short": "Decides whether text, tables and figures really disagree about a claim."},
    # --- Datasets -------------------------------------------------------------------------------
    "orkg": {"term": "ORKG EmpiRE", "short": "Requirements-engineering papers with expert labels (research method, data, validity). Reference-based."},
    "docbench": {"term": "DocBench", "short": "Documents from five domains (academia, finance, government, law, news) with gold answers."},
    "vectara": {"term": "Vectara (with questions)", "short": "arXiv papers with author-style questions and gold answers. Can be downloaded on demand."},
    "vectara_noq": {"term": "Vectara (no questions)", "short": "arXiv papers without gold questions; answered with the 8 general questions, reference-free only."},
    "own": {"term": "Your own files", "short": "Uploaded PDF or Word files; answered with the 8 general questions plus any questions you add."},
}


def short(key: str) -> str:
    return GLOSSARY.get(key, {}).get("short", "")


def help_text(key: str) -> str:
    """Tooltip text: the short line, plus the longer explanation when there is one."""
    g = GLOSSARY.get(key, {})
    return (g.get("short", "") + ("\n\n" + g["long"] if g.get("long") else "")).strip()
