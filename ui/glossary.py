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

    # --- Measure families (Results) -------------------------------------------------------------
    "ref_based": {"term": "Reference-based measures", "group": "Measure families",
                  "short": "Compare the answer with the dataset's gold answer. Only for questions that have a gold answer.",
                  "long": "They say whether the answer is right. They need a dataset with gold answers (ORKG, DocBench, "
                          "Vectara with questions, SPIQA, QASPER, MMLongBench). Your own files and general questions have none."},
    "ref_free": {"term": "Reference-free measures", "group": "Measure families",
                 "short": "Check the answer against the paper's own evidence. No gold answer needed, so every answer has them.",
                 "long": "They say whether what the answer states is backed by the passages, tables and figures it cites. "
                         "An answer can be right and still be badly backed, or well backed and still wrong: the two families "
                         "answer different questions."},
    "abstention": {"term": "Abstention", "group": "Measure families",
                   "short": "Questions the paper cannot answer. The right reply is to decline.",
                   "long": "Only measurable where the gold answer says 'not in the paper' (ORKG, DocBench). Declining "
                           "correctly avoids made-up answers; declining when the answer is there is a miss."},

    # --- Reference-based ------------------------------------------------------------------------
    "correct": {"term": "Correct", "group": "Reference-based",
                "short": "Out of 100 answers with a gold answer, how many match it.",
                "long": "DocBench, Vectara and the other free-text datasets: a separate model (the correctness judge) "
                        "reads the question, the gold answer and the answer, and says yes or no. ORKG: the predicted labels "
                        "must match the gold labels exactly (label F1 gives partial credit)."},
    "label_p": {"term": "Label precision", "group": "Reference-based", "short": "ORKG: of the predicted labels, how many (of 100) are in the gold."},
    "label_r": {"term": "Label recall", "group": "Reference-based", "short": "ORKG: of the gold labels, how many (of 100) were predicted."},
    "label_f1": {"term": "Label F1", "group": "Reference-based", "short": "ORKG: label precision and recall in one number (0–100); partial credit."},
    "em": {"term": "Exact match", "group": "Reference-based · baselines", "short": "The answer is word for word the gold answer. A baseline."},
    "contains": {"term": "Contains gold", "group": "Reference-based · baselines", "short": "The answer contains the gold answer word for word. A baseline."},
    "token_f1": {"term": "Token F1", "group": "Reference-based · baselines", "short": "Word overlap between answer and gold answer (0–100). A baseline."},
    "semantic_f1": {"term": "Semantic F1", "group": "Reference-based · baselines", "short": "Overlap of the meaning units of answer and gold answer (0–100). A baseline."},
    "bertscore": {"term": "BERTScore", "group": "Reference-based · baselines", "short": "Word-by-word similarity of answer and gold answer in a language model (0–100). A baseline."},
    "neural": {"term": "Similarity", "group": "Reference-based · baselines", "short": "Similarity of the whole answer and the gold answer as sentence embeddings (0–100). A baseline.",
               "long": "The baselines are kept to show why word overlap alone does not judge a free-text answer well: a "
                       "correct answer in other words scores low."},

    # --- Reference-free -------------------------------------------------------------------------
    "faith": {"term": "Faithfulness", "group": "Reference-free",
              "short": "Out of 100 statements in an answer, how many its cited evidence supports.",
              "long": "The answer is split into statements; each is checked against the passages it cites (an NLI model), "
                      "numbers are checked against cited tables, and figures and tables against their images. Steps: NLI "
                      "only → text only (+ numbers) → final (+ images). Lenient also counts statements close to the evidence: "
                      "an upper bound, not the result."},
    "faith_nli": {"term": "Faithfulness, NLI only", "group": "Reference-free", "short": "First step: statements the cited text entails, before numbers and images are checked."},
    "faith_text": {"term": "Faithfulness, text only", "group": "Reference-free", "short": "Second step: as the final score, but without checking figure and table images."},
    "faith_lenient": {"term": "Faithfulness, lenient", "group": "Reference-free", "short": "Upper bound: also counts statements close to the evidence but not strictly supported."},
    "contradiction": {"term": "Contradicted", "group": "Reference-free", "short": "Out of 100 statements, how many the cited evidence contradicts."},
    "valid": {"term": "Valid citations", "group": "Reference-free", "short": "Out of 100 citations, how many point to a real piece of the paper."},
    "cit_p": {"term": "Citation precision", "group": "Reference-free", "short": "Out of 100 cited pieces, how many support at least one statement of the answer."},
    "cit_r": {"term": "Citation recall", "group": "Reference-free", "short": "Out of 100 statements, how many at least one cited piece supports."},
    "cit_f1": {"term": "Citation F1", "group": "Reference-free", "short": "Citation precision and recall in one number (0–100): do the citations fit the answer?"},
    "mod_acc": {"term": "Modality match", "group": "Reference-free",
                "short": "Out of 100 answers with citations, how many cite the type of evidence (modality) the question asks for.",
                "long": "Each question says which modality it needs: text, table, figure, or one of several (e.g. text or figure). "
                        "A match = at least one cited piece of that modality. Answers without citations are not counted. "
                        "Called 'modality accuracy' in the earlier report."},
    "alignment": {"term": "Alignment", "group": "Reference-free · baselines",
                  "short": "How close the answer's wording is to its cited evidence (0–100). A baseline; faithfulness is the real check."},
    "cmci": {"term": "CMCI (cross-modal conflict index)", "group": "Reference-free",
             "short": "Do the paper's text, tables and figures cited by one answer disagree with each other?",
             "long": "Compared: answers that cite two types of evidence that can be compared. First pass (v2): NLI and number "
                     "checks flag statement pairs that may disagree. Second pass (v2.2): a model (the adjudicator) reads each "
                     "flagged pair and decides: agree, not the same point, different scope, or conflict. Only confirmed "
                     "conflicts count."},
    "cmci_cand": {"term": "Flagged pairs (CMCI v2)", "group": "Reference-free", "short": "First pass: statement pairs the NLI and number checks flagged as possibly conflicting."},
    "cmci_adj": {"term": "Adjudicator (CMCI v2.2)", "group": "Reference-free", "short": "Second pass: a model reads each flagged pair and decides whether the two really disagree."},
    "cmci_v1": {"term": "CMCI v1", "group": "Reference-free · baselines",
                "short": "Earlier version, a baseline: 100 minus the similarity of the cited text, table and figure content (0–100).",
                "long": "It measures difference in wording, not real disagreement, which is why v2 replaced it."},

    # --- Abstention -----------------------------------------------------------------------------
    "decline": {"term": "Declined correctly", "group": "Abstention",
                "short": "Out of 100 questions whose gold says 'not in the paper', how many the system declined."},
    "decline_p": {"term": "Decline precision", "group": "Abstention",
                  "short": "Out of 100 times the system declined, how many the gold also says 'not in the paper'."},

    # --- How the system worked ------------------------------------------------------------------
    "result": {"term": "Result", "group": "How the system worked",
               "short": "correct / wrong against the gold answer; 'no gold answer' when there is none; 'declined' when the system said the paper does not answer it."},
    "sent_back": {"term": "Sent back", "group": "How the system worked",
                  "short": "Out of 100 answers, how many the judge rejected and the agent rewrote."},
    "still_rejected": {"term": "Still rejected", "group": "How the system worked",
                       "short": "Out of 100 answers, how many the judge rejected in the last round too (kept, marked rejected)."},
    "route": {"term": "Answered by", "group": "How the system worked",
              "short": "One prompt for all questions, or the agent (asked for by the question, after 'not found', or after the judge)."},
    "range": {"term": "95% range", "group": "Reading the numbers",
              "short": "Where the average would likely lie for other papers of the same kind (papers resampled 1,000 times).",
              "long": "Questions of one paper are not independent, so papers, not questions, are resampled. A wide range "
                      "means few papers or very different papers."},
    "scale": {"term": "0–100 scale", "group": "Reading the numbers",
              "short": "Every measure is shown out of 100: 87 correct = 87 of 100 answers; faithfulness 45 = 45 of 100 statements."},
    "billed": {"term": "Billed and nominal cost", "group": "Cost",
               "short": "Billed: what was paid. Nominal: what all model calls would cost without reusing stored answers from earlier runs."},
}

# One line under each section of the Results page: what it shows and how to read it.
SECTIONS = {
    "summary": "The whole run: how many papers and questions, how long, what it cost, and what failed.",
    "glance": "The main measure of each family per dataset group, all out of 100. Pick a dataset above to see only that group.",
    "how_ran": "The settings and the six models of this run, as recorded when it started.",
    "measures": "Every measure in detail, by family. Each tab starts with its main table; more detail opens on click.",
    "ref_based": "Is the answer right? Compared with the gold answer, so only groups with gold answers appear.",
    "ref_free": "Is what the answer states backed by the evidence it cites? No gold answer needed.",
    "abstention": "When the paper has no answer, does the system say so? Only where the gold answer says 'not in the paper'.",
    "system": "How the system got its answers: how often the judge sent answers back, which route answered, what was cited and looked at.",
    "papers": "Every paper with its main measures. Click a row to open it in Paper detail.",
    "paper": "One paper: its measures and cost, then each question. Open a question for the answer, its evidence on the page, all its measures and the judge's rounds.",
    "inside": "What the system extracted from the paper, and the run's files for it.",
    "cost": "What the run cost, by stage and by model, per question for each group, and the papers that cost most or took longest.",
}


def short(key: str) -> str:
    return GLOSSARY.get(key, {}).get("short", "")


def help_text(key: str) -> str:
    """Tooltip text: the short line, plus the longer explanation when there is one."""
    g = GLOSSARY.get(key, {})
    return (g.get("short", "") + ("\n\n" + g["long"] if g.get("long") else "")).strip()
