# Beyond Text: An Agentic Framework for Verifying LLM-Generated Scientific Knowledge Using Multimodal Evidence

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Protocol](https://img.shields.io/badge/MCP-Model%20Context%20Protocol-purple.svg)](https://modelcontextprotocol.io/)
[![UI](https://img.shields.io/badge/UI-Streamlit-red.svg)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/tests-161%20passing-brightgreen.svg)](tests/)

A framework that answers questions about scientific documents with an LLM and then **verifies the answers against the document's own multimodal evidence**: text passages, tables and figures. Every claim must cite extracted evidence; an agentic LLM judge checks each answer with exact tool checks and sends wrong answers back with concrete fixes; and a metric suite measures how well each answer is supported, **with and without gold answers**: reference-based scores, reference-free scores (NLI faithfulness checked against text, table numbers and figure images, citation quality) and the thesis' own **Cross-Modal Conflict Index (CMCI)**.

The pipeline needs no domain- or paper-specific schema: every document becomes the same generic evidence model, and runs can mix papers from different datasets and domains.

## 📌 Status (October 21, 2026)

- **Code freeze — tag [`code-freeze-2026-10-21`](../../tree/code-freeze-2026-10-21).** The pipeline, evaluation metrics, models and command line used for the final thesis runs are frozen at this tag. It replaces `code-freeze-2026-10-19` after two fixes found in the check of the first final run: figure descriptions now work when papers extracted on Windows are processed on Linux (F76), and faithfulness and citation quality accept a claim whose quote is wrapped in a reporting phrase such as "the document states: ..." (F77). The first half of the evaluation set is therefore run again on this tag. Every run records the code commit it ran on, and a run cannot be continued on a different commit.
- **Final runs:** the evaluation set is processed in two halves (581 papers each) in WSL with the pinned environment in `requirements-lock.txt`. Before each run: `check_final_run.py` and an inspected demo run (`inspect_run.py`).
- **Dataset independence (E10):** the frozen code is also run, without any code change, on three datasets never used in development (QASPER, SPIQA, MMLongBench-Doc; `experiments/new_datasets/`). See "Use your own dataset".
- **UI work continues after the freeze** on a separate branch. The Streamlit redesign changes only `ui/` (how runs are started, followed and shown), not how papers are processed or scored.
  - Done: **New run** (step-by-step setup, question plan, cost estimate) and **Live run** (progress, pause/stop, continue a stopped run, retry failed papers, reuse a run's setup).
  - Pending: **Results** (grouped reference-based / reference-free / abstentions, billed vs nominal cost, JSON/CSV/Excel and PDF downloads, cited evidence shown on the page image), **Questions**, **Compare two runs**, **Home and glossary**, final look and feel.
  - Known issues to fix with it: the New run cost estimate leaves out figure descriptions for papers extracted earlier but not yet described; Live run counts failures of an earlier session until the paper is redone.

---

## 🏗️ Architecture Overview

One shared pipeline core (`src/pipeline_core.py`) runs the same stages, with the same defaults, for the CLI, the Streamlit UI and the MCP servers:

```
                  +-----------------------------------+
                  |   Input document (PDF / DOCX)     |
                  +-----------------+-----------------+
                                    |
                                    v
     +-------------------------------------------------------------+
     |  Stage 1: Modality extraction                               |
     |  - Tables: caption-anchored; ruled grids, booktabs and      |
     |    unruled tables, rotated pages, multi-row headers         |
     |  - Figures: crops bounded by the figure's graphics          |
     |  - Text blocks without table/caption duplicates             |
     |  - Figure descriptions by a vision model (cached)           |
     |  - Every item: stable ID, page, bounding box                |
     +------------------------------+------------------------------+
                                    |
                                    v
     +-------------------------------------------------------------+
     |  Stage 3: Answering (actor), routed                         |
     |  - Per-question evidence retrieval (MiniLM embeddings)      |
     |  - Document-level and figure questions -> tool-using agent  |
     |    (page text, sections, term counts, document stats,       |
     |    look at a figure / table / page); others -> one batch    |
     |  - Every sentence cites [txt_...], [tbl_...], [img_...]     |
     |  - Explicit "answerable" field ("Not found in the document")|
     +------------------------------+------------------------------+
                                    |
                                    v
     +-------------------------------------------------------------+
     |  Stage 4: Agentic judge (critic, LLM-as-a-judge)            |
     |  - Per answer: exact checks (cited IDs exist, numbers in    |
     |    cited evidence, NLI), then one LLM verdict that confirms |
     |    or dismisses each flag; sees cited figures as images     |
     |  - FAIL: only the failed questions are re-asked, with fixes |
     +------------------------------+------------------------------+
                                    | PASS / last attempt
                                    v
     +-------------------------------------------------------------+
     |  Stage 2: Grounding and evaluation                          |
     |  - Reference-based: correctness judge (DocBench), label     |
     |    P/R/F1 (ORKG), exact match, token F1, semantic F1,       |
     |    BERTScore                                                |
     |  - Reference-free: citation validity, faithfulness (text,   |
     |    table numbers, image check), citation P/R/F1, CMCI v2.2  |
     +------------------------------+------------------------------+
                                    |
                                    v
                  +-----------------+-----------------+
                  | Reports, dashboards, cost ledger, |
                  | MCP tools                         |
                  +-----------------------------------+
```

---

## ✨ Key Features

* **Multimodal extraction from PDF and DOCX.** Caption-anchored tables (ruled, booktabs and unruled, rotated landscape pages, merged and multi-row headers; numbers kept exactly as printed), figure crops bounded by their graphics, text blocks without duplicated table cells or captions, appendices after the bibliography kept. Measured on 20 Vectara papers: 61 of 61 captioned tables and 194 of 198 figure captions found. DOCX files are read in document order (tables, inline pictures, native Word charts with their data, shape-drawn diagrams, tab-separated tables).
* **Figure descriptions.** A vision model describes every figure once (type, axes, labels, trend, readable values); the description becomes evidence. Cached per figure and stable across operating systems.
* **Agents see figures and tables.** Text is read; figures and tables are also *seen* as images (`--see-evidence`, default on). The answering agent can look at a figure, a table screenshot or a whole page (`view_evidence`, `view_page`); the judge receives the images of cited figures (their descriptions are model-written and can be wrong) and of cited tables when the exact checks cannot settle a claim.
* **Routed, agentic answering.** Questions about the whole document (counts, pages, sections, authors) and about figures go to a tool-using agent; all others are answered in one batch call. Every answer states whether the paper answers the question at all.
* **Agentic judge with exact checks.** One answer at a time; code checks what code can check exactly (do cited IDs exist, are the claim's numbers in the cited evidence, NLI support/contradiction); the LLM confirms or dismisses each flag and returns typed issues with concrete fixes. Non-existent citations can never be overruled. Only failed answers are re-asked. Planted-error test (20 papers): 100% of invented citations and wrong numbers caught (one-shot judge: 29% / 83%).
* **Reference-based and reference-free metrics**, including the image-checked faithfulness and the **Cross-Modal Conflict Index (CMCI v2.2)** (see below).
* **Schema-free and multi-dataset.** One evidence model for every document; each dataset only maps its questions and gold answers once (adapters for Vectara open_ragbench, ORKG EmpiRE, DocBench); scoring follows the answer type; one run can mix datasets.
* **Reproducibility.** Temperature 0, SQLite cache of every LLM call, each run keeps the extraction it used, `rescore_run.py` re-scores saved answers at no API cost, `--repeat N` for repeated runs with fresh answers, full traces per question (answers, citations, judge verdicts, CMCI decisions, image checks).
* **Cost accounting.** The billed cost of every call (from OpenRouter) per stage, model and question; every paid run is appended to a cost ledger (`reports/cost_ledger.jsonl`); `check_api_budget.py` shows the key's remaining budget; runs stop cleanly when the API refuses calls.
* **Streamlit UI and MCP servers** on top of the same pipeline core.

---

## 📚 Datasets

| Dataset | Size | Questions and gold answers | Adapter |
|---|---|---|---|
| **Vectara open_ragbench** | 1,000 arXiv papers (16 arXiv subject groups) | 3,045 questions with gold answers on 396 papers, labelled text / text-table / text-image / text-table-image; 604 papers without questions (usable with reference-free metrics) | `src/datasets/vectara_adapter.py` |
| **ORKG EmpiRE** (KG-EmpiRE, ORKG template R186491) | 777 annotated IEEE RE papers (1993–2025); 768 matched to their PDFs by title and year | 6 questions per paper from the annotations (research questions, data collection, data analysis, data type, threats to validity, research paradigm), label answers with synonyms, "Not found in the paper." as gold where nothing is annotated | `src/datasets/orkg_adapter.py` |
| **DocBench** | 229 documents in 5 domains: academia 49, finance 40, government 44, law 46, news 50 | ~1,100 questions with gold answers: text-only, table, figure, meta-data, unanswerable ("needs the web" questions excluded; questions about the reference list reported as out of scope) | `src/datasets/docbench_adapter.py` |

```bash
# Vectara: download the most multimodal papers and their questions
python -m src.datasets.vectara_adapter --sample 20 --download-pdfs
# ORKG EmpiRE: match the annotated papers to IEEE RE PDFs and sample 2 per year (PDFs are not redistributed)
python -m src.datasets.orkg_adapter --per-year 2 --seed 7
# DocBench: from the official download (github.com/Anni-Zou/DocBench)
python -m src.datasets.docbench_adapter --source "<DocBench>/data" --domains academia finance government law news
```

Question banks: `data/benchmark_queries_vectara.json`, `data/benchmark_queries_orkg.json`, `data/benchmark_queries_docbench.json`, plus `data/benchmark_queries.json` (general and custom questions). A paper without benchmark questions gets 6 general questions (reference-free scoring only).

**Evaluation sets.** Tuning used a fixed development set of 23 papers (DocBench 12, ORKG 6, Vectara 5); final runs use other papers. `sample_pools.py` draws seeded, disjoint document pools and records them before any result; `experiments/generalisation/prepare_generalisation.py` prepares documents beyond academic papers (DocBench's other domains, Vectara papers without questions) and profiles their extraction.

---

## 📂 Project Structure

```
├── config.py                       # Framework configuration (models, metric switches)
├── requirements.txt                # Python dependencies (metric libraries pinned)
├── .env.example                    # Environment variables template
├── evaluate_multi_papers.py        # CLI: run the full pipeline on a folder of papers
├── run_parallel.py                 # CLI: several processes over disjoint papers, one run folder
├── rescore_run.py                  # Re-score a finished run with the current metric code (no API cost)
├── analyze_runs.py                 # Per-dataset summaries with bootstrap CIs; paired comparisons (McNemar)
├── cost_report.py                  # Cost ledger summary by week and configuration
├── check_api_budget.py             # Remaining OpenRouter key budget and next reset
├── sample_pools.py                 # Seeded, disjoint document pools for the final runs
├── generate_master_report.py       # Master dashboard over a run's per-paper reports
├── run_vectara_benchmark.py        # Legacy Vectara runner (superseded by evaluate_multi_papers.py)
├── mcp_servers/
│   ├── data_server.py              # MCP "thesis-data": read-only evidence tools (no API cost)
│   ├── pipeline_server.py          # MCP "thesis-pipeline": extract, answer, verify, evaluate, full pipeline
│   └── run_via_mcp.py              # Real MCP client (stdio)
├── src/
│   ├── pipeline_core.py            # Shared engine, builders and default configuration
│   ├── datasets/                   # Adapters: Vectara open_ragbench, ORKG EmpiRE, DocBench
│   ├── models/                     # Pydantic models (manifest, query, pipeline trace)
│   ├── stage1_extraction/          # Text, table, figure and DOCX extractors; figure_verbalizer.py
│   ├── stage2_evaluation/          # Grounder, metrics, CMCI + adjudicator, visual support check,
│   │                               # answer-correctness judge, label metrics, evaluator
│   ├── stage3_reasoning/           # Batch reasoner, agentic reasoner, routed/hybrid reasoner, document tools
│   ├── stage4_consistency/         # One-shot auditor, agentic judge and its exact-check tools
│   └── utils/                      # LLM client and cache, cost tracker and ledger, vision, vector store, reports
├── ui/
│   ├── app.py                      # Streamlit entry point and overview
│   └── pages/                      # 1 upload · 2 pipeline · 3 dashboard · 4 evidence · 5 comparison · 6 query bank
├── experiments/
│   ├── cmci_validation/            # CMCI validation set v2 (written, planted on real evidence, human-labelled real pairs)
│   ├── judge_validation/           # Planted-error tests of the judges (catch rate, false alarms, cost)
│   ├── vision/                     # Does seeing help? DocBench figure questions, judge image rules
│   ├── figure_models/              # Comparison of figure-description models
│   ├── timing/                     # Timing and cost per paper of the default configuration
│   ├── generalisation/             # Documents beyond academic papers: preparation and profile
│   └── labeling/                   # Human labelling tools (CMCI, judge, figure descriptions)
├── data/
│   ├── benchmark_queries*.json     # Question banks (general/custom, Vectara, ORKG, DocBench)
│   ├── orkg/                       # ORKG EmpiRE export
│   ├── raw_inputs/                 # Input documents (not in git)
│   └── extracted_modalities/       # Extracted manifests, table CSVs/screenshots, figure crops (not in git)
├── reports/                        # Per-run reports, master dashboards, cost ledger (not in git)
└── tests/                          # 119 unit and integration tests
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.11 (tested with 3.11 on Windows and 3.13 on WSL/Ubuntu)
- An OpenRouter API key
- Optional: an NVIDIA GPU for the local evaluation models (≈ 11× faster Stage 2). On a 6 GB GPU run at most two scoring processes at once.

### 2. Setup

```bash
git clone https://github.com/harit-sarangi/Beyond-Text-Agentic-Framework-for-Verifying-LLM-Generated-Scientific-Knowledge.git
cd Beyond-Text-Agentic-Framework-for-Verifying-LLM-Generated-Scientific-Knowledge

python -m venv venv
# Windows (PowerShell):  .\venv\Scripts\Activate.ps1
# Linux / macOS / WSL:   source venv/bin/activate

pip install -r requirements.txt
python -m pytest tests -q          # 119 passed
```

**GPU check:** `python -c "import torch; print(torch.cuda.is_available())"`. If it prints `False` on a machine with an NVIDIA GPU, install the CUDA build:
```bash
pip install --force-reinstall torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
```

**Do not install `nltk`** in the evaluation environment, and keep the pinned metric libraries, so that runs stay comparable (see `requirements.txt`).

After the evaluation models have been downloaded once, set `HF_HUB_OFFLINE=1` so that model loading does not wait on network checks. On Windows consoles also set `PYTHONIOENCODING=utf-8`.

### 3. Environment configuration

```bash
cp .env.example .env
```

```dotenv
OPENROUTER_API_KEY=your_openrouter_api_key
OPENAI_BASE_URL=https://openrouter.ai/api/v1
REASONING_LLM_MODEL=z-ai/glm-5.3-flash        # Stage 3 answering
AUDITOR_LLM_MODEL=google/gemini-3.8-flash     # Stage 4 judge (and default CMCI adjudicator)
VISION_LLM_MODEL=openai/gpt-6-luna           # figure descriptions
# Optional:
# ANSWER_JUDGE_MODEL=qwen/qwen3.8-omni-flash    # correctness judge for free-text gold answers (DocBench)
# VISUAL_SUPPORT_MODEL=qwen/qwen3.8-omni-flash  # image check of faithfulness
# VISUAL_SUPPORT=0                    # text-only faithfulness
# CMCI_JUDGE_MODEL=...                # separate model for CMCI adjudication
# CMCI_ADJUDICATION=0                 # NLI-only CMCI (v2) instead of v2.2
# CLIP_SCORE=1                        # raw CLIP image-text score (off: not a thesis metric)
```

### 4. Models: six roles, each changeable

Every model role can be changed in every mode of execution: a CLI flag, the UI (Upload page, "Models"), an MCP tool option or the `.env` file. Precedence: explicit choice > `.env` > default. Any OpenRouter model ID works; models not in the price table are priced from OpenRouter's public model list. Every run records all six models in its `run_config.json`.

| Role | Default | Company | `.env` | CLI flag | Why this default |
|---|---|---|---|---|---|
| Figure descriptions (Stage 1) | `openai/gpt-6-luna` | OpenAI | `VISION_LLM_MODEL` | `--vision-model` | blind human check: 70% vs 57% correct descriptions (Gemini 3.5 Flash Lite) |
| Answering (Stage 3), incl. the agent's looks | `z-ai/glm-5.3-flash` | Z.ai | `REASONING_LLM_MODEL` | `--reasoning-model` | best accuracy at the lowest cost on the development set |
| Judge (Stage 4), incl. seeing cited images | `google/gemini-3.8-flash` | Google | `AUDITOR_LLM_MODEL` | `--auditor-model` | planted-error tests and hand-labelled precision |
| Correctness judge (evaluation) | `qwen/qwen3.8-omni-flash` | Alibaba | `ANSWER_JUDGE_MODEL` | `--answer-judge-model` | best agreement with human labels on disputed cases (8 models compared) |
| Image check of faithfulness (evaluation) | `qwen/qwen3.8-omni-flash` | Alibaba | `VISUAL_SUPPORT_MODEL` | `--visual-support-model` | as above; ~10x cheaper than GPT-4o |
| CMCI conflict check (evaluation) | `google/gemini-3.8-flash` | Google | `CMCI_JUDGE_MODEL` | `--cmci-model` | CMCI v2.2 was validated with it |

Figure descriptions, answering, judging and evaluation come from four different companies, so no model grades its own company's answers. In MCP, `run_full_pipeline` takes all six as options; `extract_document`, `answer_questions`, `verify_answer` and `evaluate_answers` take the models of their stage.

---

## 🧪 Running the Pipeline (CLI)

The CLI is the reference way to produce results; the UI and MCP run the same engine with the same defaults (`src/pipeline_core.py`).

**Default configuration** (chosen on the development set for accuracy, verifiability and cost): routed answering (`--reasoner routed`), per-answer judge deciding in one call (`--audit agentic --judge-tool-budget 0`), figures described, agents see figure and table images (`--see-evidence`), at most 2 attempts.

```bash
# The papers in a folder with the default configuration
python evaluate_multi_papers.py --corpus-dir data/raw_inputs/vectara

# Several processes at the same time (one run folder)
python run_parallel.py --shards 2 -- --corpus-dir data/raw_inputs/docbench

# Selected documents only (matched by file name)
python evaluate_multi_papers.py --corpus-dir data/raw_inputs --doc-ids 2402.03953v4 TATQA

# Your own questions on selected papers (instead of their benchmark questions; --custom-mode add to combine)
python evaluate_multi_papers.py --corpus-dir data/raw_inputs/docbench --doc-ids N19-1421 \
    --custom-queries "How many tables does the paper contain?" "What does Figure 4 show?"

# Comparison configurations (ablations)
python evaluate_multi_papers.py --corpus-dir data/raw_inputs/vectara --audit none                  # no judge
python evaluate_multi_papers.py --corpus-dir data/raw_inputs/vectara --reasoner batch --audit llm  # one-shot workflow
python evaluate_multi_papers.py --corpus-dir data/raw_inputs/vectara --no-see-evidence             # text only

# A repeated run (fresh answers and verdicts, same extraction and scoring)
python evaluate_multi_papers.py --corpus-dir data/raw_inputs/vectara --repeat 1

# Remaining API budget (OpenRouter key) and next reset
python check_api_budget.py

# Before a final run (in the run's environment, e.g. WSL): code, environment, data as this system sees it,
# budget, other processes; then a demo run of a few papers, inspected (also usable on a running run)
python check_final_run.py --corpus-dir data/raw_inputs/eval_A
python inspect_run.py <run-id>
```

| Flag | Meaning |
|---|---|
| `--corpus-dir` | Folder to search (recursively) for `*.pdf` / `*.docx`; default `data/raw_inputs` |
| `--reasoner {routed,batch,agentic,hybrid}` | Stage 3 answering. `routed` (default): document-level and figure questions to the tool-using agent, the rest in one batch prompt; `batch`: all questions in one prompt; `agentic`: every question with tools; `hybrid`: batch, agent only for "not found" answers |
| `--reasoner-tool-budget N` | Max tool calls per question for the agent (default 4) |
| `--audit {agentic,llm,none}` | Stage 4 judge: `agentic` per-answer judge (default), `llm` one-shot batch judge, `none` no judge (ablation) |
| `--judge-tool-budget N` | Searches per answer for the agentic judge: 0 (default) = one call per answer from the cited evidence and the exact checks; up to 4 |
| `--verbalize-figures` / `--no-verbalize-figures` | Describe figures with the vision model before answering (default on; cached, once per figure) |
| `--see-evidence` / `--no-see-evidence` | Agents see figures and tables as images (default on) |
| `--repeat N` | Repeated runs: repeat 1, 2, … ask the answering and judging models again (own cache per repeat); extraction, figure descriptions and evaluation are shared. 0 (default) = normal run |
| `--max-retries N` | Maximum attempts per paper (default 2) |
| `--include-universal` | Also ask the 6 general questions on papers that have benchmark questions |
| `--doc-ids ...` | Only documents whose file name contains one of these strings |
| `--vectara-sample N` | Download and run the top-N Vectara papers |
| `--queries-file`, `--custom-queries` | Your own questions (JSON/CSV/TXT file, or strings) |
| `--custom-mode {only,add}` | With your own questions: ask only them (default) or add them to the benchmark questions |
| `--run-id ID` (existing) | Continues that run in its folder: papers already finished are skipped; refused if the settings or the code version differ from the recorded ones. `--no-resume` processes every paper again |
| `--question-plan FILE` | Your questions for all papers and for specific papers, saved by the UI (New run, step 4); asked exactly as in a UI run and recorded in `run_config.json` |
| `--run-id`, `--shard I/K` | Used by `run_parallel.py` |

**Extraction is reused.** If `data/extracted_modalities/<doc>/extracted_manifest.json` exists, extraction is skipped (delete it to re-extract; re-extract whenever the extractor code changes). Each run saves a copy of the extractions it used.

**Outputs.**
- `reports/Stage_2_Reports/Stage_2_Report_<run>/eval_<doc>/`: `eval_summary.json` (metrics, cost by stage), `pipeline_trace.json` (questions, answers, citations, tool calls, judge verdicts, per-question metrics, CMCI decisions, image checks), `report.html`
- `reports/Master_Reports/Master_Report_<run>/master_evaluation_dashboard.html` and `master_benchmark_report.log`
- `reports/cost_ledger.jsonl`: one line per paid run (configuration, billed and nominal cost by stage and model, cost per paper and question, tokens, time)

### Analysis, re-scoring and costs

```bash
python analyze_runs.py Stage_2_Report_<run>                                  # per-dataset summary with 95% CIs
python analyze_runs.py Stage_2_Report_<run_A> Stage_2_Report_<run_B> --compare   # paired comparison, McNemar
python rescore_run.py --run reports/Stage_2_Reports/Stage_2_Report_<run> --label <name>   # new metric code, same answers
python cost_report.py                                                        # cost ledger by week and configuration
```

### Experiments (one command each)

```bash
python experiments/judge_validation/planted_errors.py --run reports/Stage_2_Reports/<run> --judges llm agentic agentic_t0
python experiments/cmci_validation/build_validation_set.py && python experiments/cmci_validation/run_validation_v2.py
python experiments/cmci_validation/mine_real_conflicts.py        # real conflict candidates for human labelling
python experiments/vision/figure_questions.py                    # DocBench figure questions: text vs seeing
python experiments/figure_models/compare_vision_models.py        # figure-description models
python experiments/timing/timing_test.py                         # time and cost per paper
python experiments/generalisation/prepare_generalisation.py --docbench-source "<DocBench>/data"   # free preparation + profile
python sample_pools.py --list A --orkg 300 --vectara 50          # document IDs of a pool
```

### Tests
```bash
python -m pytest tests -q                  # 119 passed
RUN_MCP_E2E=1 python -m pytest tests/test_mcp_servers.py   # MCP run = CLI run (uses cached answers)
```

---

## 🧩 Use your own dataset

The pipeline has no dataset-specific logic: any PDF or Word document becomes the same evidence model, and which scores a question gets depends only on the fields of the question. A new dataset needs **no code change**, only two things:

1. **Documents** in a folder (`*.pdf`, `*.docx`; searched recursively). The file name without extension is the document ID.
2. **Questions** in one JSON file, `{document ID: [question, ...]}`, passed with `--queries-file`. Documents without an entry get the 8 general questions (reference-free scoring only).

| Field | Required | Effect |
|---|---|---|
| `query_id` | yes | Unique within the document |
| `question` | yes | The only field the answering model and the judge see (the evaluation judges also see `ground_truth`); put any dataset-specific instruction, e.g. a label list, into the question text |
| `ground_truth` | no | Gold answer: enables the reference-based scores (token F1, semantic F1, BERTScore) |
| `judge_correctness` | no | `true`: an LLM judge decides whether the answer is right compared with `ground_truth` (free-text gold answers) |
| `none_gold` | no | `true`: the gold says the document does not contain the answer; "not found" answers are scored as correct abstentions |
| `answer_type`, `gold_labels` | no | `label`, `label_set` or `text_list` with the gold labels: label accuracy and label F1 (as for ORKG EmpiRE) |
| `expected_modality` | no | `text`, `table`, `image` or `multi`: the modality check of the citations |
| `question_type` | no | Category used to break results down (e.g. `yes/no`, `extractive`) |
| `dataset` | no | Name used to group results in reports and the cost ledger |

Reference-free scores (citation validity, faithfulness, citation quality, CMCI) are computed for every answer, with or without gold.

```json
{
  "paper_001": [
    {"query_id": "q1", "question": "Which corpus is used for training?",
     "ground_truth": "<gold answer from the dataset>", "judge_correctness": true,
     "question_type": "extractive", "dataset": "qasper"},
    {"query_id": "q2", "question": "Do the authors report results on a second language?",
     "ground_truth": "Unanswerable", "none_gold": true, "judge_correctness": true,
     "question_type": "unanswerable", "dataset": "qasper"}
  ]
}
```

```bash
python evaluate_multi_papers.py --corpus-dir data/raw_inputs/my_dataset --queries-file my_dataset_questions.json
```

The adapters in `src/datasets/` (Vectara, ORKG EmpiRE, DocBench) are three examples of converting a benchmark into this format.

## 🖥️ Streamlit UI

```bash
streamlit run ui/app.py
```

**Environment used for the thesis results:** WSL2 (Ubuntu 24.04), Python 3.13.9, exact package versions in `requirements-lock.txt` (`python3.13 -m venv ~/venvs/thesis && ~/venvs/thesis/bin/pip install -r requirements-lock.txt`; keep the environment inside the Linux file system, not on a Windows drive, or start-up takes minutes). Every run records its environment (Python, key package versions, GPU, code commit) in `run_config.json` → `environment`.

Light and dark mode: menu at the top right → Settings → Theme. The UI is being redesigned page by page (Oct 2026); pages not yet redesigned open their previous version.

* **New run** (four steps): (1) papers from a dataset (a number, an evaluation-set half, or by ID), your own files (PDF, Word or a ZIP; every file is checked and invalid ones are listed) or a search, plus downloading Vectara papers from arXiv; (2) questions: the standard ones (dataset questions, or the 8 general questions), your questions for all papers (added or instead) and questions for specific papers (optionally only those); (3) settings and the model for each of the six roles (any OpenRouter model; roles not used in the run are greyed out; text-only models are blocked for roles that need images); (4) the exact questions per paper, a cost and time estimate per paper and per stage, the weekly budget, and the same run as a terminal command (`--question-plan` carries your own questions).
* **Pipeline:** live status, logs, pause/resume/stop.
* **Dashboard / Comparison:** per-run and cross-run results, per-paper reports with every question's answer, citations, judge feedback and metrics.
* **Evidence:** extracted tables, figure crops (or chart data for native Word charts) and text blocks.
* **Query Bank:** general, dataset and custom questions.

The human labelling tools are **research tools used to produce the human labels reported in the thesis, not part of the framework** (the CLI, UI and MCP never use them); they run on their own:
`streamlit run experiments/labeling/cmci_labeling.py`, `streamlit run experiments/labeling/judge_labeling.py`, `streamlit run experiments/labeling/figure_labeling.py`
(the system's verdict or the model names stay hidden until an item is labelled; labels are appended to `labels.jsonl`).

---

## 🔌 Model Context Protocol (MCP)

Two MCP servers expose the pipeline to any MCP host (Claude Desktop, Claude Code, other agents). They use the same tools as the pipeline's own agents and the same defaults as the CLI and UI.

**`thesis-data`** (`mcp_servers/data_server.py`) — read-only, no API cost:
`list_documents`, `get_document_overview` (pages, words, header, sections), `get_text_blocks` (paged),
`get_tables`, `get_figures`, `search_evidence`, `get_evidence`, `get_page_text`, `count_term`,
`view_evidence` / `view_page` (the image of a figure, table or page, for the calling model to look at),
`check_citations` (exact checks of an answer's citations: IDs exist, numbers present, NLI),
`get_queries_for_doc`, `get_evaluation_report`.

**`thesis-pipeline`** (`mcp_servers/pipeline_server.py`) — calls LLMs (API cost, reported per call; full runs are recorded in the cost ledger):
`extract_document`, `answer_questions` (cited answers), `verify_answer` (judge one answer, e.g. one the calling agent wrote, against the paper), `evaluate_answers` (metrics), `run_full_pipeline`, `download_vectara_papers`.

```bash
python mcp_servers/run_via_mcp.py --list-tools                       # real MCP client (stdio)
python mcp_servers/run_via_mcp.py --overview docbench_17_N19-1421
python mcp_servers/run_via_mcp.py --check docbench_17_N19-1421 "Human accuracy is 88.9% [txt_p7_b81]."
python mcp_servers/run_via_mcp.py --verify docbench_17_N19-1421 "QUESTION" "ANSWER citing [ids]"
python mcp_servers/run_via_mcp.py --file data/raw_inputs/docbench/docbench_17_N19-1421.pdf --question "..."
```

Claude Code picks the servers up from `.mcp.json`. Claude Desktop (`claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "thesis-pipeline": { "command": "python", "args": ["-m", "mcp_servers.pipeline_server"], "cwd": "/path/to/repository" },
    "thesis-data":     { "command": "python", "args": ["-m", "mcp_servers.data_server"],     "cwd": "/path/to/repository" }
  }
}
```

---

## 📊 Evaluation Metrics

### Reference-based (need a gold answer)
| Metric | Definition |
|---|---|
| Answer correctness | Binary LLM judge (default `qwen/qwen3.8-omni-flash`) comparing the answer with the gold answer, citations removed (DocBench) |
| Label P / R / F1, label accuracy | Labels named in the answer (whole words, synonyms, longest match; quoted evidence and negated mentions ignored) vs the gold label set (ORKG EmpiRE) |
| Abstention precision / recall | "Not found in the paper" answers vs gold answers that say the information is absent |
| Exact match | SQuAD-normalised answer equals the gold answer (0 for long-form gold answers by construction) |
| Answer containment | Normalised gold answer contained in the answer |
| Token F1 | Multiset token overlap F1 (SQuAD) |
| Semantic F1 | Sentence-level soft F1 with MiniLM embeddings: P = mean over answer sentences of the best cosine to a gold sentence, R = mean over gold sentences of the best cosine to an answer sentence, F1 = 2PR/(P+R) |
| BERTScore F1 | Token-level contextual similarity to the gold answer |
| Modality accuracy | Cited modalities match the question's expected evidence sources (lenient: any; strict: share covered) |

### Reference-free (no gold answer needed)
| Metric | Definition |
|---|---|
| Citation validity | Share of citations that resolve to real extracted evidence |
| Evidence alignment | Mean over answer sentences of the best embedding similarity to a cited chunk (a trend indicator, not proof of support) |
| Faithfulness | Share of answer claims supported by **at least one** cited chunk: NLI entailment (`cross-encoder/nli-deberta-v3-base`); a claim whose numbers all appear in a relevant cited table or figure counts as supported; a claim citing a figure or table that the text cannot confirm is checked against the original **image** by an independent vision model (default `qwen/qwen3.8-omni-flash`). Also reported: `faithfulness_text` (before the image check) and `faithfulness_nli_only` |
| Faithfulness (lenient) | Also counts neutral claims close to cited evidence (cosine ≥ 0.40); a heuristic, reported separately |
| Contradiction rate | Share of claims the most relevant cited chunk contradicts |
| Citation precision / recall / F1 | ALCE-style, with NLI support: cited chunks that support a claim / claims supported by a cited chunk |
| **CMCI v2.2** | See below |

Answers that say the information is not in the paper are excluded from reference-free averages (nothing to ground) and scored as abstentions.

### Cross-Modal Conflict Index (CMCI v2.2), the thesis' signature metric
CMCI asks whether the evidence an answer cites **from different modalities** (text, tables, figures) disagrees about the answer's claims.
1. Evidence is grouped by modality; for each claim, an NLI model measures each modality's stance (entails / contradicts), on whole chunks and, for text and figure descriptions, sentence by sentence.
2. Candidate conflicts: one modality supports the claim while another contradicts it; one modality states a distinctive number of the claim while the closest sentence of another states a different one.
3. An LLM judge confirms each candidate as `CONFLICT` under a strict definition (same quantity, same condition, incompatible statements) or rejects it (`SCOPE_DIFFERENCE`, `NOT_ADDRESSED`, `CONSISTENT`).
4. CMCI = 100 × mean over comparable claims of the share of confirmed conflicting modality pairs. `N/A` when fewer than two modalities are cited or nothing is comparable (reported as coverage).

Validation (`experiments/cmci_validation/`, 294 cases incl. 181 human-labelled real evidence pairs): precision 0.91, 61% of conflicts planted into real paper evidence found, 3 false alarms on the real pairs. CMCI v1 (100 − mean pairwise embedding cosine between modality groups) is still computed as a baseline (`cmci_v1_score`).

---

## 📚 References

* **RAGAS**: Es et al., *RAGAS: Automated Evaluation of Retrieval Augmented Generation*. [arXiv:2309.15217](https://arxiv.org/abs/2309.15217)
* **ARES**: Saad-Falcon et al., *ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems*. [arXiv:2311.10448](https://arxiv.org/abs/2311.10448)
* **ALCE**: Gao et al., *Enabling Large Language Models to Generate Text with Citations*, EMNLP 2023. [arXiv:2305.14627](https://arxiv.org/abs/2305.14627)
* **CMC-Bench**: *When Image and Text Disagree: Cross-Modal Evidence Conflict in Multimodal RAG*, MAGMaR 2026. [ACL Anthology](https://aclanthology.org/2026.magmar-main.3/)
* **CLASH**: cross-modal contradiction detection benchmark. [arXiv:2511.19199](https://arxiv.org/abs/2511.19199)
* **BERTScore**: Zhang et al., *BERTScore: Evaluating Text Generation with BERT*, ICLR 2020. [arXiv:1904.09675](https://arxiv.org/abs/1904.09675)
* **DeBERTaV3**: He et al., *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training*. [arXiv:2111.09543](https://arxiv.org/abs/2111.09543)
* **Sentence-BERT**: Reimers & Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*, EMNLP 2019. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)
* **Vectara open_ragbench**: multimodal RAG benchmark over arXiv papers. [Hugging Face](https://huggingface.co/datasets/vectara/open_ragbench)
* **KG-EmpiRE**: Karras, Wernlein, Klünder, Auer, *Divide and Conquer the EmpiRE: A Community-Maintainable Knowledge Graph of Empirical Research in Requirements Engineering*, ESEM 2023. [DOI 10.1109/ESEM56168.2023.10304795](https://doi.org/10.1109/ESEM56168.2023.10304795); Karras, *KG-EmpiRE*, RE 2024. [DOI 10.1109/RE59067.2024.00063](https://doi.org/10.1109/RE59067.2024.00063)
* **ORKG**: Jaradeh et al., *Open Research Knowledge Graph: Next Generation Infrastructure for Semantic Scholarly Knowledge*, K-CAP 2019. [DOI 10.1145/3360901.3364435](https://doi.org/10.1145/3360901.3364435)
* **DocBench**: Zou et al., *DocBench: A Benchmark for Evaluating LLM-based Document Reading Systems*. [arXiv:2407.10701](https://arxiv.org/abs/2407.10701), [GitHub](https://github.com/Anni-Zou/DocBench)
* **Model Context Protocol (MCP)**: [modelcontextprotocol.io](https://modelcontextprotocol.io/)

---

## 🤝 Acknowledgements and use of AI assistance

Large language models were used as assistants in this project, in particular Anthropic's **Claude** (via Claude Code): for help with writing and refactoring code, debugging, tests, documentation, literature search and checking references, and for analysing experiment results. The author designed the framework and its research questions, decided on every change, ran and reviewed the experiments, and is responsible for the code, the results and their interpretation.
