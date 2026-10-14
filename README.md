# Beyond Text: An Agentic Framework for Verifying LLM-Generated Scientific Knowledge Using Multimodal Evidence

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Protocol](https://img.shields.io/badge/MCP-Model%20Context%20Protocol-purple.svg)](https://modelcontextprotocol.io/)
[![UI](https://img.shields.io/badge/UI-Streamlit-red.svg)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/tests-72%20passing-brightgreen.svg)](tests/)

A framework that answers questions about scientific documents with an LLM and then **verifies the answers against the document's own multimodal evidence**: text passages, tables and figures. Every claim carries citations to extracted evidence; an LLM judge audits the answers and sends corrections back to the reasoner; and a reference-free metric suite (NLI faithfulness, citation quality, and the **Cross-Modal Conflict Index, CMCI**) measures how well each answer is supported, also when no gold answer exists.

---

## 🏗️ Architecture Overview

One shared pipeline core (`src/pipeline_core.py`) runs the same stages for the CLI, the Streamlit UI and the MCP server:

```
                  +-----------------------------------+
                  |   Input document (PDF / DOCX)     |
                  +-----------------+-----------------+
                                    |
                                    v
     +-------------------------------------------------------------+
     |  Stage 1: Modality extraction                               |
     |  - Tables: ruled grids (PyMuPDF) and booktabs/unruled       |
     |    tables (rule- or prose-bounded regions, column gaps)     |
     |  - Figures: crops bounded by the figure's graphics          |
     |  - Text blocks without table/caption duplicates             |
     |  - Optional figure descriptions by a vision model           |
     |  - Bounding boxes and captions in extracted_manifest.json   |
     +------------------------------+------------------------------+
                                    |
                                    v
     +-------------------------------------------------------------+
     |  Stage 3: Reasoning agent (actor)                           |
     |  - Per-question evidence retrieval (MiniLM embeddings)      |
     |  - One batched LLM call answers all questions of a paper    |
     |  - Citations: [tbl_...], [img_...], [txt_...], [docx_txt_...]|
     +------------------------------+------------------------------+
                                    |
                                    v
     +-------------------------------------------------------------+
     |  Stage 4: Consistency auditor (critic, LLM-as-a-judge)      |
     |  - Audits the answers against the extracted evidence        |
     |  - FAIL feeds a critique back to the reasoner (retry)       |
     +------------------------------+------------------------------+
                                    | PASS / last attempt
                                    v
     +-------------------------------------------------------------+
     |  Stage 2: Grounding and evaluation                          |
     |  - Reference-based: exact match, token F1, semantic F1,     |
     |    BERTScore (when gold answers exist)                      |
     |  - Reference-free: citation validity, evidence alignment,   |
     |    NLI faithfulness, citation P/R/F1, CMCI v2.1             |
     +------------------------------+------------------------------+
                                    |
                                    v
                  +-----------------+-----------------+
                  |  Reports, dashboards and MCP API  |
                  +-----------------------------------+
```

---

## ✨ Key Features

* **Multimodal extraction from PDF and DOCX.** Caption-anchored tables (ruled, booktabs and unruled, including rotated landscape pages, merged and multi-row headers), figure crops bounded by their graphics, text blocks without duplicated table cells or captions, appendices after the bibliography kept. DOCX files are read in document order (tables, inline pictures, native Word charts with their data, shape-drawn diagrams, tab-separated tables).
* **Figure descriptions.** With `--verbalize-figures`, a vision model describes every figure once (type, labels, trend, readable values); the description becomes evidence. Cached per figure and stable across operating systems.
* **Agents see figures and tables.** Text is read; figures and tables are also *seen* as images (`--see-evidence`, default on). The answering agent can look at a figure, a table screenshot or a whole page and ask about it (`view_evidence`, `view_page`); the judge receives the images of the figures an answer cites (figure descriptions are model-written and can be wrong) and of cited tables when the exact checks cannot settle a claim. Each look is cached and its cost recorded.
* **Evidence-grounded reasoning.** Each question gets its own most relevant passages; all tables and figures are always available. Citations resolve to bounding boxes on the page.
* **Actor–critic loop with an agentic judge.** Stage 4 is an LLM-as-a-judge. The **agentic judge** (`--audit agentic`) verifies one answer at a time: exact tool checks per claim (do cited IDs exist, are the numbers in the cited evidence, NLI entailment), then the LLM confirms or dismisses each flag and may search the paper itself (`search_evidence`, `get_evidence`). Exact facts cannot be overridden. Only failed answers are asked again, with concrete fixes. The one-shot batch judge (`--audit llm`) and no judge (`--audit none`) remain for comparison. Truncated or incomplete judge replies are reported as `AUDIT_ERROR`, never as a false FAIL.
* **Reference-based and reference-free metrics** (see below), including the thesis' own **Cross-Modal Conflict Index (CMCI)**.
* **Reproducibility.** Temperature 0, SQLite cache of every LLM call (`data/.cache/llm_cache.db`), pinned metric libraries, `rescore_run.py` to re-score saved answers with new metric code at no API cost, and full traces (answers, citations, audit verdicts, CMCI decisions) per question.
* **Cost accounting.** Cost per stage, model and question, using the cost OpenRouter reports for each call; cache hits are counted separately from billed calls.
* **Streamlit UI and MCP servers** on top of the same pipeline core.

---

## 📂 Project Structure

```
├── config.py                       # Framework configuration (models, metric switches)
├── requirements.txt                # Python dependencies (metric libraries pinned)
├── .env.example                    # Environment variables template
├── evaluate_multi_papers.py        # CLI: run the full pipeline on a folder of papers
├── rescore_run.py                  # CLI: re-score a finished run with the current metric code
├── generate_master_report.py       # Master dashboard over a run's per-paper reports
├── run_vectara_benchmark.py        # Legacy Vectara runner (superseded by evaluate_multi_papers.py)
├── mcp_servers/
│   ├── data_server.py              # MCP: documents, tables, figures, text, queries
│   ├── pipeline_server.py          # MCP: extraction, reasoning, auditing, evaluation tools
│   ├── run_via_mcp.py              # Runner that calls the pipeline tools
│   └── test_client.py              # MCP server test client
├── src/
│   ├── pipeline_core.py            # Shared stage loop: extraction -> reasoning -> audit/retry -> evaluation
│   ├── datasets/                   # Dataset adapters (Vectara open_ragbench)
│   ├── models/                     # Pydantic models (manifest, query, pipeline trace)
│   ├── stage1_extraction/          # Text, table, figure and DOCX extractors; figure_verbalizer.py
│   ├── stage2_evaluation/          # Grounder, metrics, CMCI, conflict adjudicator, vision sidecar, evaluator
│   ├── stage3_reasoning/           # Reasoning agent (actor)
│   ├── stage4_consistency/         # Judges: one-shot auditor, agentic judge + its tools
│   └── utils/                      # LLM client and cache, cost tracker, vector store, UI runner, reports
├── ui/
│   ├── app.py                      # Streamlit entry point and overview
│   └── pages/                      # 1 upload · 2 pipeline · 3 dashboard · 4 evidence ·
│                                   # 5 comparison · 6 query bank
├── experiments/cmci_validation/    # CMCI validation: controlled cases, real-data review, injected conflicts
├── experiments/judge_validation/   # Judge validation with planted errors (catch rate, false alarms, cost)
├── experiments/labeling/           # Human labelling tools (CMCI conflicts, judge verdicts), separate from the UI
├── data/
│   ├── benchmark_queries.json      # General questions and per-paper custom questions
│   ├── benchmark_queries_vectara.json # Vectara open_ragbench questions with gold answers
│   ├── raw_inputs/                 # Input documents (PDF/DOCX); raw_inputs/vectara/ for Vectara papers
│   └── extracted_modalities/       # Extracted manifests, table CSVs/screenshots, figure crops
├── reports/                        # Per-run Stage 2 reports and master dashboards
└── tests/                          # 77 unit and integration tests
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.11 (tested with 3.11 on Windows and 3.13 on WSL/Ubuntu)
- Optional: an NVIDIA GPU for the evaluation models (≈ 10× faster Stage 2)

### 2. Setup

```bash
git clone https://github.com/harit-sarangi/Beyond-Text-Agentic-Framework-for-Verifying-LLM-Generated-Scientific-Knowledge.git
cd Beyond-Text-Agentic-Framework-for-Verifying-LLM-Generated-Scientific-Knowledge

python -m venv venv
# Windows (PowerShell):  .\venv\Scripts\Activate.ps1
# Linux / macOS / WSL:   source venv/bin/activate

pip install -r requirements.txt
python -m pytest tests -q          # 77 passed
```

**GPU check:** `python -c "import torch; print(torch.cuda.is_available())"`. If it prints `False` on a machine with an NVIDIA GPU, install the CUDA build:
```bash
pip install --force-reinstall torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
```

**Do not install `nltk`** in the evaluation environment: older code switched sentence splitting to nltk when it was present, and the metric libraries are pinned so that runs stay comparable (see `requirements.txt`).

After the evaluation models have been downloaded once, set `export HF_HUB_OFFLINE=1` (Linux/WSL) so that model loading does not wait on network checks.

### 3. Environment configuration

```bash
cp .env.example .env
```

```dotenv
OPENROUTER_API_KEY=your_openrouter_api_key
OPENAI_BASE_URL=https://openrouter.ai/api/v1
REASONING_LLM_MODEL=z-ai/glm-5.3-flash        # Stage 3 reasoner
AUDITOR_LLM_MODEL=google/gemini-3.8-flash     # Stage 4 judge (and default CMCI judge)
VISION_LLM_MODEL=google/gemini-3.5-flash-lite # figure descriptions
# Optional:
# CMCI_JUDGE_MODEL=...      # separate model for CMCI adjudication
# CMCI_ADJUDICATION=0       # NLI-only CMCI (v2) instead of v2.1
# CLIP_SCORE=1              # raw CLIP image-text score (off: not a thesis metric)
```

---

## 🧪 Running the Pipeline (CLI)

The CLI is the reference way to produce results; the UI runs the same engine with the same defaults
(both read them from `src/pipeline_core.py`).

**Default configuration** (chosen on the development set for accuracy, verifiability and cost):
routed answering (`--reasoner routed`), per-answer judge deciding in one call
(`--audit agentic --judge-tool-budget 0`), figures described by the vision model, agents see figure and table images (`--see-evidence`).

```bash
# The 20 Vectara papers in data/raw_inputs/vectara with the default configuration
python evaluate_multi_papers.py --corpus-dir data/raw_inputs/vectara

# Several papers at the same time (3 processes, one run folder)
python run_parallel.py --shards 3 -- --corpus-dir data/raw_inputs/docbench

# Selected documents only (matched by file name)
python evaluate_multi_papers.py --corpus-dir data/raw_inputs --doc-ids 2402.03953v4 TATQA

# Your own questions on selected papers (instead of their benchmark questions; --custom-mode add to combine)
python evaluate_multi_papers.py --corpus-dir data/raw_inputs/docbench --doc-ids N19-1421 \
    --custom-queries "How many tables does the paper contain?" "What does Figure 4 show?"

# Comparison configurations (ablations)
python evaluate_multi_papers.py --corpus-dir data/raw_inputs/vectara --audit none            # no judge
python evaluate_multi_papers.py --corpus-dir data/raw_inputs/vectara --reasoner batch --audit llm   # B0-style

# Remaining API budget (OpenRouter key) and next reset
python check_api_budget.py
```

| Flag | Meaning |
|---|---|
| `--corpus-dir` | Folder to search (recursively) for `*.pdf` / `*.docx`; default `data/raw_inputs` |
| `--reasoner {routed,batch,agentic,hybrid}` | Stage 3 answering. `routed` (default): document-level and figure questions to the tool-using agent, the rest in one batch prompt; `batch`: all questions in one prompt; `agentic`: every question with tools; `hybrid`: batch, agent only for "not found" answers |
| `--reasoner-tool-budget N` | Max tool calls per question for the agent (default 4) |
| `--audit {agentic,llm,none}` | Stage 4 judge: `agentic` per-answer judge (default), `llm` one-shot batch judge, `none` no judge (ablation) |
| `--judge-tool-budget N` | Searches per answer for the agentic judge: 0 (default) = one call per answer from the cited evidence and the exact checks; up to 4 |
| `--verbalize-figures` / `--no-verbalize-figures` | Describe figures with the vision model before reasoning (default on; cached, once per figure) |
| `--see-evidence` / `--no-see-evidence` | Agents see figures and tables as images: the answering agent may look at a figure, table or page, the judge gets the images of cited figures/tables (default on) |
| `--repeat N` | Repeated runs: repeat 1, 2, … ask the answering and judging models again (own cache per repeat); extraction, figure descriptions and evaluation are shared, so every repeat is scored the same way. 0 (default) = normal run |
| `--max-retries N` | Maximum reasoning attempts per paper (default 2) |
| `--include-universal` | Also ask the 6 general questions on papers that have benchmark questions |
| `--doc-ids ...` | Only documents whose file name contains one of these strings |
| `--vectara-sample N` | Download and run the top-N Vectara papers |
| `--queries-file`, `--custom-queries` | Your own questions (JSON/CSV/TXT file, or strings) |
| `--custom-mode {only,add}` | With your own questions: ask only them (default) or add them to the benchmark questions |
| `--run-id`, `--shard I/K` | Used by `run_parallel.py` |

**Question sets.** A paper gets its benchmark questions if `data/benchmark_queries_vectara.json` or `data/benchmark_queries.json` has an entry for it, otherwise the 6 general questions. Only benchmark questions with gold answers produce reference-based metrics.

**Extraction is reused.** If `data/extracted_modalities/<doc>/extracted_manifest.json` exists, extraction is skipped; delete it to re-extract.

**Outputs.**
- `reports/Stage_2_Reports/Stage_2_Report_<timestamp>/eval_<doc>/`: `eval_summary.json` (metrics), `pipeline_trace.json` (questions, answers, citations, audit verdicts, per-question metrics and CMCI decisions), `report.html`
- `reports/Master_Reports/Master_Report_<timestamp>/master_evaluation_dashboard.html` and `master_benchmark_report.log`

### Re-score a finished run (no API cost)

When only metric code changes, re-score the saved answers instead of re-running the models:
```bash
python rescore_run.py --run reports/Stage_2_Reports/Stage_2_Report_<timestamp> --label <name>
```

### Tests
```bash
python -m pytest tests -q
```

---

## 🖥️ Streamlit UI

```bash
streamlit run ui/app.py
```

* **Upload & Process:** choose documents and questions, see a cost and time estimate, and start a run. The sidebar settings *Describe figures with the vision model* (on) and *Also ask the 6 general questions on papers with benchmark questions* (off) match the CLI defaults, so UI and CLI runs are comparable.
* **Pipeline:** live status, logs, pause/resume/stop.
* **Dashboard / Comparison:** per-run and cross-run results.
* **Evidence:** extracted tables, figure crops (or chart data for native Word charts) and text blocks.
* **Query Bank:** general, dataset and custom questions.

The human labelling tools used to validate CMCI and the judge are not part of the UI; they run on their own:
`streamlit run experiments/labeling/cmci_labeling.py` and `streamlit run experiments/labeling/judge_labeling.py`
(the system's verdict stays hidden until an item is labelled; labels are appended to the review folder's `labels.jsonl`).

Evaluation models load on first use within a run (a few seconds on a GPU).

---

## 🔌 Model Context Protocol (MCP)

Two MCP servers expose the pipeline to any MCP host (Claude Desktop, Claude Code, other agents).
They use the same tools as the pipeline's own agents and the same defaults as the CLI and UI.

**`thesis-data`** (`mcp_servers/data_server.py`) — read-only, no API cost:
`list_documents`, `get_document_overview` (pages, words, header, sections), `get_text_blocks` (paged),
`get_tables`, `get_figures`, `search_evidence`, `get_evidence`, `get_page_text`, `count_term`,
`view_evidence` / `view_page` (the image of a figure, table or page, for the calling model to look at),
`check_citations` (exact checks of an answer's citations: IDs exist, numbers present, NLI),
`get_queries_for_doc`, `get_evaluation_report`.

**`thesis-pipeline`** (`mcp_servers/pipeline_server.py`) — calls LLMs (API cost, reported per call;
full runs are recorded in the cost ledger):
`extract_document`, `answer_questions` (cited answers), `verify_answer` (judge one answer, e.g. one the
calling agent wrote, against the paper), `evaluate_answers` (metrics), `run_full_pipeline`, `download_vectara_papers`.

```bash
python mcp_servers/run_via_mcp.py --list-tools                       # real MCP client (stdio)
python mcp_servers/run_via_mcp.py --overview docbench_17_N19-1421
python mcp_servers/run_via_mcp.py --check docbench_17_N19-1421 "Human accuracy is 88.9% [txt_p7_b81]."
python mcp_servers/run_via_mcp.py --verify docbench_17_N19-1421 "QUESTION" "ANSWER citing [ids]"
python mcp_servers/run_via_mcp.py --file data/raw_inputs/docbench/docbench_17_N19-1421.pdf --question "..."
RUN_MCP_E2E=1 pytest tests/test_mcp_servers.py   # MCP run = CLI run (from the cache)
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
| Exact match | SQuAD-normalised answer equals the gold answer (0 for long-form answers by construction) |
| Answer containment | Normalised gold answer contained in the answer |
| Token F1 | Multiset token overlap F1 (SQuAD) |
| Semantic F1 | Sentence-level soft F1 with MiniLM embeddings: P = mean over answer sentences of the best cosine to a gold sentence, R = mean over gold sentences of the best cosine to an answer sentence, F1 = 2PR/(P+R) |
| BERTScore F1 | Token-level contextual similarity to the gold answer |
| Modality accuracy | Cited modalities match the question's expected evidence sources (lenient: any; strict: share covered) |

### Reference-free (no gold answer needed)
| Metric | Definition |
|---|---|
| Citation validity | Share of citations that resolve to real extracted evidence (formerly "spatial precision") |
| Evidence alignment | Mean over answer sentences of the best embedding similarity to a cited chunk |
| Faithfulness (strict) | Share of answer claims entailed (NLI, `cross-encoder/nli-deberta-v3-base`) by **at least one** cited chunk |
| Faithfulness (image-checked) | A claim citing a figure or table that the item's text does not support is checked against the original **image** by an independent vision model (`VISUAL_SUPPORT_MODEL`, default gpt-4o); the score before this check is reported as `faithfulness_text`. `VISUAL_SUPPORT=0` switches it off |
| Faithfulness (lenient) | Also counts neutral claims that are close to cited evidence (cosine ≥ 0.40); a heuristic, reported separately |
| Contradiction rate | Share of claims the most relevant cited chunk contradicts |
| Citation precision / recall / F1 | ALCE-style, with NLI support: cited chunks that support a claim / claims supported by a cited chunk |
| **CMCI v2.1** | See below |

### Cross-Modal Conflict Index (CMCI v2.1), the thesis' signature metric
CMCI asks whether the evidence an answer cites **from different modalities** (text, tables, figures) disagrees about the answer's claims.
1. Evidence is grouped by modality; for each claim, an NLI model measures the stance of each modality's most relevant chunk (entails / contradicts).
2. Candidate conflicts: one modality entails the claim while another contradicts it, or one modality contains all the claim's numbers while a relevant chunk of another reports different ones.
3. An LLM judge confirms each candidate as `CONFLICT` or rejects it (`SCOPE_DIFFERENCE`, `NOT_ADDRESSED`, `CONSISTENT`).
4. CMCI = 100 × mean over comparable claims of the share of confirmed conflicting modality pairs. `N/A` when fewer than two modalities are cited or nothing is comparable (reported as coverage).

CMCI v1, the original embedding version (100 − mean pairwise cosine between modality groups), is still computed as a baseline (`cmci_v1_score`). Validation material is in `experiments/cmci_validation/`.

---

## 📚 References

* **RAGAS**: Es et al., *RAGAS: Automated Evaluation of Retrieval Augmented Generation*. [arXiv:2309.15217](https://arxiv.org/abs/2309.15217)
* **ARES**: Saad-Falcon et al., *ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems*. [arXiv:2311.10448](https://arxiv.org/abs/2311.10448)
* **ALCE**: Gao et al., *Enabling Large Language Models to Generate Text with Citations*, EMNLP 2023. [arXiv:2305.14627](https://arxiv.org/abs/2305.14627)
* **Cross-modal evidence conflict (CMC-Bench)**: *When Image and Text Disagree: Cross-Modal Evidence Conflict in Multimodal RAG*, MagMAR 2026. [ACL Anthology](https://aclanthology.org/2026.magmar-main.3/)
* **CLASH**: cross-modal contradiction detection benchmark. [arXiv:2511.19199](https://arxiv.org/abs/2511.19199)
* **BERTScore**: Zhang et al., *BERTScore: Evaluating Text Generation with BERT*, ICLR 2020. [arXiv:1904.09675](https://arxiv.org/abs/1904.09675)
* **DeBERTaV3**: He et al., *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training*. [arXiv:2111.09543](https://arxiv.org/abs/2111.09543)
* **Sentence-BERT**: Reimers & Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*, EMNLP 2019. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)
* **Vectara open_ragbench**: multimodal RAG benchmark over arXiv papers (Vectara).
* **Model Context Protocol (MCP)**: [modelcontextprotocol.io](https://modelcontextprotocol.io/)
