# Beyond Text: An Agentic Framework for Verifying LLM-Generated Scientific Knowledge Using Multimodal Evidence

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![MCP](https://img.shields.io/badge/MCP-Model%20Context%20Protocol-purple.svg)](https://modelcontextprotocol.io/)
[![UI](https://img.shields.io/badge/UI-Streamlit-red.svg)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/tests-235%20passing-brightgreen.svg)](tests/)

Ask a language model about a scientific paper and you get a fluent answer. But is it right, and where in the paper
does it come from? This framework answers questions about PDF and Word documents **and checks every answer against
the document itself**: its text, its tables and its figures.

A small example shows why that matters. Asked for single-paragraph BERT's F1 score in the open-domain setting, the
system answered **38.40**, citing two tables of the paper. The benchmark's gold answer is **38.06**, taken from the
paper's text. Both values are printed in the same paper. The answer is scored *wrong*, yet every word of it is backed
by its evidence. The framework's conflict measure (CMCI) is what notices the real problem: the paper contradicts
itself.

This repository holds the code of a Master's thesis (Leibniz University Hannover, 2026).

---

## What it does

Every document goes through four stages:

1. **Extraction.** The document becomes a list of evidence pieces: text blocks, tables and figures. Each piece has an
   ID, a page and a box on that page. A vision model describes every figure once.
2. **Answering.** Every sentence of an answer must cite evidence IDs such as `[tbl_p3_1_table_1]`. Most questions
   are answered in one batch call. Questions about the whole document or about a figure go to a tool-using agent,
   which can read pages, count terms and look at figures, tables and pages.
3. **Judging.** Code first checks each answer exactly: do the cited IDs exist, are the numbers in the cited
   evidence, does an NLI model find the claim supported? Then one LLM verdict confirms or dismisses each flag.
   Only failed answers are sent back for revision.
4. **Evaluation.** Three separate families of measures, never merged into one score:
   - *reference-based*: is the answer correct against a gold answer?
   - *reference-free*: is it backed by what it cites? This needs no gold answer.
   - *abstention*: does the system say "Not found in the document" when the document is silent?

   The **Cross-Modal Conflict Index (CMCI)** adds a fourth signal: does the cited text disagree with the cited
   tables or figures?

The pipeline has no dataset-specific code. Any PDF or Word document works, and runs can mix datasets.

## Results at a glance

From the final runs of the thesis: 1,162 documents, 7,407 questions, code tag `code-freeze-2026-10-21`.

| | |
|---|---|
| Correct answers | 86 % DocBench, 85 % Vectara open_ragbench; 48 % exact label sets on KG-EmpiRE |
| Citations that point to real evidence | at least 97.6 % |
| Statements confirmed by the strict faithfulness check | 42–62 %, a lower bound (estimated 49–66 %) |
| Planted invented citations caught by the judge | 100 % (a one-shot judge: 29 %) |
| CMCI | precision 0.91 on a labelled set; 11 of 16 conflicts it confirmed are real inconsistencies in papers |
| Agreement with blind human raters on correctness | 91 % of 45 answers |
| Cost | about $0.003 per question |
| Three datasets never seen in development | ran without a code change |

---

## Quick start

**You need** Python 3.11 or newer and an [OpenRouter](https://openrouter.ai/) API key. An NVIDIA GPU is optional but
makes the local evaluation models about 11× faster.

```bash
git clone https://github.com/harit-sarangi/Beyond-Text-Agentic-Framework-for-Verifying-LLM-Generated-Scientific-Knowledge.git
cd Beyond-Text-Agentic-Framework-for-Verifying-LLM-Generated-Scientific-Knowledge

python -m venv venv
source venv/bin/activate            # Windows PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt     # exact thesis versions: requirements-lock.txt
python -m pytest tests -q           # 235 passed

cp .env.example .env                # then put your key in .env
```

```dotenv
OPENROUTER_API_KEY=your_openrouter_api_key
OPENAI_BASE_URL=https://openrouter.ai/api/v1
```

If `python -c "import torch; print(torch.cuda.is_available())"` prints `False` on a machine with an NVIDIA GPU,
install the CUDA build of PyTorch:
`pip install --force-reinstall torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130`.

There are three ways to use the framework. All three run the same pipeline core (`src/pipeline_core.py`) with the
same defaults.

### 1. The app

```bash
streamlit run ui/app.py
```

| Page | What it is for |
|---|---|
| **Home** | What the system does, the latest run and the remaining budget |
| **New run** | Choose documents (a dataset, your own files or a search), questions, settings and the model of each role. Shows a cost estimate against the budget, and the same run as a terminal command |
| **Live run** | Progress and cost while a run works. Pause, stop, continue a stopped run, retry failed papers |
| **Results** | The measures of one run, and every question opened up: answer, citations, judge rounds and detected conflicts |
| **Compare** | Two runs side by side. It first says whether they can be compared at all, then shows the paired differences with 95 % intervals |
| **Evidence** | Any document as the system sees it: every extracted piece drawn on its page |
| **Questions** | The question sets: dataset questions, the 8 general questions and your own |
| **Guide** | How the system works and a glossary of every measure, in plain words |

Light and dark mode: menu at the top right → Settings. The pages of the first interface are kept, unused, in
`ui/old_pages/`.

### 2. The command line

The command line is the reference way to produce results.

```bash
# All papers in a folder, default configuration
python evaluate_multi_papers.py --corpus-dir data/raw_inputs/vectara

# Selected documents, with your own questions
python evaluate_multi_papers.py --corpus-dir data/raw_inputs --doc-ids N19-1421 \
    --custom-queries "How many tables does the paper contain?" "What does Figure 4 show?"

# Several processes on one run
python run_parallel.py --shards 2 -- --corpus-dir data/raw_inputs/docbench

# Remaining API budget
python check_api_budget.py
```

| Flag | Meaning |
|---|---|
| `--corpus-dir` | Folder searched for `*.pdf` and `*.docx` (default `data/raw_inputs`) |
| `--doc-ids` | Only documents whose file name contains one of these strings |
| `--queries-file`, `--custom-queries` | Your own questions (file or strings); `--custom-mode add` keeps the benchmark questions too |
| `--reasoner {routed,batch,agentic}` | How questions are answered; `routed` is the default |
| `--audit {agentic,llm,none}` | The judge: `agentic` (default), `llm` one-shot, or `none` |
| `--no-see-evidence` | Text only: agents do not look at figure and table images |
| `--repeat N` | A repeated run with fresh answers and verdicts (same extraction and scoring) |
| `--run-id ID` | Continue a stopped run; finished papers are skipped |

A run leaves everything in `reports/Stage_2_Reports/<run>/`. There is one folder per document, holding
`pipeline_trace.json` (every answer, citation, judge round and measure) and a `report.html`. Every paid run is also
added to `reports/cost_ledger.jsonl`.

### 3. MCP: for other AI agents

The [Model Context Protocol](https://modelcontextprotocol.io/) lets an AI agent call the tools of another program.
Two servers make the framework available to any MCP host, such as Claude Code or Claude Desktop:

- **`thesis-data`** is read-only and free. It lists documents and returns text blocks, tables, figures, pages and
  images. It searches evidence, counts terms, and checks an answer's citations with the judge's exact checks
  (`check_citations`).
- **`thesis-pipeline`** calls models and reports their cost. It extracts a document, answers questions, verifies an
  answer (also one the calling agent wrote), evaluates answers, and runs the full pipeline.

Claude Code picks both servers up from `.mcp.json`. For Claude Desktop, add them to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "thesis-pipeline": { "command": "python", "args": ["-m", "mcp_servers.pipeline_server"], "cwd": "/path/to/repository" },
    "thesis-data":     { "command": "python", "args": ["-m", "mcp_servers.data_server"],     "cwd": "/path/to/repository" }
  }
}
```

To try the servers without a host: `python mcp_servers/run_via_mcp.py --list-tools`.

---

## Use your own dataset

A new dataset needs **no code change**, only two things:

1. **Documents** in a folder (`*.pdf` or `*.docx`). The file name without its extension is the document ID.
2. **Questions** in one JSON file, `{document ID: [question, ...]}`, passed with `--queries-file`. A document without
   questions gets the 8 general questions, which are scored without gold answers.

Which measures a question gets depends only on its fields:

| Field | Required | Effect |
|---|---|---|
| `query_id`, `question` | yes | The question. Put any instruction, such as a list of allowed labels, into the question text |
| `ground_truth` | no | Gold answer: enables the overlap scores (token F1, semantic F1, BERTScore) |
| `judge_correctness` | no | `true`: an LLM judge decides whether the answer matches `ground_truth` |
| `none_gold` | no | `true`: the document does not contain the answer, so "not found" is the correct reply |
| `answer_type`, `gold_labels` | no | `label`, `label_set` or `text_list`: label accuracy and label F1 |
| `expected_modality` | no | `text`, `table`, `image` or `multi`: checks that the answer cites the right kind of evidence |
| `question_type`, `dataset` | no | Used to group results in the reports |

```json
{
  "paper_001": [
    {"query_id": "q1", "question": "Which corpus is used for training?",
     "ground_truth": "<gold answer>", "judge_correctness": true, "dataset": "my_dataset"}
  ]
}
```

```bash
python evaluate_multi_papers.py --corpus-dir data/raw_inputs/my_dataset --queries-file my_questions.json
```

The adapters in `src/datasets/` (Vectara open_ragbench, KG-EmpiRE, DocBench) are three worked examples.

## Datasets of the thesis

| Dataset | What it contributes | Adapter |
|---|---|---|
| [KG-EmpiRE](https://doi.org/10.1109/RE59067.2024.00063) (ORKG) | IEEE Requirements Engineering papers; six curated fields per paper become questions with label answers | `src/datasets/orkg_adapter.py` |
| [DocBench](https://github.com/Anni-Zou/DocBench) | Documents from five domains with text, table, figure, metadata and unanswerable questions | `src/datasets/docbench_adapter.py` |
| [Vectara open_ragbench](https://huggingface.co/datasets/vectara/open_ragbench) | arXiv papers with questions, gold answers and the modality of the source | `src/datasets/vectara_adapter.py` |

QASPER, SPIQA and MMLongBench-Doc were used once, unchanged, as unseen datasets (`experiments/new_datasets/`). PDFs
and datasets are not redistributed in this repository.

## Models

Six roles. Each can be changed in the app, by a command-line flag, by an MCP option or in `.env`, and every run records
which models it used. The defaults come from four companies, so no model judges answers from its own company.

| Role | Default | Command-line flag |
|---|---|---|
| Figure descriptions | `openai/gpt-6-luna` | `--vision-model` |
| Answering (batch and agent) | `z-ai/glm-5.3-flash` | `--reasoning-model` |
| Judge | `google/gemini-3.8-flash` | `--auditor-model` |
| Correctness judge (evaluation) | `qwen/qwen3.8-omni-flash` | `--answer-judge-model` |
| Image check of faithfulness (evaluation) | `qwen/qwen3.8-omni-flash` | `--visual-support-model` |
| CMCI conflict check (evaluation) | `google/gemini-3.8-flash` | `--cmci-model` |

Local models run on your machine: a DeBERTa-v3 NLI model for claim support, and MiniLM embeddings for retrieval.

## How CMCI works

CMCI asks whether the evidence an answer cites **from different modalities** (text, tables, figures) disagrees about
the answer's claims.

1. For each claim, an NLI model measures each modality's stance: does it support or contradict the claim?
2. Candidate conflicts are pairs where one modality supports the claim and another contradicts it, and pairs that
   give different numbers for the same quantity.
3. An LLM adjudicator confirms a candidate only under a strict definition: same quantity, same condition,
   incompatible statements. Rounding (38.0611 vs 38.06) is not a conflict.
4. CMCI = 100 × the share of comparable modality pairs that conflict, averaged over the claims. It is `N/A` when an
   answer cites fewer than two modalities.

---

## Reproducing the thesis results

- **Code:** tag [`code-freeze-2026-10-21`](../../tree/code-freeze-2026-10-21). The pipeline, measures and models of
  the final runs are frozen there. Later commits change only the user interface and this README.
- **Environment:** WSL2 (Ubuntu 24.04), Python 3.13, `pip install -r requirements-lock.txt`. Every run records its
  environment and code commit in `run_config.json`, and a run refuses to continue on a different commit.
- **Deterministic as far as possible:** temperature 0 and a cache of every model call. Repeated runs still vary by a
  few points, because providers do not guarantee identical outputs.
- **Useful tools:**

```bash
python check_final_run.py --corpus-dir <folder>       # before a run: code, environment, data paths, budget
python inspect_run.py <run-id>                        # check a demo run or a running run
python analyze_runs.py Stage_2_Report_<run>           # per-dataset summary with 95 % intervals
python analyze_runs.py Stage_2_Report_<A> Stage_2_Report_<B> --compare   # paired comparison
python rescore_run.py --run reports/Stage_2_Reports/Stage_2_Report_<run> --label <name>   # re-score, no API cost
```

The validation experiments (planted errors for the judge, the CMCI validation set, figure-description models) are in
`experiments/`, one folder each. The human labelling tools in `experiments/labeling/` were used to produce the human
labels of the thesis. They are not part of the framework.

## Project structure

```
├── evaluate_multi_papers.py   # command line: run the pipeline on a folder of documents
├── config.py                  # models and measure settings
├── src/
│   ├── pipeline_core.py       # the shared engine behind the command line, the app and MCP
│   ├── stage1_extraction/     # text, tables, figures, figure descriptions
│   ├── stage3_reasoning/      # batch answering, the tool-using agent, routing
│   ├── stage4_consistency/    # the judge and its exact checks
│   ├── stage2_evaluation/     # all measures, CMCI, correctness judge
│   ├── datasets/              # adapters: Vectara, KG-EmpiRE, DocBench
│   └── utils/                 # model client, cache, cost ledger, reports
├── ui/                        # the Streamlit app (views/ = the pages, old_pages/ = the first interface)
├── mcp_servers/               # the two MCP servers and a test client
├── experiments/               # validation experiments and labelling tools
└── tests/                     # 235 tests
```

The folder numbers follow the first design, in which evaluation was stage 2. They were kept so that older runs stay
readable. The run order is extraction → answering → judging → evaluation.

## References

* **RAGAS**: Es et al., *RAGAS: Automated Evaluation of Retrieval Augmented Generation*. [arXiv:2309.15217](https://arxiv.org/abs/2309.15217)
* **ALCE**: Gao et al., *Enabling Large Language Models to Generate Text with Citations*, EMNLP 2023. [arXiv:2305.14627](https://arxiv.org/abs/2305.14627)
* **FActScore**: Min et al., *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation*, EMNLP 2023. [arXiv:2305.14251](https://arxiv.org/abs/2305.14251)
* **DeBERTaV3**: He et al., *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training*. [arXiv:2111.09543](https://arxiv.org/abs/2111.09543)
* **Sentence-BERT**: Reimers & Gurevych, *Sentence-BERT*, EMNLP 2019. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)
* **BERTScore**: Zhang et al., ICLR 2020. [arXiv:1904.09675](https://arxiv.org/abs/1904.09675)
* **KG-EmpiRE**: Karras, Wernlein, Klünder, Auer, ESEM 2023, [DOI](https://doi.org/10.1109/ESEM56168.2023.10304795); Karras, RE 2024, [DOI](https://doi.org/10.1109/RE59067.2024.00063)
* **ORKG**: Jaradeh et al., K-CAP 2019. [DOI](https://doi.org/10.1145/3360901.3364435)
* **DocBench**: Zou et al. [arXiv:2407.10701](https://arxiv.org/abs/2407.10701)
* **Vectara open_ragbench**: [Hugging Face](https://huggingface.co/datasets/vectara/open_ragbench)
* **Model Context Protocol**: [modelcontextprotocol.io](https://modelcontextprotocol.io/)

## Acknowledgements and use of AI assistance

Large language models were used as assistants in this project, in particular Anthropic's **Claude** (via Claude Code):
for help with writing and refactoring code, debugging, tests, documentation, literature search and checking
references, and for analysing experiment results. The author designed the framework and its research questions,
decided on every change, ran and reviewed the experiments, and is responsible for the code, the results and their
interpretation.
