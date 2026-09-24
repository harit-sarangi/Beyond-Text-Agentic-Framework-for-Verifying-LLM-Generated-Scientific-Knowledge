# Beyond Text: An Agentic Framework for Verifying LLM-Generated Scientific Knowledge Using Multimodal Evidence

An end-to-end multimodal agentic architecture designed for complex document intelligence, deep knowledge extraction, ground-truth-anchored multi-step reasoning, and strict factual consistency verification.

---

## 🏗️ Architecture Overview

The framework processes multimodal research papers and structured documents across four cohesive stages:

```
                  +-----------------------------------+
                  |      Raw Input Document (PDF/DOCX)|
                  +-----------------+-----------------+
                                    |
                                    v
     +-------------------------------------------------------------+
     |  Stage 1: Modality Extraction (Text, Tables, Images)        |
     |  - Multi-engine parsing (PyMuPDF, pdfplumber, python-docx)  |
     |  - Manifest generation & modality structuring               |
     +------------------------------+------------------------------+
                                    |
                                    v
     +-------------------------------------------------------------+
     |  Stage 2: Multimodal Grounding & Evaluation                 |
     |  - Dense embedding retrieval & Vector store                 |
     |  - Semantic similarity, BERTScore, & Faithfulness scoring   |
     |  - Vision LLM sidecar for visual artifact grounding         |
     +------------------------------+------------------------------+
                                    |
                                    v
     +-------------------------------------------------------------+
     |  Stage 3: Multi-Step Reasoning Agent                        |
     |  - Dynamic query decomposition & modality synthesis         |
     |  - LLM client with retry logic & caching layer              |
     +------------------------------+------------------------------+
                                    |
                                    v
     +-------------------------------------------------------------+
     |  Stage 4: Consistency & Factuality Audit                    |
     |  - Cross-modality contradiction detection                   |
     |  - Hallucination scoring & self-correction trace            |
     +------------------------------+------------------------------+
                                    |
                                    v
                  +-----------------+-----------------+
                  |   Evaluation Dashboards & Reports |
                  +-----------------------------------+
```

---

## 📂 Project Structure

```
├── config.py                       # Global framework configuration dataclasses
├── requirements.txt                # Python dependencies
├── .env.example                    # Sample environment variables template
├── evaluate_multi_papers.py        # Multi-paper evaluation pipeline runner
├── generate_master_report.py       # Aggregated master benchmark dashboard generator
├── run_vectara_benchmark.py        # Vectara benchmark runner
├── src/
│   ├── datasets/                   # Benchmark datasets & adapters (e.g. Vectara)
│   ├── models/                     # Data models (Manifest, Query, Trace, Evaluation)
│   ├── stage1_extraction/          # Text, Table, DOCX, & Image extractors
│   ├── stage2_evaluation/          # Grounder, Vision sidecar, & Metrics
│   ├── stage3_reasoning/           # Multi-step reasoning agent
│   ├── stage4_consistency/         # Consistency auditor agent
│   └── utils/                      # LLM clients, Cost tracking, Caching, Rendering
├── data/
│   ├── benchmark_queries.json      # Evaluation benchmark queries
│   ├── raw_inputs/                 # Input documents (PDF/DOCX)
│   └── extracted_modalities/       # Generated extraction artifacts
├── reports/                        # HTML reports and trace evaluation summaries
└── tests/                          # Unit and integration test suite
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+ (Python 3.11 / 3.13 supported)
- Git

### 2. Clone and Setup Environment

```bash
# Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# Create a virtual environment
python -m venv venv

# Activate virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Configuration

Copy `.env.example` to `.env` and provide your API keys:

```bash
cp .env.example .env
```

Configure your `.env` parameters:
```dotenv
OPENROUTER_API_KEY=your_openrouter_or_openai_api_key
OPENAI_BASE_URL=https://openrouter.ai/api/v1
REASONING_LLM_MODEL=z-ai/glm-5.3-flash
AUDITOR_LLM_MODEL=google/gemini-3.8-flash
```

---

## 🧪 Running Evaluations & Benchmarks

### Run Multi-Paper Evaluation
```bash
python evaluate_multi_papers.py
```

### Run Vectara Hallucination Benchmark
```bash
python run_vectara_benchmark.py
```

### Generate Master Evaluation Dashboard
```bash
python generate_master_report.py
```

### Run Test Suite
```bash
pytest tests/
```

---

## 📊 Evaluation & Metrics
- **Faithfulness Score**: Measures alignment between generated answers and grounded modal contexts.
- **Semantic F1 / BERTScore**: Contextual embedding similarity for open-ended queries.
- **Cost & Token Tracking**: Detailed per-stage token usage and cost accounting.
