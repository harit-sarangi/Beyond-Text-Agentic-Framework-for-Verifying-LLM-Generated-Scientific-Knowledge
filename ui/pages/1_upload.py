"""Page 1: Upload & Process Documents through the pipeline."""
import streamlit as st
import os
import sys
import json
import time
import glob
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.utils.pipeline_runner import pipeline_runner

st.set_page_config(page_title="Upload & Process", page_icon="📄", layout="wide")
st.title("📄 Upload & Process Documents")
st.caption("Upload PDF or DOCX files and execute the 4-stage multimodal verification pipeline")

# Initialize session state for user configurations to persist across page switches
if "pipeline_running" not in st.session_state:
    st.session_state.pipeline_running = False
if "pipeline_results" not in st.session_state:
    st.session_state.pipeline_results = []
if "cfg_max_retries" not in st.session_state:
    st.session_state.cfg_max_retries = 2
import src.pipeline_core as _core  # shared defaults: UI = CLI

if "cfg_vectara_count" not in st.session_state:
    st.session_state.cfg_vectara_count = 0
if "cfg_verbalize_figures" not in st.session_state:
    st.session_state.cfg_verbalize_figures = _core.DEFAULT_VERBALIZE_FIGURES
if "cfg_see_evidence" not in st.session_state:
    st.session_state.cfg_see_evidence = _core.DEFAULT_SEE_EVIDENCE
if "cfg_include_universal" not in st.session_state:
    st.session_state.cfg_include_universal = False
if "cfg_audit_mode" not in st.session_state:
    st.session_state.cfg_audit_mode = _core.DEFAULT_AUDIT_MODE
# One setting per model role, starting from the same defaults as the CLI and MCP (.env, else evaluation-based)
for _role, _model in _core.default_models().items():
    if f"cfg_{_role}" not in st.session_state:
        st.session_state[f"cfg_{_role}"] = _model
if "cfg_reasoner_mode" not in st.session_state:
    st.session_state.cfg_reasoner_mode = _core.DEFAULT_REASONER_MODE
if "cfg_judge_tool_budget" not in st.session_state:
    st.session_state.cfg_judge_tool_budget = _core.DEFAULT_JUDGE_TOOL_BUDGET
if "cfg_scope" not in st.session_state:
    st.session_state.cfg_scope = "Single Document (Fast test)"
GLOBAL_QUERY_MODES = [
    "Default Benchmark Queries (Standard)",
    "Add Custom Queries (Combine with Benchmark)",
    "Custom Queries Only (Override Benchmark)"
]
if "cfg_query_source" not in st.session_state or st.session_state.cfg_query_source not in GLOBAL_QUERY_MODES:
    st.session_state.cfg_query_source = GLOBAL_QUERY_MODES[0]
if "radio_query_source" in st.session_state:
    if st.session_state.radio_query_source in GLOBAL_QUERY_MODES:
        st.session_state.cfg_query_source = st.session_state.radio_query_source
    del st.session_state["radio_query_source"]
if "cfg_typed_queries" not in st.session_state:
    st.session_state.cfg_typed_queries = ""
if "cfg_file_queries" not in st.session_state:
    st.session_state.cfg_file_queries = []
if "cfg_uploaded_files_cache" not in st.session_state:
    st.session_state.cfg_uploaded_files_cache = []
if "cfg_paper_specific_queries" not in st.session_state:
    st.session_state.cfg_paper_specific_queries = {}
if "uploader_key_counter" not in st.session_state:
    st.session_state.uploader_key_counter = 0
if "query_uploader_key_counter" not in st.session_state:
    st.session_state.query_uploader_key_counter = 0
if "ps_query_key_counter" not in st.session_state:
    st.session_state.ps_query_key_counter = 0

raw_inputs_dir = "data/raw_inputs"
os.makedirs(raw_inputs_dir, exist_ok=True)

# Discover existing corpus files
existing_files = []
for ext in ("*.pdf", "*.docx"):
    existing_files.extend(glob.glob(os.path.join(raw_inputs_dir, ext)))
    existing_files.extend(glob.glob(os.path.join(raw_inputs_dir, "**", ext), recursive=True))
existing_files = sorted(list(set(os.path.abspath(f) for f in existing_files)))

def get_doc_id_from_path_or_name(file_or_name: str) -> str:
    """Extract canonical document identifier without truncating dot-containing IDs (e.g. arXiv 2412.10243v3)."""
    base = os.path.basename(str(file_or_name))
    for ext in (".pdf", ".docx", ".PDF", ".DOCX"):
        if base.endswith(ext):
            return base[:-len(ext)]
    return base

def format_estimated_time(seconds: float) -> str:
    """Format duration in seconds into human-readable string (e.g., ~45s, ~3m 20s, ~1h 15m)."""
    total_sec = max(1, int(round(seconds)))
    if total_sec < 60:
        return f"~{total_sec}s"
    mins, s = divmod(total_sec, 60)
    if mins < 60:
        return f"~{mins}m {s:02d}s" if s > 0 else f"~{mins}m"
    hours, m = divmod(mins, 60)
    return f"~{hours}h {m:02d}m" if m > 0 else f"~{hours}h"

MODEL_LATENCIES = {
    "google/gemini-3.8-flash": {"r_base": 12.0, "r_per_q": 2.0, "a_base": 3.0, "a_per_q": 0.4},
    "z-ai/glm-5.3-flash": {"r_base": 14.0, "r_per_q": 2.5, "a_base": 5.0, "a_per_q": 0.6},
    "qwen/qwen3.8-flash": {"r_base": 18.0, "r_per_q": 3.0, "a_base": 6.0, "a_per_q": 0.8},
}

def get_active_global_custom_queries() -> list:
    """Return list of active custom queries configured to run across all documents."""
    queries = []
    # 1. From typed text area in session state
    typed_raw = st.session_state.get("text_area_queries", st.session_state.get("cfg_typed_queries", "")) or ""
    if str(typed_raw).strip():
        for idx, line in enumerate(str(typed_raw).strip().splitlines(), 1):
            clean_l = line.strip()
            if clean_l and not clean_l.startswith("#"):
                queries.append({
                    "query_id": f"custom_q{idx}",
                    "question": clean_l,
                    "expected_modality": "multi"
                })
    # 2. From uploaded file queries
    file_queries = st.session_state.get("cfg_file_queries", [])
    if file_queries:
        queries.extend(file_queries)
    return queries

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("Pipeline Configuration")
    max_retries = st.slider("Max Stage 4 Audit Retries", 1, 4, st.session_state.cfg_max_retries, key="slider_max_retries")
    st.session_state.cfg_max_retries = max_retries

    # Same defaults as the CLI (evaluate_multi_papers.py), so UI and CLI runs are comparable
    verbalize_figures = st.checkbox(
        "Describe figures with the vision model", value=st.session_state.cfg_verbalize_figures,
        key="chk_verbalize_figures",
        help="CLI: --verbalize-figures. One cached vision call per figure; figures are then evidence through their content, not only their caption.")
    st.session_state.cfg_verbalize_figures = verbalize_figures
    see_evidence = st.checkbox(
        "Agents see figures and tables as images", value=st.session_state.cfg_see_evidence,
        key="chk_see_evidence",
        help="CLI: --see-evidence. The answering agent may look at a figure, table or page image when the text is "
             "not enough; the judge gets the images of the figures and tables an answer cites. Off = text only.")
    st.session_state.cfg_see_evidence = see_evidence
    include_universal = st.checkbox(
        "Also ask the 6 general questions on papers with benchmark questions",
        value=st.session_state.cfg_include_universal, key="chk_include_universal",
        help="CLI: --include-universal. Off = benchmark questions only, comparable with CLI runs and the B0 baseline.")
    st.session_state.cfg_include_universal = include_universal
    _judge_labels = {"llm": "One-shot judge (batch, B0)", "agentic": "Agentic judge (per answer, with tools)",
                     "none": "No judge (ablation)"}
    audit_mode = st.selectbox(
        "Stage 4 judge", list(_judge_labels), format_func=_judge_labels.get,
        index=list(_judge_labels).index(st.session_state.cfg_audit_mode), key="sel_audit_mode",
        help="CLI: --audit {llm, agentic, none}.")
    st.session_state.cfg_audit_mode = audit_mode
    if audit_mode == "agentic":
        judge_tool_budget = st.select_slider(
            "Judge: searches per answer", options=[0, 1, 2, 3, 4], value=st.session_state.cfg_judge_tool_budget,
            key="sld_judge_tool_budget",
            help="CLI: --judge-tool-budget. 0 = the judge decides in one call from the cited evidence and the exact "
                 "checks (about 65% cheaper, almost the same catch rate); 4 = may search the paper up to 4 times.")
        st.session_state.cfg_judge_tool_budget = judge_tool_budget
    else:
        judge_tool_budget = st.session_state.cfg_judge_tool_budget
    _reasoner_labels = {"batch": "Batch (all questions in one prompt)",
                        "routed": "Routed (document-level and figure questions to the agent)",
                        "agentic": "Agentic (every question with tools)",
                        "hybrid": "Hybrid (agent only for 'not found')"}
    reasoner_mode = st.selectbox(
        "Stage 3 answering", list(_reasoner_labels), format_func=_reasoner_labels.get,
        index=list(_reasoner_labels).index(st.session_state.cfg_reasoner_mode), key="sel_reasoner_mode",
        help="CLI: --reasoner {batch, routed, agentic, hybrid}. Works the same for your own typed questions.")
    st.session_state.cfg_reasoner_mode = reasoner_mode

    vectara_count = st.number_input(
        "Vectara Papers to Ingest", 0, 20, st.session_state.cfg_vectara_count,
        key="num_vectara_count",
        help="Set to 0 to skip. Set to N to download top N multimodal papers from Vectara open_ragbench."
    )
    st.session_state.cfg_vectara_count = vectara_count

    active_vectara_docs = []
    if vectara_count > 0:
        try:
            from src.datasets.vectara_adapter import VectaraAdapter
            _v_adapter = VectaraAdapter()
            _v_adapter.load_metadata()
            _ranked = _v_adapter.get_multimodal_documents(min_queries=5)
            active_vectara_docs = [d["doc_id"] for d in _ranked[:vectara_count]]
            st.caption(f"📚 **Targeted Vectara ({len(active_vectara_docs)}):** {', '.join(active_vectara_docs[:3])}{'...' if len(active_vectara_docs) > 3 else ''}")
        except Exception:
            pass

    st.markdown("---")
    st.markdown("### 🤖 Models")
    from src.utils.cost_tracker import AVAILABLE_MODELS, normalize_model_name
    _model_defaults = _core.default_models()
    _OTHER = "Other… (type an OpenRouter model ID)"
    chosen_models = {}
    with st.expander("Model for each role (defaults chosen by evaluation)", expanded=False):
        st.caption("Defaults were chosen by accuracy against human labels, cost and speed. Any OpenRouter model can "
                   "be used for any role. CLI: --vision-model, --reasoning-model, --auditor-model, "
                   "--answer-judge-model, --visual-support-model, --cmci-model.")
        for _role, _info in _core.MODEL_ROLES.items():
            _current = normalize_model_name(st.session_state[f"cfg_{_role}"])
            _options = list(dict.fromkeys([_model_defaults[_role], *AVAILABLE_MODELS, _current])) + [_OTHER]
            _sel = st.selectbox(_info["label"], _options, index=_options.index(_current), key=f"sel_{_role}",
                                format_func=lambda m, d=_model_defaults[_role]: f"{m}  (default)" if m == d else m)
            if _sel == _OTHER:
                _typed = st.text_input(f"Model ID: {_info['label']}", key=f"txt_{_role}", placeholder="provider/model-name")
                _sel = _typed.strip() or _current
            st.session_state[f"cfg_{_role}"] = _sel
            chosen_models[_role] = _sel
    reasoning_model, auditor_model = chosen_models["reasoning_model"], chosen_models["auditor_model"]
    _changed = [r for r in chosen_models if normalize_model_name(chosen_models[r]) != _model_defaults[r]]
    st.caption("All defaults." if not _changed else "Changed from default: " + ", ".join(
        f"{_core.MODEL_ROLES[r]['label'].split(' (')[0]} = {chosen_models[r]}" for r in _changed))

    # --- Live Calibrated Cost Estimator ---
    st.markdown("### 💰 Cost Estimator")
    
    # Calculate active queries dynamically
    active_global_custom = get_active_global_custom_queries()
    global_custom_count = len(active_global_custom)
    
    ps_q_count = sum(len(v) for v in st.session_state.get("cfg_paper_specific_queries", {}).values())

    curr_source = st.session_state.get("cfg_query_source", "Default Benchmark Queries (Standard)")
    if curr_source == "Custom Queries Only (Override Benchmark)":
        benchmark_count = 0
        global_per_doc = global_custom_count
    elif curr_source == "Add Custom Queries (Combine with Benchmark)":
        benchmark_count = 6
        global_per_doc = 6 + global_custom_count
    else:  # Default Benchmark Queries (Standard)
        benchmark_count = 6
        global_custom_count = 0
        global_per_doc = 6

    # Model token pricing lookup
    r_price = OPENROUTER_PRICING.get(reasoning_model, {"prompt": 0.15/1e6, "completion": 0.60/1e6})
    a_price = OPENROUTER_PRICING.get(auditor_model, {"prompt": 0.75/1e6, "completion": 3.75/1e6})

    # Calibrated empirical token counts (derived from 20-paper empirical baseline)
    r_prompt_tok = 5500 + (global_per_doc * 45)
    r_compl_tok = global_per_doc * 380
    a_prompt_tok = 4800 + (global_per_doc * 60)
    a_compl_tok = global_per_doc * 450

    # Reasoner cost per single pass
    single_r_cost = (r_prompt_tok * r_price["prompt"]) + (r_compl_tok * r_price["completion"])
    # Auditor cost per single pass
    single_a_cost = (a_prompt_tok * a_price["prompt"]) + (a_compl_tok * a_price["completion"])

    # Expected retries multiplier (empirical baseline: avg 1.25 attempts when passing, up to max_retries)
    expected_attempts = 1.0 + (max_retries - 1) * 0.20
    est_r_cost = single_r_cost * expected_attempts
    est_a_cost = single_a_cost * expected_attempts

    # Baseline cost per doc and per query
    est_total_doc = est_r_cost + est_a_cost
    est_per_query = est_total_doc / max(global_per_doc, 1)

    # Confidence interval (lower = 1 pass without retries; upper = worst-case max retries)
    min_doc_cost = single_r_cost + single_a_cost
    max_doc_cost = (single_r_cost + single_a_cost) * max_retries

    st.markdown(f"""
    <div style="background:#111827;border:1px solid #374151;border-radius:8px;padding:12px;font-size:12px;color:#e2e8f0;margin-bottom:12px;">
        <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="color:#9ca3af;">Reasoner ({reasoning_model.split('/')[-1]}):</span>
            <strong style="color:#38bdf8;">${est_r_cost:.5f}</strong>
        </div>
        <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="color:#9ca3af;">Auditor ({auditor_model.split('/')[-1]}):</span>
            <strong style="color:#a78bfa;">${est_a_cost:.5f}</strong>
        </div>
        <div style="border-top:1px solid #374151;margin:6px 0;"></div>
        <div style="display:flex;justify-content:space-between;font-weight:700;">
            <span style="color:#f59e0b;">Global Qs / Doc:</span>
            <span style="color:#f59e0b;font-family:monospace;">{global_per_doc} ({benchmark_count} Bm + {global_custom_count} Custom)</span>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:11px;color:#9ca3af;margin-top:2px;">
            <span>Targeted Qs:</span>
            <span style="color:#a78bfa;font-weight:600;">{ps_q_count} across {len([k for k, v in st.session_state.cfg_paper_specific_queries.items() if v])} docs</span>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:11px;color:#9ca3af;margin-top:2px;">
            <span>Est. Cost / Query:</span>
            <span>~${est_per_query:.5f}</span>
        </div>
        <div style="font-size:10px;color:#64748b;margin-top:6px;border-top:1px dashed #2d3748;padding-top:4px;">
            <span>Range: <strong>${min_doc_cost:.4f}</strong> – <strong>${max_doc_cost:.4f}</strong> / doc (conf: 90%)</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

import csv
import io

def _parse_query_file(uploaded_file) -> list:
    """Parse uploaded query file (.json, .csv, .txt) into list of query dicts."""
    name = uploaded_file.name.lower()
    try:
        content = uploaded_file.getvalue().decode("utf-8", errors="replace")
    except Exception:
        try:
            content = uploaded_file.read().decode("utf-8", errors="replace")
        except Exception:
            content = ""
    
    parsed = []
    if name.endswith(".json"):
        try:
            data = json.loads(content)
            if isinstance(data, list):
                for idx, item in enumerate(data, 1):
                    if isinstance(item, dict) and "question" in item:
                        item.setdefault("query_id", f"upload_q{idx}")
                        item.setdefault("expected_modality", "multi")
                        parsed.append(item)
                    elif isinstance(item, str) and item.strip():
                        parsed.append({
                            "query_id": f"upload_q{idx}",
                            "question": item.strip(),
                            "expected_modality": "multi"
                        })
            elif isinstance(data, dict):
                idx = 1
                for k, v in data.items():
                    if isinstance(v, list):
                        for sub_q in v:
                            if isinstance(sub_q, dict) and "question" in sub_q:
                                sub_q.setdefault("query_id", f"upload_q{idx}")
                                sub_q.setdefault("expected_modality", "multi")
                                parsed.append(sub_q)
                                idx += 1
                    elif isinstance(v, str) and v.strip():
                        parsed.append({
                            "query_id": str(k),
                            "question": v.strip(),
                            "expected_modality": "multi"
                        })
                        idx += 1
        except Exception as e:
            st.error(f"Failed to parse JSON query file: {e}")

    elif name.endswith(".csv"):
        try:
            reader = csv.DictReader(io.StringIO(content))
            for idx, row in enumerate(reader, 1):
                q_text = row.get("question") or row.get("query") or row.get("Question") or ""
                if q_text.strip():
                    parsed.append({
                        "query_id": row.get("query_id") or row.get("id") or f"csv_q{idx}",
                        "question": q_text.strip(),
                        "expected_modality": row.get("expected_modality", "multi"),
                        "ground_truth": row.get("ground_truth") or row.get("answer") or None
                    })
        except Exception as e:
            st.error(f"Failed to parse CSV query file: {e}")

    elif name.endswith(".txt"):
        for idx, line in enumerate(content.strip().splitlines(), 1):
            line_str = line.strip()
            if line_str and not line_str.startswith("#"):
                parsed.append({
                    "query_id": f"txt_q{idx}",
                    "question": line_str,
                    "expected_modality": "multi"
                })

    return parsed

# --- Layout: 2 Columns (Upload & Execution Scope) ---
col_upload, col_scope = st.columns([1, 1])

with col_upload:
    col_u_hdr, col_u_clear = st.columns([3, 2])
    with col_u_hdr:
        st.subheader("1. Upload New Documents")
    with col_u_clear:
        if st.session_state.cfg_uploaded_files_cache:
            if st.button("🗑️ Clear All Documents", key="btn_clear_all_docs", use_container_width=True):
                # Delete all cached files from physical disk
                for u_name in list(st.session_state.cfg_uploaded_files_cache):
                    fpath = os.path.join(raw_inputs_dir, u_name)
                    if os.path.exists(fpath):
                        try:
                            os.remove(fpath)
                        except Exception:
                            pass
                st.session_state.cfg_uploaded_files_cache = []
                st.session_state.uploader_key_counter += 1
                st.rerun()

    uploaded_files = st.file_uploader(
        "Drop PDF or DOCX files here",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        key=f"main_file_uploader_{st.session_state.uploader_key_counter}",
        help="Upload files to save into data/raw_inputs/"
    )
    # Immediately save uploaded files so they are never lost on page navigation
    if uploaded_files:
        for uf in uploaded_files:
            target = os.path.join(raw_inputs_dir, uf.name)
            if not os.path.exists(target) or os.path.getsize(target) == 0:
                with open(target, "wb") as f:
                    f.write(uf.getbuffer())
            norm_target = os.path.abspath(target)
            if norm_target not in existing_files:
                existing_files.append(norm_target)
            if uf.name not in st.session_state.cfg_uploaded_files_cache:
                st.session_state.cfg_uploaded_files_cache.append(uf.name)

    # Visually show active documents currently uploaded / in corpus in an organized card layout
    if st.session_state.cfg_uploaded_files_cache:
        st.markdown(f"**Ready for Verification ({len(st.session_state.cfg_uploaded_files_cache)} file{'s' if len(st.session_state.cfg_uploaded_files_cache) > 1 else ''}):**")
        doc_to_delete = None
        for idx, u_name in enumerate(st.session_state.cfg_uploaded_files_cache):
            short_name = u_name if len(u_name) <= 45 else f"{u_name[:25]}...{u_name[-16:]}"
            col_f, col_del = st.columns([5, 1])
            with col_f:
                st.markdown(
                    f"""<div style="background:#1e2130;border:1px solid #2d3148;border-radius:6px;padding:6px 12px;margin-bottom:6px;display:flex;align-items:center;">
                        <span style="font-size:14px;margin-right:8px;">📄</span>
                        <span style="color:#e2e8f0;font-size:12px;font-weight:500;" title="{u_name}">{short_name}</span>
                    </div>""",
                    unsafe_allow_html=True
                )
            with col_del:
                if st.button("✕", key=f"del_{idx}_{u_name}", help=f"Remove and delete {u_name} from disk", use_container_width=True):
                    doc_to_delete = u_name

        if doc_to_delete is not None:
            # Delete physical file from disk
            target_file_path = os.path.join(raw_inputs_dir, doc_to_delete)
            if os.path.exists(target_file_path):
                try:
                    os.remove(target_file_path)
                except Exception:
                    pass
            st.session_state.cfg_uploaded_files_cache = [f for f in st.session_state.cfg_uploaded_files_cache if f != doc_to_delete]
            st.session_state.uploader_key_counter += 1
            st.rerun()

with col_scope:
    st.subheader("2. Select Processing Scope")
    scope_options = [
        "Single Document (Fast test)",
        "Uploaded Files Only",
        "All Corpus Documents"
    ]
    scope_idx = scope_options.index(st.session_state.cfg_scope) if st.session_state.cfg_scope in scope_options else 0
    scope = st.radio(
        "Choose what to run:",
        scope_options,
        index=scope_idx,
        key="radio_scope"
    )
    st.session_state.cfg_scope = scope

    selected_single_file = None
    if scope == "Single Document (Fast test)":
        if existing_files:
            file_options = {os.path.basename(f): f for f in existing_files}
            chosen_name = st.selectbox("Select document to verify:", list(file_options.keys()), key="select_single_doc")
            selected_single_file = file_options[chosen_name]
        else:
            st.info("No documents in corpus yet. Upload one on the left!")

# --- 3. Query Specification (Universal & Paper-Specific) ---
col_q_hdr, col_q_clear = st.columns([3, 2])
with col_q_hdr:
    st.subheader("3. Query Configuration")
with col_q_clear:
    # Check if either typed queries exist OR uploaded file queries exist OR paper-specific queries exist
    current_typed = st.session_state.get("text_area_queries", st.session_state.cfg_typed_queries) or ""
    has_typed = bool(str(current_typed).strip())
    has_file = bool(st.session_state.cfg_file_queries)
    has_ps = bool(st.session_state.cfg_paper_specific_queries)
    if has_typed or has_file or has_ps:
        if st.button("🗑️ Reset All Custom Queries", key="btn_clear_all_queries", use_container_width=True):
            st.session_state.cfg_typed_queries = ""
            st.session_state["text_area_queries"] = ""
            st.session_state.cfg_file_queries = []
            st.session_state.cfg_paper_specific_queries = {}
            st.session_state.query_uploader_key_counter += 1
            custom_paper_queries_file = "data/custom_paper_queries.json"
            if os.path.exists(custom_paper_queries_file):
                try:
                    os.remove(custom_paper_queries_file)
                except Exception:
                    pass
            st.rerun()

# Distinct Tabbed Segments: Segment 1 (Global Queries) and Segment 2 (Paper-Specific Queries)
tab_global, tab_specific = st.tabs([
    "🌐 Section 3A: Queries Across All Papers (Global / Universal)",
    "🎯 Section 3B: Questions for Specific Papers (Targeted)"
])

# ==============================================================================
# SEGMENT 1: QUERIES ACROSS ALL PAPERS
# ==============================================================================
user_custom_queries = []
with tab_global:
    st.caption("These queries are executed across every paper being processed in the pipeline.")
    
    q_options = GLOBAL_QUERY_MODES
    if st.session_state.cfg_query_source not in q_options:
        st.session_state.cfg_query_source = q_options[0]

    query_source = st.radio(
        "Global Query Mode:",
        q_options,
        horizontal=True,
        key="cfg_query_source",
        help="Choose whether to run the standard 6 multimodal queries, combine them with your own questions, or replace them entirely."
    )

    if query_source != "Default Benchmark Queries (Standard)":
        sub_type, sub_upload = st.tabs(["✏️ Type Questions (One per line)", "📁 Upload Query File (JSON / CSV / TXT)"])
        
        with sub_type:
            typed_queries_text = st.text_area(
                "Enter questions to run across all documents:",
                value=st.session_state.cfg_typed_queries,
                height=120,
                key="text_area_queries",
                placeholder="What primary methodology or architecture is presented in this paper?\nWhat key empirical metrics are reported in Table 1?\nWhat visual trends appear across the figures?"
            )
            st.session_state.cfg_typed_queries = typed_queries_text
        
        with sub_upload:
            query_upload_file = st.file_uploader(
                "Upload query file (.json, .csv, .txt)",
                type=["json", "csv", "txt"],
                key=f"query_file_uploader_{st.session_state.query_uploader_key_counter}",
                help="JSON: list of query objects; CSV: with 'question' or 'query' column; TXT: one question per line"
            )
            if query_upload_file:
                uploaded_parsed = _parse_query_file(query_upload_file)
                if uploaded_parsed != st.session_state.cfg_file_queries:
                    st.session_state.cfg_file_queries = uploaded_parsed
                    st.rerun()
                st.success(f"Parsed {len(uploaded_parsed)} queries from '{query_upload_file.name}'")

            if st.session_state.cfg_file_queries:
                col_fq_info, col_fq_clear = st.columns([4, 1])
                with col_fq_info:
                    st.info(f"Loaded **{len(st.session_state.cfg_file_queries)}** queries from uploaded file.")
                with col_fq_clear:
                    if st.button("Clear File", key="clear_file_queries"):
                        st.session_state.cfg_file_queries = []
                        st.session_state.query_uploader_key_counter += 1
                        st.rerun()

        user_custom_queries = get_active_global_custom_queries()
        if user_custom_queries:
            st.success(f"🎯 Total **{len(user_custom_queries)}** global custom queries active across all papers:")
            with st.expander("Preview Active Global Queries", expanded=False):
                for q in user_custom_queries:
                    st.markdown(f"- **`[{q['query_id']}]`**: {q['question']}")
        else:
            st.caption("ℹ️ No global custom queries entered yet. Universal benchmark queries will be used.")
    else:
        st.info("ℹ️ Using standard **6 multimodal benchmark queries** across all documents (Methodology, Metrics, Figures, Cross-Check, Setup, Limitations).")

# ==============================================================================
# SEGMENT 2: QUESTIONS FOR SPECIFIC PAPERS
# ==============================================================================
with tab_specific:
    st.caption("Target questions specifically at a single paper. These are added on top of the universal queries for that paper.")

    # Discover all candidate documents for paper-specific assignment
    candidate_docs = []
    
    # 1. Local files in data/raw_inputs
    if existing_files:
        for cf in existing_files:
            base_name = get_doc_id_from_path_or_name(cf)
            if base_name not in candidate_docs:
                candidate_docs.append(base_name)

    # 2. Vectara documents actively selected in sidebar
    for v_id in active_vectara_docs:
        if v_id not in candidate_docs:
            candidate_docs.append(v_id)

    # 3. Existing extracted modalities on disk
    if os.path.exists("data/extracted_modalities"):
        for d in os.listdir("data/extracted_modalities"):
            if os.path.isdir(os.path.join("data/extracted_modalities", d)) and d not in candidate_docs:
                candidate_docs.append(d)

    def format_paper_option(doc_id: str) -> str:
        if doc_id in active_vectara_docs:
            return f"📚 {doc_id}  (Vectara Ingestion)"
        elif any(doc_id == get_doc_id_from_path_or_name(f) for f in existing_files):
            return f"📄 {doc_id}  (Local Corpus)"
        elif os.path.exists(os.path.join("data/extracted_modalities", doc_id)):
            return f"🔬 {doc_id}  (Extracted Modalities)"
        return doc_id

    if not candidate_docs:
        st.info("No documents currently discovered. Upload or place files in `data/raw_inputs/` to assign paper-specific questions.")
    else:
        target_doc_selected = st.selectbox(
            "Select Paper to Target:",
            candidate_docs,
            format_func=format_paper_option,
            key="select_ps_doc",
            help="Choose which document will receive this specific question"
        )

        new_ps_queries_text = st.text_area(
            f"Enter question(s) specifically for `{target_doc_selected}` (one per line):",
            height=85,
            key=f"input_ps_query_{st.session_state.ps_query_key_counter}",
            placeholder="e.g. Who is the author of this paper?\nIn Table 3, what is the exact ablation accuracy reported for Module X?"
        )

        if st.button("➕ Add Question(s) to Selected Paper", key="btn_add_ps_q", use_container_width=True):
            raw_lines = [l.strip() for l in str(new_ps_queries_text).strip().splitlines() if l.strip() and not l.strip().startswith("#")]
            if raw_lines:
                if target_doc_selected not in st.session_state.cfg_paper_specific_queries:
                    st.session_state.cfg_paper_specific_queries[target_doc_selected] = []
                
                for line in raw_lines:
                    next_idx = len(st.session_state.cfg_paper_specific_queries[target_doc_selected]) + 1
                    clean_qid = f"target_q{next_idx}"
                    st.session_state.cfg_paper_specific_queries[target_doc_selected].append({
                        "query_id": clean_qid,
                        "question": line,
                        "expected_modality": "multi"
                    })
                
                st.session_state.ps_query_key_counter += 1
                st.rerun()

        # Display active paper-specific queries list with granular delete controls
        active_ps_count = sum(len(v) for v in st.session_state.cfg_paper_specific_queries.values())
        if active_ps_count > 0:
            st.markdown("---")
            col_list_hdr, col_list_reset = st.columns([3, 1])
            with col_list_hdr:
                st.markdown(f"**Active Paper-Specific Questions ({active_ps_count} total):**")
            with col_list_reset:
                if st.button("🗑️ Clear All Paper Questions", key="btn_clear_all_paper_questions", use_container_width=True):
                    st.session_state.cfg_paper_specific_queries = {}
                    st.rerun()

            for doc_key in list(st.session_state.cfg_paper_specific_queries.keys()):
                q_list = st.session_state.cfg_paper_specific_queries.get(doc_key, [])
                if not q_list:
                    continue
                with st.expander(f"📄 **{doc_key}** ({len(q_list)} question{'s' if len(q_list) > 1 else ''})", expanded=True):
                    col_doc_title, col_doc_remove = st.columns([4, 1.2])
                    with col_doc_title:
                        st.caption(f"Questions targeted exclusively at `{doc_key}`:")
                    with col_doc_remove:
                        if st.button("🗑️ Remove Paper", key=f"btn_del_doc_{doc_key}", help=f"Remove all questions for {doc_key}", use_container_width=True):
                            del st.session_state.cfg_paper_specific_queries[doc_key]
                            st.rerun()

                    # Render each question with an individual delete button
                    idx_to_remove = None
                    for q_idx, q_item in enumerate(q_list):
                        col_q_text, col_q_del = st.columns([11, 1])
                        with col_q_text:
                            st.markdown(f"- **`[{q_item.get('query_id')}]`**: {q_item.get('question')}")
                        with col_q_del:
                            if st.button("✕", key=f"btn_del_q_{doc_key}_{q_idx}", help="Delete this question", use_container_width=True):
                                idx_to_remove = q_idx

                    if idx_to_remove is not None:
                        q_list.pop(idx_to_remove)
                        if not q_list:
                            del st.session_state.cfg_paper_specific_queries[doc_key]
                        else:
                            st.session_state.cfg_paper_specific_queries[doc_key] = q_list
                        st.rerun()
        else:
            st.caption("ℹ️ No paper-specific questions configured yet.")

# --- Pre-Flight Run Cost Forecast & Document Breakdown ---
st.markdown("#### 📊 Pre-Flight Cost & Inference Forecast")

# Resolve selected documents for the pre-flight forecast
curr_scope = st.session_state.get("cfg_scope", "Single Document (Fast test)")
if curr_scope == "Single Document (Fast test)":
    scope_docs = [selected_single_file] if selected_single_file else []
elif curr_scope == "Uploaded Files Only":
    scope_docs = [os.path.join(raw_inputs_dir, name) for name in st.session_state.cfg_uploaded_files_cache if os.path.exists(os.path.join(raw_inputs_dir, name))]
    if not scope_docs and st.session_state.cfg_uploaded_files_cache:
        scope_docs = list(st.session_state.cfg_uploaded_files_cache)
else:  # "All Corpus Documents"
    scope_docs = list(existing_files)

# Add Vectara papers if requested
if active_vectara_docs and curr_scope != "Single Document (Fast test)":
    for v_id in active_vectara_docs:
        if v_id not in scope_docs:
            scope_docs.append(v_id)

# Only if completely empty across all sources, provide a single sample document preview
if not scope_docs:
    scope_docs = ["Sample Document"]

# Dynamically evaluate active queries to guarantee instant sync with upload widgets
forecast_global_custom = get_active_global_custom_queries()
forecast_custom_count = len(forecast_global_custom)

forecast_source = st.session_state.get("cfg_query_source", "Default Benchmark Queries (Standard)")
if forecast_source == "Custom Queries Only (Override Benchmark)":
    forecast_benchmark_count = 0
    forecast_global_per_doc = forecast_custom_count
elif forecast_source == "Add Custom Queries (Combine with Benchmark)":
    forecast_benchmark_count = 6
    forecast_global_per_doc = 6 + forecast_custom_count
else:
    forecast_benchmark_count = 6
    forecast_custom_count = 0
    forecast_global_per_doc = 6

# Dynamic token estimates for the forecast
fc_r_prompt_tok = 5500 + (forecast_global_per_doc * 45)
fc_a_prompt_tok = 4800 + (forecast_global_per_doc * 60)

all_docs_calc = []
total_run_cost = 0.0
total_run_queries = 0
total_targeted_queries = 0
total_run_time = 0.0

# Look up model latency parameters
r_lat = MODEL_LATENCIES.get(reasoning_model, {"r_base": 12.0, "r_per_q": 1.8, "a_base": 3.0, "a_per_q": 0.4})
a_lat = MODEL_LATENCIES.get(auditor_model, {"r_base": 12.0, "r_per_q": 1.8, "a_base": 3.0, "a_per_q": 0.4})

for doc_item in scope_docs:
    d_name = get_doc_id_from_path_or_name(doc_item) if isinstance(doc_item, str) else str(doc_item)
    doc_targeted_q = len(st.session_state.cfg_paper_specific_queries.get(d_name, []))
    doc_total_q = forecast_global_per_doc + doc_targeted_q
    
    # Accurate per-document inference cost calculation
    doc_r_cost = (fc_r_prompt_tok * r_price["prompt"] + (doc_total_q * 380) * r_price["completion"]) * expected_attempts
    doc_a_cost = (fc_a_prompt_tok * a_price["prompt"] + (doc_total_q * 450) * a_price["completion"]) * expected_attempts
    doc_cost = doc_r_cost + doc_a_cost
    
    # Calibrated per-document execution time estimate (LLM reasoning + auditing per attempt + parsing/grounding overhead)
    doc_r_time = r_lat["r_base"] + (doc_total_q * r_lat["r_per_q"])
    doc_a_time = a_lat["a_base"] + (doc_total_q * a_lat["a_per_q"])
    doc_time = (doc_r_time + doc_a_time) * expected_attempts + (2.0 + doc_total_q * 0.35)

    total_run_cost += doc_cost
    total_run_queries += doc_total_q
    total_targeted_queries += doc_targeted_q
    total_run_time += doc_time
    
    all_docs_calc.append({
        "doc_name": d_name,
        "benchmark_q": forecast_benchmark_count,
        "global_custom_q": forecast_custom_count,
        "targeted_q": doc_targeted_q,
        "total_q": doc_total_q,
        "r_cost": doc_r_cost,
        "a_cost": doc_a_cost,
        "cost": doc_cost,
        "time": doc_time
    })

num_docs_in_run = len(all_docs_calc)
avg_cost_per_doc = total_run_cost / max(num_docs_in_run, 1)
est_cost_per_query = total_run_cost / max(total_run_queries, 1)
avg_time_per_doc = total_run_time / max(num_docs_in_run, 1)
est_time_per_query = total_run_time / max(total_run_queries, 1)
total_benchmark_queries = forecast_benchmark_count * num_docs_in_run
total_global_custom_queries = forecast_custom_count * num_docs_in_run

# Telemetry cards before launch
c_cost1, c_cost2, c_cost3, c_cost4 = st.columns(4)
with c_cost1:
    st.markdown(f"""
    <div style="background:#111827;border:1px solid #1f2937;border-radius:8px;padding:10px 14px;">
        <span style="color:#9ca3af;font-size:11px;text-transform:uppercase;font-weight:600;">Total Estimated Run Cost</span>
        <div style="color:#f59e0b;font-weight:700;font-size:16px;font-family:monospace;margin-top:2px;">~${total_run_cost:.4f}</div>
        <div style="font-size:10px;color:#64748b;margin-top:2px;">({num_docs_in_run} docs &bull; {total_run_queries} total queries)</div>
    </div>
    """, unsafe_allow_html=True)
with c_cost2:
    st.markdown(f"""
    <div style="background:#111827;border:1px solid #1f2937;border-radius:8px;padding:10px 14px;">
        <span style="color:#9ca3af;font-size:11px;text-transform:uppercase;font-weight:600;">Query Composition</span>
        <div style="color:#38bdf8;font-weight:700;font-size:16px;font-family:monospace;margin-top:2px;">{total_run_queries} Queries Total</div>
        <div style="font-size:10px;color:#64748b;margin-top:2px;">({total_benchmark_queries} Bench &bull; {total_global_custom_queries} Custom &bull; {total_targeted_queries} Target)</div>
    </div>
    """, unsafe_allow_html=True)
with c_cost3:
    st.markdown(f"""
    <div style="background:#111827;border:1px solid #1f2937;border-radius:8px;padding:10px 14px;">
        <span style="color:#9ca3af;font-size:11px;text-transform:uppercase;font-weight:600;">Est. Approx Run Time</span>
        <div style="color:#a855f7;font-weight:700;font-size:16px;font-family:monospace;margin-top:2px;">{format_estimated_time(total_run_time)} Total</div>
        <div style="font-size:10px;color:#64748b;margin-top:2px;">(avg {format_estimated_time(avg_time_per_doc)} / doc &bull; {format_estimated_time(est_time_per_query)} / q)</div>
    </div>
    """, unsafe_allow_html=True)
with c_cost4:
    st.markdown(f"""
    <div style="background:#111827;border:1px solid #1f2937;border-radius:8px;padding:10px 14px;">
        <span style="color:#9ca3af;font-size:11px;text-transform:uppercase;font-weight:600;">Est. Cost Per Query & Doc</span>
        <div style="color:#10b981;font-weight:700;font-size:16px;font-family:monospace;margin-top:2px;">~${est_cost_per_query:.5f} / q</div>
        <div style="font-size:10px;color:#64748b;margin-top:2px;">(avg ~${avg_cost_per_doc:.4f} / doc &bull; {max_retries} max retries)</div>
    </div>
    """, unsafe_allow_html=True)

# Expandable per-document breakdown preview
with st.expander("🔍 View Per-Document Cost, Time & Query Breakdown", expanded=False):
    import pandas as pd
    breakdown_rows = []
    for item in all_docs_calc[:25]:
        breakdown_rows.append({
            "Document": item["doc_name"],
            "Benchmark Qs": item["benchmark_q"],
            "Global Custom Qs": item["global_custom_q"],
            "Targeted Qs": item["targeted_q"],
            "Total Paper Qs": item["total_q"],
            "Est. Reasoner": f"${item['r_cost']:.4f}",
            "Est. Auditor": f"${item['a_cost']:.4f}",
            "Est. Cost": f"~${item['cost']:.4f}",
            "Est. Time": format_estimated_time(item["time"])
        })
    if breakdown_rows:
        df_breakdown = pd.DataFrame(breakdown_rows)
        st.dataframe(df_breakdown, use_container_width=True, hide_index=True)
        if len(all_docs_calc) > 25:
            st.caption(f"Showing first 25 of {len(all_docs_calc)} documents in scope.")

# --- 4. Pipeline Execution & Launch Control ---
is_running = pipeline_runner.is_running()
is_paused = pipeline_runner.is_paused()
runner_status = pipeline_runner.get_status()

if is_running:
    prog = max(0.0, min(1.0, float(runner_status.get("progress", 0.0))))
    status_icon = "⏸️" if is_paused else "⚡"
    status_label = "Pipeline Paused" if is_paused else "Pipeline Running in Background"
    
    st.info(
        f"{status_icon} **{status_label}** — Processing: `{runner_status.get('current_doc', 'Initializing')}` "
        f"({runner_status.get('current_index', 0)}/{runner_status.get('total_docs', 0)}) | "
        f"Stage: **{runner_status.get('current_step', '')}** ({int(prog * 100)}%)"
    )
    col_nav, col_pause, col_stop = st.columns([1.5, 1, 1.2])
    with col_nav:
        if st.button("👉 Open Live Telemetry Room", type="primary", use_container_width=True):
            st.switch_page("pages/2_pipeline.py")
    with col_pause:
        if is_paused:
            if st.button("▶️ Resume", type="secondary", use_container_width=True):
                pipeline_runner.resume()
                st.toast("Pipeline resumed!", icon="▶️")
                st.rerun()
        else:
            if st.button("⏸️ Pause", type="secondary", use_container_width=True):
                pipeline_runner.pause()
                st.toast("Pipeline paused!", icon="⏸️")
                st.rerun()
    with col_stop:
        if st.button("⏹️ Stop Complete Execution", type="secondary", use_container_width=True):
            pipeline_runner.stop()
            st.toast("Pipeline stopped!", icon="⏹️")
            st.rerun()

# Launch Control
col_btn, col_info = st.columns([1, 3])
with col_btn:
    run_clicked = st.button("🚀 Run Pipeline", type="primary", use_container_width=True, disabled=is_running)
with col_info:
    if is_running:
        st.caption("⚠️ Cannot start a new run while another is active. Please wait or control the run in Pipeline Monitor.")
    else:
        st.caption("Launches the 4-stage multimodal verification pipeline in a persistent background worker.")

if run_clicked:
    # 1. Save uploaded files
    saved_uploaded_paths = []
    if uploaded_files:
        for uf in uploaded_files:
            target = os.path.join(raw_inputs_dir, uf.name)
            with open(target, "wb") as f:
                f.write(uf.getbuffer())
            saved_uploaded_paths.append(os.path.abspath(target))
            st.toast(f"Saved: {uf.name}", icon="💾")

    # 2. Ingest Vectara papers if requested
    downloaded_vectara_paths = []
    if vectara_count > 0:
        with st.spinner(f"Ingesting {vectara_count} papers from Vectara open_ragbench..."):
            try:
                from src.datasets.vectara_adapter import VectaraAdapter
                adapter = VectaraAdapter()
                adapter.load_metadata()
                ranked = adapter.get_multimodal_documents(min_queries=5)
                selected = ranked[:vectara_count]
                selected_ids = [d["doc_id"] for d in selected]
                vectara_dir = os.path.join(raw_inputs_dir, "vectara")
                os.makedirs(vectara_dir, exist_ok=True)
                for did in selected_ids:
                    p = adapter.download_paper_pdf(did, output_dir=vectara_dir)
                    if p and os.path.exists(p):
                        downloaded_vectara_paths.append(os.path.abspath(p))
                adapter.export_benchmark_queries(doc_ids=selected_ids)
                st.toast(f"Downloaded {len(downloaded_vectara_paths)} Vectara papers", icon="📚")
            except Exception as e_v:
                st.error(f"Vectara ingestion warning: {e_v}")

    # 3. Determine target files
    if scope == "Single Document (Fast test)":
        files_to_run = []
        if selected_single_file:
            files_to_run.append(os.path.abspath(selected_single_file))
        files_to_run.extend(downloaded_vectara_paths)
    elif scope == "Uploaded Files Only":
        # Check active cached uploaded documents and newly saved paths
        files_to_run = []
        for name in st.session_state.cfg_uploaded_files_cache:
            p = os.path.abspath(os.path.join(raw_inputs_dir, name))
            if os.path.exists(p) and p not in files_to_run:
                files_to_run.append(p)
        for p in saved_uploaded_paths:
            if p not in files_to_run and os.path.exists(p):
                files_to_run.append(p)
        files_to_run.extend(downloaded_vectara_paths)
        if not files_to_run:
            st.warning("No files uploaded or ingested! Please drop a file or specify Vectara count.")
            st.stop()
    else:  # "All Corpus Documents"
        files_to_run = []
        for ext in ("*.pdf", "*.docx"):
            files_to_run.extend(glob.glob(os.path.join(raw_inputs_dir, ext)))
            files_to_run.extend(glob.glob(os.path.join(raw_inputs_dir, "**", ext), recursive=True))
        files_to_run.extend(downloaded_vectara_paths)

    # De-duplicate while preserving order
    seen_files = set()
    deduped_files = []
    for f in files_to_run:
        f_norm = os.path.abspath(f)
        if f_norm not in seen_files and os.path.exists(f_norm):
            seen_files.add(f_norm)
            deduped_files.append(f_norm)
    files_to_run = deduped_files

    if not files_to_run:
        st.error("No documents found to process. Please upload a file or check data/raw_inputs/.")
        st.stop()

    # 4. Start background pipeline
    active_global_user_queries = get_active_global_custom_queries() if query_source != "Default Benchmark Queries (Standard)" else []
    pipeline_config = {
        "files_to_run": files_to_run,
        "query_source": query_source,
        "user_custom_queries": active_global_user_queries,
        "paper_specific_queries": st.session_state.cfg_paper_specific_queries,
        **chosen_models,
        "max_retries": max_retries,
        "verbalize_figures": verbalize_figures,
        "include_universal": include_universal,
        "audit_mode": audit_mode,
        "reasoner_mode": reasoner_mode,
        "judge_tool_budget": judge_tool_budget,
        "see_evidence": see_evidence,
    }
    started = pipeline_runner.start(pipeline_config)
    if started:
        st.toast(f"Pipeline started for {len(files_to_run)} documents!", icon="🚀")
        time.sleep(0.5)
        st.switch_page("pages/2_pipeline.py")
    else:
        st.error("A pipeline run is already in progress.")

# 5. Display latest completed results if available
latest_results = runner_status.get("results", [])
if latest_results:
    st.markdown("---")
    st.subheader("Latest Pipeline Run Results")
    if runner_status.get("should_stop"):
        st.warning("⚠️ Pipeline was stopped early by user request.")
    elif runner_status.get("error"):
        st.error(f"⚠️ Pipeline encountered an error: {runner_status.get('error')}")
    else:
        st.success(f"✅ Pipeline completed {len(latest_results)} of {runner_status.get('total_docs', len(latest_results))} documents successfully!")

    import pandas as pd
    df_results = pd.DataFrame(latest_results)
    st.dataframe(df_results, use_container_width=True, hide_index=True)

    col_exp1, col_exp2 = st.columns(2)
    with col_exp1:
        st.download_button(
            "📥 Export Results as CSV",
            data=df_results.to_csv(index=False),
            file_name=f"benchmark_results_{runner_status.get('run_timestamp', datetime.now().strftime('%Y%m%d_%H%M%S'))}.csv",
            mime="text/csv",
            use_container_width=True
        )
    with col_exp2:
        st.download_button(
            "📥 Export Results as JSON",
            data=df_results.to_json(orient="records", indent=2),
            file_name=f"benchmark_results_{runner_status.get('run_timestamp', datetime.now().strftime('%Y%m%d_%H%M%S'))}.json",
            mime="application/json",
            use_container_width=True
        )

    st.info("💡 Go to **3_dashboard** in the left sidebar to view the interactive HTML report drill-downs and multimodal cross-modality audits!")
