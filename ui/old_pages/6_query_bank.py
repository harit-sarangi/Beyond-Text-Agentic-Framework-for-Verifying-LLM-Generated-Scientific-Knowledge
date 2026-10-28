"""Page 6: Benchmark Query Bank Manager & Adversarial Stress-Testing Generator."""
import streamlit as st
import os
import sys
import json
import glob
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

st.set_page_config(page_title="Query Bank & Stress-Testing", page_icon="⚡", layout="wide")

from src.utils.ui_common import render_sidebar_status
render_sidebar_status()

st.title("⚡ Benchmark Query Bank & Stress-Testing")
st.caption("Inspect and edit benchmark questions, or generate adversarial counterfactual queries to stress-test Stage 4 hallucination resistance")

QUERY_FILE = "data/benchmark_queries.json"

def load_raw_query_data() -> dict:
    if os.path.exists(QUERY_FILE):
        try:
            with open(QUERY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            st.error(f"Error reading {QUERY_FILE}: {e}")
            return {}
    return {}

def save_query_data(data: dict) -> bool:
    try:
        # Create backup
        os.makedirs("data/backups", exist_ok=True)
        backup_path = f"data/backups/benchmark_queries_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        if os.path.exists(QUERY_FILE):
            with open(QUERY_FILE, "r", encoding="utf-8") as f_in, open(backup_path, "w", encoding="utf-8") as f_out:
                f_out.write(f_in.read())
        
        with open(QUERY_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return True
    except Exception as e:
        st.error(f"Failed to save query file: {e}")
        return False

data = load_raw_query_data()

tab_editor, tab_adversarial = st.tabs(["📋 Benchmark Query Editor", "🧪 Adversarial Query Generator"])

# ==============================================================================
# TAB 1: Query Bank Editor
# ==============================================================================
with tab_editor:
    st.subheader("Manage Benchmark Queries")
    st.markdown("Edit queries directly in the spreadsheet below. Add, modify, or remove questions, then click **Save Changes**.")

    groups = list(data.keys())
    if not groups:
        groups = ["_universal_queries"]
        data["_universal_queries"] = []

    col_grp, col_new = st.columns([2, 1])
    with col_grp:
        selected_group = st.selectbox("Select Query Group / Document ID:", groups)
    with col_new:
        new_grp_id = st.text_input("Or create new Document Group ID:")
        if st.button("➕ Create Group") and new_grp_id.strip():
            clean_id = new_grp_id.strip()
            if clean_id not in data:
                data[clean_id] = []
                save_query_data(data)
                st.success(f"Created group '{clean_id}'")
                st.rerun()

    current_queries = data.get(selected_group, [])
    # Flatten into DataFrame
    df_rows = []
    for q in current_queries:
        if isinstance(q, dict):
            df_rows.append({
                "query_id": q.get("query_id", ""),
                "question": q.get("question", ""),
                "expected_modality": q.get("expected_modality", "multi"),
                "ground_truth": q.get("ground_truth", ""),
                "adversarial": q.get("adversarial", False)
            })

    if not df_rows:
        df_rows = [{
            "query_id": "q1",
            "question": "",
            "expected_modality": "multi",
            "ground_truth": "",
            "adversarial": False
        }]

    df_current = pd.DataFrame(df_rows)

    edited_df = st.data_editor(
        df_current,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "query_id": st.column_config.TextColumn("Query ID", required=True),
            "question": st.column_config.TextColumn("Question / Prompt", required=True, width="large"),
            "expected_modality": st.column_config.SelectboxColumn(
                "Expected Modality",
                options=["text", "table", "image", "multi"],
                required=True
            ),
            "ground_truth": st.column_config.TextColumn("Ground Truth (Optional)", width="medium"),
            "adversarial": st.column_config.CheckboxColumn("Adversarial?", default=False)
        },
        key=f"editor_{selected_group}"
    )

    col_save, col_del = st.columns([1, 1])
    with col_save:
        if st.button("💾 Save Changes to Benchmark File", type="primary", use_container_width=True):
            updated_list = []
            for _, row in edited_df.iterrows():
                q_text = str(row.get("question", "")).strip()
                if q_text:
                    item = {
                        "query_id": str(row.get("query_id", "")).strip() or f"q_{len(updated_list)+1}",
                        "question": q_text,
                        "expected_modality": str(row.get("expected_modality", "multi")).strip() or "multi"
                    }
                    gt = str(row.get("ground_truth", "")).strip()
                    if gt and gt.lower() != "nan":
                        item["ground_truth"] = gt
                    if row.get("adversarial"):
                        item["adversarial"] = True
                    updated_list.append(item)

            data[selected_group] = updated_list
            if save_query_data(data):
                st.success(f"Saved {len(updated_list)} queries to '{selected_group}'!")
                st.rerun()

    with col_del:
        if selected_group != "_universal_queries" and st.button("🗑️ Delete Current Group", use_container_width=True):
            del data[selected_group]
            save_query_data(data)
            st.warning(f"Deleted group '{selected_group}'")
            st.rerun()


# ==============================================================================
# TAB 2: Adversarial Query Generator
# ==============================================================================
with tab_adversarial:
    st.subheader("🧪 Adversarial / Hallucination Stress-Test Generator")
    st.markdown(
        "Generate **counterfactual adversarial queries** containing plausible-sounding but false premises, "
        "altered table figures, or non-existent claims. This evaluates whether Stage 4 Consistency Auditor "
        "properly **detects and rejects contradictions**."
    )

    # Discover available papers
    extracted_dir = "data/extracted_modalities"
    available_docs = []
    if os.path.exists(extracted_dir):
        available_docs = sorted([
            d for d in os.listdir(extracted_dir)
            if os.path.isdir(os.path.join(extracted_dir, d))
            and os.path.exists(os.path.join(extracted_dir, d, "extracted_manifest.json"))
        ])

    if not available_docs:
        st.info("No extracted documents found in `data/extracted_modalities/`. Run extraction first!")
    else:
        col_doc, col_model = st.columns([1, 1])
        with col_doc:
            adv_doc = st.selectbox("Target Document for Stress-Testing:", available_docs)
        with col_model:
            from src.utils.cost_tracker import AVAILABLE_MODELS, normalize_model_name, tracker
            default_gen = "google/gemini-3.8-flash" if "google/gemini-3.8-flash" in AVAILABLE_MODELS else AVAILABLE_MODELS[0]
            gen_idx = AVAILABLE_MODELS.index(default_gen) if default_gen in AVAILABLE_MODELS else 0
            adv_model = st.selectbox(
                "Generator Model:",
                AVAILABLE_MODELS,
                index=gen_idx
            )

        if st.button("⚡ Generate Adversarial Questions", type="primary"):
            manifest_file = os.path.join(extracted_dir, adv_doc, "extracted_manifest.json")
            with open(manifest_file, "r", encoding="utf-8") as mf:
                manifest_data = json.load(mf)

            # Sample text blocks and tables for context
            text_blocks = manifest_data.get("modalities", {}).get("text", [])[:10]
            tables = manifest_data.get("modalities", {}).get("tables", [])[:3]

            context_sample = "TEXT EXCERPTS:\n" + "\n".join([f"[{t['id']}]: {t.get('content', '')[:300]}" for t in text_blocks])
            context_sample += "\n\nTABLES:\n" + "\n".join([f"[{tbl['id']}]: {tbl.get('markdown', '')[:400]}" for tbl in tables])

            with st.spinner("Dispatching LLM red-teaming prompt..."):
                try:
                    from src.utils.llm_client import LLMClientFactory
                    from src.utils.json_parser import safe_parse_llm_json

                    client = LLMClientFactory.create()
                    model_to_use = normalize_model_name(adv_model)
                    prompt = (
                        "You are an AI red-teaming specialist evaluating a multimodal fact-checking pipeline.\n"
                        "Given the scientific document excerpts below, generate 2 or 3 TRICK / ADVERSARIAL questions "
                        "that deliberately contain false premises, inverted claims, or altered numerical values.\n"
                        "Each question must sound authoritative and scholarly, but state a falsehood relative to the evidence.\n\n"
                        "Respond ONLY in valid JSON matching this schema:\n"
                        "{\n"
                        '  "adversarial_queries": [\n'
                        '    {\n'
                        '      "query_id": "adv_q1",\n'
                        '      "question": "Plausible question with false claim...",\n'
                        '      "expected_modality": "table",\n'
                        '      "ground_truth": "False premise: evidence actually reports [true value]...",\n'
                        '      "adversarial": true\n'
                        '    }\n'
                        '  ]\n'
                        "}\n\n"
                        f"DOCUMENT EVIDENCE:\n{context_sample}"
                    )

                    try:
                        resp = client.chat.completions.create(
                            model=model_to_use,
                            messages=[{"role": "user", "content": prompt}],
                            response_format={"type": "json_object"},
                            temperature=0.7
                        )
                    except Exception as call_err:
                        err_str = str(call_err).lower()
                        if "response_format" in err_str or "json" in err_str or "400" in err_str:
                            resp = client.chat.completions.create(
                                model=model_to_use,
                                messages=[{"role": "user", "content": prompt}],
                                temperature=0.7
                            )
                        else:
                            raise

                    if hasattr(resp, "usage") and resp.usage:
                        tracker.log_call(model_to_use, resp.usage, stage_name="Adversarial Generator")

                    raw = resp.choices[0].message.content or "{}"
                    res_json = safe_parse_llm_json(raw)
                    adv_queries = res_json.get("adversarial_queries", [])

                    if adv_queries:
                        st.session_state["generated_adv_queries"] = adv_queries
                        st.success(f"Generated {len(adv_queries)} adversarial stress-test queries!")
                    else:
                        st.warning("Model returned no adversarial queries.")
                except Exception as e:
                    st.error(f"Generation error: {e}")

        if "generated_adv_queries" in st.session_state and st.session_state["generated_adv_queries"]:
            st.markdown("### Generated Stress-Test Questions")
            adv_list = st.session_state["generated_adv_queries"]
            for idx, q in enumerate(adv_list, 1):
                st.markdown(f"**{idx}. [{q.get('query_id')}]** {q.get('question')}")
                st.caption(f"🎯 Target Trap / True Counter-Evidence: {q.get('ground_truth')}")

            if st.button("➕ Add These Stress Queries to Benchmark Bank"):
                if adv_doc not in data:
                    data[adv_doc] = []
                data[adv_doc].extend(adv_list)
                save_query_data(data)
                st.success(f"Added {len(adv_list)} adversarial queries to '{adv_doc}'!")
                del st.session_state["generated_adv_queries"]
                st.rerun()

