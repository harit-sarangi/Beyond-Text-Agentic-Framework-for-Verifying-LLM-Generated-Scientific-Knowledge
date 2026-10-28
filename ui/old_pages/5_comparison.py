"""Page 5: Multi-document benchmark comparison view."""
import streamlit as st
import os
import sys
import json
import glob

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

st.set_page_config(page_title="Benchmark Comparison", page_icon="📈", layout="wide")

from src.utils.ui_common import render_sidebar_status
render_sidebar_status()

st.title("📈 Benchmark Comparison")
st.caption("Cross-run benchmark telemetry, Master Execution Dashboards, and verification trace viewer")

# -----------------------------------------------------------------------------
# 1. Cross-Run Comparative Table
# -----------------------------------------------------------------------------
st.subheader("🏁 Cross-Run Comparative Performance")

stage2_dir = "reports/Stage_2_Reports"
run_dirs = glob.glob(os.path.join(stage2_dir, "Stage_2_Report_*"))
run_dirs += glob.glob(os.path.join(stage2_dir, "Vectara_Run_*"))
run_dirs = sorted(list(set(run_dirs)), key=os.path.getmtime, reverse=True)

if run_dirs:
    import pandas as pd
    from datetime import datetime

    run_table_rows = []
    for rd in run_dirs:
        r_name = os.path.basename(rd)
        summaries = glob.glob(os.path.join(rd, "**", "eval_summary.json"), recursive=True)
        if not summaries:
            continue
        try:
            mtime = datetime.fromtimestamp(os.path.getmtime(rd)).strftime("%Y-%m-%d %H:%M")
        except Exception:
            mtime = "N/A"

        tot_p = len(summaries)
        precs = []
        mods = []
        aligns = []
        faiths = []
        cits = []
        cmcis = []

        for sf in summaries:
            try:
                with open(sf, "r", encoding="utf-8") as f:
                    d = json.load(f)
                    precs.append(d.get("spatial_localization", {}).get("retrieval_precision", 0))
                    mods.append(d.get("modality_verification", {}).get("accuracy_rate", 0))
                    rf = d.get("reference_free_evaluation", {})
                    aligns.append(rf.get("avg_evidence_alignment", 0))
                    faiths.append(rf.get("avg_faithfulness", 0))
                    cits.append(rf.get("avg_citation_f1", 0))
                    if rf.get("avg_cmci") is not None:
                        cmcis.append(rf["avg_cmci"])
            except Exception:
                pass

        avg_p = sum(precs)/tot_p if tot_p else 0
        avg_m = sum(mods)/tot_p if tot_p else 0
        avg_a = sum(aligns)/tot_p if tot_p else 0
        avg_f = sum(faiths)/tot_p if tot_p else 0
        avg_c = sum(cits)/tot_p if tot_p else 0
        avg_cm = sum(cmcis)/len(cmcis) if cmcis else None

        # Extract model names for this run
        r_model = "Unknown"
        a_model = "Unknown"
        cfg_p = os.path.join(rd, "run_config.json")
        if os.path.exists(cfg_p):
            try:
                with open(cfg_p, "r", encoding="utf-8") as f_c:
                    cdata = json.load(f_c)
                    r_model = cdata.get("reasoning_model", r_model)
                    a_model = cdata.get("auditor_model", a_model)
            except Exception:
                pass
        if (r_model == "Unknown" or a_model == "Unknown") and summaries:
            for sf in summaries:
                try:
                    with open(sf, "r", encoding="utf-8") as f_s:
                        sd = json.load(f_s)
                        mu = sd.get("models_used", {})
                        if mu.get("reasoning_model"):
                            if r_model == "Unknown": r_model = mu.get("reasoning_model")
                            if a_model == "Unknown": a_model = mu.get("auditor_model", a_model)
                        bmod = sd.get("cost_summary", {}).get("by_model", {})
                        if bmod:
                            mkeys = list(bmod.keys())
                            if len(mkeys) >= 2:
                                if r_model == "Unknown": r_model = mkeys[0]
                                if a_model == "Unknown": a_model = mkeys[1]
                            elif len(mkeys) == 1 and r_model == "Unknown":
                                r_model = mkeys[0]
                except Exception:
                    pass
        if r_model == "Unknown": r_model = os.getenv("REASONING_LLM_MODEL", "z-ai/glm-5.3-flash")
        if a_model == "Unknown": a_model = os.getenv("AUDITOR_LLM_MODEL", "google/gemini-3.8-flash")

        run_table_rows.append({
            "Run Name": r_name,
            "Date": mtime,
            "Reasoner": r_model.split("/")[-1],
            "Auditor": a_model.split("/")[-1],
            "Papers": tot_p,
            "Avg Precision": f"{avg_p:.1f}%",
            "Avg Modality Acc": f"{avg_m:.1f}%",
            "Evidence Alignment": f"{avg_a:.1f}%",
            "NLI Faithfulness": f"{avg_f:.1f}%",
            "Citation F1": f"{avg_c:.1f}%",
            "CMCI (Conflict)": "N/A" if avg_cm is None else f"{avg_cm:.1f}%"
        })

    if run_table_rows:
        df_runs = pd.DataFrame(run_table_rows)
        st.dataframe(df_runs, use_container_width=True, hide_index=True)
    else:
        st.info("No run summaries found to compare.")

st.markdown("---")

# -----------------------------------------------------------------------------
# 2. Master Evaluation Dashboard & Direct Paper Trace Viewer
# -----------------------------------------------------------------------------
master_dir = "reports/Master_Reports"
if os.path.exists(master_dir):
    dashboards = glob.glob(os.path.join(master_dir, "**", "master_evaluation_dashboard.html"), recursive=True)
    dashboards.sort(key=os.path.getmtime, reverse=True)
    
    if dashboards:
        st.subheader("📊 Master Evaluation Dashboard")
        selected_dashboard = st.selectbox(
            "Select Dashboard Run", 
            dashboards,
            format_func=lambda x: os.path.basename(os.path.dirname(x)) or "Global"
        )
        
        # Associated run directory
        d_run_name = os.path.basename(os.path.dirname(selected_dashboard))
        # Map Master_Report_ to Stage_2_Report_
        stage2_run_name = d_run_name.replace("Master_Report_", "Stage_2_Report_")
        matching_stage2 = os.path.join("reports", "Stage_2_Reports", stage2_run_name)
        if not os.path.exists(matching_stage2):
            matching_stage2 = os.path.join("reports", "Stage_2_Reports", d_run_name)
        if not os.path.exists(matching_stage2):
            matching_stage2 = "reports/Stage_2_Reports"
        else:
            try:
                from src.utils.static_sync import ensure_single_run_linked
                ensure_single_run_linked(matching_stage2)
            except Exception:
                pass

        if selected_dashboard and os.path.exists(selected_dashboard):
            dash_dir = os.path.dirname(selected_dashboard)
            d_reasoner = "Unknown"
            d_auditor = "Unknown"
            d_cfg_path = os.path.join(dash_dir, "run_config.json")
            if not os.path.exists(d_cfg_path) and os.path.exists(matching_stage2):
                d_cfg_path = os.path.join(matching_stage2, "run_config.json")
            if os.path.exists(d_cfg_path):
                try:
                    with open(d_cfg_path, "r", encoding="utf-8") as f_dcfg:
                        d_cdata = json.load(f_dcfg)
                        d_reasoner = d_cdata.get("reasoning_model", d_reasoner)
                        d_auditor = d_cdata.get("auditor_model", d_auditor)
                except Exception:
                    pass
            if d_reasoner == "Unknown": d_reasoner = os.getenv("REASONING_LLM_MODEL", "z-ai/glm-5.3-flash")
            if d_auditor == "Unknown": d_auditor = os.getenv("AUDITOR_LLM_MODEL", "google/gemini-3.8-flash")

            c_d1, c_d2 = st.columns(2)
            with c_d1:
                st.markdown(f"""
                <div style="background:#111827;border:1px solid #1f2937;border-radius:8px;padding:8px 14px;margin-bottom:10px;">
                    <span style="color:#94a3b8;font-size:11px;text-transform:uppercase;">🧠 Stage 3 Reasoner:</span>
                    <span style="color:#38bdf8;font-weight:700;font-size:13px;font-family:monospace;margin-left:6px;">{d_reasoner}</span>
                </div>
                """, unsafe_allow_html=True)
            with c_d2:
                st.markdown(f"""
                <div style="background:#111827;border:1px solid #1f2937;border-radius:8px;padding:8px 14px;margin-bottom:10px;">
                    <span style="color:#94a3b8;font-size:11px;text-transform:uppercase;">⚖️ Stage 4 Auditor:</span>
                    <span style="color:#a78bfa;font-weight:700;font-size:13px;font-family:monospace;margin-left:6px;">{d_auditor}</span>
                </div>
                """, unsafe_allow_html=True)

            with open(selected_dashboard, "r", encoding="utf-8") as f:
                html_content = f.read()
            st.components.v1.html(html_content, height=880, scrolling=True)
    else:
        st.info("No master dashboards found. Run the pipeline to generate one.")
else:
    st.info("No master reports directory found.")

st.markdown("---")

# Export functionality
st.subheader("Export Results")
if st.button("Export All Results as JSON"):
    reports_dir = "reports/Stage_2_Reports"
    summary_files = glob.glob(os.path.join(reports_dir, "**", "eval_summary.json"), recursive=True)
    
    all_data = []
    for sf in summary_files:
        try:
            with open(sf, "r", encoding="utf-8") as f:
                all_data.append(json.load(f))
        except Exception:
            pass
    
    if all_data:
        json_str = json.dumps(all_data, indent=2)
        st.download_button(
            label="Download JSON",
            data=json_str,
            file_name="evaluation_results_export.json",
            mime="application/json"
        )
    else:
        st.warning("No results to export.")

if st.button("Export as CSV"):
    import pandas as pd
    reports_dir = "reports/Stage_2_Reports"
    summary_files = glob.glob(os.path.join(reports_dir, "**", "eval_summary.json"), recursive=True)
    
    rows = []
    for sf in summary_files:
        try:
            with open(sf, "r", encoding="utf-8") as f:
                data = json.load(f)
                sp = data.get("spatial_localization", {})
                mv = data.get("modality_verification", {})
                rf = data.get("reference_free_evaluation", {})
                rows.append({
                    "doc_id": data.get("doc_id"),
                    "mode": data.get("mode"),
                    "retrieval_precision": sp.get("retrieval_precision", 0),
                    "modality_accuracy": mv.get("accuracy_rate", 0),
                    "evidence_alignment": rf.get("avg_evidence_alignment", 0),
                    "faithfulness": rf.get("avg_faithfulness", 0),
                    "citation_f1": rf.get("avg_citation_f1", 0),
                    "cmci": rf.get("avg_cmci"),
                    "grounded_citations": sp.get("grounded_citations", 0),
                    "total_citations": sp.get("total_citations", 0)
                })
        except Exception:
            pass
    
    if rows:
        df = pd.DataFrame(rows)
        csv = df.to_csv(index=False)
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name="evaluation_results_export.csv",
            mime="text/csv"
        )
    else:
        st.warning("No results to export.")
