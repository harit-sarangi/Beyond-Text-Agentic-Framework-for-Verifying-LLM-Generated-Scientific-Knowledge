"""Common UI utilities and components for Streamlit application."""
import streamlit as st
from src.utils.pipeline_runner import pipeline_runner


def render_sidebar_status():
    """Renders persistent background status indicators in the Streamlit sidebar."""
    # Evaluation models load on first use inside a run (no background warm-up thread: it could
    # deadlock with the run's own imports). The badge only reports what is already loaded.
    from src.stage2_evaluation.evaluation_metrics import get_warmup_status
    w_status = get_warmup_status()
    if w_status.get("is_ready"):
        st.sidebar.markdown("""
        <div style="background:#064e3b;border:1px solid #059669;border-radius:8px;padding:6px 10px;margin-bottom:12px;">
            <div style="color:#6ee7b7;font-size:11px;font-weight:600;">🟢 Evaluation models loaded</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.sidebar.markdown("""
        <div style="background:#1e293b;border:1px solid #475569;border-radius:8px;padding:6px 10px;margin-bottom:12px;">
            <div style="color:#cbd5e1;font-size:11px;font-weight:600;">⚪ Evaluation models load on first use</div>
        </div>
        """, unsafe_allow_html=True)

    if pipeline_runner.is_running():
        status = pipeline_runner.get_status()
        doc = status.get('current_doc', 'Processing')
        step = status.get('current_step', 'Active')
        idx = status.get('current_index', 0)
        total = status.get('total_docs', 0)

        st.sidebar.markdown(f"""
        <div style="background:#1e1b4b;border:1px solid #6366f1;border-radius:8px;padding:10px;margin-bottom:12px;">
            <div style="color:#a5b4fc;font-weight:700;font-size:11px;letter-spacing:0.5px;">⚡ PIPELINE ACTIVE IN BACKGROUND</div>
            <div style="color:#ffffff;font-size:13px;font-weight:600;margin-top:3px;word-break:break-all;">{doc}</div>
            <div style="color:#94a3b8;font-size:11px;margin-top:2px;">{step} ({idx}/{total})</div>
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.sidebar.columns(2)
        with c1:
            st.page_link("views/live_run.py", label="Live run", icon=":material/monitoring:")
        with c2:
            if st.button("⏹️ Stop", key="sb_stop_btn", type="secondary", use_container_width=True):
                pipeline_runner.stop()
                st.sidebar.toast("Stop requested...", icon="⏹️")
                st.rerun()

