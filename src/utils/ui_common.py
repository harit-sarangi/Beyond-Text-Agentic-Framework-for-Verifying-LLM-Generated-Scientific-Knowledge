"""Common UI utilities and components for Streamlit application."""
import streamlit as st
from src.utils.pipeline_runner import pipeline_runner


def render_sidebar_status():
    """Renders persistent background status indicators in the Streamlit sidebar."""
    from src.stage2_evaluation.evaluation_metrics import get_warmup_status, start_async_model_warmup
    start_async_model_warmup()

    w_status = get_warmup_status()
    if w_status.get("is_warming"):
        model_name = w_status.get("current_model", "Models")
        st.sidebar.markdown(f"""
        <div style="background:#2d1b00;border:1px solid #d97706;border-radius:8px;padding:8px 10px;margin-bottom:12px;">
            <div style="color:#fbbf24;font-size:11px;font-weight:600;">🟡 Warming Models in Background...</div>
            <div style="color:#e2e8f0;font-size:11px;margin-top:2px;">{model_name}</div>
        </div>
        """, unsafe_allow_html=True)
    elif w_status.get("is_ready"):
        st.sidebar.markdown("""
        <div style="background:#064e3b;border:1px solid #059669;border-radius:8px;padding:6px 10px;margin-bottom:12px;">
            <div style="color:#6ee7b7;font-size:11px;font-weight:600;">🟢 Neural Models Warm & Ready</div>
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
            st.page_link("pages/2_pipeline.py", label="Live Monitor", icon="⚡")
        with c2:
            if st.button("⏹️ Stop", key="sb_stop_btn", type="secondary", use_container_width=True):
                pipeline_runner.stop()
                st.sidebar.toast("Stop requested...", icon="⏹️")
                st.rerun()

