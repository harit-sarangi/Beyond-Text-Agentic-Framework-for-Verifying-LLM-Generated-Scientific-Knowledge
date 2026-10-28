"""Page 4: Evidence Viewer - Multimodal evidence gallery with citations."""
import streamlit as st
import os
import sys
import json
import glob

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

st.set_page_config(page_title="Evidence Viewer", page_icon="🔍", layout="wide")

from src.utils.ui_common import render_sidebar_status
render_sidebar_status()

st.title("🔍 Evidence Viewer")
st.caption("Explore extracted modalities and cited evidence for each document")


def resolve_image_path(raw_path: str, doc_id: str, extracted_dir: str = "data/extracted_modalities") -> str | None:
    """Robustly resolves image paths, handling relative paths and duplicate directory prefixes."""
    if not raw_path:
        return None
    doc_dir = os.path.join(extracted_dir, doc_id)
    clean = raw_path.replace("\\", "/")

    candidates = [
        clean,
        os.path.join(doc_dir, clean),
        os.path.join(doc_dir, "images", os.path.basename(clean)),
        os.path.join(os.getcwd(), clean) if not os.path.isabs(clean) else None,
    ]
    # Check deduplication of repeated segments (e.g. data/extracted_modalities/<doc>/data/extracted_modalities/...)
    parts = clean.split("/")
    for i in range(1, len(parts)):
        sub = "/".join(parts[i:])
        candidates.append(sub)
        candidates.append(os.path.join(os.getcwd(), sub))
        candidates.append(os.path.join(doc_dir, sub))

    for c in candidates:
        if c and os.path.exists(c):
            return os.path.normpath(c)

    # Glob search in doc_dir/images
    base_name = os.path.basename(clean)
    if base_name:
        glob_match = glob.glob(os.path.join(doc_dir, "**", base_name), recursive=True)
        if glob_match and os.path.exists(glob_match[0]):
            return os.path.normpath(glob_match[0])

    return None


# List available documents
extracted_dir = "data/extracted_modalities"
if not os.path.exists(extracted_dir):
    st.info("No extracted documents found. Run the pipeline first!")
    st.stop()

doc_ids = sorted([
    d for d in os.listdir(extracted_dir)
    if os.path.isdir(os.path.join(extracted_dir, d))
    and os.path.exists(os.path.join(extracted_dir, d, "extracted_manifest.json"))
])

if not doc_ids:
    st.info("No extracted documents found.")
    st.stop()

selected_doc = st.selectbox("Select Document", doc_ids)

if selected_doc:
    manifest_path = os.path.join(extracted_dir, selected_doc, "extracted_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    modalities = manifest.get("modalities", {})

    # Summary KPI cards
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Text Blocks", len(modalities.get("text", [])))
    col2.metric("Tables", len(modalities.get("tables", [])))
    col3.metric("Images", len(modalities.get("images", [])))

    # Check if pipeline trace exists
    trace_pattern = os.path.join("reports", "Stage_2_Reports", "**", f"eval_{selected_doc}", "pipeline_trace.json")
    matching_traces = glob.glob(trace_pattern, recursive=True)
    matching_traces.sort(key=os.path.getmtime, reverse=True)
    col4.metric("Verification Runs", len(matching_traces))

    st.markdown("---")

    # Tabs for each modality + cited evidence
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Tables", "🖼️ Images", "📄 Text Blocks", "🎯 Cited Evidence by Query"])

    with tab1:
        tables = modalities.get("tables", [])
        if not tables:
            st.info("No tables extracted.")
        for tbl in tables:
            with st.expander(f"Table: {tbl['id']} (Page {tbl.get('page', 'N/A')})"):
                if tbl.get("caption"):
                    st.caption(tbl["caption"])
                if tbl.get("markdown"):
                    st.markdown(tbl["markdown"])
                st.json({
                    "id": tbl["id"],
                    "row_count": tbl.get("row_count"),
                    "col_count": tbl.get("col_count"),
                    "bbox": tbl.get("bbox"),
                    "page": tbl.get("page")
                })

    with tab2:
        images = modalities.get("images", [])
        if not images:
            st.info("No images extracted for this document.")
        else:
            cols = st.columns(3)
            for idx, img in enumerate(images):
                with cols[idx % 3]:
                    img_path = img.get("path") or img.get("image_path")
                    resolved_path = resolve_image_path(img_path, selected_doc, extracted_dir)
                    if resolved_path and os.path.exists(resolved_path):
                        st.image(resolved_path, caption=f"{img['id']} (Page {img.get('page', 'N/A')})", use_container_width=True)
                        if img.get("caption"):
                            st.caption(f"**Caption:** {img['caption']}")
                    elif img.get("extraction_method") in ("docx_native_chart", "docx_shape_drawing"):
                        # Native Word chart or shape diagram: no image file, its content was read from the document
                        st.markdown(f"**{img['id']}** ({img.get('format')}, read from the document)")
                        if img.get("caption"):
                            st.caption(f"**Caption:** {img['caption']}")
                        st.json(img.get("parsed_vision", {}))
                    else:
                        st.warning(f"Image file not found: {img_path}")
                    st.text(f"Page: {img.get('page', 'N/A')} | Res: {img.get('width', '?')}x{img.get('height', '?')}")

    with tab3:
        text_blocks = modalities.get("text", [])
        if not text_blocks:
            st.info("No text blocks extracted.")
        else:
            page_size = 20
            total_pages = max(1, (len(text_blocks) + page_size - 1) // page_size)
            page_num = st.number_input("Page", 1, total_pages, 1)

            start = (page_num - 1) * page_size
            end = min(start + page_size, len(text_blocks))

            for txt in text_blocks[start:end]:
                with st.expander(f"{txt['id']} (Page {txt.get('page', 'N/A')})"):
                    st.text(txt.get("content", ""))

    with tab4:
        if matching_traces:
            with open(matching_traces[0], "r", encoding="utf-8") as f:
                trace_data = json.load(f)

            st.caption(f"Showing citations from latest run: `{os.path.basename(os.path.dirname(os.path.dirname(matching_traces[0])))}`")
            queries = trace_data.get("queries", [])
            if not queries:
                st.info("No queries found in latest trace.")

            for q_idx, q in enumerate(queries, 1):
                audit_status = q.get("audit_status", "PASS")
                badge = "✅ PASS" if audit_status == "PASS" else ("⚠️ PARTIAL" if audit_status == "PARTIAL_PASS" else "❌ FAIL")
                q_title = f"Q{q_idx}: {q.get('query_id')} [{badge}] — {q.get('question', '')[:90]}..."

                with st.expander(q_title, expanded=(q_idx == 1)):
                    st.markdown(f"**Question:** {q.get('question')}")
                    st.markdown(f"**Synthesized Answer:**")
                    st.info(q.get("answer", "No answer recorded."))

                    cites = q.get("cited_evidence", [])
                    st.markdown(f"**Cited Evidence Assets ({len(cites)}):**")
                    if not cites:
                        st.caption("No explicit citations grounded for this query.")

                    for ev_idx, ev in enumerate(cites, 1):
                        mod = ev.get("modality", "unknown").upper()
                        status = "✅ Grounded" if ev.get("status") == "GROUNDED" else "❌ Ungrounded"
                        st.markdown(f"--- \n`[{ev.get('asset_id')}]` **{mod}** | Page {ev.get('page', 'N/A')} | {status}")

                        if ev.get("modality") == "image":
                            raw_ip = ev.get("file_path") or f"{ev.get('asset_id')}.png"
                            resolved_ip = resolve_image_path(raw_ip, selected_doc, extracted_dir)
                            if resolved_ip and os.path.exists(resolved_ip):
                                st.image(resolved_ip, caption=f"Cited Figure: {ev.get('asset_id')}", use_container_width=True)
                            else:
                                st.warning(f"Image not found at: {raw_ip}")
                            if ev.get("text_span"):
                                st.caption(f"**Figure Caption / Text:** {ev.get('text_span')}")

                        elif ev.get("modality") == "table":
                            if ev.get("text_span"):
                                st.markdown(ev.get("text_span"))
                            else:
                                st.caption("No table data snippet available.")

                        else:  # text
                            span_txt = (ev.get("text_span") or "").strip()
                            if span_txt:
                                st.markdown(f"> {span_txt}")
                            else:
                                st.caption("No text span recorded.")
        else:
            st.info("No evaluation trace found for this document yet. Run the verification pipeline to view query citations and localization proofs.")
