"""Page 4: Evidence Viewer - Multimodal evidence gallery with citations."""
import streamlit as st
import os
import sys
import json
import glob

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

st.set_page_config(page_title="Evidence Viewer", page_icon="🔍", layout="wide")
st.title("🔍 Evidence Viewer")
st.caption("Explore extracted modalities and cited evidence for each document")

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
    
    # Summary
    col1, col2, col3 = st.columns(3)
    col1.metric("Text Blocks", len(modalities.get("text", [])))
    col2.metric("Tables", len(modalities.get("tables", [])))
    col3.metric("Images", len(modalities.get("images", [])))
    
    st.markdown("---")
    
    # Tabs for each modality
    tab1, tab2, tab3 = st.tabs(["Tables", "Images", "Text Blocks"])
    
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
            st.info("No images extracted.")
        cols = st.columns(3)
        for idx, img in enumerate(images):
            with cols[idx % 3]:
                img_path = img.get("path") or img.get("image_path")
                if img_path:
                    full_path = os.path.join(extracted_dir, selected_doc, img_path)
                    if os.path.exists(full_path):
                        st.image(full_path, caption=f"{img['id']} - {img.get('caption', 'No caption')}", use_container_width=True)
                    else:
                        st.warning(f"Image file not found: {full_path}")
                st.text(f"Page: {img.get('page', 'N/A')}")
    
    with tab3:
        text_blocks = modalities.get("text", [])
        if not text_blocks:
            st.info("No text blocks extracted.")
        
        # Pagination for text blocks
        page_size = 20
        total_pages = max(1, (len(text_blocks) + page_size - 1) // page_size)
        page_num = st.number_input("Page", 1, total_pages, 1)
        
        start = (page_num - 1) * page_size
        end = min(start + page_size, len(text_blocks))
        
        for txt in text_blocks[start:end]:
            with st.expander(f"{txt['id']} (Page {txt.get('page', 'N/A')})"):
                st.text(txt.get("content", ""))
