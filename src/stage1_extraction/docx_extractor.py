import os
import re
import docx
import zipfile
import io
import pandas as pd
from PIL import Image
from typing import List, Dict, Any, Optional

from .text_extractor import TextExtractor
from .table_extractor import TableExtractor
from .image_extractor import ImageExtractor

class DocxExtractor:
    """
    Enhanced Multimodal Extractor for Microsoft Word (.docx) documents.
    Provides complete functional parity with PDF extraction:
    - Automated reference/bibliography section stripping
    - Layout & textual uncertainty auditing
    - Table caption association & narrative text filtering
    - Embedded image extraction with aspect ratio & resolution filtering
    - Resilient merged-cell table normalization
    """

    @staticmethod
    def extract_from_docx(docx_path: str, table_dir: str, image_dir: str) -> Dict[str, Any]:
        os.makedirs(table_dir, exist_ok=True)
        os.makedirs(image_dir, exist_ok=True)
        
        if not os.path.exists(docx_path):
            raise FileNotFoundError(f"DOCX file not found: {docx_path}")

        doc = docx.Document(docx_path)

        text_blocks: List[Dict[str, Any]] = []
        tables: List[Dict[str, Any]] = []
        images: List[Dict[str, Any]] = []

        table_caption_pattern = re.compile(r'^(?:Tab(?:le)?\.?\s*(?:S?\d+|[A-Z]\d*))', re.IGNORECASE)
        fig_caption_pattern = re.compile(r'^(?:Figure|Fig\.)\s*(?:S?\d+|[A-Z]\d*)', re.IGNORECASE)

        # ----------------------------------------------------------------------
        # 1. First Pass: Scan Paragraphs for Text & Captions
        # ----------------------------------------------------------------------
        candidate_captions = []
        total_paras = len(doc.paragraphs)
        in_references = False
        valid_block_idx = 0

        for p_idx, p in enumerate(doc.paragraphs):
            raw_text = p.text.strip()
            if not raw_text:
                continue

            # Track detected captions with their position for association
            if table_caption_pattern.match(raw_text):
                candidate_captions.append({"type": "table", "p_idx": p_idx, "text": raw_text})
            elif fig_caption_pattern.match(raw_text):
                candidate_captions.append({"type": "image", "p_idx": p_idx, "text": raw_text})

            # Check for reference / bibliography section header (in latter half of doc)
            if p_idx > total_paras * 0.4 and TextExtractor.is_reference_header(raw_text):
                in_references = True

            if in_references:
                continue

            if p_idx > total_paras * 0.5 and TextExtractor.is_citation_block(raw_text):
                continue

            valid_block_idx += 1
            uncertainty = TextExtractor.check_text_uncertainty(raw_text)

            # Assign simulated spatial coordinate in document flow
            simulated_bbox = [0.0, float(p_idx * 20), 595.0, float((p_idx + 1) * 20)]

            text_blocks.append({
                "id": f"docx_txt_p1_b{valid_block_idx}",
                "page": 1,
                "bbox": simulated_bbox,
                "content": raw_text,
                "doubtful": uncertainty["doubtful"],
                "doubt_reasons": uncertainty["doubt_reasons"],
                "source_modality": "text"
            })

        # ----------------------------------------------------------------------
        # 2. Extract Word Tables with Normalization & Filtering
        # ----------------------------------------------------------------------
        table_captions = [c for c in candidate_captions if c["type"] == "table"]

        for t_idx, table in enumerate(doc.tables):
            data = [[cell.text.strip().replace("\n", " ") for cell in row.cells] for row in table.rows]
            if len(data) < 2:
                continue

            max_cols = max(len(row) for row in data)
            if max_cols == 0:
                continue

            # Normalize header row to max_cols
            first_row = data[0] + [""] * (max_cols - len(data[0]))
            headers = [f"Col_{i+1}" if not col.strip() else col.strip() for i, col in enumerate(first_row)]

            # Normalize all subsequent rows to max_cols to prevent pandas ragged row errors
            normalized_rows = [row + [""] * (max_cols - len(row)) for row in data[1:]]
            df = pd.DataFrame(normalized_rows, columns=headers)

            # Filter out narrative prose disguised as single-column tables
            if TableExtractor.is_narrative_text(df):
                continue

            # Uncertainty check
            uncertainty = TableExtractor.check_table_uncertainty(df)

            # Associate caption if available
            caption = ""
            if t_idx < len(table_captions):
                caption = table_captions[t_idx]["text"]
            else:
                caption = f"Word Table {t_idx + 1}"

            table_id = f"tbl_docx_{t_idx + 1}"
            csv_path = os.path.join(table_dir, f"{table_id}.csv")
            df.to_csv(csv_path, index=False)

            tables.append({
                "id": table_id,
                "page": 1,
                "caption": caption[:250],
                "csv_path": csv_path,
                "screenshot_path": None,
                "markdown": df.to_markdown(index=False),
                "row_count": len(df),
                "col_count": len(df.columns),
                "bbox": [0.0, 0.0, 595.0, float(len(df) * 20)],
                "doubtful": uncertainty["doubtful"],
                "doubt_reasons": uncertainty["doubt_reasons"],
                "source_modality": "table"
            })

        # ----------------------------------------------------------------------
        # 3. Extract Embedded Images from DOCX XML Package (word/media/)
        # ----------------------------------------------------------------------
        fig_captions = [c for c in candidate_captions if c["type"] == "image"]

        try:
            with zipfile.ZipFile(docx_path, 'r') as z:
                media_files = [f for f in z.namelist() if f.startswith('word/media/')]
                img_count = 0

                for media_file in media_files:
                    img_bytes = z.read(media_file)
                    try:
                        pil_img = Image.open(io.BytesIO(img_bytes))

                        # Quality filter: minimum resolution
                        if pil_img.width < 120 or pil_img.height < 120:
                            continue

                        # Quality filter: extreme aspect ratio (dividers/icons)
                        aspect_ratio = max(pil_img.width / max(pil_img.height, 1), pil_img.height / max(pil_img.width, 1))
                        if aspect_ratio > 3.5:
                            continue

                        img_count += 1
                        ext = os.path.splitext(media_file)[1].replace(".", "") or "png"
                        img_id = f"img_docx_{img_count}"
                        img_filename = f"{img_id}.{ext}"
                        img_path = os.path.join(image_dir, img_filename)

                        pil_img.save(img_path)

                        # Associate figure caption if available
                        caption = ""
                        if (img_count - 1) < len(fig_captions):
                            caption = fig_captions[img_count - 1]["text"]
                        else:
                            caption = f"Embedded Word Image {img_count}"

                        uncertainty = ImageExtractor.check_image_uncertainty(caption, pil_img.width, pil_img.height)

                        images.append({
                            "id": img_id,
                            "page": 1,
                            "caption": caption[:250],
                            "image_path": img_path,
                            "width": pil_img.width,
                            "height": pil_img.height,
                            "format": ext,
                            "bbox": [0.0, 0.0, float(pil_img.width), float(pil_img.height)],
                            "doubtful": uncertainty["doubtful"],
                            "doubt_reasons": uncertainty["doubt_reasons"],
                            "source_modality": "image"
                        })
                    except Exception:
                        continue
        except Exception as e:
            print(f"[DocxExtractor] Warning extracting embedded media: {e}")

        return {"text": text_blocks, "tables": tables, "images": images}