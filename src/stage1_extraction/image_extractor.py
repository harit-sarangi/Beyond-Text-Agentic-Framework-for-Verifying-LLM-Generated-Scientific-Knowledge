import os
import re
import pymupdf as fitz  # PyMuPDF
from PIL import Image
import io
from typing import List, Dict, Any

class ImageExtractor:
    """
    Layout-Aware Image Extractor for Scientific Documents.
    Captures complete vector graphics, bar charts, and multi-panel figures without clipping text labels.
    """

    @staticmethod
    def check_image_uncertainty(caption: str, width: int, height: int) -> Dict[str, Any]:
        reasons = []
        if not caption or caption.startswith("Fallback"):
            reasons.append("no explicit figure caption detected")
        if width < 200 or height < 200:
            reasons.append(f"low resolution image ({width}x{height})")
        
        aspect_ratio = max(width / max(height, 1), height / max(width, 1))
        if aspect_ratio > 3.5:
            reasons.append("extreme aspect ratio — may be an axis line or decorative divider")

        return {
            "doubtful": bool(reasons),
            "doubt_reasons": reasons
        }

    @staticmethod
    def extract_from_pdf(
        pdf_path: str, 
        output_dir: str, 
        dpi: int = 200, 
        min_width: int = 150, 
        min_height: int = 120
    ) -> List[Dict[str, Any]]:
        extracted_images = []
        os.makedirs(output_dir, exist_ok=True)
        doc = fitz.open(pdf_path)

        fig_caption_pattern = re.compile(
            r'^(?:Figure|Fig\.)\s*(?:S?\d+|[A-Z]\d*)(?:\.[a-z0-9]*)?[\.\:\s]', 
            re.IGNORECASE
        )

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_rect = page.rect
            blocks = page.get_text("blocks", sort=True)

            drawings = page.get_drawings()
            drawing_rects = [d["rect"] for d in drawings if d["rect"].width > 12 and d["rect"].height > 12]

            captions_on_page = []
            for b_idx, block in enumerate(blocks):
                if len(block) >= 7 and block[6] == 0:
                    text = block[4].strip()
                    if fig_caption_pattern.match(text) and not text.startswith("("):
                        label_match = re.search(r'(Fig(?:ure)?\.?\s*[S\d]+)', text, re.I)
                        label = label_match.group(1).replace(" ", "_").replace(".", "").lower() if label_match else f"fig_{b_idx}"
                        
                        captions_on_page.append({
                            "block_idx": b_idx,
                            "label": label,
                            "text": text,
                            "bbox": block[:4]
                        })

            for idx, cap in enumerate(captions_on_page):
                cap_x0, cap_y0, cap_x1, cap_y1 = cap["bbox"]
                
                # Collect drawings AND non-caption text blocks above this caption
                above_drawings = [r for r in drawing_rects if r.y1 <= cap_y0 + 20]
                above_text_blocks = [fitz.Rect(b[:4]) for b in blocks if b[1] < cap_y0 and b[:4] != cap["bbox"]]
                
                if idx > 0:
                    prev_cap_y1 = captions_on_page[idx - 1]["bbox"][3]
                    above_drawings = [r for r in above_drawings if r.y0 >= prev_cap_y1 - 10]
                    above_text_blocks = [r for r in above_text_blocks if r.y0 >= prev_cap_y1 - 10]
                    min_top = prev_cap_y1 + 5
                else:
                    min_top = 15

                # Top boundary: Include extra vertical padding (-35pt) for titles
                if above_drawings:
                    top_y = min(r.y0 for r in above_drawings) - 35
                elif above_text_blocks:
                    top_y = min(r.y0 for r in above_text_blocks) - 20
                else:
                    top_y = cap_y0 - 520

                top_y = max(min_top, top_y)

                # Horizontal boundaries: Add safety margins (-30pt / +30pt)
                if above_drawings:
                    max_drawing_w = max(r.x1 for r in above_drawings) - min(r.x0 for r in above_drawings)
                    if max_drawing_w > (page_rect.width * 0.45):
                        left_x = max(5, page_rect.width * 0.02)
                        right_x = min(page_rect.width - 5, page_rect.width * 0.98)
                    else:
                        left_x = max(5, min(r.x0 for r in above_drawings) - 30)
                        right_x = min(page_rect.width - 5, max(r.x1 for r in above_drawings) + 30)
                else:
                    left_x = max(5, page_rect.width * 0.03)
                    right_x = min(page_rect.width - 5, page_rect.width * 0.97)

                # Stop bounding box right above caption
                fig_rect = fitz.Rect(left_x, top_y, right_x, cap_y0 - 2)
                zoom = dpi / 72.0
                mat = fitz.Matrix(zoom, zoom)

                if fig_rect.height > 50:
                    pix = page.get_pixmap(matrix=mat, clip=fig_rect)

                    if pix.width >= min_width and pix.height >= min_height:
                        img_id = f"img_p{page_idx + 1}_{idx + 1}_{cap['label']}"
                        img_filename = f"{img_id}.png"
                        img_path = os.path.join(output_dir, img_filename)

                        pix.save(img_path)
                        uncertainty = ImageExtractor.check_image_uncertainty(cap["text"], pix.width, pix.height)

                        extracted_images.append({
                            "id": img_id,
                            "page": page_idx + 1,
                            "caption": cap["text"][:250],
                            "image_path": img_path,
                            "width": pix.width,
                            "height": pix.height,
                            "format": "png",
                            "doubtful": uncertainty["doubtful"],
                            "doubt_reasons": uncertainty["doubt_reasons"],
                            "source_modality": "image"
                        })

            # Fallback for pages without explicit figure captions
            if not captions_on_page:
                image_list = page.get_images(full=True)
                valid_stream_count = 0

                for img_idx, img_info in enumerate(image_list):
                    xref = img_info[0]
                    try:
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image["image"]
                        image_ext = base_image["ext"]

                        image = Image.open(io.BytesIO(image_bytes))
                        if image.width < min_width or image.height < min_height:
                            continue

                        aspect_ratio = max(image.width / image.height, image.height / image.width)
                        if aspect_ratio > 3.5:
                            continue

                        valid_stream_count += 1
                        if valid_stream_count > 3:
                            break

                        img_id = f"img_p{page_idx + 1}_{valid_stream_count}_stream"
                        img_filename = f"{img_id}.{image_ext}"
                        img_path = os.path.join(output_dir, img_filename)

                        image.save(img_path)
                        uncertainty = ImageExtractor.check_image_uncertainty("", image.width, image.height)

                        extracted_images.append({
                            "id": img_id,
                            "page": page_idx + 1,
                            "caption": "Fallback stream extraction",
                            "image_path": img_path,
                            "width": image.width,
                            "height": image.height,
                            "format": image_ext,
                            "doubtful": uncertainty["doubtful"],
                            "doubt_reasons": uncertainty["doubt_reasons"],
                            "source_modality": "image"
                        })
                    except Exception:
                        continue

        doc.close()
        return extracted_images