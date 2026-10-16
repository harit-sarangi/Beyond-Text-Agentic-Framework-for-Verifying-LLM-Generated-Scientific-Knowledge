import os
import re
import pymupdf as fitz  # PyMuPDF
from PIL import Image
import io
from typing import List, Dict, Any, Optional

from .table_extractor import TableExtractor

class ImageExtractor:
    """
    Caption-anchored figure extractor for scientific documents.

    The figure region is the union of the graphics (raster images and vector drawings) between
    the caption and the nearest paragraph, caption or table in the caption's column, plus the
    labels lying among them. The region is rendered at high resolution, so vector charts and
    multi-panel figures are captured with their text labels.
    """

    # Label followed by a delimiter, a line break or a capitalised word; body sentences
    # such as "Figure 3 shows ..." are not captions.
    FIG_CAPTION_PATTERN = re.compile(
        r'^((?:Figure|Fig\.?)\s*(?:S?\d+|[IVXLC]+|[A-Z](?:\.?\d+)*|[-–—]\s*\d+\s*[-–—])(?:\.[a-z0-9]+)?)'
        r'(?=\s*(?:[:.|\-–—]|\n|$)|\s+(?-i:[A-Z]))',
        re.IGNORECASE
    )
    _ANY_CAPTION = re.compile(r'^(?:Figure|Fig\.?|Table|Tab\.)\s*[-–—]?\s*(?:S?\d|[IVXLC]+\b|[A-Z](?:\.?\d)+)', re.IGNORECASE)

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
    def _is_prose(text: str) -> bool:
        words = text.split()
        if len(words) < 8:
            return False
        digit_ratio = sum(c.isdigit() for c in text) / max(len(text), 1)
        return (sum(len(w) for w in words) / len(words) > 3.5 and digit_ratio < 0.12
                and text.strip().count("\n") <= max(1, len(words) / 10))

    @staticmethod
    def _caption_extent(cap_bbox, blocks) -> tuple:
        """Caption bbox and text including continuation lines stored as separate blocks."""
        x0, y0, x1, y1 = cap_bbox
        parts = []
        extended = True
        used = set()
        while extended:
            extended = False
            for i, b in enumerate(blocks):
                if i in used:
                    continue
                if (0 <= b[1] - y1 <= 6 and min(b[2], x1) - max(b[0], x0) > 0
                        and TableExtractor._is_caption_line(b[:4], b[4], x0, x1)
                        and not ImageExtractor._ANY_CAPTION.match(b[4].strip())):
                    y1 = max(y1, b[3])
                    parts.append(b[4].strip())
                    used.add(i)
                    extended = True
        return (x0, y0, x1, y1), parts

    @staticmethod
    def _column_range(cap_bbox, page_width) -> tuple:
        """Horizontal range of the caption's column: left half, right half, or full width."""
        mid = page_width / 2
        cx0, _, cx1, _ = cap_bbox
        if cx1 <= mid + 10:
            return (0, mid)
        if cx0 >= mid - 10:
            return (mid, page_width)
        return (0, page_width)

    @staticmethod
    def _graphics(page) -> List[fitz.Rect]:
        """Raster image placements and vector drawing boxes on the page (page margins excluded)."""
        h = page.rect.height
        page_area = page.rect.get_area()
        rects = []
        for info in page.get_image_info():
            r = fitz.Rect(info["bbox"])
            if r.width > 8 and r.height > 8:
                rects.append(r)
        try:
            drawings = page.get_drawings()
        except Exception:
            drawings = []
        for d in drawings:
            r = fitz.Rect(d["rect"])
            if (r.width > 2 or r.height > 2) and r.y0 > 0.05 * h and r.y1 < 0.95 * h:
                rects.append(r)
        # Page-sized backgrounds are not figure content
        return [r for r in rects if r.get_area() < 0.6 * page_area]

    @staticmethod
    def _figure_rect(page, cap_bbox, blocks, other_regions, graphics, direction: str = "above") -> Optional[fitz.Rect]:
        """Region of the figure belonging to a caption (figure above the caption by default)."""
        W, H = page.rect.width, page.rect.height
        col0, col1 = ImageExtractor._column_range(cap_bbox, W)
        cx0, cy0, cx1, cy1 = cap_bbox
        in_col = lambda x0, x1: min(x1, col1) - max(x0, col0) > 0.5 * min(x1 - x0, col1 - col0) or (x0 >= col0 - 5 and x1 <= col1 + 5)
        # Paragraph-like text drawn inside a box (e.g. a prompt template) is figure content
        boxes = [g for g in graphics if g.width > 40 and g.height > 20]
        blocks = [b for b in blocks
                  if not any(fitz.Rect(b[:4]) in (g + (-2, -2, 2, 2)) for g in boxes)
                  or not ImageExtractor._is_prose(b[4])]

        # Body text bounds a figure. A figure's own one-line legend ("Nuclei (DAPI) Epithelium
        # (KRT7) ...") reads like prose but is narrow: a single line counts as body text only if
        # it spans most of the column; a multi-line paragraph always does.
        span = max(min(col1, W) - col0, 1.0)
        # Multi-line = physically at least two lines tall (side-by-side panel labels such as
        # "(d) MLP  (e) Performance ..." contain a line break but occupy one line)
        multi_line = lambda b: (b[3] - b[1]) >= 18 or len(b[4].split()) >= 20
        is_body_text = lambda b: (ImageExtractor._is_prose(b[4])
                                  and not re.match(r"^\s*\(?[a-z]\)", b[4])  # panel labels "(a) ..."
                                  and (multi_line(b)
                                       or (b[2] - b[0]) >= 0.6 * min(span, max(cx1 - cx0, 0.5 * span))))

        if direction == "above":
            limits = [b[3] for b in blocks if b[3] <= cy0 + 1 and b[1] < cy0 - 1 and in_col(b[0], b[2])
                      and (is_body_text(b) or ImageExtractor._ANY_CAPTION.match(b[4].strip()))]
            limits += [r[3] for r in other_regions if r[3] <= cy0 + 1 and in_col(r[0], r[2])]
            top, bottom = max(limits + [0.04 * H]), cy0
        else:
            limits = [b[1] for b in blocks if b[1] >= cy1 - 1 and in_col(b[0], b[2])
                      and (is_body_text(b) or ImageExtractor._ANY_CAPTION.match(b[4].strip()))]
            limits += [r[1] for r in other_regions if r[1] >= cy1 - 1 and in_col(r[0], r[2])]
            top, bottom = cy1, min(limits + [0.96 * H])
        if bottom - top < 20:
            return None

        parts = [g for g in graphics
                 if g.y0 >= top - 2 and g.y1 <= bottom + 2 and in_col(g.x0, g.x1)]
        if not parts:
            return None
        rect = fitz.Rect(parts[0])
        for g in parts[1:]:
            rect |= g
        # Labels (axis titles, legends, panel letters) next to the graphics
        for b in blocks:
            br = fitz.Rect(b[:4])
            if (br.y0 >= top - 1 and br.y1 <= bottom + 1 and in_col(br.x0, br.x1)
                    and not ImageExtractor._is_prose(b[4]) and br.intersects(rect + (-20, -20, 20, 20))):
                rect |= br
        rect = (rect + (-4, -4, 4, 4)) & fitz.Rect(0, top, W, bottom)
        return rect if rect.width > 30 and rect.height > 30 else None

    @staticmethod
    def extract_from_pdf(
        pdf_path: str,
        output_dir: str,
        dpi: int = 200,
        min_width: int = 150,
        min_height: int = 120,
        table_regions: Optional[Dict[int, List[list]]] = None
    ) -> List[Dict[str, Any]]:
        """`table_regions` maps page number -> table bboxes (figure crops never extend into a table)."""
        extracted_images = []
        os.makedirs(output_dir, exist_ok=True)
        table_regions = table_regions or {}
        doc = fitz.open(pdf_path)
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            blocks = [b for b in page.get_text("blocks", sort=True) if len(b) >= 7 and b[6] == 0 and b[4].strip()]

            captions_on_page = []
            for b_idx, block in enumerate(blocks):
                text = block[4].strip()
                match = ImageExtractor.FIG_CAPTION_PATTERN.match(text)
                if not match or text.startswith("("):
                    continue
                # "... as shown in Fig. 3." at the end of a body sentence is not a caption
                if not text[match.end():].strip(" .:|-–—\n") and text.endswith("."):
                    continue
                # "Fig. 14" -> "fig_14", "Figure A.1" -> "figure_a_1", "Figure -3-" -> "figure_3"
                label = re.sub(r"[\s.\-–—]+", "_", match.group(1)).strip("_").lower()
                bbox, continuation = ImageExtractor._caption_extent(block[:4], blocks)
                caption = " ".join(" ".join([text] + continuation).split())
                captions_on_page.append({"label": label, "text": caption, "bbox": bbox, "block_bbox": tuple(block[:4])})

            graphics = ImageExtractor._graphics(page) if captions_on_page else []
            other_captions = [b[:4] for b in blocks if ImageExtractor._ANY_CAPTION.match(b[4].strip())]
            tables = [tuple(r) for r in table_regions.get(page_idx + 1, [])]

            for idx, cap in enumerate(captions_on_page):
                others = [c for c in other_captions if tuple(c) != cap["block_bbox"]] + tables
                text_blocks = [b for b in blocks if tuple(b[:4]) != cap["block_bbox"]]
                fig_rect = ImageExtractor._figure_rect(page, cap["bbox"], text_blocks, others, graphics, "above")
                if fig_rect is None:  # caption above its figure
                    fig_rect = ImageExtractor._figure_rect(page, cap["bbox"], text_blocks, others, graphics, "below")
                if fig_rect is None:
                    continue

                pix = page.get_pixmap(matrix=mat, clip=fig_rect)
                if pix.width < min_width or pix.height < min_height:
                    continue
                img_id = f"img_p{page_idx + 1}_{idx + 1}_{cap['label']}"
                img_path = os.path.join(output_dir, f"{img_id}.png")
                pix.save(img_path)
                uncertainty = ImageExtractor.check_image_uncertainty(cap["text"], pix.width, pix.height)

                extracted_images.append({
                    "id": img_id,
                    "page": page_idx + 1,
                    "bbox": [round(c, 2) for c in (fig_rect.x0, fig_rect.y0, fig_rect.x1, fig_rect.y1)],
                    "caption_bbox": [round(c, 2) for c in cap["bbox"]],
                    "caption": cap["text"],
                    "image_path": img_path,
                    "width": pix.width,
                    "height": pix.height,
                    "format": "png",
                    "extraction_method": "caption_graphics",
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

                        try:
                            rects = page.get_image_rects(xref)
                            stream_bbox = [round(c, 2) for c in (rects[0].x0, rects[0].y0, rects[0].x1, rects[0].y1)] if rects else None
                        except Exception:
                            stream_bbox = None

                        extracted_images.append({
                            "id": img_id,
                            "page": page_idx + 1,
                            "bbox": stream_bbox,
                            "caption": "Fallback stream extraction",
                            "image_path": img_path,
                            "width": image.width,
                            "height": image.height,
                            "format": image_ext,
                            "extraction_method": "embedded_stream",
                            "doubtful": uncertainty["doubtful"],
                            "doubt_reasons": uncertainty["doubt_reasons"],
                            "source_modality": "image"
                        })
                    except Exception:
                        continue

        doc.close()
        return extracted_images
