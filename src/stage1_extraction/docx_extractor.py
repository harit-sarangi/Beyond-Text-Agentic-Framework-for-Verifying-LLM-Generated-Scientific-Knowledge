import os
import re
import io
import pandas as pd
from PIL import Image
from typing import List, Dict, Any, Optional

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

from .text_extractor import TextExtractor
from .table_extractor import TableExtractor
from .image_extractor import ImageExtractor

_NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
    "v": "urn:schemas-microsoft-com:vml",
}
_W = "{%s}" % _NS["w"]


class DocxExtractor:
    """
    Multimodal extractor for Microsoft Word (.docx) documents.

    The body is walked in reading order (paragraphs, tables, inline images and native charts
    interleaved), so every caption is attached to the table or figure next to it rather than
    by counting. Page headers/footers (logos) are not body content and are ignored. Word has
    no page geometry: items carry their body `position` and no bbox.
    """

    @staticmethod
    def _iter_body(element, doc):
        """Paragraphs and tables of the body in order (content controls are descended into)."""
        for child in element.iterchildren():
            if child.tag == _W + "p":
                yield Paragraph(child, doc)
            elif child.tag == _W + "tbl":
                yield Table(child, doc)
            elif child.tag == _W + "sdt":
                content = child.find(_W + "sdtContent")
                if content is not None:
                    yield from DocxExtractor._iter_body(content, doc)

    @staticmethod
    def _table_grid(table: Table) -> List[List[Optional[str]]]:
        """Cell texts per row; a horizontally merged cell's continuation is None."""
        grid = []
        for row in table.rows:
            try:
                cells = row.cells
            except Exception:
                continue
            values, prev = [], None
            for cell in cells:
                values.append(None if prev is not None and cell._tc is prev else " ".join(cell.text.split()))
                prev = cell._tc
            grid.append(values)
        return grid

    @staticmethod
    def _table_to_df(table: Table) -> Optional[pd.DataFrame]:
        grid = DocxExtractor._table_grid(table)
        if len(grid) < 2:
            return None
        n_cols = max(len(r) for r in grid)
        grid = [r + [""] * (n_cols - len(r)) for r in grid]

        # Header rows: rows marked "repeat as header row", else the leading non-numeric rows (max 3)
        marked = 0
        for row in table.rows:
            tr_pr = row._tr.trPr
            if tr_pr is not None and tr_pr.find(_W + "tblHeader") is not None:
                marked += 1
            else:
                break
        if marked:
            n_header = min(marked, len(grid) - 1)
        else:
            n_header = 1
            for i, r in enumerate(grid[1:4], start=1):
                filled = [v for v in r if v]
                if filled and sum(1 for v in filled if TableExtractor._NUMERIC_CELL.match(v)) / len(filled) >= 0.5:
                    break
                if r[0]:  # a row label in the first column: data row
                    break
                n_header = i + 1
            n_header = min(n_header, len(grid) - 1)

        headers = []
        for c in range(n_cols):
            parts = []
            for r in grid[:n_header]:
                # A merged header cell labels every column it spans
                v = next((r[k] for k in range(c, -1, -1) if r[k] is not None), "")
                if v and v not in parts:
                    parts.append(v)
            headers.append(" ".join(parts) or f"Col_{c + 1}")
        rows = [["" if v is None else v for v in r] for r in grid[n_header:]]
        rows = [r for r in rows if any(r)]
        if not rows:
            return None
        df = pd.DataFrame(rows, columns=TableExtractor._unique_headers(headers))
        keep = [bool((df.iloc[:, i] != "").any()) or not str(h).startswith("Col_") for i, h in enumerate(df.columns)]
        return df.loc[:, keep]

    @staticmethod
    def _usable_image(blob: bytes, min_size: int) -> bool:
        """Drops icons, bullets and dividers; vector formats PIL cannot read (EMF/WMF) are kept."""
        try:
            with Image.open(io.BytesIO(blob)) as im:
                w, h = im.size
        except Exception:
            return True
        return w >= min_size and h >= min_size and max(w / max(h, 1), h / max(w, 1)) <= 3.5

    @staticmethod
    def _is_toc(df: pd.DataFrame) -> bool:
        """Table of contents: dot leaders ("Goal . . . . 4") in many rows."""
        rows = [" ".join(map(str, r)) for r in df.values.tolist()] + [" ".join(map(str, df.columns))]
        return sum(1 for r in rows if re.search(r"(?:\.\s?){4,}", r)) >= 0.3 * len(rows)

    @staticmethod
    def _rows_to_df(rows: List[List[str]]) -> Optional[pd.DataFrame]:
        """Tab-separated rows -> DataFrame (first row is the header)."""
        if len(rows) < 2:
            return None
        n_cols = max(len(r) for r in rows)
        rows = [r + [""] * (n_cols - len(r)) for r in rows]
        headers = [h or f"Col_{i + 1}" for i, h in enumerate(rows[0])]
        df = pd.DataFrame(rows[1:], columns=TableExtractor._unique_headers(headers))
        return df if df.shape[1] >= 2 else None

    @staticmethod
    def _merge_tab_tables(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Tables typed as tab-separated paragraphs (common after PDF/LaTeX conversion).

        A run of consecutive paragraphs with tabs (>= 2 of them; short tab-less lines are
        continuations of the previous row's last cell) becomes one table, but only when a
        table caption is directly before or after the run, so ordinary tabbed text stays text.
        """
        out, i = [], 0
        while i < len(items):
            it = items[i]
            if it["kind"] != "para" or "\t" not in it["text"] or it["caption"]:
                out.append(it)
                i += 1
                continue
            j, rows, tabbed = i, [], 0
            while j < len(items) and items[j]["kind"] == "para" and not items[j]["caption"]:
                t = items[j]["text"]
                if "\t" in t:
                    rows.append([" ".join(c.split()) for c in t.split("\t")])
                    tabbed += 1
                elif rows and len(t.split()) <= 6:
                    rows[-1][-1] = (rows[-1][-1] + " " + t).strip()
                else:
                    break
                j += 1
            before = out[-1] if out else None
            after = items[j] if j < len(items) else None
            captioned = any(x is not None and x["kind"] == "para" and x["caption"] == "table" for x in (before, after))
            if tabbed >= 2 and captioned:
                out.append({"kind": "tabtable", "pos": it["pos"], "rows": rows})
                i = j
            else:
                out.append(it)
                i += 1
        return out

    @staticmethod
    def _chart_data(chart_xml: bytes) -> Dict[str, Any]:
        """Title, series and values of a native Word chart (the data is stored in the file)."""
        from lxml import etree
        root = etree.fromstring(chart_xml)
        title = " ".join(t for t in root.xpath("//c:title//a:t/text()", namespaces=_NS)).strip()
        series = []
        for ser in root.xpath("//c:ser", namespaces=_NS):
            name = " ".join(ser.xpath("./c:tx//c:v/text()", namespaces=_NS)).strip()
            cats = ser.xpath("./c:cat//c:pt/c:v/text()", namespaces=_NS)
            vals = ser.xpath("./c:val//c:pt/c:v/text()", namespaces=_NS)
            series.append({"name": name, "categories": cats, "values": vals})
        return {"title": title, "series": series}

    @staticmethod
    def _caption_kind(par: Paragraph) -> Optional[str]:
        text = par.text.strip()
        if TableExtractor.is_caption_text(text, TableExtractor.TABLE_CAPTION_PATTERN):
            return "table"
        if TableExtractor.is_caption_text(text, ImageExtractor.FIG_CAPTION_PATTERN):
            return "figure"
        style = (par.style.name if par.style is not None else "") or ""
        if "caption" in style.lower():  # Word's built-in Caption style
            return "table" if re.match(r"^tab", text, re.I) else "figure"
        return None

    @staticmethod
    def extract_from_docx(docx_path: str, table_dir: str, image_dir: str,
                          min_image_size: int = 120) -> Dict[str, Any]:
        os.makedirs(table_dir, exist_ok=True)
        os.makedirs(image_dir, exist_ok=True)

        if not os.path.exists(docx_path):
            raise FileNotFoundError(f"DOCX file not found: {docx_path}")

        doc = docx.Document(docx_path)
        related = doc.part.related_parts

        # ------------------------------------------------------------------
        # 1. Walk the body in reading order
        # ------------------------------------------------------------------
        items: List[Dict[str, Any]] = []
        for pos, block in enumerate(DocxExtractor._iter_body(doc.element.body, doc)):
            if isinstance(block, Table):
                items.append({"kind": "table", "pos": pos, "obj": block})
                continue
            p = block._p
            r_id = "{%s}id" % _NS["r"]
            # Word stores each picture twice in compatibility markup (mc:Choice = DrawingML,
            # mc:Fallback = legacy VML copy); only the primary copy is evidence.
            not_fallback = lambda e: not any(str(a.tag).endswith("}Fallback") for a in e.iterancestors())
            image_rids = [e.get("{%s}embed" % _NS["r"]) for e in p.iterfind(".//a:blip", _NS) if not_fallback(e)]
            image_rids += [e.get(r_id) for e in p.iterfind(".//v:imagedata", _NS) if not_fallback(e)]  # legacy VML
            for rid in dict.fromkeys(image_rids):
                if rid in related and DocxExtractor._usable_image(related[rid].blob, min_image_size):
                    items.append({"kind": "image", "pos": pos, "part": related[rid]})
            for rid in [e.get(r_id) for e in p.iterfind(".//c:chart", _NS) if not_fallback(e)]:
                if rid in related:
                    items.append({"kind": "chart", "pos": pos, "part": related[rid]})
            # Diagrams drawn with Word shapes have no picture; their text boxes carry the content
            boxes = [" ".join("".join(t.text or "" for t in tb.iterfind(".//w:t", _NS)).split())
                     for tb in p.iterfind(".//w:txbxContent", _NS) if not_fallback(tb)]
            drawing_text = " | ".join(b for b in boxes if b)
            if len(drawing_text.split()) >= 3:
                items.append({"kind": "drawing", "pos": pos, "text": drawing_text})
            text = block.text.strip()
            if text:
                style = ((block.style.name if block.style is not None else "") or "").lower()
                items.append({"kind": "para", "pos": pos, "text": text, "caption": DocxExtractor._caption_kind(block),
                              "heading": style.startswith(("heading", "title"))})

        items = DocxExtractor._merge_tab_tables(items)

        # ------------------------------------------------------------------
        # 2. Attach captions: the nearest caption paragraph next to the object
        #    (tables: preferably above; figures: preferably below)
        # ------------------------------------------------------------------
        FIGURE_KINDS = ("image", "chart", "drawing")
        used_captions = set()

        def caption_in_direction(idx: int, kind: str, step: int) -> Optional[int]:
            """Index of an unused caption paragraph next to the object (at most one
            ordinary paragraph in between, no other object in between)."""
            j, hops = idx + step, 0
            while 0 <= j < len(items) and hops < 2:
                it = items[j]
                if it["kind"] == "para":
                    if it["caption"] == kind and j not in used_captions:
                        return j
                    hops += 1
                else:
                    return None
                j += step
            return None

        # Objects: tables individually; consecutive figure parts (no paragraph between them,
        # e.g. the panels of one figure in separate paragraphs) form one group sharing a caption.
        # Short label lines between/after panels ("(a) AI Selector") are sub-captions of the panel
        # before them when another panel or the figure caption follows.
        is_label = lambda it: (it["kind"] == "para" and not it["caption"] and not it["heading"]
                               and len(it["text"].split()) <= 12)
        groups: List[List[int]] = []
        sublabel: Dict[int, str] = {}
        i = 0
        while i < len(items):
            if items[i]["kind"] in ("table", "tabtable"):
                groups.append([i])
            elif items[i]["kind"] in FIGURE_KINDS:
                group, j = [i], i + 1
                while j < len(items):
                    nxt = items[j]
                    if nxt["kind"] in FIGURE_KINDS:
                        group.append(j)
                    elif (is_label(nxt) and j + 1 < len(items)
                          and (items[j + 1]["kind"] in FIGURE_KINDS or items[j + 1].get("caption") == "figure")):
                        sublabel[group[-1]] = nxt["text"]
                        used_captions.add(j)  # part of the figure, not body text
                    else:
                        break
                    j += 1
                groups.append(group)
                i = j
                continue
            i += 1

        captions: Dict[int, str] = {}

        def assign(group: List[int], j: int):
            used_captions.add(j)
            for g in group:
                label = sublabel.get(g)
                captions[g] = items[j]["text"] + (f" — {' '.join(label.split())}" if label else "")

        # Pass 0: a caption in the same paragraph as the picture. A "Table N" caption there means
        # the table itself is a picture (common after PDF->Word conversion): the picture keeps the
        # table caption and is marked as a table shown as an image.
        table_pictures = set()
        for group in groups:
            if items[group[0]]["kind"] in FIGURE_KINDS:
                pos_set = {items[g]["pos"] for g in group}
                j = next((k for k, it in enumerate(items) if it["kind"] == "para" and it["pos"] in pos_set
                          and it["caption"] in ("figure", "table") and k not in used_captions), None)
                if j is not None:
                    assign(group, j)
                    if items[j]["caption"] == "table":
                        table_pictures.update(group)
        # Pass 1: conventional side (table captions above, figure captions below).
        # Pass 2: the other side, for objects still without a caption. Two passes keep a
        # caption between two tables with the table it introduces.
        for pass_no in (0, 1):
            for group in groups:
                if group[0] in captions:
                    continue
                kind = "table" if items[group[0]]["kind"] in ("table", "tabtable") else "figure"
                forward = (kind == "figure") == (pass_no == 0)
                j = caption_in_direction(group[-1] if forward else group[0], kind, 1 if forward else -1)
                if j is not None:
                    assign(group, j)

        def find_caption(idx: int, kind: str) -> str:
            return captions.get(idx, "")

        tables: List[Dict[str, Any]] = []
        images: List[Dict[str, Any]] = []
        for idx, it in enumerate(items):
            if it["kind"] in ("table", "tabtable"):
                df = DocxExtractor._table_to_df(it["obj"]) if it["kind"] == "table" else DocxExtractor._rows_to_df(it["rows"])
                if df is None:
                    continue
                caption = find_caption(idx, "table")
                # Uncaptioned prose/layout tables (author blocks, forms) and tables of contents
                # ("1.2 Goal . . . . 4") are not evidence tables
                if not caption and (TableExtractor.is_narrative_text(df) or DocxExtractor._is_toc(df)):
                    continue
                uncertainty = TableExtractor.check_table_uncertainty(df)
                if not caption:
                    uncertainty["doubtful"] = True
                    uncertainty["doubt_reasons"].append("no table caption — may be a layout table")
                table_id = f"tbl_docx_{len(tables) + 1}"
                csv_path = os.path.join(table_dir, f"{table_id}.csv")
                df.to_csv(csv_path, index=False)
                tables.append({
                    "id": table_id,
                    "page": 1,
                    "position": it["pos"],
                    "bbox": None,
                    "caption": caption,
                    "csv_path": csv_path,
                    "screenshot_path": None,
                    "markdown": df.to_markdown(index=False, disable_numparse=True),
                    "row_count": len(df),
                    "col_count": len(df.columns),
                    "extraction_method": "docx_table" if it["kind"] == "table" else "docx_tab_text",
                    "doubtful": uncertainty["doubtful"],
                    "doubt_reasons": uncertainty["doubt_reasons"],
                    "source_modality": "table"
                })

            elif it["kind"] == "image":
                blob = it["part"].blob
                ext = os.path.splitext(str(it["part"].partname))[1].lstrip(".").lower() or "png"
                width = height = None
                try:
                    with Image.open(io.BytesIO(blob)) as pil_img:
                        width, height = pil_img.size
                except Exception:
                    pass  # EMF/WMF vector images: kept, but not readable by PIL
                if width is not None:
                    if width < min_image_size or height < min_image_size:
                        continue
                    if max(width / max(height, 1), height / max(width, 1)) > 3.5:
                        continue  # dividers, rules, banners
                caption = find_caption(idx, "figure")
                img_id = f"img_docx_{len(images) + 1}"
                img_path = os.path.join(image_dir, f"{img_id}.{ext}")
                with open(img_path, "wb") as f:
                    f.write(blob)
                uncertainty = ImageExtractor.check_image_uncertainty(caption, width or 0, height or 0)
                if width is None:
                    uncertainty["doubt_reasons"] = [r for r in uncertainty["doubt_reasons"] if "resolution" not in r]
                    uncertainty["doubt_reasons"].append(f"vector image format ({ext}) — not readable by the vision model")
                    uncertainty["doubtful"] = True
                images.append({
                    "id": img_id,
                    "page": 1,
                    "position": it["pos"],
                    "bbox": None,
                    "caption": caption,
                    "image_path": img_path,
                    "width": width,
                    "height": height,
                    "format": ext,
                    "extraction_method": "docx_table_image" if idx in table_pictures else "docx_inline_image",
                    **({"depicts": "table"} if idx in table_pictures else {}),
                    "doubtful": uncertainty["doubtful"],
                    "doubt_reasons": uncertainty["doubt_reasons"],
                    "source_modality": "image"
                })

            elif it["kind"] == "chart":
                try:
                    data = DocxExtractor._chart_data(it["part"].blob)
                except Exception:
                    continue
                caption = find_caption(idx, "figure")
                labels = [s["name"] for s in data["series"] if s["name"]]
                values = [f"{s['name'] or 'series'}: " + ", ".join(f"{c}={v}" for c, v in zip(s["categories"], s["values"]))
                          if s["categories"] else f"{s['name'] or 'series'}: " + ", ".join(s["values"])
                          for s in data["series"]]
                images.append({
                    "id": f"img_docx_{len(images) + 1}",
                    "page": 1,
                    "position": it["pos"],
                    "bbox": None,
                    "caption": caption or data["title"],
                    "image_path": None,
                    "format": "chart",
                    "extraction_method": "docx_native_chart",
                    # The chart's own data replaces a vision-model description
                    "parsed_vision": {
                        "figure_type": "chart (data read from the Word file)",
                        "key_trend": data["title"],
                        "chart_labels": labels,
                        "numerical_data": values,
                    },
                    "doubtful": not caption,
                    "doubt_reasons": [] if caption else ["no explicit figure caption detected"],
                    "source_modality": "image"
                })

            elif it["kind"] == "drawing":
                caption = find_caption(idx, "figure")
                if not caption:
                    continue  # uncaptioned text boxes are layout (sidebars, call-outs), not figures
                images.append({
                    "id": f"img_docx_{len(images) + 1}",
                    "page": 1,
                    "position": it["pos"],
                    "bbox": None,
                    "caption": caption,
                    "image_path": None,
                    "format": "drawing",
                    "extraction_method": "docx_shape_drawing",
                    # No picture exists; the diagram's text-box labels are its evidence
                    "parsed_vision": {
                        "figure_type": "diagram drawn with Word shapes (text read from its text boxes)",
                        "chart_labels": [t.strip() for t in it["text"].split(" | ") if t.strip()],
                    },
                    "doubtful": True,
                    "doubt_reasons": ["diagram without a picture — only its text labels are available"],
                    "source_modality": "image"
                })

        # ------------------------------------------------------------------
        # 3. Text: paragraphs that are not attached captions, without the bibliography
        # ------------------------------------------------------------------
        paras = [(i, it) for i, it in enumerate(items) if it["kind"] == "para" and i not in used_captions]
        text_blocks: List[Dict[str, Any]] = []
        in_references = False
        for k, (i, it) in enumerate(paras):
            raw_text = it["text"]
            # Word marks headings explicitly; unstyled documents fall back to the position rule
            if (it["heading"] or k > len(paras) * 0.4) and TextExtractor.is_reference_header(raw_text):
                in_references = True
                continue
            if in_references:
                if TextExtractor.is_appendix_header(raw_text) and not TextExtractor.is_citation_block(raw_text):
                    in_references = False
                else:
                    continue
            if k > len(paras) * 0.5 and TextExtractor.is_citation_block(raw_text):
                continue

            uncertainty = TextExtractor.check_text_uncertainty(raw_text)
            text_blocks.append({
                "id": f"docx_txt_p1_b{len(text_blocks) + 1}",
                "page": 1,
                "position": it["pos"],
                "bbox": None,
                "content": raw_text,
                "doubtful": uncertainty["doubtful"],
                "doubt_reasons": uncertainty["doubt_reasons"],
                "source_modality": "text"
            })

        return {"text": text_blocks, "tables": tables, "images": images}
