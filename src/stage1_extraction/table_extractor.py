import os
import re
import statistics
import pymupdf as fitz  # PyMuPDF
import pandas as pd
from typing import List, Dict, Any, Optional

class TableExtractor:
    """
    Caption-anchored table extractor for scientific PDFs.

    1. Fully ruled (grid) tables: PyMuPDF's line-based table detector.
    2. Booktabs / unruled tables: the table region is bounded by its horizontal rules or by
       the nearest paragraph of prose, and cells are recovered by whitespace projection.
    Rotated (landscape) table pages are handled by working in the text's reading frame.
    """

    # A cell that is essentially a number (with optional sign, unit, brackets or footnote marks)
    _NUMERIC_CELL = re.compile(r"^[\s\-−+–~≈<>≤≥±()\[\]$%*†‡]*\d[\d\s.,:/%x×eE\-−+±()*†‡]*[a-zA-Zµ%]{0,4}[*†‡]*$")
    # A caption label must be followed by a delimiter (':', '.', '|', dash), a line break,
    # or a capitalised word ("Table 2 Summary ...") — so body sentences such as
    # "Table 2 presents the statistics" are not treated as captions. Roman numerals: "TABLE II".
    TABLE_CAPTION_PATTERN = re.compile(
        r'^(Tab(?:le)?\.?\s*(?:S?\d+(?:\.\d+)*|[IVXLC]+|[A-Z](?:\.?\d+)*'  # "Table A.1", "Table B2"
        r'|[-–—]\s*\d+\s*[-–—]))'  # dash style: "Table -1-", "Table – 7-"
        r'(?=\s*(?:[:.|\-–—]|\n|$)|\s+(?-i:[A-Z]))',
        re.IGNORECASE
    )

    @staticmethod
    def is_caption_text(text: str, pattern) -> Optional["re.Match"]:
        """Caption label match, or None for a body sentence ending in "... in Table 5." """
        match = pattern.match(text)
        if match and not text[match.end():].strip(" .:|-–—\n") and text.rstrip().endswith("."):
            return None
        return match

    _CAPTION_START = re.compile(r"^(?:Table|Tab\.|Figure|Fig\.)\s*[-–—]?\s*(?:S?\d|[IVXLC]+\b)", re.IGNORECASE)

    @staticmethod
    def is_narrative_text(df: pd.DataFrame) -> bool:
        if df is None or df.empty:
            return True

        all_cells = [str(val).strip() for val in df.values.flatten() if str(val).strip()]
        if not all_cells:
            return True

        full_string = " ".join(all_cells)
        words = full_string.split()
        if len(words) < 4:
            return True

        avg_cell_len = sum(len(c) for c in all_cells) / len(all_cells)
        if avg_cell_len > 32:
            return True

        common_prose = {
            'the', 'this', 'paper', 'that', 'with', 'from', 'have', 'been',
            'which', 'where', 'these', 'their', 'also', 'such', 'more', 'about'
        }
        prose_count = sum(1 for w in words if w.lower().strip(",.") in common_prose)
        if (prose_count / len(words)) > 0.08:
            return True

        if len(re.findall(r'\.\s+[A-Z]', full_string)) >= 2:
            return True

        return False

    @staticmethod
    def check_table_uncertainty(df: pd.DataFrame) -> Dict[str, Any]:
        reasons = []
        if df.shape[0] < 2:
            reasons.append("only 1 data row extracted — may be an incomplete table")

        empty_cells = df.isna().sum().sum() + (df == "").sum().sum()
        empty_ratio = empty_cells / max(df.size, 1)
        if empty_ratio > 0.45:
            reasons.append(f"{empty_ratio:.0%} of cells are empty — sparse table")

        auto_headers = [c for c in df.columns if str(c).startswith("Col_")]
        if auto_headers:
            reasons.append(f"{len(auto_headers)} column(s) have auto-generated headers")

        return {
            "doubtful": bool(reasons),
            "doubt_reasons": reasons
        }

    # ------------------------------------------------------------------
    # Reading frame (rotated landscape tables)
    # ------------------------------------------------------------------
    @staticmethod
    def _text_direction(page) -> tuple:
        """Dominant text direction on the page: (1, 0) normal, (0, -1) / (0, 1) rotated."""
        weight = {}
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                d = (round(line["dir"][0]), round(line["dir"][1]))
                weight[d] = weight.get(d, 0) + sum(len(s["text"]) for s in line["spans"])
        return max(weight, key=weight.get) if weight else (1, 0)

    @staticmethod
    def _to_frame(rect, d, page) -> tuple:
        """Page coordinates -> reading frame (text runs left-to-right, lines top-to-bottom)."""
        x0, y0, x1, y1 = rect[:4]
        if d == (0, -1):
            h = page.rect.height
            return (h - y1, x0, h - y0, x1)
        if d == (0, 1):
            w = page.rect.width
            return (y0, w - x1, y1, w - x0)
        return (x0, y0, x1, y1)

    @staticmethod
    def _horizontal_rules(page, d) -> List[tuple]:
        """Horizontal rules (in the reading frame) as (x0, y, x1), sorted top to bottom."""
        rules = []
        for drawing in page.get_drawings():
            for item in drawing["items"]:
                if item[0] == "l":
                    r = fitz.Rect(item[1], item[2]).normalize()
                elif item[0] == "re":
                    r = fitz.Rect(item[1])
                else:
                    continue
                fx0, fy0, fx1, fy1 = TableExtractor._to_frame(r, d, page)
                if fy1 - fy0 < 2.5 and fx1 - fx0 > 30:
                    rules.append((fx0, (fy0 + fy1) / 2, fx1))
        return sorted(rules, key=lambda r: r[1])

    @staticmethod
    def _is_caption_line(bb, text: str, cx0: float, cx1: float) -> bool:
        """A continuation line of a caption, as opposed to a table header cell: one line of
        running text (or a longer wrapped block) that starts at the caption's left edge or
        spans most of its width."""
        words = text.split()
        one_line = text.strip().count("\n") == 0 or (len(words) >= 8 and text.strip().count("\n") <= len(words) / 10)
        aligned = abs(bb[0] - cx0) <= 6 or (bb[2] - bb[0]) >= 0.6 * (cx1 - cx0)
        return one_line and aligned

    @staticmethod
    def _is_prose(text: str) -> bool:
        """A paragraph (or a single line of one): many words, few digits, and not one cell per line."""
        words = text.split()
        if len(words) < 8:
            return False
        digit_ratio = sum(c.isdigit() for c in text) / max(len(text), 1)
        line_breaks = text.strip().count("\n")
        return (sum(len(w) for w in words) / len(words) > 3.5 and digit_ratio < 0.12
                and line_breaks <= max(1, len(words) / 10))

    # ------------------------------------------------------------------
    # Booktabs / unruled tables: region + whitespace-projection parser
    # ------------------------------------------------------------------
    @staticmethod
    def _find_table_region(page, cap_frame, direction, d, blocks_frame) -> Optional[dict]:
        """Region (reading frame) of the table next to a caption, or None.

        With >= 2 horizontal rules the table spans from its top to its bottom rule; without
        rules it spans from the caption to the next paragraph of prose or the next caption.
        The caption may share a text block with the table cells, so only its first line is
        treated as the caption boundary when rules are present.
        """
        cx0, cy0, cx1, cy1 = cap_frame
        overlaps = lambda a0, a1: min(a1, cx1) - max(a0, cx0) > 0
        frame_h = TableExtractor._to_frame(page.rect, d, page)[3]
        # Rules in the page margins are running-header / footer lines, not table rules
        # Table rules overlap the caption for at least half of the shorter of the two (a table
        # in the neighbouring column does not); partial rules (cmidrules, figure axes) are dropped.
        rules = [r for r in TableExtractor._horizontal_rules(page, d)
                 if min(r[2], cx1) - max(r[0], cx0) >= 0.5 * min(r[2] - r[0], cx1 - cx0)
                 and 0.06 * frame_h < r[1] < 0.94 * frame_h]
        if rules:
            widest = max(r[2] - r[0] for r in rules)
            rules = [r for r in rules if r[2] - r[0] >= 0.7 * widest]
        others = [(bb, t) for bb, t in blocks_frame if not (abs(bb[1] - cy0) < 1 and abs(bb[0] - cx0) < 1)]
        first_line_bottom = cy0 + 14
        # Some PDFs store every caption line as its own block: absorb the continuation lines
        # (directly below, overlapping, one text line rather than a row of cells).
        extended = True
        while extended:
            extended = False
            for item in others:
                bb, t = item
                if (0 <= bb[1] - cy1 <= 8 and min(bb[2], cx1) - max(bb[0], cx0) > 0
                        and TableExtractor._is_caption_line(bb, t, cx0, cx1)):
                    cy1 = max(cy1, bb[3])
                    others.remove(item)
                    extended = True
                    break

        if direction == "below":
            stops = [bb[1] for bb, t in others if bb[1] > first_line_bottom and overlaps(bb[0], bb[2])
                     and (TableExtractor._is_prose(t) or TableExtractor._CAPTION_START.match(t))]
            stop = min(stops + [frame_h - 20])
            rs = [r for r in rules if first_line_bottom - 2 <= r[1] <= stop]
            if len(rs) >= 2:
                # distance from the caption (rules may also start inside a caption+table block)
                gap = max(0.0, rs[0][1] - cy1)
                if gap > 60:
                    return None
                top, bottom = max(rs[0][1], first_line_bottom), rs[-1][1]
            else:
                rs, gap = [], 0.0
                top, bottom = cy1, stop
        else:
            starts = [bb[3] for bb, t in others if bb[3] < cy0 and overlaps(bb[0], bb[2])
                      and (TableExtractor._is_prose(t) or TableExtractor._CAPTION_START.match(t))]
            start = max(starts + [20])
            rs = [r for r in rules if start <= r[1] <= cy0 + 2]
            if len(rs) >= 2:
                gap = cy0 - rs[-1][1]
                if gap > 60:
                    return None
                top, bottom = rs[0][1], rs[-1][1]
            else:
                rs, gap = [], 0.0
                top, bottom = start, cy0
        if bottom - top < 12:
            return None

        x0 = min([cx0] + [r[0] for r in rs])
        x1 = max([cx1] + [r[2] for r in rs])
        # Widen to non-prose blocks inside the vertical span that overlap the table horizontally
        # (tables wider than their caption); blocks of the neighbouring column do not overlap.
        changed = True
        while changed:
            changed = False
            for bb, t in others:
                if (bb[1] >= top - 1 and bb[3] <= bottom + 1 and min(bb[2], x1) - max(bb[0], x0) > 0
                        and (bb[0] < x0 or bb[2] > x1) and not TableExtractor._is_prose(t)):
                    x0, x1 = min(x0, bb[0]), max(x1, bb[2])
                    changed = True
        return {"rect": (x0 - 1, top - 1, x1 + 1, bottom + 1), "rule_ys": [r[1] for r in rs], "gap": gap}

    @staticmethod
    def _cluster_rows(words: List[tuple]) -> List[dict]:
        words = sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0]))
        tol = 0.45 * statistics.median(w[3] - w[1] for w in words)
        rows = []
        for w in words:
            yc = (w[1] + w[3]) / 2
            if rows and abs(yc - rows[-1]["yc"]) <= tol:
                rows[-1]["words"].append(w)
                rows[-1]["yc"] += (yc - rows[-1]["yc"]) / len(rows[-1]["words"])
            else:
                rows.append({"yc": yc, "words": [w]})
        for r in rows:
            r["words"].sort(key=lambda w: w[0])
        return rows

    @staticmethod
    def _column_separators(rows: List[dict], x0: float, x1: float, min_gap: float) -> List[float]:
        """x-positions of vertical whitespace channels that (almost) no row crosses."""
        res = 2.0
        n = int((x1 - x0) / res) + 2
        cover = [0] * n
        for r in rows:
            occupied = set()
            for w in r["words"]:
                occupied.update(range(max(0, int((w[0] - x0) / res)), min(n, int((w[2] - x0) / res) + 1)))
            for i in occupied:
                cover[i] += 1
        allow = len(rows) // 8
        seps, start = [], None
        for i in range(n):
            if cover[i] <= allow:
                start = i if start is None else start
            else:
                if start is not None and start > 0 and (i - start) * res >= min_gap:
                    seps.append(x0 + (start + i) / 2 * res)
                start = None
        return seps

    @staticmethod
    def parse_region_words(words: List[tuple], rule_ys: List[float]) -> Optional[pd.DataFrame]:
        """Words (x0, y0, x1, y1, text) of one table region -> DataFrame.

        Columns come from whitespace channels in the data rows, so a word is never split
        across cells; multi-row headers (rows above the booktabs mid-rule, or above the first
        numeric row) are merged into one header per column.
        """
        if len(words) < 4:
            return None
        rows = TableExtractor._cluster_rows(words)
        if len(rows) < 2:
            return None
        min_gap = max(4.0, 0.55 * statistics.median(w[3] - w[1] for w in words))

        def n_segments(row):
            ws = row["words"]
            return 1 + sum(1 for a, b in zip(ws, ws[1:]) if b[0] - a[2] >= min_gap)

        # Data rows define the column channels: below the mid-rule, and split into >= 2 segments
        # (full-width section labels such as "Random initialization" would bridge every gap).
        body = [r for r in rows if len(rule_ys) < 3 or r["yc"] > rule_ys[1]]
        basis = [r for r in body if n_segments(r) >= 2] or [r for r in rows if n_segments(r) >= 2] or rows
        x0 = min(w[0] for w in words)
        x1 = max(w[2] for w in words)
        seps = TableExtractor._column_separators(basis, x0, x1, min_gap)
        if not seps:
            return None

        grid = []
        for r in rows:
            cells = [""] * (len(seps) + 1)
            for w in r["words"]:
                col = sum(1 for s in seps if (w[0] + w[2]) / 2 > s)
                cells[col] = (cells[col] + " " + w[4]).strip()
            grid.append((r["yc"], cells))

        if len(rule_ys) >= 3:
            n_header = sum(1 for yc, _ in grid if yc < rule_ys[1])
        else:
            n_header = 1
            for i, (_, cells) in enumerate(grid[:6]):  # headers of up to 5 lines
                filled = [c for c in cells if c]
                if i > 0 and filled and sum(1 for c in filled if TableExtractor._NUMERIC_CELL.match(c)) / len(filled) >= 0.5:
                    n_header = i
                    break
        n_header = max(1, min(n_header, len(grid) - 1, 5))

        headers = [" ".join(cells[c] for _, cells in grid[:n_header] if cells[c]).strip() or f"Col_{c + 1}"
                   for c in range(len(seps) + 1)]
        data = [cells for _, cells in grid[n_header:] if any(cells)]
        if not data:
            return None
        df = pd.DataFrame(data)
        df.columns = headers
        keep = [bool((df.iloc[:, i] != "").any()) or not h.startswith("Col_") for i, h in enumerate(headers)]
        df = df.loc[:, keep]
        return df if df.shape[1] >= 2 else None

    @staticmethod
    def _extract_at_caption(page, cap_block) -> Optional[dict]:
        """Booktabs/unruled table next to a caption: {"df", "bbox" (page coords), "method"} or None."""
        cands = TableExtractor._region_candidates(page, cap_block)
        if not cands:
            return None
        best = max(cands, key=lambda c: c["pref"])
        return {"df": best["df"], "bbox": best["bbox"], "method": best["method"]}

    @staticmethod
    def _region_candidates(page, cap_block) -> list:
        """All booktabs/unruled table regions next to a caption (below and above), each with
        "df", "bbox" (page coords), "method", "gap" (caption to nearest table word, reading frame)
        and "pref" (the single-caption preference: rule-bounded, closest, below)."""
        d = TableExtractor._text_direction(page)
        blocks_frame = [(TableExtractor._to_frame(b[:4], d, page), b[4].strip())
                        for b in page.get_text("blocks", sort=True) if b[6] == 0 and b[4].strip()]
        cap_frame = TableExtractor._to_frame(cap_block[:4], d, page)
        page_words = page.get_text("words")
        candidates = []
        for direction in ("below", "above"):
            region = TableExtractor._find_table_region(page, cap_frame, direction, d, blocks_frame)
            if region is None:
                continue
            rx0, ry0, rx1, ry1 = region["rect"]
            ruled = len(region["rule_ys"]) >= 2
            words, used = [], []
            for w in page_words:
                fx = TableExtractor._to_frame(w[:4], d, page)
                xc, yc = (fx[0] + fx[2]) / 2, (fx[1] + fx[3]) / 2
                if not (rx0 <= xc <= rx1 and ry0 <= yc <= ry1):
                    continue
                # caption words (its first line when rules bound the table, else the whole block)
                cap_bottom = min(cap_frame[3], cap_frame[1] + 14) if ruled else cap_frame[3]
                if cap_frame[0] <= xc <= cap_frame[2] and cap_frame[1] <= yc <= cap_bottom:
                    continue
                words.append((*fx, w[4]))
                used.append(w[:4])
            df = TableExtractor.parse_region_words(words, region["rule_ys"])
            if df is None or (not ruled and TableExtractor.is_narrative_text(df)):
                continue
            bbox = fitz.Rect(min(u[0] for u in used), min(u[1] for u in used),
                             max(u[2] for u in used), max(u[3] for u in used))
            content_gap = (min(w[1] for w in words) - cap_frame[3] if direction == "below"
                           else cap_frame[1] - max(w[3] for w in words))
            candidates.append({
                "df": df, "bbox": bbox, "method": "rule_region" if ruled else "text_region",
                "gap": max(0.0, content_gap),
                # Prefer a rule-bounded region, then the one closest to the caption, then "below"
                "pref": (ruled, -region["gap"], direction == "below"),
            })
        return candidates

    @staticmethod
    def _unique_headers(columns) -> list:
        """'Acc', 'Acc' -> 'Acc', 'Acc (2)' so every column is addressable."""
        seen, out = {}, []
        for c in map(str, columns):
            seen[c] = seen.get(c, 0) + 1
            out.append(c if seen[c] == 1 else f"{c} ({seen[c]})")
        return out

    @staticmethod
    def _save_table(df, page, page_idx, page_table_count, table_label, caption_text, table_rect,
                    caption_bbox, output_dir, method: str, screenshot_rect=None) -> Dict[str, Any]:
        """Writes CSV + screenshot and returns the manifest entry for one table."""
        # Merged header cells produce columns that are empty in every row; drop them
        df = df.fillna("").astype(str)
        # Positional access: duplicate header names would make df[c] a DataFrame
        keep = [bool((df.iloc[:, i] != "").any()) or not str(c).startswith("Col_") for i, c in enumerate(df.columns)]
        df = df.loc[:, keep]
        df.columns = TableExtractor._unique_headers(df.columns)
        table_id = f"tbl_p{page_idx + 1}_{page_table_count}_{table_label}"
        csv_path = os.path.join(output_dir, f"{table_id}.csv")
        df.to_csv(csv_path, index=False)

        screenshot_path = os.path.join(output_dir, f"{table_id}_screenshot.png")
        try:
            clip = fitz.Rect(screenshot_rect or table_rect) | fitz.Rect(caption_bbox)
            page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=clip).save(screenshot_path)
        except Exception:
            screenshot_path = None

        uncertainty = TableExtractor.check_table_uncertainty(df)
        return {
            "id": table_id,
            "page": page_idx + 1,
            "bbox": [round(c, 2) for c in (table_rect.x0, table_rect.y0, table_rect.x1, table_rect.y1)],
            "caption_bbox": [round(c, 2) for c in caption_bbox],
            "caption": caption_text,
            "csv_path": csv_path,
            "screenshot_path": screenshot_path,
            "markdown": df.to_markdown(index=False, disable_numparse=True),
            "row_count": len(df),
            "col_count": len(df.columns),
            "extraction_method": method,
            "doubtful": uncertainty["doubtful"],
            "doubt_reasons": uncertainty["doubt_reasons"],
            "source_modality": "table"
        }

    @staticmethod
    def _find_tables_on_page(page) -> list:
        """PyMuPDF's built-in (line-based) table detector; [] if unavailable."""
        try:
            return [t for t in page.find_tables().tables if t.row_count >= 2 and t.col_count >= 2]
        except Exception:
            return []

    @staticmethod
    def _match_detected_table(cap_bbox, detected: list, used: set, max_gap: float = 60.0):
        """Detected table directly below (preferred) or above a caption, overlapping it horizontally."""
        cap_x0, cap_y0, cap_x1, cap_y1 = cap_bbox
        best, best_gap = None, None
        for idx, t in enumerate(detected):
            if idx in used:
                continue
            tx0, ty0, tx1, ty1 = t.bbox
            if min(cap_x1, tx1) - max(cap_x0, tx0) <= 0:
                continue
            gap_below = ty0 - cap_y1
            gap_above = cap_y0 - ty1
            gap = gap_below if -5 <= gap_below <= max_gap else (gap_above + 1000 if -5 <= gap_above <= max_gap else None)
            if gap is not None and (best_gap is None or gap < best_gap):
                best, best_gap = idx, gap
        return best

    @staticmethod
    def _detected_table_to_df(table) -> pd.DataFrame:
        df = table.to_pandas().fillna("").astype(str)
        filled = [v for v in df.values.flatten() if v.strip()]
        # Cells holding several stacked lines: the detector merged rows (booktabs without row rules)
        multiline_ratio = sum(1 for v in filled if "\n" in v.strip()) / max(len(filled), 1)
        # PyMuPDF names missing headers "Col0", "Col1", ...; real headers such as "Color" are kept
        header = ["" if re.fullmatch(r"Col\d+", str(c).strip()) else " ".join(str(c).split()) for c in df.columns]
        rows = [[" ".join(v.split()) for v in r] for r in df.values.tolist()]
        rows = [r for r in rows if any(r)]
        grid = [header] + rows

        # A merged header cell spans two grid columns: the label lands in one, the values in
        # its neighbour. Merge adjacent columns that are never both filled in the same row.
        c = 0
        while c < len(grid[0]) - 1:
            if all(not (r[c] and r[c + 1]) for r in grid):
                for r in grid:
                    r[c] = r[c] or r[c + 1]
                    del r[c + 1]
            else:
                c += 1

        # Multi-row headers: while the header still has gaps, promote following non-numeric rows
        # (or rows without a row label, e.g. "| | SP | CBS |") into it, at most 3.
        header, rows = grid[0], grid[1:]
        for _ in range(3):
            if not rows or all(header) or len(rows) < 2:
                break
            filled = [v for v in rows[0] if v]
            numeric = filled and sum(1 for v in filled if TableExtractor._NUMERIC_CELL.match(v)) / len(filled) >= 0.5
            if numeric and rows[0][0]:
                break
            header = [(h + " " + v).strip() for h, v in zip(header, rows[0])]
            rows = rows[1:]
        header = [h or f"Col_{i + 1}" for i, h in enumerate(header)]
        out = pd.DataFrame(rows, columns=TableExtractor._unique_headers(header))
        out.attrs["multiline_ratio"] = multiline_ratio
        return out

    @staticmethod
    def extract_from_pdf(pdf_path: str, output_dir: str) -> List[Dict[str, Any]]:
        """Caption-anchored table extraction.

        For each "Table N" caption: use the line-detected (grid) table adjacent to the caption;
        otherwise locate the table region by its horizontal rules or the surrounding prose and
        parse it by whitespace projection. Tables without a caption are ignored (they are
        mostly figure grids, algorithm boxes or layout artefacts).
        """
        extracted_tables = []
        os.makedirs(output_dir, exist_ok=True)
        doc = fitz.open(pdf_path)

        table_caption_pattern = TableExtractor.TABLE_CAPTION_PATTERN

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            captions = []
            for block in page.get_text("blocks", sort=True):
                if len(block) >= 7 and block[6] == 0:
                    text = block[4].strip()
                    match = table_caption_pattern.match(text)
                    if not match:
                        continue
                    # "... utilized in the model in Table-5-." is the end of a body sentence:
                    # only punctuation follows the label and it ends with a full stop.
                    if not text[match.end():].strip(" .:|-–—\n") and text.endswith("."):
                        continue
                    # "Table -1-" -> "table_1", "TABLE II" -> "table_ii", "Table 3.4.1." -> "table_3_4_1"
                    captions.append({"block": block, "bbox": tuple(block[:4]), "text": " ".join(text.split()),
                                     "label": re.sub(r"[\s.\-–—]+", "_", match.group(1)).strip("_").lower()})
            if not captions:
                continue

            candidates = TableExtractor._page_candidates(page, captions)
            chosen = TableExtractor._assign_tables(captions, candidates)

            page_table_count = 0
            for ci, cap in enumerate(captions):
                c = chosen.get(ci)
                if c is None:
                    continue
                page_table_count += 1
                extracted_tables.append(TableExtractor._save_table(
                    c["df"], page, page_idx, page_table_count, cap["label"], cap["text"],
                    fitz.Rect(c["rect"]), cap["bbox"], output_dir, method=c["method"]))

        doc.close()
        return extracted_tables

    @staticmethod
    def _assign_tables(captions: list, candidates: list) -> dict:
        """Caption index -> chosen candidate.

        Each caption first takes its own preferred table: a line-detected table not yet taken
        (directly below preferred, else above), otherwise the preferred rule-/prose-bounded
        region. When two captions end up with the same table (two tables between two captions,
        e.g. ACL captions below their tables), the captions involved are re-matched by distance,
        closest pair first, so each table goes to the caption it is nearest to (F57).
        """
        by_cap = {}
        for c in candidates:
            by_cap.setdefault(c["cap"], []).append(c)
        chosen, used_det = {}, set()
        for ci in range(len(captions)):
            cands = by_cap.get(ci, [])
            det = [c for c in cands if c["method"] == "find_tables" and c["rect"] not in used_det]
            pick = min(det, key=lambda c: c["gap"] if c["below"] else c["gap"] + 1000) if det else None
            if pick is not None and pick["valid"]:
                used_det.add(pick["rect"])
            else:  # no adjacent detected table, or it is unusable: the region parser's table
                regions = [c for c in cands if c["method"] != "find_tables"]
                pick = max(regions, key=lambda c: c["pref"]) if regions else None
            if pick is not None:
                chosen[ci] = pick

        clash = {a for a in chosen for b in chosen
                 if a != b and TableExtractor._overlap_share(chosen[a]["rect"], chosen[b]["rect"]) > 0.5}
        if not clash:
            return chosen
        taken = [c["rect"] for ci, c in chosen.items() if ci not in clash]
        for ci in clash:
            del chosen[ci]
        pool = [c for c in candidates if c["cap"] in clash and c["valid"]]
        for c in sorted(pool, key=lambda c: (c["gap"], not c["structured"], not c["below"])):
            if c["cap"] in chosen or any(TableExtractor._overlap_share(c["rect"], r) > 0.5 for r in taken):
                continue
            chosen[c["cap"]] = c
            taken.append(c["rect"])
        return chosen

    @staticmethod
    def _overlap_share(a, b) -> float:
        """Intersection area as a share of the smaller rectangle."""
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
        return ix * iy / smaller if smaller > 0 else 0.0

    @staticmethod
    def _page_candidates(page, captions: list, max_gap: float = 60.0) -> list:
        """Every (caption, table) pairing on a page: line-detected tables adjacent to the caption
        and rule-/prose-bounded regions above or below it."""
        detected = TableExtractor._find_tables_on_page(page)
        det_dfs = {}
        out = []
        for ci, cap in enumerate(captions):
            try:
                regions = TableExtractor._region_candidates(page, cap["block"])
            except Exception:
                regions = []
            best_region_rows = len(max(regions, key=lambda r: r["pref"])["df"]) if regions else 0
            cx0, cy0, cx1, cy1 = cap["bbox"]
            for ti, t in enumerate(detected):
                tx0, ty0, tx1, ty1 = t.bbox
                if min(cx1, tx1) - max(cx0, tx0) <= 0:
                    continue
                below, above = ty0 - cy1, cy0 - ty1
                if -5 <= below <= max_gap:
                    gap, is_below = below, True
                elif -5 <= above <= max_gap:
                    gap, is_below = above, False
                else:
                    continue
                if ti not in det_dfs:
                    try:
                        det_dfs[ti] = TableExtractor._detected_table_to_df(t)
                    except Exception:
                        det_dfs[ti] = None
                df = det_dfs[ti]
                valid = df is not None and len(df) >= 1 and df.shape[1] >= 2
                # Rows merged into stacked cells: the region parser usually recovers them
                if valid and (len(df) < 2 or df.attrs.get("multiline_ratio", 0) > 0.3) and best_region_rows > len(df):
                    valid = False
                out.append({"cap": ci, "df": df, "rect": tuple(t.bbox), "method": "find_tables", "valid": valid,
                            "structured": True, "gap": max(0.0, gap), "below": is_below})
            for r in regions:
                out.append({"cap": ci, "df": r["df"], "rect": tuple(r["bbox"]), "method": r["method"],
                            "structured": r["method"] == "rule_region", "gap": r["gap"], "valid": True,
                            "below": r["pref"][2], "pref": r["pref"]})
        return out
