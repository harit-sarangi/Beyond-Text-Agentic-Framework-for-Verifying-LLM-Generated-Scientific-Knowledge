import os
import re
import pymupdf as fitz  # PyMuPDF
import pandas as pd
from typing import List, Dict, Any

class TableExtractor:
    """
    Spatial Layout-Aware Table Extractor for Scientific PDFs.
    Groups words into 2D matrices via X/Y coordinate clustering, splits side-by-side tables,
    renders table region screenshots, and filters out narrative prose text.
    """

    @staticmethod
    def fix_reversed_text(text: str) -> str:
        if not text:
            return ""
        words = text.split()
        fixed_words = []
        for word in words:
            if re.search(r'(mroN|daeH|drawroF|elacS|elbairaV)', word):
                fixed_words.append(word[::-1])
            else:
                fixed_words.append(word)
        return " ".join(fixed_words)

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

    @staticmethod
    def parse_words_into_table(words: List[tuple]) -> pd.DataFrame:
        if not words:
            return None

        rows_dict = {}
        for w in words:
            x0, y0, x1, y1, text = w[0], w[1], w[2], w[3], w[4]
            matched_y = None
            for y_key in rows_dict.keys():
                if abs(y_key - y0) < 3.5:
                    matched_y = y_key
                    break
            
            if matched_y is None:
                matched_y = y0
                rows_dict[matched_y] = []
            
            rows_dict[matched_y].append((x0, x1, text))

        sorted_y_keys = sorted(rows_dict.keys())
        if len(sorted_y_keys) < 2:
            return None

        all_x_starts = []
        for y_key in sorted_y_keys:
            rows_dict[y_key].sort(key=lambda item: item[0])
            for item in rows_dict[y_key]:
                all_x_starts.append(item[0])

        all_x_starts.sort()
        
        col_clusters = []
        for x in all_x_starts:
            if not col_clusters:
                col_clusters.append([x])
            else:
                if abs(x - col_clusters[-1][-1]) < 18:
                    col_clusters[-1].append(x)
                else:
                    col_clusters.append([x])

        if len(col_clusters) < 2:
            return None

        col_centers = [sum(cluster) / len(cluster) for cluster in col_clusters]
        col_centers.sort()

        grid = []
        for y_key in sorted_y_keys:
            row_cells = [""] * len(col_centers)
            for w in rows_dict[y_key]:
                wx0, wx1, wtext = w
                wtext = TableExtractor.fix_reversed_text(wtext)
                closest_col_idx = min(range(len(col_centers)), key=lambda i: abs(col_centers[i] - wx0))
                if row_cells[closest_col_idx]:
                    row_cells[closest_col_idx] += " " + wtext
                else:
                    row_cells[closest_col_idx] = wtext
            
            if any(row_cells):
                grid.append(row_cells)

        if len(grid) < 2:
            return None

        headers = [c if c else f"Col_{i+1}" for i, c in enumerate(grid[0])]
        data_rows = grid[1:]

        df = pd.DataFrame(data_rows, columns=headers)
        df = df.dropna(how="all").loc[:, (df != "").any(axis=0)]

        if TableExtractor.is_narrative_text(df):
            return None

        return df

    @staticmethod
    def extract_from_pdf(pdf_path: str, output_dir: str) -> List[Dict[str, Any]]:
        extracted_tables = []
        os.makedirs(output_dir, exist_ok=True)
        doc = fitz.open(pdf_path)

        table_caption_pattern = re.compile(
            r'^(Tab(?:le)?\.?\s*(?:S?\d+|[A-Z]\d*))', 
            re.IGNORECASE
        )

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_rect = page.rect
            blocks = page.get_text("blocks", sort=True)
            page_table_count = 0

            for b_idx, block in enumerate(blocks):
                if len(block) >= 7 and block[6] == 0:
                    text = block[4].strip()
                    match = table_caption_pattern.match(text)

                    if match:
                        table_label = match.group(1).replace(" ", "_").replace(".", "").lower()
                        cap_x0, cap_y0, cap_x1, cap_y1 = block[:4]

                        bbox_below = fitz.Rect(
                            max(0, cap_x0 - 30),
                            cap_y1,
                            min(page_rect.width, cap_x1 + 350),
                            min(page_rect.height, cap_y1 + 450)
                        )
                        bbox_above = fitz.Rect(
                            max(0, cap_x0 - 30),
                            max(0, cap_y0 - 450),
                            min(page_rect.width, cap_x1 + 350),
                            cap_y0
                        )

                        df = None
                        target_bbox = bbox_below
                        words = page.get_text("words", clip=bbox_below)
                        
                        if len(words) > 10:
                            df = TableExtractor.parse_words_into_table(words)

                        if df is None or df.empty:
                            target_bbox = bbox_above
                            words = page.get_text("words", clip=bbox_above)
                            if len(words) > 10:
                                df = TableExtractor.parse_words_into_table(words)

                        if df is not None and not df.empty:
                            page_table_count += 1
                            table_id = f"tbl_p{page_idx + 1}_{page_table_count}_{table_label}"
                            csv_filename = f"{table_id}.csv"
                            csv_path = os.path.join(output_dir, csv_filename)

                            # Save CSV
                            df.to_csv(csv_path, index=False)

                            # Render Table Screenshot PNG for UI
                            screenshot_path = os.path.join(output_dir, f"{table_id}_screenshot.png")
                            try:
                                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=target_bbox)
                                pix.save(screenshot_path)
                            except Exception:
                                screenshot_path = None

                            uncertainty = TableExtractor.check_table_uncertainty(df)

                            extracted_tables.append({
                                "id": table_id,
                                "page": page_idx + 1,
                                "caption": text[:250],
                                "csv_path": csv_path,
                                "screenshot_path": screenshot_path,
                                "markdown": df.to_markdown(index=False),
                                "row_count": len(df),
                                "col_count": len(df.columns),
                                "doubtful": uncertainty["doubtful"],
                                "doubt_reasons": uncertainty["doubt_reasons"],
                                "source_modality": "table"
                            })

        doc.close()
        return extracted_tables