import pymupdf as fitz  # PyMuPDF
import re
from typing import List, Dict, Any

class TextExtractor:
    """
    Extracts layout-ordered text blocks from PDF files with spatial bounding box metadata.
    Includes automated Reference/Bibliography section stripping and uncertainty auditing.
    """

    _REF_HEADER_PATTERN = re.compile(
        r'^\s*(?:[0-9\.]+\s*)?(?:references|bibliography|literature\s+cited|works\s+cited)\b',
        re.IGNORECASE
    )

    _CITATION_DENSITY_PATTERN = re.compile(
        r'(?:\bhttps?://doi\.org/|\bdoi:\s*10\.|\bvol\.\s*\d+|\bpp\.\s*\d+|\b\[\d+\]\s+[A-Z])',
        re.IGNORECASE
    )

    @staticmethod
    def is_reference_header(text: str) -> bool:
        if not text:
            return False
        first_line = text.strip().split('\n')[0].strip()
        return bool(TextExtractor._REF_HEADER_PATTERN.match(first_line))

    @staticmethod
    def is_citation_block(text: str) -> bool:
        if not text:
            return False
        text_clean = text.strip()
        if len(TextExtractor._CITATION_DENSITY_PATTERN.findall(text_clean)) >= 2:
            return True
        years = len(re.findall(r"\b(19|20)\d{2}\b", text_clean))
        citations = len(re.findall(r"\[\d+\]", text_clean))
        return (years + citations) > (len(text_clean.split()) / 5)

    @staticmethod
    def check_text_uncertainty(text: str) -> Dict[str, Any]:
        reasons = []
        if len(text) < 40:
            reasons.append("text block too short (< 40 chars)")
        
        digit_count = sum(c.isdigit() for c in text)
        if (digit_count / max(len(text), 1)) > 0.45:
            reasons.append("high numeric density — may be a table snippet or reference label")

        alpha_chars = [c for c in text if c.isalpha()]
        if alpha_chars and (sum(c.isupper() for c in alpha_chars) / len(alpha_chars)) > 0.70:
            reasons.append("mostly uppercase — likely a section heading or acronym block")

        return {
            "doubtful": bool(reasons),
            "doubt_reasons": reasons
        }

    @staticmethod
    def extract_from_pdf(pdf_path: str) -> List[Dict[str, Any]]:
        extracted_text_blocks = []
        doc = fitz.open(pdf_path)

        all_blocks = []
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            blocks = page.get_text("blocks", sort=True)
            for b in blocks:
                if len(b) >= 7 and b[6] == 0:  # Text block
                    text_content = b[4].strip()
                    if text_content:
                        all_blocks.append({
                            "page": page_idx + 1,
                            "bbox": [round(coord, 2) for coord in b[:4]],
                            "content": text_content.replace("\n", " ")
                        })

        # Truncate trailing bibliography section
        total_blocks = len(all_blocks)
        in_references = False
        block_count = 0

        for idx, b in enumerate(all_blocks):
            txt = b["content"]
            
            # Detect references section header (in second half of document)
            if idx > total_blocks * 0.4 and TextExtractor.is_reference_header(txt):
                in_references = True

            if in_references:
                continue

            if idx > total_blocks * 0.5 and TextExtractor.is_citation_block(txt):
                continue

            block_count += 1
            uncertainty = TextExtractor.check_text_uncertainty(txt)

            extracted_text_blocks.append({
                "id": f"txt_p{b['page']}_b{block_count}",
                "page": b["page"],
                "bbox": b["bbox"],
                "content": txt,
                "doubtful": uncertainty["doubtful"],
                "doubt_reasons": uncertainty["doubt_reasons"],
                "source_modality": "text"
            })

        doc.close()
        return extracted_text_blocks