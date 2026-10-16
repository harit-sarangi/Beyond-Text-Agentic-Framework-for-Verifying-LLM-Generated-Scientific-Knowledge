import pymupdf as fitz  # PyMuPDF
import re
from typing import List, Dict, Any, Optional

class TextExtractor:
    """
    Extracts layout-ordered text blocks from PDF files with spatial bounding box metadata.
    Strips the bibliography (but keeps appendices after it), removes text that belongs to
    tables, figures and captions (those are evidence of their own modality), repairs
    line-break hyphenation and ligatures, and audits block uncertainty.
    """

    _REF_HEADER_PATTERN = re.compile(
        r'^\s*(?:[0-9\.]+\s*)?(?:references|bibliography|literature\s+cited|works\s+cited)\b',
        re.IGNORECASE
    )

    # Appendix headings after the bibliography: "Appendix", "Supplementary Material",
    # "A Additional Experimental Details", "B.1 Proofs" (not "A. Smith, ..." reference entries)
    _APPENDIX_HEADER_PATTERN = re.compile(
        r'^\s*(?:appendix|appendices|supplementary\s+(?:material|information|materials)|'
        r'supporting\s+information|[A-H](?:\.\d+)*\s+(?-i:[A-Z][a-z]+))',
        re.IGNORECASE
    )

    _CITATION_DENSITY_PATTERN = re.compile(
        r'(?:\bhttps?://doi\.org/|\bdoi:\s*10\.|\bvol\.\s*\d+|\bpp\.\s*\d+|\b\[\d+\]\s+[A-Z])',
        re.IGNORECASE
    )

    # arXiv side-bar stamp ("arXiv:2408.16004v3 [cs.CL] 12 Sep 2024") and bare page numbers
    _ARXIV_STAMP = re.compile(r'^arXiv:\d{4}\.\d{4,5}(?:v\d+)?\s*\[[^\]]+\]')
    _PAGE_NUMBER = re.compile(r'^[\s\-–—]*\d{1,3}[\s\-–—]*$')

    # Ligatures expanded ("ﬁ" -> "fi"); everything else as in the default block extraction
    _TEXT_FLAGS = fitz.TEXTFLAGS_BLOCKS & ~fitz.TEXT_PRESERVE_LIGATURES

    @staticmethod
    def is_reference_header(text: str) -> bool:
        if not text:
            return False
        first_line = text.strip().split('\n')[0].strip()
        return bool(TextExtractor._REF_HEADER_PATTERN.match(first_line))

    @staticmethod
    def is_appendix_header(text: str) -> bool:
        if not text or len(text) > 120:
            return False
        return bool(TextExtractor._APPENDIX_HEADER_PATTERN.match(text.strip()))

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
    def clean_block_text(raw: str) -> str:
        """Joins lines, repairing words hyphenated at a line break ("multi-\\nmodal" -> "multimodal")."""
        text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", raw.strip())
        return " ".join(text.split())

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

        if "�" in text:
            reasons.append("contains unmapped glyphs (�) — font without text encoding")

        return {
            "doubtful": bool(reasons),
            "doubt_reasons": reasons
        }

    @staticmethod
    def _inside_share(block_bbox, region) -> float:
        b = fitz.Rect(block_bbox)
        inter = b & fitz.Rect(region)
        return 0.0 if inter.is_empty else inter.get_area() / max(b.get_area(), 1e-6)

    @staticmethod
    def _is_prose(text: str) -> bool:
        words = text.split()
        return len(words) >= 12 and sum(len(w) for w in words) / len(words) > 3.5

    @staticmethod
    def extract_from_pdf(pdf_path: str, exclude_regions: Optional[Dict[int, List[dict]]] = None) -> List[Dict[str, Any]]:
        """Text blocks of a PDF.

        `exclude_regions` maps page number -> [{"bbox": [...], "kind": "table"|"figure"|"caption"}]
        (from the table and figure extractors). Blocks inside a table or caption region are
        dropped; inside a figure region only non-prose blocks (axis labels, legends) are dropped,
        because figure crops can include neighbouring paragraphs.
        """
        exclude_regions = exclude_regions or {}
        extracted_text_blocks = []
        doc = fitz.open(pdf_path)

        all_blocks = []
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            regions = exclude_regions.get(page_idx + 1, [])
            blocks = page.get_text("blocks", sort=True, flags=TextExtractor._TEXT_FLAGS)
            for b in blocks:
                if len(b) >= 7 and b[6] == 0:  # Text block
                    text_content = TextExtractor.clean_block_text(b[4])
                    if not text_content:
                        continue
                    if TextExtractor._ARXIV_STAMP.match(text_content) or TextExtractor._PAGE_NUMBER.match(text_content):
                        continue
                    skip = False
                    for reg in regions:
                        share = TextExtractor._inside_share(b[:4], reg["bbox"])
                        if reg["kind"] in ("table", "caption") and share > 0.6:
                            skip = True
                        elif reg["kind"] == "figure" and share > 0.6 and not TextExtractor._is_prose(text_content):
                            skip = True
                        if skip:
                            break
                    if skip:
                        continue
                    all_blocks.append({
                        "page": page_idx + 1,
                        "bbox": [round(coord, 2) for coord in b[:4]],
                        "content": text_content
                    })

        # Drop the bibliography; text resumes at an appendix heading after it
        total_blocks = len(all_blocks)
        in_references = False
        block_count = 0

        for idx, b in enumerate(all_blocks):
            txt = b["content"]

            # Detect references section header (in second half of document)
            if idx > total_blocks * 0.4 and TextExtractor.is_reference_header(txt):
                in_references = True
                continue

            if in_references:
                if TextExtractor.is_appendix_header(txt) and not TextExtractor.is_citation_block(txt):
                    in_references = False
                else:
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
