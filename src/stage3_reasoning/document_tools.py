"""
Document tools for the agentic reasoner (Stage 3), on top of the judge's evidence tools.

Evidence tools (shared with the Stage 4 judge, judge_tools.EvidenceTools):
  - search_evidence(query, k): most relevant evidence items (text blocks, tables, figure descriptions)
  - get_evidence(evidence_id): full content of one item
Document tools (whole-document questions that retrieval cannot answer: page layout, counts,
section structure; DocBench meta-data and "non-existent section" questions):
  - get_page_text(page): the page's text blocks with their evidence IDs (citable); the raw page
    text when the page has no extracted blocks (e.g. the bibliography, removed in Stage 1)
  - list_sections(): section headings found in the PDF (number, title, page)
  - count_term(term): whole-word, case-insensitive occurrences in the PDF text, per page
  - document_stats(): pages, words, extracted figures/tables/text blocks, first-page header blocks

Counts and page texts come from the original PDF (PyMuPDF), so they include everything printed
in the paper; extracted evidence IDs are returned wherever they exist, so answers stay citable.
"""
import glob
import os
import re
import threading
from typing import Dict, List, Optional

from src.stage4_consistency.judge_tools import JUDGE_TOOL_SPECS, EvidenceTools, run_tool as run_evidence_tool

MAX_PAGE_CHARS = 4000
_HEADING_RE = re.compile(r"^(?:(\d{1,2}(?:\.\d{1,2}){0,3})\.?|([IVX]{1,5})\.|(Appendix\s+[A-Z0-9]+)[.:]?)\s+(\S.{1,90})$")
_UNNUMBERED = re.compile(r"^(Abstract|Introduction|Related Work|Background|Conclusions?|Discussion|"
                         r"Acknowledg(?:e)?ments?|References|Bibliography|Appendix|Limitations)\s*$", re.IGNORECASE)


_NUMBER_ONLY = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?|[IVX]{1,5}\.)$")
_BOLD_FONT = re.compile(r"bold|medi|semibold|black|heavy|demi", re.IGNORECASE)


def _is_bold(span: dict) -> bool:
    return bool(span.get("flags", 0) & 16) or bool(_BOLD_FONT.search(span.get("font", "")))


def _resolve_pdf(manifest: dict, manifest_path: str) -> Optional[str]:
    """The source PDF: the stored path, else the same file name under data/raw_inputs (the stored
    path is absolute and differs between Windows and WSL)."""
    src = manifest.get("source_file") or ""
    if src and os.path.exists(src):
        return src
    name = os.path.basename(src.replace("\\", "/")) if src else (manifest.get("doc_id", "") + ".pdf")
    hits = glob.glob(os.path.join("data", "raw_inputs", "**", name), recursive=True)
    return hits[0] if hits else None


class DocumentTools(EvidenceTools):
    """Evidence tools + whole-document tools for one paper."""

    def __init__(self, manifest_path: str):
        super().__init__(manifest_path)
        import json
        with open(manifest_path, encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.pdf_path = _resolve_pdf(self.manifest, manifest_path)
        self.manifest_path = manifest_path
        self._pages: Optional[List[str]] = None
        self._sections: Optional[List[dict]] = None
        # The agentic reasoner answers a paper's questions in parallel threads that share these
        # tools: PDF reading must finish before anyone sees the result (F61: a second thread read
        # the half-built page list and got "0 pages / 0 words").
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ PDF access (lazy, thread-safe)
    def _page_texts(self) -> List[str]:
        with self._lock:
            if self._pages is None:
                self._pages = self._read_pages()
            return self._pages

    def _read_pages(self) -> List[str]:
        pages: List[str] = []
        if self.pdf_path and self.pdf_path.lower().endswith(".pdf"):
            import fitz
            with fitz.open(self.pdf_path) as doc:
                pages = [p.get_text() for p in doc]
        if not pages:  # DOCX or missing PDF: rebuild pages from the extracted text blocks
            by_page: Dict[int, List[str]] = {}
            for t in self.manifest.get("modalities", {}).get("text", []):
                by_page.setdefault(int(t.get("page") or 1), []).append(t.get("content", ""))
            n = max(by_page) if by_page else 0
            pages = ["\n".join(by_page.get(i, [])) for i in range(1, n + 1)]
        return pages

    # ------------------------------------------------------------------ tools
    def get_page_text(self, page: int) -> dict:
        pages = self._page_texts()
        if not 1 <= page <= len(pages):
            return {"page": page, "exists": False, "n_pages": len(pages)}
        blocks = [{"evidence_id": t["id"], "content": t.get("content", "")}
                  for t in self.manifest.get("modalities", {}).get("text", []) if int(t.get("page") or 0) == page]
        out = {"page": page, "exists": True, "n_pages": len(pages), "blocks": blocks}
        if not blocks:
            out["raw_text"] = pages[page - 1][:MAX_PAGE_CHARS]
            out["note"] = "No extracted text blocks on this page (e.g. bibliography); raw text is not citable."
        else:
            # first printed line that is not a bare page number / running header number
            out["first_line_on_page"] = next((l.strip() for l in pages[page - 1].splitlines()
                                              if l.strip() and not l.strip().isdigit()), "")
        return out

    def list_sections(self) -> dict:
        with self._lock:
            if self._sections is None:
                self._sections = self._find_sections()
            sections = self._sections
        return {"sections": sections, "n_sections": len(sections),
                "note": ("Headings detected automatically from the PDF layout (bold, larger or capitalised lines); "
                         "the list can be incomplete. Before concluding that a section does not exist, check with search_evidence.")}

    def _find_sections(self) -> List[dict]:
        found: List[dict] = []
        if self.pdf_path and self.pdf_path.lower().endswith(".pdf"):
            import fitz
            with fitz.open(self.pdf_path) as doc:
                for pno, page in enumerate(doc, 1):
                    raw = []     # (column, y, x, text, emphasised)
                    sizes = {}
                    mid = page.rect.width / 2
                    for block in page.get_text("dict").get("blocks", []):
                        for line in block.get("lines", []):
                            spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
                            for s in spans:
                                sizes[round(s["size"], 1)] = sizes.get(round(s["size"], 1), 0) + len(s["text"])
                            text = " ".join(s["text"].strip() for s in spans)
                            if spans and len(text) <= 100:
                                raw.append((spans, line["bbox"], text))
                    body = max(sizes, key=sizes.get) if sizes else 10.0
                    lines = []
                    for spans, bb, text in raw:
                        # A heading line is bold, or larger than the body text, or set in capitals
                        # (IEEE "I. INTRODUCTION")
                        emphasised = (all(_is_bold(s) for s in spans) or min(s["size"] for s in spans) >= body + 0.8
                                      or (sum(c.isupper() for c in text) >= 0.7 * max(1, sum(c.isalpha() for c in text))
                                          and sum(c.isalpha() for c in text) >= 4))
                        if emphasised:
                            column = 0 if bb[0] < mid - 20 else 1
                            lines.append((column if bb[2] - bb[0] < mid else 0, round(bb[1]), bb[0], text))
                    # "2.1" and "Model" are often separate lines on the same row: join them
                    lines.sort()
                    merged = []
                    for col, y, x, text in lines:
                        if merged and merged[-1][0] == col and abs(merged[-1][1] - y) <= 3 and _NUMBER_ONLY.match(merged[-1][3]):
                            merged[-1] = (col, merged[-1][1], merged[-1][2], merged[-1][3] + " " + text)
                        else:
                            merged.append((col, y, x, text))
                    for _, _, _, text in merged:
                        m = _HEADING_RE.match(text)
                        if m and m.group(4)[:1].isalpha() and len(m.group(4)) >= 3:
                            number = m.group(1) or m.group(2) or m.group(3)
                            found.append({"number": number, "title": m.group(4).strip(), "page": pno})
                        elif _UNNUMBERED.match(text):
                            found.append({"number": None, "title": text, "page": pno})
        return found

    def count_term(self, term: str) -> dict:
        term = (term or "").strip()
        if not term:
            return {"error": "empty term"}
        pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])", re.IGNORECASE)
        per_page = {}
        for i, text in enumerate(self._page_texts(), 1):
            n = len(pattern.findall(re.sub(r"-\n", "", text).replace("\n", " ")))
            if n:
                per_page[i] = n
        # Extracted text blocks that contain the term: citable evidence for the count
        ids = [t["id"] for t in self.manifest.get("modalities", {}).get("text", [])
               if pattern.search(t.get("content", ""))]
        return {"term": term, "count": sum(per_page.values()), "per_page": per_page,
                "evidence_ids": ids[:15], "n_blocks_with_term": len(ids),
                "note": "Whole-word, case-insensitive, over the full PDF text (incl. captions, footnotes, references)."}

    def document_stats(self) -> dict:
        pages = self._page_texts()
        mods = self.manifest.get("modalities", {})
        first = [{"evidence_id": t["id"], "content": t.get("content", "")[:300]}
                 for t in mods.get("text", []) if int(t.get("page") or 0) == 1][:6]
        return {"n_pages": len(pages), "n_words": sum(len(p.split()) for p in pages),
                "n_figures_extracted": len(mods.get("images", [])), "n_tables_extracted": len(mods.get("tables", [])),
                "n_text_blocks": len(mods.get("text", [])), "first_page_header_blocks": first,
                "note": "Word count = whitespace-separated tokens of the PDF text layer (all pages)."}

    # ------------------------------------------------------------------ seeing figures, tables, pages
    # The owner sets vision_model (the agent's own multimodal model) and, optionally, a client.
    vision_model: Optional[str] = None
    vision_client = None
    vision_role = "reasoner"

    def view_evidence(self, evidence_id: str, question: str, query_id: str = None) -> dict:
        """Look at the original image of a figure or table (its crop / screenshot) and answer a question about it."""
        from src.utils import vision
        if not self.vision_model:
            return {"error": "viewing is not available"}
        png = vision.evidence_image(self.manifest, self.manifest_path, evidence_id)
        if png is None:
            kind = "text block" if evidence_id.startswith(("txt_", "docx_txt_")) else "unknown ID"
            return {"evidence_id": evidence_id, "error": f"no image for {evidence_id} ({kind}); use get_evidence for text"}
        out = vision.look(png, question, self.vision_model, self.vision_client, self.vision_role, query_id,
                          context=(self.index.get(evidence_id, {}).get("raw_content") or "")[:300])
        return {"evidence_id": evidence_id, "seen": "figure" if evidence_id.startswith("img_") else "table image",
                **{k: v for k, v in out.items() if k != "usage"}}

    def view_page(self, page: int, question: str, query_id: str = None) -> dict:
        """Look at a whole rendered page (e.g. a table or figure the extraction missed) and answer a question."""
        from src.utils import vision
        if not self.vision_model:
            return {"error": "viewing is not available"}
        png = vision.page_image(self.pdf_path, page)
        if png is None:
            return {"page": page, "error": "page not available (not a PDF or out of range)"}
        out = vision.look(png, question, self.vision_model, self.vision_client, self.vision_role, query_id)
        return {"page": page, "seen": "page", **{k: v for k, v in out.items() if k != "usage"},
                "note": "Seen on the rendered page; cite the page's evidence IDs if text blocks state the same, "
                        "otherwise say that the value was read from page " + str(page) + "."}


DOCUMENT_TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "get_page_text",
        "description": "Text of one page (1-based): its extracted text blocks with evidence IDs, in reading order. "
                       "Use for questions about a specific page (e.g. its first sentence).",
        "parameters": {"type": "object", "properties": {"page": {"type": "integer"}}, "required": ["page"]}}},
    {"type": "function", "function": {
        "name": "list_sections",
        "description": "The paper's section headings (number, title, page). Use it to check that a section "
                       "asked about exists before describing it.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "count_term",
        "description": "How often a word or phrase occurs in the paper (whole word, case-insensitive), per page.",
        "parameters": {"type": "object", "properties": {"term": {"type": "string"}}, "required": ["term"]}}},
    {"type": "function", "function": {
        "name": "document_stats",
        "description": "Number of pages, words, figures and tables, and the first-page header blocks (title, authors, affiliations).",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "view_evidence",
        "description": "LOOK at the original image of a figure (img_...) or a table (tbl_...) and ask a specific question "
                       "about it, e.g. a value, label, axis, legend entry or trend that the text description or the "
                       "extracted table does not show. The answer can be cited with the same evidence ID.",
        "parameters": {"type": "object", "properties": {
            "evidence_id": {"type": "string"}, "question": {"type": "string"}}, "required": ["evidence_id", "question"]}}},
    {"type": "function", "function": {
        "name": "view_page",
        "description": "LOOK at a whole page (1-based) as an image and ask a question about it — for a table or "
                       "figure that has no evidence ID (missed by the extraction) or for the page layout.",
        "parameters": {"type": "object", "properties": {
            "page": {"type": "integer"}, "question": {"type": "string"}}, "required": ["page", "question"]}}},
]
REASONER_TOOL_SPECS = JUDGE_TOOL_SPECS + DOCUMENT_TOOL_SPECS


def run_tool(tools: DocumentTools, name: str, args: dict) -> dict:
    try:
        if name == "get_page_text":
            return tools.get_page_text(int(args.get("page", 0) or 0))
        if name == "list_sections":
            return tools.list_sections()
        if name == "count_term":
            return tools.count_term(str(args.get("term", "")))
        if name == "document_stats":
            return tools.document_stats()
        if name == "view_evidence":
            return tools.view_evidence(str(args.get("evidence_id", "")), str(args.get("question", "")))
        if name == "view_page":
            return tools.view_page(int(args.get("page", 0) or 0), str(args.get("question", "")))
        return run_evidence_tool(tools, name, args)
    except Exception as e:  # a tool error is reported to the model, never raised
        from src.utils.llm_client import FatalAPIError
        if isinstance(e, FatalAPIError):
            raise
        return {"error": f"{name} failed: {e}"}
