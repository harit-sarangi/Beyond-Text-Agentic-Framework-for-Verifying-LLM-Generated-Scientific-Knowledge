"""
Seeing the evidence: the original pictures of figures, tables and pages for the agents.

Text is read as text; figures and tables are SEEN as images (the figure crop, the table screenshot,
or a rendered page) instead of only through a stored description or the extracted Markdown. Used by
  - the answering agent's tools view_evidence / view_page (it decides when to look), and
  - the judge, which receives the images of the figures and tables an answer cites.

Images come from the extraction (figure crops, table screenshots) or are rendered from the PDF.
Looks (model + image + question) are cached and cost-tracked like every other LLM call.
"""
import base64
import glob
import hashlib
import io
import json
import os
from typing import Optional

PROMPT_VERSION = "view-evidence-v1"
MAX_SIDE = 1600          # px; larger images are scaled down (enough to read tables and plot labels)
STAGE = {"reasoner": "Stage 3 Visual Look", "judge": "Stage 4 Visual Look"}


def _path(p: str, doc_dir: str = None) -> Optional[str]:
    """Stored paths may use Windows separators or another root (WSL): try the stored path, then
    the file name inside the document's folder."""
    if not p:
        return None
    p = p.replace("\\", "/")
    if os.path.exists(p):
        return p
    if doc_dir:
        hits = glob.glob(os.path.join(doc_dir, "**", os.path.basename(p)), recursive=True)
        if hits:
            return hits[0]
    return None


def _shrink(png: bytes) -> bytes:
    """PNG scaled so that its longer side is at most MAX_SIDE (keeps tokens and cost bounded)."""
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(png))
        if max(im.size) <= MAX_SIDE:
            return png
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return png


def evidence_image(manifest: dict, manifest_path: str, evidence_id: str) -> Optional[bytes]:
    """PNG of a figure (its crop) or a table (its screenshot); None for text or if unavailable."""
    doc_dir = os.path.dirname(manifest_path)
    mods = manifest.get("modalities", {})
    for kind, key in (("images", "image_path"), ("tables", "screenshot_path")):
        for item in mods.get(kind, []):
            if item.get("id") == evidence_id:
                p = _path(item.get(key), doc_dir)
                return _shrink(open(p, "rb").read()) if p else None
    return None


def page_image(pdf_path: str, page: int, zoom: float = 1.6) -> Optional[bytes]:
    """PNG rendering of one PDF page (1-based); None if not a PDF or out of range."""
    if not pdf_path or not pdf_path.lower().endswith(".pdf") or not os.path.exists(pdf_path):
        return None
    import fitz
    with fitz.open(pdf_path) as doc:
        if not 1 <= page <= len(doc):
            return None
        return _shrink(doc[page - 1].get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("png"))


def image_part(png: bytes) -> dict:
    """OpenAI-style message part carrying an image."""
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


def look(png: bytes, question: str, model: str, client=None, role: str = "reasoner", query_id: str = None,
         context: str = "") -> dict:
    """Asks `model` a question about one image (cached). Returns {"answer", "model"} or {"error"}."""
    from src.utils.cost_tracker import tracker
    from src.utils.llm_cache import LLMCache
    prompt = ("You are looking at an image from a scientific paper (a figure, a table, or a page). "
              "Answer the question only from what is visible in the image. Copy numbers and labels exactly. "
              "If the image does not show the answer, say so.\n"
              + (f"Context: {context}\n" if context else "") + f"Question: {question}")
    key = json.dumps({"v": PROMPT_VERSION, "model": model, "image": hashlib.sha256(png).hexdigest(),
                      "prompt": prompt}, sort_keys=True)
    cache = LLMCache(per_repeat=True)   # the agents' looks are part of a repeat (E7)
    hit = cache.get(key)
    if hit:
        out = json.loads(hit)
        if out.get("usage"):
            tracker.log_call(model, out["usage"], stage_name=STAGE.get(role, role), query_id=query_id, cached=True)
        return out
    if client is None:
        from src.utils.llm_client import LLMClientFactory
        client = LLMClientFactory.create(timeout=120.0)
    try:
        r = client.chat.completions.create(
            model=model, temperature=0.0, max_tokens=1500, extra_body={"reasoning": {"max_tokens": 600}},
            messages=[{"role": "user", "content": [{"type": "text", "text": prompt}, image_part(png)]}])
    except Exception as e:
        from src.utils.llm_client import raise_if_fatal
        raise_if_fatal(e)
        return {"error": f"vision call failed: {e}", "model": model}
    tracker.log_call(model, r.usage, stage_name=STAGE.get(role, role), query_id=query_id)
    out = {"answer": (r.choices[0].message.content or "").strip(), "model": model}
    if getattr(r, "usage", None):
        out["usage"] = {k: getattr(r.usage, k, 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        if isinstance(getattr(r.usage, "cost", None), (int, float)):
            out["usage"]["cost"] = r.usage.cost
    if getattr(r.choices[0], "finish_reason", None) != "length" and out["answer"]:
        cache.set(key, json.dumps(out))
    return out
