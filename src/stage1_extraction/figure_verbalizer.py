"""
Figure verbalization: adds a vision-model description (`parsed_vision`) to every figure
in an extracted manifest, so figures are evidence through their content and not only
through their caption.
"""
import hashlib
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)


def _source_hash(path: str) -> str:
    """sha256 of the source document, or None if it is not available."""
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _figure_key(doc_hash: str, img: dict) -> str:
    """Platform-independent identity of a figure rendered from a PDF: document + page + region
    (+ crop method). None for pictures embedded in DOCX files, whose bytes are already stable."""
    if not doc_hash or not img.get("bbox") or str(img.get("extraction_method", "")).startswith("docx"):
        return None
    region = ",".join(f"{c:.1f}" for c in img["bbox"])
    return f"{doc_hash}:p{img.get('page')}:{region}:{img.get('extraction_method', 'pdf')}"


def enrich_manifest_figures(manifest_path: str, parser=None, force: bool = False, workers: int = 4) -> dict:
    """Describes each figure in the manifest once and writes the result back.

    Figures that already have a valid `parsed_vision` are skipped unless `force` is set.
    Returns counts: {"figures", "described", "skipped", "failed"}.
    """
    from src.stage2_evaluation.vision_llm_sidecar import VisionSidecarParser

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    parser = parser or VisionSidecarParser()
    images = manifest.get("modalities", {}).get("images", [])
    counts = {"figures": len(images), "described": 0, "skipped": 0, "failed": 0}
    doc_hash = _source_hash(manifest.get("source_file"))

    todo = []
    for img in images:
        existing = img.get("parsed_vision")
        # A description by another vision model is replaced when the configured model changes
        # (figure descriptions moved to a model from a third vendor, 2026-10-13)
        other_model = bool(existing) and existing.get("model") not in (None, getattr(parser, "model_name", None))
        if existing and not force and not other_model and existing.get("figure_type") != "parse_error":
            counts["skipped"] += 1
        else:
            todo.append(img)

    def describe(img):
        caption = img.get("caption", "")
        if caption.startswith("Fallback"):
            caption = ""
        return parser.parse_figure(img.get("image_path"), existing_caption=caption,
                                   figure_key=_figure_key(doc_hash, img))

    # Figures are independent: describe several at once (each call mostly waits on the network).
    # Results are written back in manifest order, so the output does not depend on timing.
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(describe, todo))
    for img, parsed in zip(todo, results):
        img["parsed_vision"] = parsed
        if parsed.get("figure_type") == "parse_error":
            counts["failed"] += 1
        else:
            counts["described"] += 1

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info("Figure verbalization for %s: %s", manifest.get("doc_id"), counts)
    return counts
