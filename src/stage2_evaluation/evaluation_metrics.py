import os
import re
from difflib import SequenceMatcher
from sentence_transformers import SentenceTransformer, util
import bert_score
import logging
import torch
from PIL import Image

logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)

_embedder = None

def _get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer('all-MiniLM-L6-v2')
    return _embedder

# Optional CLIP loader for visual-textual compatibility
_clip_model = None
_clip_processor = None

def _load_clip():
    global _clip_model, _clip_processor
    if _clip_model is None:
        try:
            from transformers import CLIPProcessor, CLIPModel
            _clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            _clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        except Exception:
            _clip_model = False

def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\[(tbl|img|txt)_[^\]]+\]", "", str(text))
    return text.strip().lower()

# ==============================================================================
# REFERENCE-BASED METRICS (evaluatorV3.py core)
# ==============================================================================

def run_track_1_em(extracted_answers: list[str], reference_answers: list[str]) -> str:
    """Exact Match (literal strings/numbers and bidirectional containment)."""
    if not extracted_answers or not reference_answers:
        return "FAIL"
    norm_refs = {normalize_text(ref) for ref in reference_answers if ref}
    for ext in extracted_answers:
        norm_ext = normalize_text(ext)
        if not norm_ext:
            continue
        if norm_ext in norm_refs:
            return "PASS"
        if any(norm_ext in ref and len(norm_ext) > 4 for ref in norm_refs):
            return "PASS"
        if any(ref in norm_ext and len(ref) > 4 for ref in norm_refs):
            return "PASS"
    return "FAIL"

def run_track_2_token_f1(extracted_answers: list[str], reference_answers: list[str]) -> dict:
    """Unigram Token F1, Precision, and Recall."""
    if not extracted_answers or not reference_answers:
        return {"precision": "0.00%", "recall": "0.00%", "f1_score": "0.00%", "f1_float": 0.0}

    def tokenize(items):
        tokens = set()
        for item in items:
            words = "".join(c.lower() if c.isalnum() or c.isspace() else " " for c in str(item)).split()
            tokens.update(words)
        return tokens

    pred_set = tokenize(extracted_answers)
    ref_set = tokenize(reference_answers)

    if not pred_set or not ref_set:
        return {"precision": "0.00%", "recall": "0.00%", "f1_score": "0.00%", "f1_float": 0.0}

    inter = pred_set.intersection(ref_set)
    p = len(inter) / len(pred_set) if pred_set else 0.0
    r = len(inter) / len(ref_set) if ref_set else 0.0
    f1 = (2 * p * r) / (p + r) if (p + r) else 0.0

    return {
        "precision": f"{p:.2%}",
        "recall": f"{r:.2%}",
        "f1_score": f"{f1:.2%}",
        "f1_float": round(f1, 4)
    }

def run_track_3_semantic_f1(extracted_answers: list[str], reference_answers: list[str], threshold: float = 0.20) -> dict:
    """SequenceMatcher alignment ratio and quality matching."""
    if not extracted_answers or not reference_answers:
        return {"precision": "0.00%", "recall": "0.00%", "f1_score": "0.00%", "quality": "0.00%", "f1_float": 0.0}

    matched_indices = set()
    total_sim = 0.0
    matches = 0

    for ref in reference_answers:
        best_s = 0.0
        best_i = -1
        for idx, ext in enumerate(extracted_answers):
            if idx in matched_indices:
                continue
            s = SequenceMatcher(None, normalize_text(ext), normalize_text(ref)).ratio()
            if s > best_s:
                best_s = s
                best_i = idx

        if best_s >= threshold:
            matched_indices.add(best_i)
            total_sim += best_s
            matches += 1

    p = matches / len(extracted_answers) if extracted_answers else 0.0
    r = matches / len(reference_answers) if reference_answers else 0.0
    f1 = (2 * p * r) / (p + r) if (p + r) else 0.0
    quality = total_sim / matches if matches > 0 else 0.0

    return {
        "precision": f"{min(p, 1.0):.2%}",
        "recall": f"{min(r, 1.0):.2%}",
        "f1_score": f"{f1:.2%}",
        "f1_float": round(f1, 4),
        "quality": f"{quality:.2%}"
    }

def compute_neural_similarity(extracted_answers: list[str], reference_answers: list[str]) -> dict:
    """all-MiniLM-L6-v2 Cosine Similarity and BERTScore F1."""
    if not extracted_answers or not reference_answers:
        return {"cosine_similarity": 0.0, "bertscore_f1": 0.0}

    clean_ext = [normalize_text(a) for a in extracted_answers if normalize_text(a)]
    clean_ref = [normalize_text(r) for r in reference_answers if normalize_text(r)]

    if not clean_ext or not clean_ref:
        return {"cosine_similarity": 0.0, "bertscore_f1": 0.0}

    embedder = _get_embedder()
    ext_emb = embedder.encode(clean_ext, convert_to_tensor=True, show_progress_bar=False)
    ref_emb = embedder.encode(clean_ref, convert_to_tensor=True, show_progress_bar=False)
    cos_matrix = util.cos_sim(ext_emb, ref_emb)
    max_c, best_idx = cos_matrix.max(dim=1)
    avg_cosine = float(max_c.mean().item()) * 100.0

    paired_refs = [clean_ref[i] for i in best_idx.tolist()]
    _, _, F1 = bert_score.score(clean_ext, paired_refs, lang="en", verbose=False)

    return {
        "cosine_similarity": round(avg_cosine, 2),
        "bertscore_f1": round(float(F1.mean().item()) * 100.0, 2)
    }

# ==============================================================================
# REFERENCE-FREE METRICS (Exploration & Visual Compatibility)
# ==============================================================================

def compute_clip_score(text: str, image_path: str) -> float:
    """CLIPScore for visual-textual compatibility against cited figure asset."""
    _load_clip()
    if not _clip_model or not os.path.exists(image_path):
        return 0.0

    try:
        image = Image.open(image_path).convert("RGB")
        clean_prompt = normalize_text(text)[:75]
        inputs = _clip_processor(text=[clean_prompt], images=image, return_tensors="pt", padding=True)
        outputs = _clip_model(**inputs)
        logits_per_image = outputs.logits_per_image
        return round(float(logits_per_image.item()), 2)
    except Exception:
        return 0.0

def compute_reference_free_grounding(pred_answer: str, citations: list[dict]) -> dict:
    """NLI/Faithfulness scoring and Parametric_Fallback detection."""
    if not citations:
        return {
            "grounding_rate": 0.0,
            "evidence_alignment_score": 0.0,
            "clip_scores": [],
            "status": "PARAMETRIC_FALLBACK"
        }

    valid_cites = [c for c in citations if c.get("status") == "GROUNDED"]
    grounding_rate = (len(valid_cites) / len(citations)) * 100.0 if citations else 0.0

    evidence_corpus = " ".join([c.get("raw_content", "") for c in valid_cites if c.get("raw_content")])
    clean_ans = normalize_text(pred_answer)
    clean_evi = normalize_text(evidence_corpus)

    if not clean_evi or not clean_ans:
        return {
            "grounding_rate": round(grounding_rate, 2),
            "evidence_alignment_score": 0.0,
            "clip_scores": [],
            "status": "PARAMETRIC_FALLBACK"
        }

    embedder = _get_embedder()
    ans_emb = embedder.encode(clean_ans, convert_to_tensor=True, show_progress_bar=False)
    evi_emb = embedder.encode(clean_evi, convert_to_tensor=True, show_progress_bar=False)
    alignment_score = float(util.cos_sim(ans_emb, evi_emb).item()) * 100.0

    clip_scores = []
    for c in valid_cites:
        if c.get("modality") == "image" and c.get("file_path"):
            score = compute_clip_score(pred_answer, c["file_path"])
            clip_scores.append({"asset_id": c["asset_id"], "clip_score": score})

    return {
        "grounding_rate": round(grounding_rate, 2),
        "evidence_alignment_score": round(max(0.0, alignment_score), 2),
        "clip_scores": clip_scores,
        "status": "FAITHFULLY_GROUNDED" if alignment_score >= 35.0 else "WEAK_GROUNDING"
    }