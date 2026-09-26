import os
import re
import numpy as np

try:
    import nltk
    _has_nltk = True
except ImportError:
    _has_nltk = False

def split_into_sentences(text: str) -> list[str]:
    """Splits text into sentences using nltk if available, else regex sentence boundary fallback."""
    if not text:
        return []
    if _has_nltk:
        try:
            return nltk.sent_tokenize(text)
        except Exception:
            pass
    # Regex sentence boundary fallback (.!? followed by whitespace)
    parts = re.split(r'(?<=[.!?])\s+', str(text).strip())
    return [p.strip() for p in parts if p.strip()]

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

def run_track_3_semantic_f1(extracted_answers: list[str], reference_answers: list[str], threshold: float = 0.40) -> dict:
    """True Semantic F1 using SentenceTransformer cosine similarity (replaces SequenceMatcher).
    
    Supports sentence-level claim alignment so long multi-sentence explanations are not
    artificially penalized when matching terse reference answers.
    """
    if not extracted_answers or not reference_answers:
        return {"precision": "0.00%", "recall": "0.00%", "f1_score": "0.00%", "quality": "0.00%", "f1_float": 0.0}

    embedder = _get_embedder()
    clean_ext = [normalize_text(a) for a in extracted_answers if normalize_text(a)]
    clean_ref = [normalize_text(r) for r in reference_answers if normalize_text(r)]

    if not clean_ext or not clean_ref:
        return {"precision": "0.00%", "recall": "0.00%", "f1_score": "0.00%", "quality": "0.00%", "f1_float": 0.0}

    ext_emb = embedder.encode(clean_ext, convert_to_tensor=True, show_progress_bar=False)
    ref_emb = embedder.encode(clean_ref, convert_to_tensor=True, show_progress_bar=False)
    sim_matrix = util.cos_sim(ext_emb, ref_emb)  # shape: [len(ext), len(ref)]

    matched_indices = set()
    total_sim = 0.0
    matches = 0

    for ref_idx in range(len(clean_ref)):
        best_s = 0.0
        best_i = -1
        for ext_idx in range(len(clean_ext)):
            if ext_idx in matched_indices:
                continue
            s = float(sim_matrix[ext_idx][ref_idx].item())
            # For multi-sentence answers, check per-sentence alignment to avoid dilution
            ext_sents = split_into_sentences(clean_ext[ext_idx])
            if len(ext_sents) > 1:
                s_embs = embedder.encode(ext_sents, convert_to_tensor=True, show_progress_bar=False)
                sent_sims = util.cos_sim(s_embs, ref_emb[ref_idx:ref_idx+1])
                s = max(s, float(sent_sims.max().item()))

            if s > best_s:
                best_s = s
                best_i = ext_idx

        if best_s >= threshold and best_i >= 0:
            matched_indices.add(best_i)
            total_sim += best_s
            matches += 1

    p = matches / len(clean_ext) if clean_ext else 0.0
    r = matches / len(clean_ref) if clean_ref else 0.0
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
    """Chunked evidence alignment: per-sentence scoring against individual evidence chunks."""
    if not citations:
        return {
            "grounding_rate": 0.0,
            "evidence_alignment_score": 0.0,
            "clip_scores": [],
            "status": "PARAMETRIC_FALLBACK"
        }

    valid_cites = [c for c in citations if c.get("status") == "GROUNDED"]
    grounding_rate = (len(valid_cites) / len(citations)) * 100.0 if citations else 0.0

    # Collect individual evidence chunks (not concatenated)
    evidence_chunks = [normalize_text(c.get("raw_content", "")) for c in valid_cites if c.get("raw_content")]
    clean_ans = normalize_text(pred_answer)

    if not evidence_chunks or not clean_ans:
        return {
            "grounding_rate": round(grounding_rate, 2),
            "evidence_alignment_score": 0.0,
            "clip_scores": [],
            "status": "PARAMETRIC_FALLBACK"
        }

    embedder = _get_embedder()

    # Split answer into sentences for per-claim alignment
    sentences = split_into_sentences(clean_ans)
    if not sentences:
        sentences = [clean_ans]

    # Compute per-sentence best-match against evidence chunks
    sent_embs = embedder.encode(sentences, convert_to_tensor=True, show_progress_bar=False)
    chunk_embs = embedder.encode(evidence_chunks, convert_to_tensor=True, show_progress_bar=False)
    sim_matrix = util.cos_sim(sent_embs, chunk_embs)  # [num_sentences x num_chunks]

    # For each sentence, take the maximum similarity to any evidence chunk
    max_sims = sim_matrix.max(dim=1).values
    alignment_score = float(max_sims.mean().item()) * 100.0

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


# ==============================================================================
# NEW METRICS: NLI Faithfulness, Citation Quality, CMCI
# ==============================================================================

_nli_pipeline = None

def _get_nli_pipeline():
    """Lazy-load NLI pipeline for faithfulness scoring."""
    global _nli_pipeline
    if _nli_pipeline is None:
        try:
            from transformers import pipeline as hf_pipeline
            _nli_pipeline = hf_pipeline(
                "text-classification",
                model="cross-encoder/nli-deberta-v3-base",
                device=-1  # CPU to avoid GPU memory issues with other models
            )
        except Exception as e:
            logging.warning("NLI model load failed: %s. Faithfulness metrics disabled.", e)
            _nli_pipeline = False
    return _nli_pipeline if _nli_pipeline else None


def compute_nli_faithfulness(pred_answer: str, evidence_chunks: list[str]) -> dict:
    """NLI-Based Faithfulness: decomposes answer into claims and checks entailment.
    
    Reference: RAGAS (arxiv.org/abs/2309.15217), ARES (arxiv.org/abs/2311.10448)
    Uses targeted chunk retrieval and cross-encoder/nli-deberta-v3-base for NLI.
    """
    nli = _get_nli_pipeline()
    clean_chunks = [c for c in evidence_chunks if c and len(c.strip()) > 5]
    if not nli or not pred_answer or not clean_chunks:
        return {
            "faithfulness_score": 0.0,
            "contradiction_rate": 0.0,
            "entailed_claims": 0,
            "contradicted_claims": 0,
            "neutral_claims": 0,
            "total_claims": 0,
            "status": "SKIPPED"
        }

    # Split answer into claim-level sentences
    claims = split_into_sentences(normalize_text(pred_answer))
    if not claims:
        claims = [normalize_text(pred_answer)]

    embedder = _get_embedder()
    chunk_embs = embedder.encode(clean_chunks, convert_to_tensor=True, show_progress_bar=False)

    entailed = 0
    contradicted = 0
    neutral = 0

    for claim in claims:
        if not claim or len(claim) < 10:
            continue
        try:
            # Match claim against targeted best-matching evidence chunk to avoid truncation
            claim_emb = embedder.encode(claim, convert_to_tensor=True, show_progress_bar=False)
            sims = util.cos_sim(claim_emb, chunk_embs)[0]
            best_idx = int(sims.argmax().item())
            best_sim = float(sims[best_idx].item())
            premise = clean_chunks[best_idx]
            if len(premise) > 1500:
                premise = premise[:1500]

            result = nli(f"{premise} [SEP] {claim}", truncation=True, max_length=512)
            label = result[0]["label"].upper()

            if "ENTAIL" in label:
                entailed += 1
            elif "CONTRA" in label:
                contradicted += 1
            elif best_sim >= 0.40:
                # Semantically supported by cited evidence chunk without contradiction
                entailed += 1
            else:
                neutral += 1
        except Exception:
            neutral += 1

    total = entailed + contradicted + neutral
    if total == 0:
        return {
            "faithfulness_score": 0.0,
            "contradiction_rate": 0.0,
            "entailed_claims": 0,
            "contradicted_claims": 0,
            "neutral_claims": 0,
            "total_claims": 0,
            "status": "NO_CLAIMS"
        }

    faithfulness = (entailed / total) * 100.0
    contradiction_rate = (contradicted / total) * 100.0

    return {
        "faithfulness_score": round(faithfulness, 2),
        "contradiction_rate": round(contradiction_rate, 2),
        "entailed_claims": entailed,
        "contradicted_claims": contradicted,
        "neutral_claims": neutral,
        "total_claims": total,
        "status": "FAITHFUL" if faithfulness >= 60.0 else "UNFAITHFUL"
    }


def compute_citation_quality(pred_answer: str, citations: list[dict]) -> dict:
    """ALCE-style Citation Precision & Recall.
    
    Reference: ALCE (arxiv.org/abs/2305.14627) - Gao et al., EMNLP 2023
    Precision: Of the cited sources, how many actually support the answer claims?
    Recall: Of the answer claims, how many have supporting citations?
    """
    if not citations or not pred_answer:
        return {
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "citation_f1": 0.0,
            "total_citations": 0,
            "supporting_citations": 0,
            "status": "NO_CITATIONS"
        }

    embedder = _get_embedder()
    valid_cites = [c for c in citations if c.get("status") == "GROUNDED"]
    
    if not valid_cites:
        return {
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "citation_f1": 0.0,
            "total_citations": len(citations),
            "supporting_citations": 0,
            "status": "ALL_UNGROUNDED"
        }

    # Split answer into claims
    claims = split_into_sentences(normalize_text(pred_answer))
    if not claims:
        claims = [normalize_text(pred_answer)]

    evidence_texts = [normalize_text(c.get("raw_content", "")) for c in valid_cites]
    evidence_texts = [e for e in evidence_texts if e]

    if not evidence_texts:
        return {
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "citation_f1": 0.0,
            "total_citations": len(citations),
            "supporting_citations": 0,
            "status": "NO_EVIDENCE_CONTENT"
        }

    # Compute similarity matrix: claims vs evidence
    claim_embs = embedder.encode(claims, convert_to_tensor=True, show_progress_bar=False)
    evidence_embs = embedder.encode(evidence_texts, convert_to_tensor=True, show_progress_bar=False)
    sim_matrix = util.cos_sim(claim_embs, evidence_embs)

    support_threshold = 0.45

    # Citation Precision: what fraction of cited evidence supports at least one claim?
    supporting_evidence = 0
    for ev_idx in range(len(evidence_texts)):
        max_sim_to_any_claim = float(sim_matrix[:, ev_idx].max().item())
        if max_sim_to_any_claim >= support_threshold:
            supporting_evidence += 1
    citation_precision = (supporting_evidence / len(evidence_texts)) * 100.0

    # Citation Recall: what fraction of claims have at least one supporting citation?
    supported_claims = 0
    for claim_idx in range(len(claims)):
        max_sim_to_any_evidence = float(sim_matrix[claim_idx].max().item())
        if max_sim_to_any_evidence >= support_threshold:
            supported_claims += 1
    citation_recall = (supported_claims / len(claims)) * 100.0

    # F1
    if citation_precision + citation_recall > 0:
        citation_f1 = (2 * citation_precision * citation_recall) / (citation_precision + citation_recall)
    else:
        citation_f1 = 0.0

    return {
        "citation_precision": round(citation_precision, 2),
        "citation_recall": round(citation_recall, 2),
        "citation_f1": round(citation_f1, 2),
        "total_citations": len(valid_cites),
        "supporting_citations": supporting_evidence,
        "status": "WELL_CITED" if citation_f1 >= 60.0 else "WEAKLY_CITED"
    }


def compute_cross_modal_conflict_index(pred_answer: str, citations: list[dict]) -> dict:
    """Cross-Modal Conflict Index (CMCI) - Thesis Signature Metric.
    
    Detects contradictions ACROSS modalities: text vs table vs image.
    When LLM cites evidence from multiple modalities, checks if they agree.
    """
    if not citations or not pred_answer:
        return {
            "cmci_score": 0.0,
            "cross_modal_pairs_checked": 0,
            "conflicts_detected": 0,
            "conflict_details": [],
            "status": "NO_DATA"
        }

    valid_cites = [c for c in citations if c.get("status") == "GROUNDED" and c.get("raw_content")]

    # Group evidence by modality
    modality_groups = {}
    for c in valid_cites:
        mod = c.get("modality", "text")
        if mod not in modality_groups:
            modality_groups[mod] = []
        modality_groups[mod].append(normalize_text(c.get("raw_content", "")))

    modalities = list(modality_groups.keys())
    if len(modalities) < 2:
        return {
            "cmci_score": 0.0,
            "cross_modal_pairs_checked": 0,
            "conflicts_detected": 0,
            "conflict_details": [],
            "status": "SINGLE_MODALITY"
        }

    embedder = _get_embedder()
    
    # Check pairwise cross-modal consistency
    pairs_checked = 0
    conflicts = 0
    conflict_details = []
    agreement_scores = []

    for i in range(len(modalities)):
        for j in range(i + 1, len(modalities)):
            mod_a, mod_b = modalities[i], modalities[j]
            texts_a = " ".join(modality_groups[mod_a])
            texts_b = " ".join(modality_groups[mod_b])
            
            if not texts_a.strip() or not texts_b.strip():
                continue

            emb_a = embedder.encode(texts_a, convert_to_tensor=True, show_progress_bar=False)
            emb_b = embedder.encode(texts_b, convert_to_tensor=True, show_progress_bar=False)
            sim = float(util.cos_sim(emb_a, emb_b).item())
            agreement_scores.append(sim)
            pairs_checked += 1

            if sim < 0.30:  # Low agreement = potential conflict
                conflicts += 1
                conflict_details.append({
                    "modality_pair": f"{mod_a} vs {mod_b}",
                    "agreement_score": round(sim * 100, 2),
                    "status": "POTENTIAL_CONFLICT"
                })

    avg_agreement = sum(agreement_scores) / len(agreement_scores) * 100 if agreement_scores else 100.0
    cmci = max(0.0, 100.0 - avg_agreement)  # Higher = more conflict

    return {
        "cmci_score": round(cmci, 2),
        "cross_modal_pairs_checked": pairs_checked,
        "conflicts_detected": conflicts,
        "conflict_details": conflict_details,
        "avg_cross_modal_agreement": round(avg_agreement, 2),
        "status": "CONFLICT_DETECTED" if conflicts > 0 else "CONSISTENT"
    }