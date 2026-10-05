import os
import re
import numpy as np

# Normalize Windows paths if running under Linux/WSL
if os.name == 'posix':
    for env_k in ("HF_HOME", "SENTENCE_TRANSFORMERS_HOME", "TRANSFORMERS_CACHE"):
        val = os.environ.get(env_k, "")
        if val and len(val) >= 2 and val[1] == ':':
            drive = val[0].lower()
            rest = val[2:].replace("\\", "/").lstrip("/")
            linux_path = f"/mnt/{drive}/{rest}"
            if os.path.exists(linux_path):
                os.environ[env_k] = linux_path
            else:
                os.environ.pop(env_k, None)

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

import logging
from PIL import Image

logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)

import threading

_embedder_lock = threading.Lock()
_nli_lock = threading.Lock()
_bert_lock = threading.Lock()
_clip_lock = threading.Lock()
_warmup_event = threading.Event()

_embedder = None

def _get_embedder():
    global _embedder
    if _embedder is None:
        with _embedder_lock:
            if _embedder is None:
                from sentence_transformers import SentenceTransformer
                try:
                    # Try offline local load first (0.5s) to avoid remote HF round-trips
                    _embedder = SentenceTransformer('all-MiniLM-L6-v2', local_files_only=True)
                except Exception:
                    _embedder = SentenceTransformer('all-MiniLM-L6-v2')
    return _embedder

class _LazyUtil:
    def __getattr__(self, name):
        from sentence_transformers import util
        return getattr(util, name)

util = _LazyUtil()

# Optional CLIP loader for visual-textual compatibility
_clip_model = None
_clip_processor = None
_clip_score_cache = {}

def _load_clip():
    global _clip_model, _clip_processor
    if _clip_model is None:
        with _clip_lock:
            if _clip_model is None:
                try:
                    import torch
                    from transformers import CLIPProcessor, CLIPModel
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    try:
                        _clip_model = CLIPModel.from_pretrained(
                            "openai/clip-vit-base-patch32",
                            low_cpu_mem_usage=True,
                            local_files_only=True
                        ).to(device)
                        _clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
                    except Exception:
                        _clip_model = CLIPModel.from_pretrained(
                            "openai/clip-vit-base-patch32",
                            low_cpu_mem_usage=True
                        ).to(device)
                        _clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                except Exception as e:
                    logging.warning("CLIP model load failed: %s", e)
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

_bert_scorer = None

def _get_bert_scorer():
    """Lazy-load and cache BERTScorer singleton to avoid reloading 1.4GB weights on every query."""
    global _bert_scorer
    if _bert_scorer is None:
        with _bert_lock:
            if _bert_scorer is None:
                try:
                    import torch
                    from bert_score import BERTScorer
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    _bert_scorer = BERTScorer(lang="en", rescale_with_baseline=False, device=device)
                except Exception as e:
                    logging.warning("BERTScorer load failed: %s", e)
                    _bert_scorer = False
    return _bert_scorer if _bert_scorer else None

def compute_neural_similarity(extracted_answers: list[str], reference_answers: list[str], compute_bertscore: bool = True) -> dict:
    """all-MiniLM-L6-v2 Cosine Similarity and optional cached BERTScore F1."""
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

    bert_f1 = 0.0
    if compute_bertscore:
        paired_refs = [clean_ref[i] for i in best_idx.tolist()]
        scorer = _get_bert_scorer()
        if scorer is not None:
            try:
                _, _, F1 = scorer.score(clean_ext, paired_refs, verbose=False)
                bert_f1 = round(float(F1.mean().item()) * 100.0, 2)
            except Exception:
                bert_f1 = 0.0

    return {
        "cosine_similarity": round(avg_cosine, 2),
        "bertscore_f1": bert_f1
    }

# ==============================================================================
# REFERENCE-FREE METRICS (Exploration & Visual Compatibility)
# ==============================================================================

def compute_clip_score(text: str, image_path: str) -> float:
    """CLIPScore for visual-textual compatibility against cited figure asset."""
    _load_clip()
    if not _clip_model or not image_path or not os.path.exists(image_path):
        return 0.0

    cache_key = (normalize_text(text)[:75], os.path.abspath(image_path))
    if cache_key in _clip_score_cache:
        return _clip_score_cache[cache_key]

    try:
        import torch
        image = Image.open(image_path).convert("RGB")
        clean_prompt = normalize_text(text)[:75]
        inputs = _clip_processor(text=[clean_prompt], images=image, return_tensors="pt", padding=True)
        device = next(_clip_model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = _clip_model(**inputs)
            logits_per_image = outputs.logits_per_image
            score = round(float(logits_per_image.item()), 2)
            _clip_score_cache[cache_key] = score
            return score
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
        with _nli_lock:
            if _nli_pipeline is None:
                try:
                    import torch
                    from transformers import pipeline as hf_pipeline
                    device = 0 if torch.cuda.is_available() else -1
                    try:
                        _nli_pipeline = hf_pipeline(
                            "text-classification",
                            model="cross-encoder/nli-deberta-v3-base",
                            device=device,
                            model_kwargs={"local_files_only": True}
                        )
                    except Exception:
                        _nli_pipeline = hf_pipeline(
                            "text-classification",
                            model="cross-encoder/nli-deberta-v3-base",
                            device=device
                        )
                except Exception as e:
                    logging.warning("NLI model load failed: %s. Faithfulness metrics disabled.", e)
                    _nli_pipeline = False
    return _nli_pipeline if _nli_pipeline else None


_warmup_status = {
    "is_warming": False,
    "is_ready": False,
    "current_model": "",
    "progress": 0.0,
    "error": None
}
_warmup_thread = None
_warmup_lock = threading.Lock()

def get_warmup_status() -> dict:
    """Returns the current background model warm-up status."""
    with _warmup_lock:
        return dict(_warmup_status)

def start_async_model_warmup():
    """Spawns a non-blocking background thread to warm up evaluation models without blocking the UI."""
    global _warmup_thread
    with _warmup_lock:
        if _warmup_status["is_ready"] or _warmup_status["is_warming"]:
            return  # Already ready or currently warming
        _warmup_status["is_warming"] = True
        _warmup_status["progress"] = 0.0
        _warmup_event.clear()

    def _worker():
        # SentenceTransformer (80MB) and DeBERTa (500MB) are the primary per-query scorers
        models_to_warm = [
            ("SentenceTransformer (Embeddings)", _get_embedder, 0.40),
            ("DeBERTa-v3 (NLI Faithfulness)", _get_nli_pipeline, 0.75),
            ("BERTScore (RoBERTa-large)", _get_bert_scorer, 0.95),
            ("CLIP (Vision-Text Grounding)", _load_clip, 1.0)
        ]
        try:
            for name, loader, pct in models_to_warm:
                with _warmup_lock:
                    _warmup_status["current_model"] = name
                loader()
                with _warmup_lock:
                    _warmup_status["progress"] = pct

            with _warmup_lock:
                _warmup_status["is_warming"] = False
                _warmup_status["is_ready"] = True
                _warmup_status["current_model"] = "Ready"
                _warmup_status["progress"] = 1.0
            _warmup_event.set()
        except Exception as e:
            logging.warning("Async model warm-up error: %s", e)
            with _warmup_lock:
                _warmup_status["is_warming"] = False
                _warmup_status["error"] = str(e)
            _warmup_event.set()

    _warmup_thread = threading.Thread(target=_worker, daemon=True)
    _warmup_thread.start()

def wait_for_models(timeout: float = 90.0, logger_fn=None) -> bool:
    """Blocks until background model warmup completes or timeout occurs.
    
    Ensures safe synchronization between background UI warmup and evaluation stages.
    """
    with _warmup_lock:
        if _warmup_status["is_ready"]:
            return True
        is_warming = _warmup_status["is_warming"]

    if not is_warming:
        # If not already warming, kick off warmup now
        if logger_fn:
            logger_fn("  Starting on-demand model warm-up...")
        start_async_model_warmup()

    if logger_fn:
        logger_fn("  Awaiting model warm-up readiness...")
    
    ready = _warmup_event.wait(timeout=timeout)
    if ready:
        if logger_fn:
            logger_fn("  Evaluation models verified and ready [OK]")
    else:
        if logger_fn:
            logger_fn(f"  Warning: Model warmup wait timed out after {timeout}s; proceeding with direct fallback.")
    return ready

def warmup_evaluation_models(logger_fn=None):
    """Synchronous fallback or direct warmer for evaluation models."""
    models_to_warm = [
        ("SentenceTransformer (Embeddings)", _get_embedder),
        ("DeBERTa-v3 (NLI Faithfulness)", _get_nli_pipeline),
        ("BERTScore (RoBERTa-large)", _get_bert_scorer),
        ("CLIP (Vision-Text Grounding)", _load_clip)
    ]
    for name, loader in models_to_warm:
        try:
            if logger_fn:
                logger_fn(f"  Pre-warming {name}...")
            loader()
        except Exception as e:
            if logger_fn:
                logger_fn(f"  Warning: Pre-warming {name} failed: {e}")
    with _warmup_lock:
        _warmup_status["is_ready"] = True
        _warmup_status["is_warming"] = False
        _warmup_status["progress"] = 1.0
        _warmup_status["current_model"] = "Ready"
    _warmup_event.set()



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
    valid_claims = [c for c in claims if c and len(c) >= 10]
    if not valid_claims:
        valid_claims = [claims[0]] if claims else []

    if not valid_claims:
        return {
            "faithfulness_score": 0.0,
            "contradiction_rate": 0.0,
            "entailed_claims": 0,
            "contradicted_claims": 0,
            "neutral_claims": 0,
            "total_claims": 0,
            "status": "NO_CLAIMS"
        }

    embedder = _get_embedder()
    chunk_embs = embedder.encode(clean_chunks, convert_to_tensor=True, show_progress_bar=False)
    claim_embs = embedder.encode(valid_claims, convert_to_tensor=True, show_progress_bar=False)
    sim_matrix = util.cos_sim(claim_embs, chunk_embs)

    pairs = []
    best_sims = []
    for c_idx, claim in enumerate(valid_claims):
        sims = sim_matrix[c_idx]
        best_idx = int(sims.argmax().item())
        best_sim = float(sims[best_idx].item())
        best_sims.append(best_sim)
        premise = clean_chunks[best_idx]
        if len(premise) > 1500:
            premise = premise[:1500]
        pairs.append(f"{premise} [SEP] {claim}")

    try:
        results = nli(pairs, truncation=True, max_length=512, batch_size=min(8, len(pairs)))
    except Exception as e:
        logging.debug("NLI batched inference fallback: %s", e)
        results = []
        for pair in pairs:
            try:
                results.extend(nli(pair, truncation=True, max_length=512))
            except Exception:
                results.append([{"label": "NEUTRAL"}])

    entailed = 0
    contradicted = 0
    neutral = 0

    for res, best_sim in zip(results, best_sims):
        r_item = res[0] if isinstance(res, list) and res else res
        label = r_item.get("label", "").upper() if isinstance(r_item, dict) else ""
        if "ENTAIL" in label:
            entailed += 1
        elif "CONTRA" in label:
            contradicted += 1
        elif best_sim >= 0.40:
            entailed += 1
        else:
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
