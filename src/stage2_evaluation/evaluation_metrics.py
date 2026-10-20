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

# Abbreviations common in scientific writing whose trailing period must not end a sentence
# ("as shown in Fig. 4", "Smith et al. report", "e.g. accuracy").
_SCI_ABBREV_RE = re.compile(
    r"\b(figs?|eqs?|tabs?|secs?|refs?|nos?|vs|approx|resp|cf|al|e\.g|i\.e|etc|ca)\.(?=\s)",
    re.IGNORECASE,
)
_ABBREV_PLACEHOLDER = "․"  # one-dot leader, restored to "." after splitting


def split_into_sentences(text: str) -> list[str]:
    """Splits text into sentences at . ! ? followed by whitespace, without breaking on
    scientific abbreviations such as 'Fig.', 'Eq.', 'et al.', 'e.g.'.

    Deliberately self-contained: claims feed faithfulness, semantic F1 and CMCI, so the split
    must not change with optional packages installed in the environment (finding F47; an
    earlier version switched to nltk.sent_tokenize when nltk happened to be importable).
    """
    if not text:
        return []
    protected = _SCI_ABBREV_RE.sub(lambda m: m.group(1) + _ABBREV_PLACEHOLDER, str(text).strip())
    parts = re.split(r'(?<=[.!?])\s+', protected)
    return [p.replace(_ABBREV_PLACEHOLDER, ".").strip() for p in parts if p.strip()]


# Attribution frames (F77, Oct 2026): answers that quote their evidence often wrap it in a reporting frame
# ("the document states: '...'", "according to table 2, ..."). NLI reads such a claim literally, and the
# cited passage does not say that "the document states" something, so an exact quote came out as not
# entailed (0.03 with the frame, 0.97 without). A claim now counts as entailed if a cited chunk entails it
# as written OR without its frame. Only reporting frames followed by "that", ":", "," or a quotation are
# removed, never one before a bare noun phrase ("table 1 lists 51 factors", "they report an F1 of ...").
_FRAME_SUBJECT = (r"(?:(?:the|this|our)\s+)?(?:document|paper|article|text|report|study|authors?|abstract|"
                  r"introduction|conclusions?|caption|passage|evidence|source|section\s+[\w.]+|table\s+[\w.]+|"
                  r"figure\s+[\w.]+|fig\.\s*[\w.]+)|it|they")
_FRAME_ADVERB = r"(?:(?:also|explicitly|further|clearly|directly|specifically)\s+)?"
_REPORT_VERB = (r"(?:states?|stated|says|said|notes?|noted|writes?|wrote|reports?|reported|mentions?|mentioned|"
                r"explains?|explained|argues?|argued|claims?|claimed|concludes?|concluded|confirms?|confirmed|"
                r"specifies|specified|emphasi[sz]es|emphasi[sz]ed|highlights?|highlighted|acknowledges?|"
                r"acknowledged|observes?|observed|adds|added|remarks?|points out|pointed out)")
_SHOW_VERB = (r"(?:shows?|showed|indicates?|indicated|demonstrates?|demonstrated|reveals?|revealed|finds|found|"
              r"describes?|described|presents?|presented|suggests?|suggested)")
_FRAME_RES = (
    re.compile(rf"^(?:{_FRAME_SUBJECT})\s+{_FRAME_ADVERB}{_REPORT_VERB}(?:\s+that\b|\s*[:,]|\s+(?=['\"\u201c\u2018]))\s*", re.I),
    re.compile(rf"^(?:{_FRAME_SUBJECT})\s+{_FRAME_ADVERB}{_SHOW_VERB}(?:\s+that\b|\s*:)\s*", re.I),
    re.compile(rf"^(?:according to|as (?:stated|noted|reported|described|shown|mentioned|explained|given) "
               rf"(?:in|by)) (?:{_FRAME_SUBJECT})\s*[,:]\s*", re.I),
    re.compile(r"^(?:yes|no)\s*[,.:;]\s+", re.I),
)
_QUOTES = "'\"“”‘’"


def strip_attribution_frame(claim: str):
    """The claim without a leading reporting frame and its quotation marks, or None if it has no frame
    (or too little would remain to be a statement)."""
    c = claim.strip()
    for _ in range(3):                      # nested frames: "yes. the paper states that ..."
        before = c
        for rx in _FRAME_RES:
            c = rx.sub("", c, count=1)
        if c == before:
            break
    if c == claim.strip():
        return None
    if c[:1] in _QUOTES:                    # "states: 'X' ." -> X
        c = c[1:]
        last = max(c.rfind(q) for q in _QUOTES)
        if last >= 0:
            c = c[:last] + c[last + 1:]
    c = c.strip()
    return c if len(c) >= 10 else None

import logging
from PIL import Image

logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)

import threading

_embedder_lock = threading.Lock()
_nli_lock = threading.Lock()
_bert_lock = threading.Lock()
_clip_lock = threading.Lock()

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

import string
from collections import Counter as _Counter


def squad_normalize(text: str) -> str:
    """SQuAD answer normalisation (Rajpurkar et al., 2016): lower-case, drop citation tags,
    punctuation and articles, collapse whitespace."""
    text = re.sub(r"\[(tbl|img|txt|docx_txt)_[^\]]+\]", " ", str(text or "")).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match_score(pred: str, gold: str) -> float:
    """Per-query Exact Match (SQuAD): 1.0 iff normalised strings are identical."""
    return 1.0 if squad_normalize(pred) and squad_normalize(pred) == squad_normalize(gold) else 0.0


def answer_containment_score(pred: str, gold: str) -> float:
    """Per-query containment: 1.0 iff the normalised gold answer appears as a whole-word
    span inside the normalised prediction (useful when long answers face short golds)."""
    g, p = squad_normalize(gold), squad_normalize(pred)
    return 1.0 if g and f" {g} " in f" {p} " else 0.0


def token_f1_score(pred: str, gold: str) -> float:
    """Per-query token F1 over token multisets (SQuAD definition), in [0, 1]."""
    p_toks, g_toks = squad_normalize(pred).split(), squad_normalize(gold).split()
    if not p_toks or not g_toks:
        return 0.0
    common = sum((_Counter(p_toks) & _Counter(g_toks)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p_toks), common / len(g_toks)
    return 2 * precision * recall / (precision + recall)


def compute_bertscore_pairs(preds: list[str], refs: list[str]) -> list[float] | None:
    """BERTScore F1 (0-100) for aligned (prediction_i, reference_i) pairs; None if unavailable."""
    if not preds or len(preds) != len(refs):
        return None
    scorer = _get_bert_scorer()
    if scorer is None:
        return None
    try:
        _, _, f1 = scorer.score([normalize_text(p) for p in preds], [normalize_text(r) for r in refs], verbose=False)
        return [round(float(x) * 100.0, 2) for x in f1.tolist()]
    except Exception as e:
        logging.warning("BERTScore failed: %s", e)
        return None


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
    """Semantic F1: sentence-level soft matching with SentenceTransformer cosine similarity.

    Answers and references are split into sentences (claims). Each answer sentence is scored by
    its similarity to the closest reference sentence (precision side), and each reference
    sentence by its similarity to the closest answer sentence (recall side):

        P = mean_i max_j cos(a_i, r_j)    R = mean_j max_i cos(a_i, r_j)    F1 = 2PR / (P + R)

    The sentence-level analogue of BERTScore (which matches tokens). Continuous, so it does not
    collapse to 0/1 when one answer is compared with one reference. `threshold` only drives the
    reported `match_rate` (share of reference sentences with a match >= threshold).
    """
    empty = {"precision": "0.00%", "recall": "0.00%", "f1_score": "0.00%", "quality": "0.00%",
             "f1_float": 0.0, "match_rate": "0.00%"}
    if not extracted_answers or not reference_answers:
        return empty

    ans_sents = [s for a in extracted_answers for s in split_into_sentences(normalize_text(_strip_element_refs(a))) if s.strip()]
    ref_sents = [s for r in reference_answers for s in split_into_sentences(normalize_text(r)) if s.strip()]
    if not ans_sents or not ref_sents:
        return empty

    embedder = _get_embedder()
    a_emb = embedder.encode(ans_sents, convert_to_tensor=True, show_progress_bar=False)
    r_emb = embedder.encode(ref_sents, convert_to_tensor=True, show_progress_bar=False)
    sim = util.cos_sim(a_emb, r_emb).clamp(min=0.0)  # [n_answer, n_reference]

    p = float(sim.max(dim=1).values.mean().item())
    r = float(sim.max(dim=0).values.mean().item())
    f1 = (2 * p * r) / (p + r) if (p + r) else 0.0
    match_rate = float((sim.max(dim=0).values >= threshold).float().mean().item())

    return {
        "precision": f"{p:.2%}",
        "recall": f"{r:.2%}",
        "f1_score": f"{f1:.2%}",
        "f1_float": round(f1, 4),
        "quality": f"{r:.2%}",
        "match_rate": f"{match_rate:.2%}",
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
    from config import config as _cfg
    for c in (valid_cites if _cfg.evaluation.clip_score else []):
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
                        # Load from the local HF cache first (no network round-trips)
                        from transformers import AutoTokenizer, AutoModelForSequenceClassification
                        name = "cross-encoder/nli-deberta-v3-base"
                        _nli_pipeline = hf_pipeline(
                            "text-classification",
                            model=AutoModelForSequenceClassification.from_pretrained(name, local_files_only=True),
                            tokenizer=AutoTokenizer.from_pretrained(name, local_files_only=True),
                            device=device,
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


# Evaluation models load on first use, in the thread that needs them (as in the CLI).
# A background warm-up thread used to load them while the UI and the pipeline thread imported
# the same heavy libraries (torch, transformers); concurrent first imports can deadlock, and on
# 2026-10-07 the warm-up hung and blocked a UI run (pipeline waiting on the embedder lock).
# On the GPU with models on disk, loading takes seconds, so the warm-up no longer pays off.
_EVAL_MODELS = [
    ("SentenceTransformer (embeddings)", lambda: _embedder),
    ("DeBERTa-v3 (NLI)", lambda: _nli_pipeline),
    ("BERTScore (RoBERTa-large)", lambda: _bert_scorer),
]


# App preload (Oct 18, revisits F53). The Streamlit app loads the scoring models once, in ONE background
# thread, when it opens. A UI run that starts meanwhile WAITS for that thread (wait_for_preload) before it
# imports anything heavy, so torch/transformers are never imported by two threads at once (the F53 deadlock).
# Only the app calls start_background_preload(); the CLI and the MCP server load on first use as before.
_preload = {"state": "off", "thread": None, "error": None, "started": None, "seconds": None}
_preload_lock = threading.Lock()


def start_background_preload() -> bool:
    """Starts loading the scoring models in one background thread (once per process). False if already started."""
    import time as _t
    with _preload_lock:
        if _preload["state"] != "off":
            return False
        _preload.update(state="loading", started=_t.time())

        def _work():
            try:
                warmup_evaluation_models()
                _preload["state"] = "ready"
            except Exception as e:          # runs then load the models themselves, as before
                _preload.update(state="failed", error=str(e)[:300])
            _preload["seconds"] = round(_t.time() - _preload["started"], 1)

        _preload["thread"] = threading.Thread(target=_work, name="model-preload", daemon=True)
        _preload["thread"].start()
        return True


def wait_for_preload(should_stop=None, poll: float = 0.5) -> bool:
    """Blocks while the app's preload is running. False if `should_stop()` became True meanwhile."""
    t = _preload.get("thread")
    while t is not None and t.is_alive():
        if should_stop is not None and should_stop():
            return False
        t.join(poll)
    return True


def get_warmup_status() -> dict:
    """Which evaluation models are loaded in this process, and the state of the app's preload (UI badge)."""
    loaded = [name for name, ref in _EVAL_MODELS if ref() not in (None, False)]
    return {"mode": "preload" if _preload["state"] != "off" else "on_demand", "loaded": loaded,
            "is_ready": len(loaded) == len(_EVAL_MODELS), "is_warming": _preload["state"] == "loading",
            "preload": {k: v for k, v in _preload.items() if k != "thread"}}


def start_async_model_warmup():
    """Kept for compatibility; the app uses start_background_preload()."""
    return None


def warmup_evaluation_models(logger_fn=None, should_stop=None):
    """Loads the evaluation models synchronously in the calling thread. With `should_stop`, loading
    ends before the next model when it returns True (a UI run stopped during startup); returns False then."""
    for name, loader in (("SentenceTransformer (embeddings)", _get_embedder),
                         ("DeBERTa-v3 (NLI)", _get_nli_pipeline),
                         ("BERTScore (RoBERTa-large)", _get_bert_scorer)):
        if should_stop is not None and should_stop():
            return False
        try:
            if logger_fn:
                logger_fn(f"  Loading {name}...")
            loader()
        except Exception as e:
            if logger_fn:
                logger_fn(f"  Warning: loading {name} failed: {e}")
    return True


def wait_for_models(timeout: float = 90.0, logger_fn=None, should_stop=None) -> bool:
    """Compatibility wrapper: loads the models now, in the caller's thread (no waiting on
    another thread, hence no timeout)."""
    return warmup_evaluation_models(logger_fn=logger_fn, should_stop=should_stop)



def _numbers_supported(claim_nums: set, chunk_nums: set) -> bool:
    """Every claim number occurs in the chunk (rounding allowed, 0.704 ~ 70.4%)."""
    def one(c):
        if c in chunk_nums:
            return True
        try:
            v = float(c)
        except ValueError:
            return False
        tol = 0.5 * 10 ** (-(len(c.split(".")[1]) if "." in c else 0)) + 1e-9
        for e in chunk_nums:
            try:
                x = float(e)
            except ValueError:
                continue
            if abs(x - v) <= tol or abs(x * 100 - v) <= tol or abs(x / 100 - v) <= tol:
                return True
        return False
    return bool(claim_nums) and all(one(c) for c in claim_nums)


# Numeric support for tables (v2, Oct 2026): NLI is weak on Markdown tables (CMCI F30). A claim that
# NLI does not entail also counts as supported when every number in it (ignoring figure/table/section
# numbers) occurs in one cited TABLE or FIGURE-DESCRIPTION chunk that is about the same thing
# (cosine >= numeric_relevance), the rule CMCI v2 uses. Text chunks keep pure NLI: applied to text,
# the rule lowered the correlation with correctness on ORKG (r_pb 0.195 -> 0.140) without gain on
# DocBench. The NLI-only score is kept as faithfulness_nli_only.
NUMERIC_SUPPORT_MODALITIES = ("table", "image")


def compute_nli_faithfulness(pred_answer: str, evidence_chunks: list[str], numeric_support: bool = True,
                             numeric_relevance: float = 0.3, chunk_modalities: list = None,
                             visual_check=None) -> dict:
    """NLI-Based Faithfulness: decomposes answer into claims and checks entailment.
    
    Reference: RAGAS (arxiv.org/abs/2309.15217), ARES (arxiv.org/abs/2311.10448)
    Uses cross-encoder/nli-deberta-v3-base; a claim counts as entailed if any cited chunk entails it.
    visual_check(claim, chunk_index) -> "SUPPORTED" | "CONTRADICTED" | "NOT_SHOWN" | None: for a claim
    the text does not support, the most relevant cited figure/table (cos >= numeric_relevance) is
    checked against its original image (F64).
    """
    nli = _get_nli_pipeline()
    mods = list(chunk_modalities) if chunk_modalities and len(chunk_modalities) == len(evidence_chunks) else [None] * len(evidence_chunks)
    kept = [(c, m) for c, m in zip(evidence_chunks, mods) if c and len(c.strip()) > 5]
    kept_idx = [i for i, c in enumerate(evidence_chunks) if c and len(c.strip()) > 5]
    clean_chunks = [c for c, _ in kept]
    clean_mods = [m for _, m in kept]
    if not nli or not pred_answer or not clean_chunks:
        return {
            "faithfulness_score": 0.0,
            "faithfulness_lenient": 0.0,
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
            "faithfulness_lenient": 0.0,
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

    # Each claim is checked against EVERY cited evidence chunk (premise = evidence,
    # hypothesis = claim). A claim is supported if ANY cited chunk entails it: a claim backed
    # by the table it cites must not fail because a cited text block is worded more similarly.
    pairs = [(chunk, claim) for claim in valid_claims for chunk in clean_chunks]
    all_probs = _nli_stance_probs(nli, pairs)
    n_chunks = len(clean_chunks)
    # the same claims without an attribution frame (F77): extra NLI pairs only for framed claims
    unframed = [strip_attribution_frame(c) for c in valid_claims]
    framed_idx = [i for i, u in enumerate(unframed) if u]
    framed_probs = _nli_stance_probs(nli, [(chunk, unframed[i]) for i in framed_idx for chunk in clean_chunks]) \
        if framed_idx else []
    unframed_entailed = {i for n, i in enumerate(framed_idx)
                         if any(max(p, key=p.get) == "entail" for p in framed_probs[n * n_chunks:(n + 1) * n_chunks])}

    entailed = contradicted = neutral = lenient_extra = numeric_extra = frame_extra = 0
    visual_extra = visual_contra = visual_checks = 0
    # numbers only from table / figure-description chunks (unknown modality: no numeric support)
    chunk_nums = [_extract_numbers(ch) if m in NUMERIC_SUPPORT_MODALITIES else set()
                  for ch, m in zip(clean_chunks, clean_mods)] if numeric_support else []
    for c_idx in range(len(valid_claims)):
        claim_probs = all_probs[c_idx * n_chunks:(c_idx + 1) * n_chunks]
        sims = sim_matrix[c_idx]
        best_idx = int(sims.argmax().item())
        best_sim = float(sims[best_idx].item())
        labels = [max(p, key=p.get) for p in claim_probs]  # 'entail' | 'contra' | 'neutral'
        # Contradiction is judged on the most relevant chunk only: NLI labels unrelated but
        # topical chunks as contradictions (see CMCI, finding F30)
        label = "entail" if "entail" in labels else labels[best_idx]
        if label != "entail" and c_idx in unframed_entailed:
            label = "entail"
            frame_extra += 1
        if label != "entail" and numeric_support:
            nums = _extract_numbers(valid_claims[c_idx])
            if any(_numbers_supported(nums, chunk_nums[k]) and float(sims[k].item()) >= numeric_relevance
                   for k in range(n_chunks)):
                label = "entail"
                numeric_extra += 1
        if label != "entail" and visual_check is not None:
            visual = sorted((k for k in range(n_chunks) if clean_mods[k] in NUMERIC_SUPPORT_MODALITIES
                             and float(sims[k].item()) >= numeric_relevance), key=lambda k: -float(sims[k].item()))
            if visual:
                visual_checks += 1
                verdict = visual_check(valid_claims[c_idx], kept_idx[visual[0]])
                if verdict == "SUPPORTED":
                    label = "entail"
                    visual_extra += 1
                elif verdict == "CONTRADICTED" and label != "contra":
                    label = "contra"
                    visual_contra += 1
        if label == "entail":
            entailed += 1
        elif label == "contra":
            contradicted += 1
        else:
            neutral += 1
            if best_sim >= 0.40:
                lenient_extra += 1

    total = entailed + contradicted + neutral
    if total == 0:
        return {
            "faithfulness_score": 0.0,
            "faithfulness_lenient": 0.0,
            "contradiction_rate": 0.0,
            "entailed_claims": 0,
            "contradicted_claims": 0,
            "neutral_claims": 0,
            "total_claims": 0,
            "status": "NO_CLAIMS"
        }

    # Strict (primary): share of claims the NLI model labels ENTAILMENT.
    # Lenient (secondary, labelled): also counts NEUTRAL claims whose best evidence chunk
    # has cosine >= 0.40 — this is a similarity heuristic, not logical support.
    faithfulness = entailed / total * 100.0
    text_only = (entailed - visual_extra) / total * 100.0          # before the image check (= C0-C3 score)
    nli_only = (entailed - numeric_extra - visual_extra) / total * 100.0
    lenient = (entailed + lenient_extra) / total * 100.0
    contradiction_rate = contradicted / total * 100.0

    return {
        "faithfulness_score": round(faithfulness, 2),
        "faithfulness_nli_only": round(nli_only, 2),
        "numeric_supported_claims": numeric_extra,
        "framed_claims": len(framed_idx),
        "frame_supported_claims": frame_extra,
        "faithfulness_text": round(text_only, 2),
        "visual_checks": visual_checks,
        "visual_supported_claims": visual_extra,
        "visual_contradicted_claims": visual_contra,
        "faithfulness_lenient": round(lenient, 2),
        "contradiction_rate": round(contradiction_rate, 2),
        "entailed_claims": entailed,
        "contradicted_claims": contradicted,
        "neutral_claims": neutral,
        "total_claims": total,
        "status": "FAITHFUL" if faithfulness >= 60.0 else "UNFAITHFUL"
    }


def compute_citation_quality(pred_answer: str, citations: list[dict], top_k: int = 3,
                             embedding_threshold: float = 0.45, numeric_support: bool = True,
                             numeric_relevance: float = 0.3, visual_check=None) -> dict:
    """ALCE-inspired Citation Precision & Recall with NLI support.

    Reference: ALCE (arxiv.org/abs/2305.14627) - Gao et al., EMNLP 2023.
    Support = NLI entailment of a claim by a cited chunk (claims checked against their
    top-k most similar cited chunks). Falls back to cosine >= embedding_threshold only if
    the NLI model is unavailable (reported in `support_method`).
    Precision: share of cited chunks that support at least one claim.
    Recall: share of answer claims supported by at least one cited chunk.
    Simplification vs. ALCE: support is judged per (claim, chunk) pair, not over the
    concatenation of all citations of a statement.
    Tables and figures (Oct 17, consistent with faithfulness): a claim the NLI step does not support
    is supported by a relevant cited table/figure chunk (cosine >= numeric_relevance) that contains all
    of its numbers, or - with `visual_check(claim, asset_id)` - whose original image shows it.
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

    kept = [(c, normalize_text(c.get("raw_content", ""))) for c in valid_cites]
    kept = [(c, e) for c, e in kept if e]
    evidence_texts = [e for _, e in kept]
    evidence_mods = [c.get("modality") for c, _ in kept]
    evidence_ids = [c.get("asset_id") for c, _ in kept]

    if not evidence_texts:
        return {
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "citation_f1": 0.0,
            "total_citations": len(citations),
            "supporting_citations": 0,
            "status": "NO_EVIDENCE_CONTENT"
        }

    # Similarity matrix: claims vs evidence (used to pick NLI candidates, or as fallback)
    claim_embs = embedder.encode(claims, convert_to_tensor=True, show_progress_bar=False)
    evidence_embs = embedder.encode(evidence_texts, convert_to_tensor=True, show_progress_bar=False)
    sim_matrix = util.cos_sim(claim_embs, evidence_embs)

    # support[c][e] = True if evidence e supports claim c
    support = [[False] * len(evidence_texts) for _ in claims]
    nli = _get_nli_pipeline()
    if nli:
        # ALCE-style: support = NLI entailment (premise = cited evidence, hypothesis = claim),
        # checked for each claim against its top-k most similar cited chunks.
        k = min(top_k, len(evidence_texts))
        candidates = [(c_idx, e_idx) for c_idx in range(len(claims))
                      for e_idx in sim_matrix[c_idx].topk(k).indices.tolist()]
        probs = _nli_stance_probs(nli, [(evidence_texts[e], claims[c]) for c, e in candidates])
        for (c_idx, e_idx), p in zip(candidates, probs):
            if max(p, key=p.get) == "entail":
                support[c_idx][e_idx] = True
        # the same claim without an attribution frame (F77), as in faithfulness
        unframed = [strip_attribution_frame(c) for c in claims]
        extra = [(c, e) for c, e in candidates if unframed[c] and not support[c][e]]
        if extra:
            for (c_idx, e_idx), p in zip(extra, _nli_stance_probs(nli, [(evidence_texts[e], unframed[c]) for c, e in extra])):
                if max(p, key=p.get) == "entail":
                    support[c_idx][e_idx] = True
        method = "nli_entailment"
    else:
        for c_idx in range(len(claims)):
            for e_idx in range(len(evidence_texts)):
                support[c_idx][e_idx] = float(sim_matrix[c_idx][e_idx].item()) >= embedding_threshold
        method = "embedding_cosine_fallback"

    # Tables and figures: number match, then the original image (same rules as faithfulness)
    extra_numeric = extra_visual = 0
    for c_idx in range(len(claims)):
        if any(support[c_idx]):
            continue
        relevant = sorted((e for e in range(len(evidence_texts))
                           if evidence_mods[e] in NUMERIC_SUPPORT_MODALITIES
                           and float(sim_matrix[c_idx][e].item()) >= numeric_relevance),
                          key=lambda e: -float(sim_matrix[c_idx][e].item()))
        nums = _extract_numbers(claims[c_idx]) if numeric_support else set()
        hit = next((e for e in relevant if nums and _numbers_supported(nums, _extract_numbers(evidence_texts[e]))), None)
        if hit is not None:
            support[c_idx][hit] = True
            extra_numeric += 1
        elif visual_check is not None and relevant and len(claims[c_idx]) >= 10:
            if visual_check(claims[c_idx], evidence_ids[relevant[0]]) == "SUPPORTED":
                support[c_idx][relevant[0]] = True
                extra_visual += 1

    # Citation Precision: share of cited evidence chunks that support at least one claim
    supporting_evidence = sum(1 for e in range(len(evidence_texts)) if any(support[c][e] for c in range(len(claims))))
    citation_precision = supporting_evidence / len(evidence_texts) * 100.0

    # Citation Recall: share of claims supported by at least one cited chunk
    supported_claims = sum(1 for c in range(len(claims)) if any(support[c]))
    citation_recall = supported_claims / len(claims) * 100.0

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
        "supported_claims": supported_claims,
        "total_claims": len(claims),
        "support_method": method,
        "numeric_supported_claims": extra_numeric,
        "visual_supported_claims": extra_visual,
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


# ==============================================================================
# CMCI v2 — claim-anchored cross-modal stance agreement
# ==============================================================================

_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)*(?![\w])")


# References to document elements: "Fig. 4", "Figure A.6", "Table 2", "Eq. (3)", "Section 5.1"
_ELEMENT_REF_RE = re.compile(
    r"\b(fig(?:ure)?s?|tab(?:le)?s?|eq(?:uation)?s?|sec(?:tion)?s?|appendix)\.?\s*\(?([a-z]?\.?\d+(?:\.\d+)*[a-z]?)\)?",
    re.IGNORECASE,
)


def _strip_element_refs(text: str) -> str:
    return _ELEMENT_REF_RE.sub(" ", text or "")


def _extract_numbers(text: str) -> set[str]:
    """Numbers in a text, ignoring figure/table/equation/section numbers and with
    thousands separators removed ('1,000' -> '1000')."""
    return {n.replace(",", "") for n in _NUMBER_RE.findall(_strip_element_refs(text))}


def _extract_referents(text: str) -> set[tuple[str, str]]:
    """Figures/tables a text refers to, e.g. {('fig', '4'), ('tab', '2')}."""
    refs = set()
    for kind, num in _ELEMENT_REF_RE.findall(text or ""):
        kind = kind.lower()
        if kind.startswith("fig"):
            refs.add(("fig", num.lower()))
        elif kind.startswith("tab"):
            refs.add(("tab", num.lower()))
    return refs


def _same_referent(claim_refs: set, chunk_refs: set) -> bool:
    """False when claim and chunk both name figures/tables of a kind but none in common
    (e.g. claim about Fig. 4, chunk about Fig. 7): they are about different things."""
    for kind in ("fig", "tab"):
        a = {n for k, n in claim_refs if k == kind}
        b = {n for k, n in chunk_refs if k == kind}
        if a and b and not (a & b):
            return False
    return True


def _nli_stance_probs(nli, pairs: list[tuple[str, str]]) -> list[dict]:
    """Runs NLI on (premise, hypothesis) pairs; returns entail/contra/neutral probabilities."""
    inputs = [{"text": p[:1500], "text_pair": h} for p, h in pairs]
    try:
        outputs = nli(inputs, top_k=None, truncation=True, max_length=512, batch_size=8)
    except Exception as e:
        logging.debug("CMCI v2 batched NLI failed, falling back per pair: %s", e)
        outputs = []
        for inp in inputs:
            try:
                outputs.append(nli(inp, top_k=None, truncation=True, max_length=512))
            except Exception:
                outputs.append([])

    probs = []
    for out in outputs:
        d = {"entail": 0.0, "contra": 0.0, "neutral": 0.0}
        for item in out or []:
            label = str(item.get("label", "")).lower()
            if "entail" in label:
                d["entail"] = float(item["score"])
            elif "contra" in label:
                d["contra"] = float(item["score"])
            else:
                d["neutral"] = float(item["score"])
        probs.append(d)
    return probs


def compute_cmci_v2(
    pred_answer: str,
    citations: list[dict],
    top_k_chunks: int = 3,
    engage_threshold: float = 0.5,
    conflict_threshold: float = 0.5,
    numeric_support: float = 0.9,
    relevance_threshold: float = 0.0,
    min_claim_words: int = 5,
    adjudicator=None,
    numeric_relevance: float = 0.3,
    candidate_mode: str = "v2.2",
    sentence_relevance: float = 0.6,
) -> dict:
    """Cross-Modal Conflict Index v2 — claim-anchored stance agreement across modalities.

    Same structure as v1 (group evidence by modality -> pairwise agreement across
    modalities -> average -> invert), but agreement is measured as agreement in
    *stance towards each claim of the answer* instead of embedding cosine:

      1. Split the answer into claims (scientific-abbreviation-aware; claims shorter
         than `min_claim_words` words are dropped).
      2. Per claim and modality, select the top-k most similar chunks (MiniLM) and run
         NLI (premise = chunk, hypothesis = claim); keep the most decisive chunk.
         A chunk is skipped if its cosine to the claim is below `relevance_threshold`
         or if it refers to a different figure/table than the claim does.
         Numeric check: if every number in the claim (ignoring figure/table/equation
         numbers) appears in the chunk, P(entail) is raised to at least
         `numeric_support` (NLI is weak on tables).
      3. A modality is *engaged* on a claim if max(P_E, P_C) >= engage_threshold.
      4. For each pair of engaged modalities:
             conflict = max(P_E(i) * P_C(j), P_C(i) * P_E(j))
         i.e. the probability that one modality supports the claim while the other
         contradicts it. Neutral modalities cannot create conflict.
      5. CMCI = 100 * mean over comparable claims of the mean pairwise conflict
              = 100 - mean pairwise agreement.

      6. v2.1 (when an `adjudicator` is given): every pair flagged by NLI is only a
         *candidate*. An LLM judge confirms it under a strict definition (same quantity or
         entity under the same condition, incompatible statements); scope or coverage
         differences are rejected. Besides NLI candidates, v2.1 also sends *numeric
         candidates* to the judge: one modality contains all of the claim's numbers while a
         relevant chunk (cosine >= `numeric_relevance`) of another modality reports numbers
         but not the claim's (NLI is often neutral on number-dense text).
         Confirmed pairs count 1.0, everything else 0.0, so v2.1 CMCI = 100 x the mean share
         of confirmed conflicting modality pairs over comparable claims.
         Motivation: on real scientific evidence NLI labels "says it about another
         setting / doesn't say it" as contradiction (THESIS_NOTEBOOK F32).

      7. v2.2 (default with an adjudicator; `candidate_mode="v2.1"` keeps v2.1): more candidates for
         the same judge, nothing else changes. Validation set v2 (Oct 15) showed that 14 of 18
         missed conflicts never reached the judge: NLI on a whole paragraph dilutes one changed
         number or flipped word, and the numeric rule needed ALL of a claim's numbers in one
         modality (real claims also contain derived numbers such as "improves by 2.55").
         a. Sentence-level premises: text and figure-description chunks are also compared
            sentence by sentence (tables stay whole); the judge still sees the whole chunk.
         b. Partial number support: a modality whose relevant unit contains one of the claim's
            distinctive numbers (decimal or >= 2 digits) supports the claim for candidate
            purposes; a pair is proposed when another modality's best unit contradicts the
            claim (NLI contradiction >= engage_threshold).
         c. Number disagreement: modality A contains a distinctive claim number, and the
            closest sentence of modality B (cosine >= `sentence_relevance`) states numbers but
            not that one.

    Returns cmci_score=None (N/A) when fewer than two modalities are cited
    (SINGLE_MODALITY) or no claim is addressed by two modalities (NOT_COMPARABLE);
    such queries must be excluded from averages.
    """
    def _result(status, cmci=None, **extra):
        res = {
            "version": ("v2.2" if adjudicator is not None and candidate_mode == "v2.2" else "v2.1") if adjudicator is not None else "v2",
            "cmci_score": None if cmci is None else round(cmci, 2),
            "avg_cross_modal_agreement": None if cmci is None else round(100.0 - cmci, 2),
            "cross_modal_pairs_checked": 0,
            "conflicts_detected": 0,
            "conflict_details": [],
            "comparable_claims": 0,
            "total_claims": 0,
            "status": status,
        }
        res.update(extra)
        return res

    if not citations or not pred_answer:
        return _result("NO_DATA")

    # modality -> list of (asset_id, normalised text)
    modality_groups: dict[str, list[tuple[str, str]]] = {}
    for c in citations:
        if c.get("status") != "GROUNDED" or not c.get("raw_content"):
            continue
        chunk = normalize_text(c.get("raw_content", ""))
        if len(chunk) > 5:
            modality_groups.setdefault(c.get("modality", "text"), []).append((c.get("asset_id", ""), chunk))

    modalities = sorted(modality_groups)
    if len(modalities) < 2:
        return _result("SINGLE_MODALITY")

    claims = [s for s in split_into_sentences(normalize_text(pred_answer)) if len(s.split()) >= min_claim_words]
    if not claims:
        return _result("NO_CLAIMS")

    nli = _get_nli_pipeline()
    if not nli:
        return _result("NLI_UNAVAILABLE", total_claims=len(claims))

    embedder = _get_embedder()
    claim_embs = embedder.encode(claims, convert_to_tensor=True, show_progress_bar=False)
    claim_refs = [_extract_referents(c) for c in claims]

    v22 = adjudicator is not None and candidate_mode == "v2.2"

    # Units per modality: (asset_id, unit text, parent chunk). v2.2 adds the sentences of
    # text and figure-description chunks (tables stay whole: their rows are not sentences).
    modality_units: dict[str, list[tuple[str, str, str]]] = {}
    for mod in modalities:
        units = []
        for asset_id, chunk in modality_groups[mod]:
            units.append((asset_id, chunk, chunk))
            if v22 and mod != "table":
                for sent in split_into_sentences(chunk):
                    if len(sent.split()) >= min_claim_words and sent.strip() != chunk.strip():
                        units.append((asset_id, sent, chunk))
        modality_units[mod] = units

    # Candidates (claim, modality, asset_id, unit, relevance, parent): top-k relevant units per modality
    triples = []
    for mod in modalities:
        items = modality_units[mod]
        sims = util.cos_sim(claim_embs, embedder.encode([u for _, u, _ in items], convert_to_tensor=True, show_progress_bar=False))
        k = min(top_k_chunks + (2 if v22 else 0), len(items))
        for c_idx in range(len(claims)):
            top = sims[c_idx].topk(k)
            for rel, ch_idx in zip(top.values.tolist(), top.indices.tolist()):
                asset_id, unit, parent = items[ch_idx]
                if rel < relevance_threshold or not _same_referent(claim_refs[c_idx], _extract_referents(unit)):
                    continue
                triples.append((c_idx, mod, asset_id, unit, rel, parent))

    probs = _nli_stance_probs(nli, [(unit, claims[c_idx]) for c_idx, _, _, unit, _, _ in triples]) if triples else []

    # Stance of each modality towards each claim = its most decisive unit
    stance: dict[tuple[int, str], dict] = {}
    unit_rows = []
    for (c_idx, mod, asset_id, unit, rel, parent), p in zip(triples, probs):
        p_e, p_c = p["entail"], p["contra"]
        claim_nums = _extract_numbers(claims[c_idx])
        unit_nums = _extract_numbers(unit)
        numeric_match = bool(claim_nums) and claim_nums <= unit_nums
        unit_rows.append({"c_idx": c_idx, "mod": mod, "asset_id": asset_id, "unit": unit, "evidence": parent,
                          "relevance": rel, "entail": p["entail"], "contra": p["contra"], "nums": unit_nums})
        if numeric_match and p_e < numeric_support:
            p_e = numeric_support
            p_c = min(p_c, 1.0 - p_e)
        cand = {"entail": p_e, "contra": p_c, "numeric_match": numeric_match, "relevance": rel,
                "asset_id": asset_id, "evidence": parent}
        best = stance.get((c_idx, mod))
        if best is None or max(p_e, p_c) > max(best["entail"], best["contra"]):
            stance[(c_idx, mod)] = cand

    # Most relevant chunk per (claim, modality), for the numeric candidate check of v2.1
    most_relevant: dict[tuple[int, str], dict] = {}
    for c_idx, mod, asset_id, unit, rel, parent in triples:
        cur = most_relevant.get((c_idx, mod))
        if cur is None or rel > cur["relevance"]:
            most_relevant[(c_idx, mod)] = {"asset_id": asset_id, "evidence": parent, "relevance": rel,
                                           "entail": 0.0, "contra": 0.0}

    def _side(st: dict) -> dict:
        return {"asset_id": st["asset_id"], "entail": round(st["entail"], 3), "contra": round(st["contra"], 3),
                "relevance": round(st["relevance"], 3), "evidence": st["evidence"][:1200]}

    neutral = {"entail": 0.0, "contra": 0.0}
    claim_conflicts = []
    conflict_details = []
    pairs_checked = 0
    candidates = 0
    adjudication_errors = 0
    for c_idx, claim in enumerate(claims):
        engaged = [m for m in modalities
                   if max(stance.get((c_idx, m), neutral)["entail"], stance.get((c_idx, m), neutral)["contra"]) >= engage_threshold]

        # Candidate pairs: (mod_a, mod_b, side_a, side_b, nli_conflict, source)
        pair_list = []
        for i in range(len(engaged)):
            for j in range(i + 1, len(engaged)):
                a, b = stance[(c_idx, engaged[i])], stance[(c_idx, engaged[j])]
                pair_list.append((engaged[i], engaged[j], a, b, max(a["entail"] * b["contra"], a["contra"] * b["entail"]), "nli"))

        if adjudicator is not None:
            # v2.1 numeric candidates: modality A contains all of the claim's numbers, while a
            # relevant chunk of modality B reports numbers but not the claim's. NLI often stays
            # neutral on number-dense text, so these pairs are sent to the judge as well.
            claim_nums = _extract_numbers(claim)
            have = {tuple(sorted((p[0], p[1]))) for p in pair_list}
            for mod_a in modalities:
                st_a = stance.get((c_idx, mod_a))
                if not claim_nums or not st_a or not st_a["numeric_match"]:
                    continue
                for mod_b in modalities:
                    rb = most_relevant.get((c_idx, mod_b))
                    if mod_b == mod_a or not rb or rb["relevance"] < numeric_relevance:
                        continue
                    b_nums = _extract_numbers(rb["evidence"])
                    if not b_nums or claim_nums <= b_nums or tuple(sorted((mod_a, mod_b))) in have:
                        continue
                    side_b = stance.get((c_idx, mod_b), rb)
                    if side_b["asset_id"] != rb["asset_id"]:
                        side_b = rb
                    pair_list.append((mod_a, mod_b, st_a, side_b, 0.0, "numeric"))
                    have.add(tuple(sorted((mod_a, mod_b))))

        if v22:
            # v2.2 candidates (b) partial number support + contradiction, (c) number disagreement
            distinctive = {n for n in _extract_numbers(claim) if "." in n or len(n.lstrip("-")) >= 2}
            rows = [r for r in unit_rows if r["c_idx"] == c_idx]
            have = {tuple(sorted((p[0], p[1]))) for p in pair_list}
            for mod_a in modalities:
                support = [r for r in rows if r["mod"] == mod_a and distinctive & r["nums"]]
                if not support:
                    continue
                ra = max(support, key=lambda r: r["relevance"])
                side_a = {"asset_id": ra["asset_id"], "evidence": ra["evidence"], "relevance": ra["relevance"],
                          "entail": max(ra["entail"], numeric_support), "contra": ra["contra"]}
                for mod_b in modalities:
                    if mod_b == mod_a or tuple(sorted((mod_a, mod_b))) in have:
                        continue
                    b_rows = [r for r in rows if r["mod"] == mod_b]
                    if not b_rows:
                        continue
                    contra_b = max(b_rows, key=lambda r: r["contra"])
                    close_b = max(b_rows, key=lambda r: r["relevance"])
                    source = None
                    if contra_b["contra"] >= engage_threshold:
                        source, rb = "partial_nli", contra_b
                    elif (close_b["relevance"] >= sentence_relevance and close_b["nums"]
                          and not (distinctive & ra["nums"] & close_b["nums"])):
                        source, rb = "number_disagreement", close_b
                    if source:
                        side_b = {"asset_id": rb["asset_id"], "evidence": rb["evidence"], "relevance": rb["relevance"],
                                  "entail": rb["entail"], "contra": rb["contra"]}
                        pair_list.append((mod_a, mod_b, side_a, side_b, 0.0, source))
                        have.add(tuple(sorted((mod_a, mod_b))))

        if not pair_list:
            continue

        pair_conflicts = []
        for mod_a, mod_b, a, b, conflict, source in pair_list:
            pairs_checked += 1
            is_candidate = conflict >= conflict_threshold or source != "nli"
            if not is_candidate:
                # v2.1: NLI only proposes candidates; sub-threshold NLI "conflict" mass is the
                # same noise the judge rejects, so non-candidates contribute zero.
                pair_conflicts.append(0.0 if adjudicator is not None else conflict)
                continue
            candidates += 1
            detail = {
                "claim": claim[:400],
                "modality_pair": f"{mod_a} vs {mod_b}",
                "candidate_source": source,
                "nli_conflict_probability": round(conflict * 100, 2),
                mod_a: _side(a),
                mod_b: _side(b),
            }
            status = "CONFLICT"
            if adjudicator is not None:
                # Step 2 of v2.1: an LLM judge confirms or rejects the candidate.
                # Confirmed = 1.0; rejected candidates and judge errors contribute no conflict.
                verdict = adjudicator.adjudicate(claim, mod_a, a["evidence"], mod_b, b["evidence"])
                detail["adjudication"] = verdict
                if verdict.get("verdict") == "ERROR":
                    adjudication_errors += 1
                    status = "ADJUDICATION_ERROR"
                elif verdict.get("verdict") != "CONFLICT":
                    status = "REJECTED_BY_ADJUDICATOR"
                conflict = 1.0 if status == "CONFLICT" else 0.0
            detail["conflict_probability"] = round(conflict * 100, 2)
            detail["status"] = status
            conflict_details.append(detail)
            pair_conflicts.append(conflict)
        claim_conflicts.append(sum(pair_conflicts) / len(pair_conflicts))

    version = ("v2.2" if v22 else "v2.1") if adjudicator is not None else "v2"
    if not claim_conflicts:
        return _result("NOT_COMPARABLE", total_claims=len(claims), version=version)

    cmci = 100.0 * sum(claim_conflicts) / len(claim_conflicts)
    confirmed_conflicts = [d for d in conflict_details if d["status"] == "CONFLICT"]
    return _result(
        "CONFLICT_DETECTED" if confirmed_conflicts else "CONSISTENT",
        cmci,
        version=version,
        cross_modal_pairs_checked=pairs_checked,
        candidate_conflicts=candidates,
        conflicts_detected=len(confirmed_conflicts),
        conflict_details=conflict_details,
        adjudication_errors=adjudication_errors,
        comparable_claims=len(claim_conflicts),
        total_claims=len(claims),
    )
