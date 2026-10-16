"""
Answer-type-aware reference scoring (roadmap 2.4) for questions whose gold answer is a set of
labels (e.g. ORKG EMPIRE annotations), a single label, or a list of texts, including explicit
abstentions ("Not found in the paper.").

Query metadata fields used: answer_type ("label_set" | "label" | "text_list"), gold_labels (list),
none_gold (bool: the gold answer is "not in the paper"), label_vocab ({label: [synonyms]}).
"""
import re

_ABSTAIN_RE = re.compile(
    r"\bnot\s+(?:found|stated|reported|mentioned|discussed|given|present|specified|described)\b"
    r"|\bno\s+(?:explicit\s+)?(?:research\s+questions?|threats?\s+to\s+validity|data\s+collection|"
    r"data\s+analysis|analysis\s+methods?)\b"
    r"|\bdoes\s+not\s+(?:state|report|mention|discuss|contain|include|describe)\b",
    re.IGNORECASE)
# Opening sentence saying the asked item is absent from the document (narrower than _ABSTAIN_RE:
# "does not discuss X using the formal categories" is an answer, not an abstention)
_ABSENT_RE = re.compile(
    r"\bnot\s+(?:present|found|available|included|given|provided)\s+in\s+(?:the\s+)?(?:provided\s+)?(?:document|paper|evidence|text)\b"
    r"|\b(?:document|paper|evidence)\b[^.]{0,40}\bdoes\s+not\s+(?:contain|have)\b"
    r"|\bno\s+(?:information|mention)\s+(?:of|about|on)\b",
    re.IGNORECASE)
_CITATION_RE = re.compile(r"\[[^\]]*(?:tbl_|img_|txt_|docx_txt_)[^\]]*\]")
_QUOTE_RE = re.compile(r"(?:(?<=[\s:(])|^)['\"“‘][^'\"”’]{3,}?['\"”’]")


def is_abstention(answer: str) -> bool:
    """An answer that says the information is not in the paper, without citing evidence for
    anything (a cited answer that mentions a missing detail is not an abstention)."""
    text = (answer or "").strip()
    if not text:
        return True
    if text.lower().startswith("not found in the paper"):
        return True
    # "Section 3.6 is not present in the provided evidence. The retrieved sections cover ... [txt_..]":
    # the opening sentence abstains without citing anything; what follows only justifies it.
    first = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0]
    if _ABSENT_RE.search(first) and not _CITATION_RE.search(first) and len(first.split()) <= 40:
        return True
    return bool(_ABSTAIN_RE.search(text)) and not _CITATION_RE.search(text) and len(text.split()) <= 60


_NEGATION_RE = re.compile(r"\b(?:not|no|neither|nor|none|without|never)\b|n't\b", re.IGNORECASE)


def drop_negated_clauses(answer: str) -> str:
    """Removes sentences/clauses that rule labels out ("The paper does not use mean, median or
    boxplots"), so the labels they list are not counted as predicted."""
    parts = re.split(r"(?<=[.!?;])\s+|\n+", answer or "")
    return " ".join(p for p in parts if not _NEGATION_RE.search(p))


def extract_labels(answer: str, vocab: dict) -> list:
    """Vocabulary labels mentioned in the answer (any synonym, whole-word, case-insensitive).
    A label is not counted when only a longer label containing it matched at the same place."""
    text = " " + re.sub(r"\s+", " ", (answer or "").lower()) + " "
    # Quoted evidence is justification, not the answer's labels ("...showcase the generalizability..."
    # inside a quote is not a predicted threat). An opening quote follows a space, ':' or '(' — so the
    # apostrophe in "paper's" is not taken as a quote.
    text = _QUOTE_RE.sub(" ", text)
    text = _CITATION_RE.sub(" ", text)
    hits = []
    for label, synonyms in vocab.items():
        for syn in sorted(set(synonyms) | {label}, key=len, reverse=True):
            s = syn.lower().strip()
            if not s:
                continue
            pattern = re.escape(s) if not s[0].isalnum() else r"(?<![a-z0-9])" + re.escape(s) + r"(?![a-z0-9])"
            m = re.search(pattern, text)
            if m:
                hits.append((label, m.start(), m.end()))
                break
    kept = []
    for label, a, b in hits:  # drop matches inside a longer match ("validity" inside "construct validity")
        if not any(o_l != label and o_a <= a and b <= o_b and (o_b - o_a) > (b - a) for o_l, o_a, o_b in hits):
            kept.append(label)
    return kept


def score_label_answer(answer: str, q_meta: dict, abstained: bool = None) -> dict:
    """Per-query scores for label / label_set / text_list questions (all values 0-1).
    `abstained`: the reasoner's own decision (answerable == False) when it gives one; otherwise
    detected from the wording."""
    atype = q_meta.get("answer_type")
    gold = list(q_meta.get("gold_labels") or [])
    none_gold = bool(q_meta.get("none_gold"))
    if abstained is None:
        abstained = is_abstention(answer)
    out = {"answer_type": atype, "abstained": abstained, "none_gold": none_gold, "predicted_labels": []}

    if none_gold or abstained:
        correct = float(none_gold and abstained)
        out.update({"label_precision": correct, "label_recall": correct, "label_f1": correct, "label_correct": correct})
        return out

    if atype == "text_list":
        from src.stage2_evaluation.evaluation_metrics import run_track_3_semantic_f1
        r = run_track_3_semantic_f1([answer], gold)
        f1 = r["f1_float"]
        out.update({"label_precision": float(r["precision"].rstrip("%")) / 100,
                    "label_recall": float(r["recall"].rstrip("%")) / 100, "label_f1": f1,
                    "label_correct": float(float(r.get("match_rate", "0%").rstrip("%")) / 100 >= 0.5)})
        return out

    vocab = q_meta.get("label_vocab") or {g: [g] for g in gold}
    for g in gold:
        vocab.setdefault(g, [g])
    pred = extract_labels(drop_negated_clauses(answer), vocab)
    if "both" in vocab and ("both" in pred or {"qualitative", "quantitative"} <= set(pred)):
        pred = ["both"]  # "both qualitative (...) and quantitative (...)" is one label
    fallback = q_meta.get("fallback_label")  # e.g. "threats without a category": only if nothing specific
    if fallback in pred and len(pred) > 1:
        pred = [l for l in pred if l != fallback]
    out["predicted_labels"] = pred
    tp = len(set(pred) & set(gold))
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    out.update({"label_precision": p, "label_recall": r, "label_f1": f1})
    # single-label question: correct if the answer names a gold label and nothing else
    out["label_correct"] = float(tp > 0 and len(pred) == 1) if atype == "label" else float(f1 == 1.0)
    return out
