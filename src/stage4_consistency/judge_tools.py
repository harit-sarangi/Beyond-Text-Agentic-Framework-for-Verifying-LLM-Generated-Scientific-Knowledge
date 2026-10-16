"""
Deterministic verification tools for the agentic judge (Stage 4).

Exact checks run by code, per claim of an answer:
  - citation check: does every cited evidence ID exist? closest valid IDs if not
  - number check:   do the claim's numbers appear in the evidence it cites (rounding allowed)?
  - NLI check:      does the cited evidence entail / contradict the claim?

Tools the judge (LLM) may call itself:
  - search_evidence(query, k): most relevant evidence items of the paper for a query
  - get_evidence(evidence_id): full content of one evidence item
"""
import difflib
import json
import re
import threading
from typing import Dict, List, Optional

from src.stage2_evaluation.grounder import SpatialGrounder
from src.stage2_evaluation.evaluation_metrics import (
    _extract_numbers, _get_embedder, _get_nli_pipeline, _nli_stance_probs,
    normalize_text, split_into_sentences, util,
)

# The GPU models are shared between judge threads: serialise their use
_MODEL_LOCK = threading.Lock()
_BRACKET_RE = re.compile(r"\[([^\]]*(?:tbl_|img_|(?:docx_)?txt_)[^\]]*)\]")
MAX_EVIDENCE_CHARS = 3000


def _numbers_match(claim_num: str, evidence_nums: set) -> bool:
    """A claim number is supported if the evidence has it, a rounding of it, or the same value
    as a percentage / fraction (0.704 -> '0.70', '70.4' <-> '0.704')."""
    if claim_num in evidence_nums:
        return True
    try:
        c = float(claim_num)
    except ValueError:
        return False
    decimals = len(claim_num.split(".")[1]) if "." in claim_num else 0
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    for e in evidence_nums:
        try:
            v = float(e)
        except ValueError:
            continue
        if abs(v - c) <= tol or abs(v * 100 - c) <= tol or abs(v / 100 - c) <= tol:
            return True
    return False


class EvidenceTools:
    """All tools for one paper (built once per paper from its extraction manifest)."""

    def __init__(self, manifest_path: str):
        self.grounder = SpatialGrounder(manifest_path)
        self.index = self.grounder.asset_index        # id -> {modality, page, raw_content, ...}
        self.ids = list(self.index.keys())
        self._emb = None                              # lazy: evidence embeddings for search
        self.manifest_path = manifest_path

    def evidence_png(self, evidence_id: str):
        """Original image of a figure or table (None for text): what the judge SEES."""
        from src.utils import vision
        if getattr(self, "manifest", None) is None:
            with open(self.manifest_path, encoding="utf-8") as f:
                self.manifest = json.load(f)
        return vision.evidence_image(self.manifest, self.manifest_path, evidence_id)

    # ------------------------------------------------------------------ evidence access
    def get_evidence(self, evidence_id: str) -> dict:
        info = self.index.get(evidence_id)
        if not info:
            return {"evidence_id": evidence_id, "exists": False,
                    "closest_valid_ids": self.closest_ids(evidence_id)}
        return {"evidence_id": evidence_id, "exists": True, "modality": info["modality"],
                "page": info.get("page"), "content": (info.get("raw_content") or "")[:MAX_EVIDENCE_CHARS]}

    def search_evidence(self, query: str, k: int = 5) -> List[dict]:
        if not self.ids:
            return []
        with _MODEL_LOCK:
            embedder = _get_embedder()
            if self._emb is None:
                texts = [normalize_text(self.index[i].get("raw_content") or "")[:2000] or i for i in self.ids]
                self._emb = embedder.encode(texts, convert_to_tensor=True, show_progress_bar=False)
            q = embedder.encode(query, convert_to_tensor=True, show_progress_bar=False)
            scores = util.cos_sim(q, self._emb)[0]
            top = scores.argsort(descending=True)[:max(1, min(k, 10))].tolist()
        return [{"evidence_id": self.ids[i], "modality": self.index[self.ids[i]]["modality"],
                 "page": self.index[self.ids[i]].get("page"), "similarity": round(float(scores[i]), 3),
                 "content": (self.index[self.ids[i]].get("raw_content") or "")[:800]} for i in top]

    def closest_ids(self, bad_id: str, n: int = 3) -> List[str]:
        prefix = bad_id.split("_")[0] + "_"
        same_kind = [i for i in self.ids if i.startswith(prefix)] or self.ids
        return difflib.get_close_matches(bad_id, same_kind, n=n, cutoff=0.5)

    # ------------------------------------------------------------------ claim analysis
    @staticmethod
    def split_claims(answer: str) -> List[dict]:
        """Sentences of the answer with the evidence IDs cited in each. A part that is only a
        citation ("... value. [tbl_x]") belongs to the sentence before it."""
        claims = []
        for part in split_into_sentences(answer or ""):
            ids = [t for b in _BRACKET_RE.findall(part) for t in SpatialGrounder._parse_bracket_content(b)]
            text_only = _BRACKET_RE.sub("", part).strip(" .;,")
            if not text_only and claims:
                claims[-1]["cited_ids"] += ids
                continue
            claims.append({"text": part.strip(), "cited_ids": ids})
        for i, c in enumerate(claims, 1):
            c["index"] = i
            c["cited_ids"] = list(dict.fromkeys(c["cited_ids"]))
        return claims

    def analyse_answer(self, answer: str) -> List[dict]:
        """Tool report: one entry per claim with citation, number and NLI checks."""
        claims = self.split_claims(answer)
        nli = None
        pairs, owners = [], []
        for c in claims:
            valid = [i for i in c["cited_ids"] if i in self.index]
            invalid = [i for i in c["cited_ids"] if i not in self.index]
            c["invalid_citations"] = [{"cited": i, "closest_valid_ids": self.closest_ids(i)} for i in invalid]
            chunks = [normalize_text(self.index[i].get("raw_content") or "") for i in valid]
            claim_norm = normalize_text(c["text"])
            nums = sorted(_extract_numbers(claim_norm))
            ev_nums = set().union(*(_extract_numbers(ch) for ch in chunks)) if chunks else set()
            c["numbers_not_in_cited_evidence"] = [n for n in nums if not _numbers_match(n, ev_nums)] if chunks else []
            c["uncited"] = not c["cited_ids"]
            c["nli"] = None
            if chunks and len(claim_norm) >= 10:
                for i, ch in zip(valid, chunks):
                    pairs.append((ch, claim_norm))
                    owners.append((c, i))
        if pairs:
            with _MODEL_LOCK:
                nli = _get_nli_pipeline()
                probs = _nli_stance_probs(nli, pairs) if nli else []
            per_claim: Dict[int, list] = {}
            for (c, ev_id), p in zip(owners, probs):
                per_claim.setdefault(c["index"], []).append((ev_id, p))
            for c in claims:
                res = per_claim.get(c["index"])
                if not res:
                    continue
                best_entail = max(res, key=lambda r: r[1]["entail"])
                best_contra = max(res, key=lambda r: r[1]["contra"])
                label = ("entailed" if best_entail[1]["entail"] >= 0.5
                         else "contradicted" if best_contra[1]["contra"] >= 0.5 else "not_entailed")
                c["nli"] = {"label": label,
                            "best_support": {"evidence_id": best_entail[0], "entail": round(best_entail[1]["entail"], 3)},
                            "strongest_contradiction": {"evidence_id": best_contra[0], "contra": round(best_contra[1]["contra"], 3)}}
        for c in claims:
            flags = []
            if c["invalid_citations"]:
                flags.append("invalid_citation")
            if c["numbers_not_in_cited_evidence"]:
                flags.append("number_not_in_cited_evidence")
            if c["nli"] and c["nli"]["label"] == "contradicted":
                flags.append("nli_contradiction")
            elif c["nli"] and c["nli"]["label"] == "not_entailed":
                flags.append("not_entailed_by_cited_evidence")
            if c["uncited"] and (_extract_numbers(normalize_text(c["text"])) or len(c["text"].split()) >= 8):
                flags.append("uncited_claim")
            c["flags"] = flags
        return claims


# OpenAI-style tool definitions offered to the judge
JUDGE_TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "search_evidence",
        "description": "Search all extracted evidence of the paper (text blocks, tables, figure descriptions) "
                       "for passages relevant to a query. Use it to check whether a claim is supported "
                       "somewhere else in the paper than in the evidence it cites.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look for, e.g. the claim or its key values."},
            "k": {"type": "integer", "description": "Number of results (1-10).", "default": 5}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_evidence",
        "description": "Read the full content of one evidence item by its ID (e.g. tbl_p6_1_table_1).",
        "parameters": {"type": "object", "properties": {
            "evidence_id": {"type": "string"}}, "required": ["evidence_id"]}}},
]


def run_tool(tools: EvidenceTools, name: str, args: dict) -> dict:
    if name == "search_evidence":
        return {"results": tools.search_evidence(str(args.get("query", "")), int(args.get("k", 5) or 5))}
    if name == "get_evidence":
        return tools.get_evidence(str(args.get("evidence_id", "")))
    return {"error": f"unknown tool {name}"}
