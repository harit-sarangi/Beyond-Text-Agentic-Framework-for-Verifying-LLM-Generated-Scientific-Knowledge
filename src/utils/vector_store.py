import os
import json
import logging
from typing import List, Dict, Any, Optional
_embedder = None

def _get_shared_embedder(embedder_name: str = "all-MiniLM-L6-v2"):
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(embedder_name)
    return _embedder

logger = logging.getLogger(__name__)

class DocumentVectorStore:
    """
    Semantic Retrieval Index for Multimodal Document Evidence.
    Indexes text blocks, tabular representations, and visual figure descriptions,
    enabling query-directed context retrieval across long scientific documents.
    Replaces blind truncation with relevance-ranked evidence retrieval.
    """

    def __init__(self, manifest: dict, embedder_name: str = "all-MiniLM-L6-v2"):
        self.doc_id = manifest.get("doc_id", "unnamed_doc")
        self.embedder = _get_shared_embedder(embedder_name)
        self.items: List[Dict[str, Any]] = []
        self._embeddings = None

        self._build_index(manifest)

    def _build_index(self, manifest: dict):
        modalities = manifest.get("modalities", {})
        corpus_texts = []

        # 1. Index Text Blocks
        for txt in modalities.get("text", []):
            content = txt.get("content", "").strip()
            if not content:
                continue
            item = {
                "id": txt["id"],
                "modality": "text",
                "page": txt.get("page", 1),
                "content": content,
                "display": f"[{txt['id']}] (Page {txt.get('page', 1)}): {content}"
            }
            self.items.append(item)
            corpus_texts.append(content)

        # 2. Index Tabular Evidence
        for tbl in modalities.get("tables", []):
            caption = tbl.get("caption", "")
            markdown = tbl.get("markdown", "")
            searchable_text = f"Table {caption}\n{markdown}"
            item = {
                "id": tbl["id"],
                "modality": "table",
                "page": tbl.get("page", 1),
                "content": searchable_text,
                "display": f"[{tbl['id']}] (Page {tbl.get('page', 1)}, Caption: {caption}):\n{markdown}\n"
            }
            self.items.append(item)
            corpus_texts.append(searchable_text)

        # 3. Index Visual Figures
        for img in modalities.get("images", []):
            caption = img.get("caption", "")
            parsed_vis = img.get("parsed_vision", "")
            vis_str = json.dumps(parsed_vis) if parsed_vis else ""
            searchable_text = f"Figure {caption} {vis_str}"
            item = {
                "id": img["id"],
                "modality": "image",
                "page": img.get("page", 1),
                "content": searchable_text,
                "display": f"[{img['id']}] (Page {img.get('page', 1)}): Caption: {caption}" + (f" | Summary: {vis_str}" if vis_str else "")
            }
            self.items.append(item)
            corpus_texts.append(searchable_text)

        if corpus_texts:
            logger.info("Indexing %d multimodal evidence items for %s...", len(corpus_texts), self.doc_id)
            self._embeddings = self.embedder.encode(corpus_texts, convert_to_tensor=True, show_progress_bar=False)
        else:
            self._embeddings = None

    def retrieve(self, queries: List[str], top_k: int = 60) -> List[Dict[str, Any]]:
        """
        Retrieves the most semantically relevant evidence blocks for the combined query intent.
        Always prioritizes tables and figures (which are high-value and sparse), then fills
        the budget with the most relevant narrative blocks.
        """
        if not self.items or self._embeddings is None:
            return []

        # If total items is less than top_k, return everything
        if len(self.items) <= top_k:
            return self.items

        combined_query = " ".join(queries)
        query_emb = self.embedder.encode(combined_query, convert_to_tensor=True, show_progress_bar=False)

        from sentence_transformers import util
        cos_scores = util.cos_sim(query_emb, self._embeddings)[0]
        top_indices = cos_scores.argsort(descending=True).tolist()

        # Separate into tables/images and text blocks
        selected_ids = set()
        results = []

        # Priority 1: Always include relevant tables and figures
        for idx in top_indices:
            item = self.items[idx]
            if item["modality"] in ("table", "image"):
                results.append(item)
                selected_ids.add(item["id"])

        # Priority 2: Fill remaining budget with top-ranked text blocks
        for idx in top_indices:
            if len(results) >= top_k:
                break
            item = self.items[idx]
            if item["id"] not in selected_ids:
                results.append(item)
                selected_ids.add(item["id"])

        logger.info("Retrieved %d relevant evidence items for %s (tables/figures preserved)", len(results), self.doc_id)
        return results

    def build_context_string(self, queries: List[str] = None, budget: int = 75) -> str:
        """Constructs an evidence context block optimized for reasoning prompts."""
        if queries:
            selected_items = self.retrieve(queries, top_k=budget)
        else:
            selected_items = self.items[:budget]

        tables = [item["display"] for item in selected_items if item["modality"] == "table"]
        images = [item["display"] for item in selected_items if item["modality"] == "image"]
        texts = [item["display"] for item in selected_items if item["modality"] == "text"]

        context_parts = []
        if tables:
            context_parts.append("=== TABULAR EVIDENCE (CSV / MARKDOWN) ===")
            context_parts.extend(tables)

        if images:
            context_parts.append("\n=== VISUAL FIGURE EVIDENCE ===")
            context_parts.extend(images)

        if texts:
            context_parts.append("\n=== NARRATIVE TEXT EVIDENCE (SEMANTICALLY RETRIEVED) ===")
            context_parts.extend(texts)

        return "\n".join(context_parts)

