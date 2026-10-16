import os
import json
import time
import logging
from openai import OpenAI
from src.utils.llm_cache import LLMCache
from src.utils.cost_tracker import tracker
from src.utils.json_parser import safe_parse_llm_json

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from src.utils.llm_client import LLMClientFactory

NOT_FOUND_ANSWER = "Not found in the document."
# Explicit abstention (roadmap 3.6): the reasoner states whether the document answers the question,
# instead of the evaluator guessing it from the wording (D1: regex detector recall 5/30).
ANSWERABLE_RULE = (
    "{n}. ANSWERABLE: Decide whether the document actually contains the answer. If it does not (e.g. the "
    "question asks about a section, page, model, dataset or result the document does not have), set "
    '"answerable": false and answer "' + NOT_FOUND_ANSWER + '" followed by at most one sentence saying what '
    "the document has instead; if the question prescribes a wording for this case, use that wording. Never "
    "answer from a similar but different section, setting or item. Otherwise set \"answerable\": true.\n"
)


class ReasoningAgent:
    """Stage 3: Agentic Reasoning Engine with Context-Budgeting, Cost Tracking & Batch Querying."""

    def __init__(self, model_name: str = None):
        from src.utils.cost_tracker import normalize_model_name
        raw_model = (
            model_name 
            or os.getenv("REASONING_LLM_MODEL") 
            or os.getenv("DEFAULT_LLM_MODEL") 
            or "z-ai/glm-5.3-flash"
        )
        self.model_name = normalize_model_name(raw_model)
        self.cache = LLMCache(per_repeat=True)   # new answers per repeat (E7)
        self.client = LLMClientFactory.create(timeout=120.0)

    def _build_context(self, manifest: dict, queries: list = None) -> str:
        if queries:
            try:
                # Extract question strings from queries list (which may contain dicts or strings)
                query_strings = [
                    q["question"] if isinstance(q, dict) else str(q)
                    for q in queries
                ]
                from src.utils.vector_store import DocumentVectorStore
                store = DocumentVectorStore(manifest)
                return store.build_context_string(query_strings, budget=80)
            except Exception as e:
                print(f"  ⚠️ Vector store retrieval fallback: {e}")

        modalities = manifest.get("modalities", {})
        context_parts = []
        
        context_parts.append("=== TABULAR EVIDENCE (CSV / MARKDOWN) ===")
        for tbl in modalities.get("tables", []):
            caption = tbl.get("caption", "N/A")
            context_parts.append(f"[{tbl['id']}] (Page {tbl.get('page', 'N/A')}, Caption: {caption}):\n{tbl['markdown']}\n")
            
        context_parts.append("\n=== VISUAL FIGURE EVIDENCE ===")
        for img in modalities.get("images", []):
            caption = img.get("caption", "N/A")
            parsed_vis = img.get("parsed_vision", "")
            vis_info = f" | Summary: {json.dumps(parsed_vis)}" if parsed_vis else ""
            context_parts.append(f"[{img['id']}] (Page {img['page']}): Caption: {caption}{vis_info}")

        context_parts.append("\n=== NARRATIVE TEXT EVIDENCE (BUDGETED) ===")
        text_blocks = modalities.get("text", [])[:120]
        for txt in text_blocks:
            context_parts.append(f"[{txt['id']}] (Page {txt['page']}): {txt['content']}")
            
        return "\n".join(context_parts)

    def run(self, query: str, manifest_path: str, feedback: dict = None) -> dict:
        """Legacy single-query execution."""
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        context_str = self._build_context(manifest, queries=[query])

        system_prompt = (
            "You are an expert scientific research agent analyzing multi-modal document evidence.\n"
            "Answer the user query using the provided text, table, and image evidence.\n\n"
            "STRICT RULES:\n"
            "1. NUMERIC ACCURACY: When quoting numerical results from tables, copy exact numbers and standard deviations as printed.\n"
            "2. EQUAL MODALITY VALUE: Evidence can derive from text, tables, or figures. Cite exact asset IDs.\n"
            "3. REASONING TRAJECTORY: Start your response with an explicit 'Reasoning Trajectory' section.\n"
            "4. PROVENANCE TAGS: Every claim must be tagged (e.g., [tbl_p5_1], [txt_p5_b282], [img_p3_1])."
        )

        user_content = f"USER QUERY: {query}\n\nEVIDENCE MANIFEST:\n{context_str}"
        if feedback:
            user_content += (
                f"\n\n=========================================\n"
                f"AUDIT FEEDBACK FROM PREVIOUS ATTEMPT:\n"
                f"Contradictions to Fix: {feedback.get('contradictions_found')}\n"
                f"Instructions: {feedback.get('feedback_for_agent')}\n"
                f"=========================================\n"
            )

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            "temperature": 0.0
        }

        req_str = json.dumps(payload, sort_keys=True)
        cached_res = self.cache.get(req_str)
        if cached_res:
            parsed_cache = json.loads(cached_res)
            # Log usage even on cache hit so token trackers account for the work
            if "usage" in parsed_cache:
                tracker.log_call(self.model_name, parsed_cache["usage"], stage_name="Stage 3 Reasoning", cached=True)
            return parsed_cache

        response = self.client.chat.completions.create(**payload)
        tracker.log_call(self.model_name, response.usage, stage_name="Stage 3 Reasoning")

        answer_text = response.choices[0].message.content or ""

        # Extract usage dict if available to cache it
        usage_dict = None
        if hasattr(response, "usage") and response.usage:
            usage_dict = {
                "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                "completion_tokens": getattr(response.usage, "completion_tokens", 0),
                "total_tokens": getattr(response.usage, "total_tokens", 0)
            }
            if isinstance(getattr(response.usage, "cost", None), (int, float)):
                usage_dict["cost"] = response.usage.cost  # OpenRouter's billed cost

        result = {
            "query": query,
            "candidate_answer": answer_text,
            "doc_id": manifest.get("doc_id"),
            "model_used": self.model_name,
            "usage": usage_dict
        }

        self.cache.set(req_str, json.dumps(result))
        return result

    def run_multi_query(self, queries: list[dict], manifest_path: str, feedback: dict = None) -> dict:
        """
        Executes multiple targeted queries against the document manifest in a single LLM pass.
        """
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        context_str = self._build_context(manifest, queries=queries)

        query_block = "\n".join(
            [f"- [{q.get('query_id', f'q_{i}')}] {q['question']}" for i, q in enumerate(queries, 1)]
        )

        system_prompt = (
            "You are an expert scientific research agent analyzing multi-modal document evidence.\n"
            "Answer EACH of the provided user queries thoroughly using the document evidence (text, tables, figures).\n\n"
            "STRICT RULES:\n"
            "1. NUMERIC ACCURACY: Retain exact numbers, standard deviations, and headers as printed in tables or text.\n"
            "2. EQUAL MODALITY VALUE: Evidence can derive from text, tables, or figures. Cite exact asset IDs.\n"
            "3. REASONING TRAJECTORY: Include a concise step-by-step reasoning trajectory (2-3 sentences) for each question.\n"
            "4. PROVENANCE TAGS: Every single factual claim or metric must be tagged (e.g., [tbl_p5_1], [txt_p2_b12], [img_p3_1]).\n"
            "5. CONCISE & FACTUAL: State answers directly with citations without conversational fluff.\n"
            + ANSWERABLE_RULE.format(n=6) +
            "7. OUTPUT FORMAT: Respond ONLY with a valid JSON object matching this schema:\n"
            "{\n"
            '  "responses": [\n'
            '    {\n'
            '      "query_id": "id",\n'
            '      "reasoning_trajectory": "Concise derivation...",\n'
            '      "answerable": true,\n'
            '      "answer": "Detailed answer with exact [asset_id] citations."\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        user_content = f"QUERIES TO ANSWER:\n{query_block}\n\nEVIDENCE MANIFEST:\n{context_str}"
        if feedback:
            user_content += (
                f"\n\n=========================================\n"
                f"AUDIT FEEDBACK FROM PREVIOUS ATTEMPT:\n"
                f"Contradictions to Fix: {feedback.get('contradictions_found')}\n"
                f"Ungrounded Claims: {feedback.get('ungrounded_claims')}\n"
                f"Instructions: {feedback.get('feedback_for_agent')}\n"
                f"=========================================\n"
            )

        max_tokens_budget = min(3000 + len(queries) * 250, 8192)
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
            "max_tokens": max_tokens_budget
        }
        if any(rm in self.model_name.lower() for rm in ["glm", "qwen", "deepseek", "r1"]):
            payload["extra_body"] = {"reasoning": {"max_tokens": 800}}

        query_ids = [q.get("query_id") for q in queries if isinstance(q, dict) and q.get("query_id")]

        req_str = json.dumps(payload, sort_keys=True)
        cached_res = self.cache.get(req_str)
        if cached_res:
            parsed_cache = json.loads(cached_res)
            if "usage" in parsed_cache:
                tracker.log_call(self.model_name, parsed_cache["usage"], stage_name="Stage 3 Batch Reasoning", query_ids=query_ids, cached=True)
            return parsed_cache

        print(f"    [Stage 3] Dispatching batch prompt ({len(queries)} queries) to {self.model_name}...")
        logging.info(f"    [Stage 3] Awaiting LLM generation for {len(queries)} queries ({self.model_name}). This may take 2-5 minutes...")
        t_start = time.time()
        try:
            from src.utils.pipeline_runner import pipeline_runner
            pipeline_runner.register_active_client(self.client)
        except Exception:
            pass

        try:
            response = self.client.chat.completions.create(**payload)
        finally:
            try:
                pipeline_runner.unregister_active_client(self.client)
            except Exception:
                pass
        elapsed = time.time() - t_start
        print(f"    [Stage 3] Response received in {elapsed:.1f}s")
        logging.info(f"    [Stage 3] Response received from {self.model_name} in {elapsed:.1f}s")
        tracker.log_call(self.model_name, response.usage, stage_name="Stage 3 Batch Reasoning", query_ids=query_ids)

        raw_content = response.choices[0].message.content
        if not raw_content:
            raise ValueError(f"Model {self.model_name} returned empty content (NoneType).")
        if getattr(response.choices[0], "finish_reason", None) == "length":
            # A cut-off answer batch must never be cached or evaluated as if complete
            raise ValueError(f"Model {self.model_name} hit max_tokens={max_tokens_budget}; answer batch truncated.")

        parsed_output = safe_parse_llm_json(raw_content)

        usage_dict = None
        if hasattr(response, "usage") and response.usage:
            usage_dict = {
                "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                "completion_tokens": getattr(response.usage, "completion_tokens", 0),
                "total_tokens": getattr(response.usage, "total_tokens", 0)
            }
            if isinstance(getattr(response.usage, "cost", None), (int, float)):
                usage_dict["cost"] = response.usage.cost  # OpenRouter's billed cost

        result = {
            "queries": queries,
            "batch_responses": parsed_output.get("responses", []),
            "doc_id": manifest.get("doc_id"),
            "model_used": self.model_name,
            "usage": usage_dict
        }

        self.cache.set(req_str, json.dumps(result))
        return result