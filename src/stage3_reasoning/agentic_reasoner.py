"""
Stage 3, agentic reasoner (roadmap 3.5): answers ONE question at a time with tools.

Per question:
  1. A small, question-specific evidence context: the most relevant tables/figures and text
     blocks (instead of one shared context of ~80 items for all questions, as in batch mode).
  2. The LLM may call tools (bounded loop, `max_tool_calls`): search_evidence, get_evidence,
     get_page_text, list_sections, count_term, document_stats (document_tools.py).
  3. It returns {"reasoning_trajectory", "answerable", "answer"}; answers cite evidence IDs as in
     batch mode, so grounding, metrics and the Stage 4 judge work unchanged.

Questions are answered concurrently. Every LLM step is cached (deterministic re-runs) and
cost-tracked per question; every tool call is kept in the response for the report.
The output has the same shape as ReasoningAgent.run_multi_query.
"""
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from src.stage3_reasoning.document_tools import REASONER_TOOL_SPECS, DocumentTools, run_tool
from src.stage3_reasoning.reasoning_agent import ANSWERABLE_RULE, NOT_FOUND_ANSWER
from src.utils.cost_tracker import tracker
from src.utils.json_parser import safe_parse_llm_json
from src.utils.llm_cache import LLMCache

# v2 (Oct 8): concise answers, every sentence cited, tool results citable (dev: v1 answers were
# 30-75% longer than batch answers with extra uncited detail -> lower faithfulness / citation F1)
# v3 (Oct 13): view_evidence / view_page — the agent can SEE figures, table images and pages.
# With see_evidence=False the v2 prompt, tools and version are used unchanged (cached v2 runs stay valid).
PROMPT_VERSION = "agentic-reasoner-v3"
PROMPT_VERSION_NO_VIEW = "agentic-reasoner-v2"
STAGE = "Stage 3 Agentic Reasoning"
MAX_ITEM_CHARS = 3000
MAX_TOOL_RESULT_CHARS = 6000

SYSTEM_PROMPT = (
    "You are an expert scientific research agent answering ONE question about a document from its "
    "extracted evidence (text blocks, tables, figure descriptions), each with an evidence ID.\n\n"
    "RULES:\n"
    "1. NUMERIC ACCURACY: copy numbers, standard deviations and headers exactly as printed.\n"
    "2. PROVENANCE TAGS: every sentence of the answer ends with the evidence IDs that state it, e.g. [tbl_p5_1_table_2], "
    "[txt_p2_b12], [img_p3_1_figure_1]. Only cite IDs you have seen in the evidence or in tool results; a sentence "
    "you cannot cite does not belong in the answer.\n"
    "3. TOOLS: the evidence below is a selection. If it is not enough, call tools:\n"
    "   - search_evidence(query) / get_evidence(evidence_id): more evidence from the document\n"
    "   - get_page_text(page): a page's text blocks (questions about a given page)\n"
    "   - list_sections(): the section headings (check that a section asked about exists)\n"
    "   - count_term(term): how often a word occurs (counting questions)\n"
    "   - document_stats(): pages, words, figures, tables, first-page header blocks (title, authors, affiliations)\n"
    "{view_tools}"
    "   At most {budget} tool calls; call a tool only when it can change your answer. For a value computed by a "
    "tool, cite the evidence IDs the tool returned (count_term and get_page_text return them); only a document-wide "
    "total (pages, words) may stay uncited, marked e.g. \"(computed over the full text)\".\n"
    "4. CONCISE: state the answer first, in as few words as the question needs. Add comparisons, context or "
    "background only if the question asks for them. No conversational fluff.\n"
    + ANSWERABLE_RULE.format(n=5) +
    "6. OUTPUT: when done, respond ONLY with a JSON object:\n"
    '{{"reasoning_trajectory": "2-3 sentences: which evidence or tools you used", "answerable": true, '
    '"answer": "answer with [evidence_id] citations"}}'
)
VIEW_TOOL_LINES = (
    "   - view_evidence(evidence_id, question): LOOK at a figure or a table image and ask about it — use it when the "
    "answer depends on what a figure or table shows (values, labels, legends, trends) and the text evidence does not state it\n"
    "   - view_page(page, question): LOOK at a whole page, e.g. a table or figure without an evidence ID\n")
VIEW_TOOLS = ("view_evidence", "view_page")


class AgenticReasoner:
    """Drop-in replacement for ReasoningAgent (same run_multi_query interface)."""

    def __init__(self, model_name: str = None, client=None, max_tool_calls: int = 4, workers: int = 4,
                 n_visual: int = 6, n_text: int = 14, max_tokens: int = 4096, see_evidence: bool = True):
        """see_evidence: the agent may LOOK at figure/table images and pages (view_evidence, view_page)
        with its own multimodal model; False = text-only tools (prompt v2)."""
        from src.utils.cost_tracker import normalize_model_name
        self.model_name = normalize_model_name(
            model_name or os.getenv("REASONING_LLM_MODEL") or os.getenv("DEFAULT_LLM_MODEL") or "z-ai/glm-5.3-flash")
        self._client = client
        self.cache = LLMCache(per_repeat=True)   # new answers per repeat (E7)
        self.max_tool_calls = max_tool_calls
        self.workers = workers
        self.n_visual = n_visual
        self.n_text = n_text
        self.max_tokens = max_tokens
        self.mode = "agentic"
        self.see_evidence = see_evidence
        self.prompt_version = PROMPT_VERSION if see_evidence else PROMPT_VERSION_NO_VIEW
        self.tool_specs = [t for t in REASONER_TOOL_SPECS
                           if see_evidence or t["function"]["name"] not in VIEW_TOOLS]

    @property
    def client(self):
        if self._client is None:
            from src.utils.llm_client import LLMClientFactory
            self._client = LLMClientFactory.create(timeout=120.0)
        return self._client

    # ------------------------------------------------------------------ one LLM step (cached)
    @staticmethod
    def _text_tool_calls(content: str) -> list:
        """Tool calls written as TEXT in GLM's native format, e.g.
        <tool_call>get_page_text<arg_key>page</arg_key><arg_value>9</arg_value></tool_call>.
        Without this, such a reply was neither a tool call nor JSON and the answer came back empty
        (pilot Oct 16: 6 of 51 agent answers on long non-academic documents; ~3% on the benchmarks)."""
        calls = []
        for i, m in enumerate(re.finditer(r"<tool_call>\s*([A-Za-z_]\w*)(.*?)(?:</tool_call>|$)", content or "", re.S)):
            args = dict(re.findall(r"<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>(.*?)</arg_value>", m.group(2), re.S))
            for k, v in args.items():
                v = v.strip()
                args[k] = int(v) if re.fullmatch(r"-?\d+", v) else v
            calls.append({"id": f"text_call_{i}", "name": m.group(1), "arguments": json.dumps(args)})
        return calls

    def _step(self, messages: list, with_tools: bool, query_id: str) -> dict:
        payload = {"model": self.model_name, "messages": messages, "temperature": 0.0, "max_tokens": self.max_tokens}
        if any(m in self.model_name.lower() for m in ("glm", "qwen", "deepseek", "r1", "gemini")):
            payload["extra_body"] = {"reasoning": {"max_tokens": 800}}
        if with_tools:
            payload["tools"] = self.tool_specs
        key = json.dumps({"prompt_version": self.prompt_version, **payload}, sort_keys=True)
        cached = self.cache.get(key)
        if cached:
            out = json.loads(cached)
            if out.get("usage"):
                tracker.log_call(self.model_name, out["usage"], stage_name=STAGE, query_id=query_id, cached=True)
            return out
        response = None
        for attempt in range(1, 4):
            try:
                response = self.client.chat.completions.create(**payload)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(3)
        tracker.log_call(self.model_name, response.usage, stage_name=STAGE, query_id=query_id)
        choice = response.choices[0]
        msg = choice.message
        out = {"content": msg.content or "",
               "tool_calls": [{"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                              for tc in (getattr(msg, "tool_calls", None) or [])],
               "finish_reason": getattr(choice, "finish_reason", None)}
        if getattr(response, "usage", None):
            out["usage"] = {k: getattr(response.usage, k, 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
            if isinstance(getattr(response.usage, "cost", None), (int, float)):
                out["usage"]["cost"] = response.usage.cost  # OpenRouter's billed cost
        if out["finish_reason"] != "length":  # a cut-off step is never cached
            self.cache.set(key, json.dumps(out))
        return out

    # ------------------------------------------------------------------ question context
    def _context(self, store, q_emb) -> str:
        """Most relevant tables/figures and text blocks for one question."""
        if not store.items or store._embeddings is None:
            return "(no evidence extracted)"
        from sentence_transformers import util
        order = util.cos_sim(q_emb, store._embeddings)[0].argsort(descending=True).tolist()
        visual = [store.items[i] for i in order if store.items[i]["modality"] in ("table", "image")][:self.n_visual]
        text = [store.items[i] for i in order if store.items[i]["modality"] == "text"][:self.n_text]
        parts = []
        for title, items in (("TABLES", [v for v in visual if v["modality"] == "table"]),
                             ("FIGURES", [v for v in visual if v["modality"] == "image"]),
                             ("TEXT", text)):
            if items:
                parts.append(f"=== {title} ===")
                parts.extend(it["display"][:MAX_ITEM_CHARS] for it in items)
        return "\n".join(parts)

    @staticmethod
    def _feedback_for(feedback: Optional[dict], query_id: str) -> str:
        if not feedback:
            return ""
        for p in feedback.get("per_query_audit") or []:
            if p.get("query_id") == query_id and p.get("issues"):
                return "\n".join(f"- {i}" for i in p["issues"])
        lines = [l for l in str(feedback.get("feedback_for_agent") or "").splitlines() if f"[{query_id}]" in l]
        return "\n".join(lines)

    # ------------------------------------------------------------------ one question
    def answer_question(self, query: dict, context: str, tools: DocumentTools, feedback_text: str = "") -> dict:
        qid = query.get("query_id")
        user = f"QUESTION [{qid}]: {query.get('question', '')}\n\nEVIDENCE (selection):\n{context}"
        if feedback_text:
            user += ("\n\nJUDGE FEEDBACK ON YOUR PREVIOUS ANSWER (fix these issues):\n" + feedback_text)
        messages = [{"role": "system", "content": SYSTEM_PROMPT.format(budget=self.max_tool_calls,
                                                                   view_tools=VIEW_TOOL_LINES if self.see_evidence else "")},
                    {"role": "user", "content": user}]
        trace, used, final_prompts, parsed = [], 0, 0, None
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        last_content = ""
        for _ in range(self.max_tool_calls + 4):
            allow = used < self.max_tool_calls
            step = self._step(messages, with_tools=allow, query_id=qid)
            for k in usage:
                usage[k] += (step.get("usage") or {}).get(k, 0)
            if not step["tool_calls"] and "<tool_call>" in (step["content"] or ""):
                step = {**step, "tool_calls": self._text_tool_calls(step["content"]), "content": ""}
            else:
                last_content = step["content"] or last_content
            if step["tool_calls"] and not allow:
                if final_prompts >= 2:
                    break
                final_prompts += 1
                messages.append({"role": "user", "content": "Your tool budget is used up. Return the final JSON answer now."})
                continue
            if step["tool_calls"]:
                messages.append({"role": "assistant", "content": step["content"] or None, "tool_calls": [
                    {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                    for tc in step["tool_calls"]]})
                for tc in step["tool_calls"]:
                    try:
                        args = json.loads(tc["arguments"] or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    result = run_tool(tools, tc["name"], args) if used < self.max_tool_calls else \
                        {"error": "tool budget used up"}
                    used += 1
                    trace.append({"tool": tc["name"], "args": args, "summary": _summarise(tc["name"], result)})
                    messages.append({"role": "tool", "tool_call_id": tc["id"],
                                     "content": json.dumps(result, ensure_ascii=False)[:MAX_TOOL_RESULT_CHARS]})
                continue
            parsed = safe_parse_llm_json(step["content"] or "{}")
            if isinstance(parsed, dict) and isinstance(parsed.get("answer"), str):
                break
            parsed = None
            if step.get("finish_reason") == "length" or final_prompts >= 2:
                break
            final_prompts += 1
            messages.append({"role": "assistant", "content": step["content"] or ""})
            messages.append({"role": "user", "content": "Return the final JSON answer now."})

        if parsed is None:  # no JSON: keep the model's text, mark it
            return {"query_id": qid, "reasoning_trajectory": "", "answerable": None,
                    "answer": last_content.strip(), "tool_calls": trace, "usage": usage,
                    "error": "no JSON answer"}
        answerable = parsed.get("answerable")
        if isinstance(answerable, str):
            answerable = answerable.strip().lower() == "true"
        return {"query_id": qid, "reasoning_trajectory": parsed.get("reasoning_trajectory", ""),
                "answerable": answerable if isinstance(answerable, bool) else None,
                "answer": parsed.get("answer", ""), "tool_calls": trace, "usage": usage}

    # ------------------------------------------------------------------ batch (pipeline interface)
    def run_multi_query(self, queries: list, manifest_path: str, feedback: dict = None) -> dict:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        from src.utils.vector_store import DocumentVectorStore
        store = DocumentVectorStore(manifest)
        tools = DocumentTools(manifest_path)
        if self.see_evidence:
            tools.vision_model, tools.vision_client, tools.vision_role = self.model_name, self._client, "reasoner"
        # Question embeddings in this thread (the embedder is shared and not thread-safe)
        q_embs = store.embedder.encode([q.get("question", "") for q in queries], convert_to_tensor=True,
                                       show_progress_bar=False) if queries else []
        contexts = {q.get("query_id"): self._context(store, q_embs[i:i + 1]) for i, q in enumerate(queries)}
        t0 = time.time()
        print(f"    [Stage 3] Agentic reasoner: {len(queries)} questions, {self.model_name}, "
              f"tool budget {self.max_tool_calls}/question")

        def answer(q):
            qid = q.get("query_id")
            try:
                return self.answer_question(q, contexts[qid], tools, self._feedback_for(feedback, qid))
            except Exception as e:
                from src.utils.llm_client import raise_if_fatal
                raise_if_fatal(e)
                return {"query_id": qid, "reasoning_trajectory": "", "answerable": None, "answer": "",
                        "tool_calls": [], "error": str(e)}

        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
            responses = list(pool.map(answer, queries))
        n_tools = sum(len(r.get("tool_calls", [])) for r in responses)
        print(f"    [Stage 3] Agentic reasoner done in {time.time() - t0:.1f}s, {n_tools} tool calls, "
              f"{sum(1 for r in responses if r.get('error'))} errors")
        total = {k: sum((r.get("usage") or {}).get(k, 0) for r in responses)
                 for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        return {"queries": queries, "batch_responses": responses, "doc_id": manifest.get("doc_id"),
                "model_used": self.model_name, "usage": total, "reasoner": "agentic",
                "prompt_version": self.prompt_version}


def _summarise(name: str, result: dict) -> dict:
    """Short record of a tool result for the report (not the full content)."""
    if "error" in result:
        return {"error": result["error"]}
    if name == "search_evidence":
        return {"result_ids": [r.get("evidence_id") for r in result.get("results", [])]}
    if name == "get_evidence":
        return {"evidence_id": result.get("evidence_id"), "exists": result.get("exists")}
    if name == "get_page_text":
        return {"page": result.get("page"), "exists": result.get("exists"), "n_blocks": len(result.get("blocks", []))}
    if name == "list_sections":
        return {"n_sections": result.get("n_sections")}
    if name == "count_term":
        return {"term": result.get("term"), "count": result.get("count")}
    if name == "document_stats":
        return {k: result.get(k) for k in ("n_pages", "n_words")}
    if name in ("view_evidence", "view_page"):
        return {k: result.get(k) for k in ("evidence_id", "page", "seen", "model") if result.get(k) is not None} | \
               {"answer": str(result.get("answer", ""))[:300]}
    return {}
