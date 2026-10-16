"""
Stage 4, agentic judge: an LLM-as-a-judge that verifies ONE answer at a time with tools.

Per answer:
  1. Exact tool checks by code (judge_tools.EvidenceTools.analyse_answer): per claim, the
     cited IDs exist (closest valid IDs if not), the claim's numbers appear in the cited
     evidence, NLI entailment/contradiction against the cited evidence.
  2. The LLM judge sees the question, the answer split into numbered claims, the full cited
     evidence and the tool report. It confirms or dismisses each flag (NLI over-flags, finding
     F30/F40), may look for more evidence itself (search_evidence / get_evidence, a bounded
     tool-use loop), and returns a verdict with specific issues and fixes.
  3. Facts from exact checks are not overridable: a non-existent cited ID is always an issue.

Answers are judged concurrently. The output has the same shape as ConsistencyAuditor.audit_batch,
so the pipeline (retry loop, evaluator, reports) works unchanged; the per-answer tool reports
and judge traces are added for inspection.
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from src.stage4_consistency.judge_tools import EvidenceTools, JUDGE_TOOL_SPECS, run_tool, MAX_EVIDENCE_CHARS
from src.utils.cost_tracker import tracker
from src.utils.json_parser import safe_parse_llm_json
from src.utils.llm_cache import LLMCache

PROMPT_VERSION = "agentic-judge-v1"
ISSUE_TYPES = ("invalid_citation", "wrong_value", "contradicted", "unsupported", "uncited")
STAGE = "Stage 4 Agentic Judge"
# exact-check flags that the extracted text cannot settle: the judge then sees the image (policy "needed")
IMAGE_FLAGS = {"number_not_in_cited_evidence", "nli_contradiction"}

SYSTEM_PROMPT = f"""You are a meticulous verifier of answers about a scientific paper (LLM-as-a-judge).
You judge ONE answer: is every claim supported by the paper's evidence it cites?

You receive the question, the answer split into numbered claims, the content of the evidence
the answer cites, and a TOOL REPORT of exact checks per claim:
- invalid_citation: the cited evidence ID does not exist (this is a FACT, always an issue)
- number_not_in_cited_evidence: a number in the claim was not found in its cited evidence
- nli_contradiction / not_entailed_by_cited_evidence: an NLI model's opinion. NLI is literal and
  often wrong on paraphrases, tables and figure descriptions: CONFIRM or DISMISS each such flag
  by reading the evidence yourself.
- uncited_claim: a factual claim without any citation

You may call tools to check claims before deciding:
- search_evidence(query): find evidence elsewhere in the paper (e.g. support for an unsupported claim,
  or the correct value)
- get_evidence(evidence_id): read one evidence item in full
Use at most 4 tool calls, only when they can change your verdict.

Issue types: {", ".join(ISSUE_TYPES)}.
- wrong_value: a number or fact differs from the cited evidence (give the correct one)
- contradicted: the cited evidence says the opposite
- unsupported: neither the cited evidence nor the paper supports the claim
- If a claim is supported by the paper but cites the wrong evidence, report it as invalid_citation
  (non-existent ID) or unsupported (existing but wrong ID) and give the correct ID in "fix".
Do NOT report omissions, style, rounding (0.704 vs 0.70) or claims that are reasonable summaries of the evidence.

Final answer: ONLY a JSON object
{{"status": "PASS" | "FAIL",
  "issues": [{{"claim": <claim number>, "type": "<issue type>", "explanation": "<one sentence>",
              "fix": "<concrete correction, e.g. the correct value or evidence ID>"}}],
  "dismissed_flags": [{{"claim": <claim number>, "flag": "<flag>", "reason": "<one sentence>"}}]}}
status is FAIL if and only if "issues" is not empty."""


class AgenticJudge:
    """Drop-in replacement for ConsistencyAuditor with per-answer, tool-using judgement."""

    def __init__(self, model_name: str = None, client=None, max_tool_calls: int = 4,
                 workers: int = 5, max_tokens: int = 4096, skip_clean: bool = False,
                 see_evidence: bool = True, max_images: int = 3, image_policy: str = "auto"):
        """max_tool_calls: search/get budget per answer (4 = v1, as validated; 0 = no tools, the judge
        still sees the exact checks). skip_clean: answers whose exact checks raise no flag at all are
        passed without an LLM call (cost variant, roadmap 1.30). see_evidence: the original images of
        the figures and tables an answer cites (up to max_images) are attached to the judge's message, so
        it checks values against what the figure/table shows, not only the extracted text.
        image_policy (which cited images the judge gets):
          "auto"   cited FIGURES always (their text is a model-written description, which can be wrong:
                   C4, a description said epoch 15 where the figure shows 30), cited TABLES only when a
                   claim's number is not in the extracted table or NLI flags a contradiction (table text
                   is extracted from the PDF itself)
          "needed" figures and tables only for such flagged claims (misses wrong descriptions, C4)
          "all"    every cited figure and table (C3)"""
        from src.utils.cost_tracker import normalize_model_name
        self.model_name = normalize_model_name(
            model_name or os.getenv("AUDITOR_LLM_MODEL") or "google/gemini-3.8-flash")
        self._client = client
        self.cache = LLMCache(per_repeat=True)   # new answers per repeat (E7)
        self.max_tool_calls = max_tool_calls
        self.skip_clean = skip_clean
        self.workers = workers
        self.max_tokens = max_tokens
        self.see_evidence = see_evidence
        self.max_images = max_images
        self.image_policy = image_policy

    @property
    def client(self):
        if self._client is None:
            from src.utils.llm_client import LLMClientFactory
            self._client = LLMClientFactory.create(timeout=120.0)
        return self._client

    # ------------------------------------------------------------------ one LLM step (cached)
    def _step(self, messages: list, with_tools: bool, query_id: str) -> dict:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "extra_body": {"reasoning": {"max_tokens": 1024}},
        }
        if with_tools:
            payload["tools"] = JUDGE_TOOL_SPECS
        key = json.dumps({"prompt_version": PROMPT_VERSION, **payload}, sort_keys=True)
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
        out = {
            "content": msg.content or "",
            "tool_calls": [{"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                           for tc in (getattr(msg, "tool_calls", None) or [])],
            "finish_reason": getattr(choice, "finish_reason", None),
        }
        if getattr(response, "usage", None):
            out["usage"] = {k: getattr(response.usage, k, 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
            cost = getattr(response.usage, "cost", None)
            if isinstance(cost, (int, float)):
                out["usage"]["cost"] = cost
        if out["finish_reason"] != "length":  # a cut-off step is never cached
            self.cache.set(key, json.dumps(out))
        return out

    # ------------------------------------------------------------------ one answer
    @staticmethod
    def _user_message(question: str, claims: list, tools: EvidenceTools) -> str:
        cited = list(dict.fromkeys(i for c in claims for i in c["cited_ids"] if i in tools.index))
        evidence = "\n\n".join(
            f"[{i}] ({tools.index[i]['modality']}, page {tools.index[i].get('page')})\n"
            f"{(tools.index[i].get('raw_content') or '')[:MAX_EVIDENCE_CHARS]}" for i in cited) or "(none)"
        claim_lines = "\n".join(f"{c['index']}. {c['text']}" for c in claims)
        report = [{k: c[k] for k in ("index", "cited_ids", "flags", "invalid_citations",
                                     "numbers_not_in_cited_evidence", "nli") if c.get(k)} for c in claims]
        return (f"QUESTION:\n{question}\n\nANSWER (numbered claims):\n{claim_lines}\n\n"
                f"CITED EVIDENCE:\n{evidence}\n\nTOOL REPORT (exact checks per claim):\n"
                f"{json.dumps(report, ensure_ascii=False, indent=1)}")

    def _system_prompt(self) -> str:
        """v1 prompt unchanged for the validated budget of 4 (keeps cached judgements valid)."""
        if self.max_tool_calls == 4:
            return SYSTEM_PROMPT
        if self.max_tool_calls == 0:
            start = SYSTEM_PROMPT.index("You may call tools")
            end = SYSTEM_PROMPT.index("Issue types:")
            return (SYSTEM_PROMPT[:start] + "No tools are available: decide from the cited evidence and the tool report.\n\n"
                    + SYSTEM_PROMPT[end:])
        return SYSTEM_PROMPT.replace("Use at most 4 tool calls", f"Use at most {self.max_tool_calls} tool call(s)")

    def judge_answer(self, query_id: str, question: str, answer: str, tools: EvidenceTools,
                     claims: list = None) -> dict:
        if not str(answer or "").strip():
            return self._finalise(query_id, [], {"status": "FAIL", "issues": [
                {"claim": 0, "type": "unsupported", "explanation": "The answer is empty.",
                 "fix": "Answer the question with cited evidence, or say 'Not found in the document.'",
                 "source": "tool"}]}, [])
        claims = claims if claims is not None else tools.analyse_answer(answer)
        if self.skip_clean and claims and not any(c.get("flags") for c in claims):
            out = self._finalise(query_id, claims, {"status": "PASS", "issues": []}, [])
            out["skipped_llm"] = True
            return out
        user = self._user_message(question, claims, tools)
        seen = self._cited_images(claims, tools) if self.see_evidence else []
        if seen:
            from src.utils.vision import image_part
            parts = [{"type": "text", "text": user + "\n\nIMAGES: the original images of the cited figures/tables "
                      "follow, in this order: " + ", ".join(f"[{i}]" for i, _ in seen) + ". The extracted text above "
                      "may be incomplete or wrong; when they disagree, trust the image."}]
            for eid, png in seen:
                parts += [{"type": "text", "text": f"[{eid}]"}, image_part(png)]
            user = parts
        messages = [{"role": "system", "content": self._system_prompt()}, {"role": "user", "content": user}]
        trace, tool_calls_used, verdict = [], 0, None
        final_prompts = 0
        for _ in range(self.max_tool_calls + 4):
            allow_tools = tool_calls_used < self.max_tool_calls  # never True with a budget of 0
            step = self._step(messages, with_tools=allow_tools, query_id=query_id)
            if step["tool_calls"] and not allow_tools:
                # Budget used up but the model still asks for tools: demand the verdict
                if final_prompts >= 2:
                    break
                final_prompts += 1
                messages.append({"role": "user", "content": "Your tool budget is used up; no more tool calls are "
                                 "possible. Return the final JSON verdict now, based on the evidence you have."})
                continue
            if step["tool_calls"] and allow_tools:
                messages.append({"role": "assistant", "content": step["content"] or None, "tool_calls": [
                    {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                    for tc in step["tool_calls"]]})
                for tc in step["tool_calls"]:
                    try:
                        args = json.loads(tc["arguments"] or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    result = run_tool(tools, tc["name"], args)
                    tool_calls_used += 1
                    trace.append({"tool": tc["name"], "args": args,
                                  "result_ids": [r.get("evidence_id") for r in result.get("results", [])] or result.get("evidence_id")})
                    messages.append({"role": "tool", "tool_call_id": tc["id"],
                                     "content": json.dumps(result, ensure_ascii=False)[:6000]})
                continue
            parsed = safe_parse_llm_json(step["content"] or "{}")
            if isinstance(parsed, dict) and parsed.get("status") in ("PASS", "FAIL"):
                verdict = parsed
                break
            if step.get("finish_reason") == "length" or final_prompts >= 2:
                break
            final_prompts += 1
            messages.append({"role": "assistant", "content": step["content"] or ""})
            messages.append({"role": "user", "content": "Return the final JSON verdict now."})
        out = self._finalise(query_id, claims, verdict, trace)
        out["images_seen"] = [i for i, _ in seen]
        return out

    def _cited_images(self, claims: list, tools: EvidenceTools) -> list:
        """(evidence_id, png) for the cited figures and tables, first cited first, at most max_images."""
        out = []
        flagged = {i for c in claims if set(c.get("flags") or []) & IMAGE_FLAGS for i in c["cited_ids"]}
        for eid in dict.fromkeys(i for c in claims for i in c["cited_ids"] if i in tools.index):
            if self.image_policy == "needed" and eid not in flagged:
                continue
            if self.image_policy == "auto" and tools.index[eid].get("modality") != "image" and eid not in flagged:
                continue
            if len(out) >= self.max_images:
                break
            if tools.index[eid].get("modality") in ("image", "table") and hasattr(tools, "evidence_png"):
                try:
                    png = tools.evidence_png(eid)
                except Exception:
                    png = None
                if png:
                    out.append((eid, png))
        return out

    @staticmethod
    def _finalise(query_id: str, claims: list, verdict: Optional[dict], trace: list) -> dict:
        issues = []
        if verdict:
            for it in verdict.get("issues") or []:
                if isinstance(it, dict) and it.get("type") in ISSUE_TYPES:
                    issues.append(it)
        # Exact facts are not overridable: every non-existent cited ID is an issue
        reported = {(i.get("claim"), "invalid_citation") for i in issues if i.get("type") == "invalid_citation"}
        for c in claims:
            for bad in c.get("invalid_citations", []):
                if (c["index"], "invalid_citation") not in reported:
                    issues.append({"claim": c["index"], "type": "invalid_citation",
                                   "explanation": f"[{bad['cited']}] does not exist in the extracted evidence.",
                                   "fix": f"Cite an existing item, e.g. {', '.join(bad['closest_valid_ids']) or 'the correct evidence'}",
                                   "source": "tool"})
        if verdict is None:
            status = "JUDGE_ERROR" if not issues else "FAIL"
        else:
            status = "FAIL" if issues else "PASS"
        text = {c["index"]: c["text"] for c in claims}
        return {
            "query_id": query_id,
            "status": status,
            "issues": [f"Claim {i.get('claim')} ({i.get('type')}): {i.get('explanation', '')} Fix: {i.get('fix', '')}".strip()
                       for i in issues],
            "issue_details": [{**i, "claim_text": text.get(i.get("claim"), "")[:300]} for i in issues],
            "dismissed_flags": (verdict or {}).get("dismissed_flags", []),
            "tool_report": [{k: c.get(k) for k in ("index", "cited_ids", "flags", "invalid_citations",
                                                    "numbers_not_in_cited_evidence", "nli")} for c in claims],
            "tool_calls": trace,
        }

    # ------------------------------------------------------------------ batch (pipeline interface)
    def audit_batch(self, candidate_result: dict, manifest_path: str, queries: list = None) -> dict:
        responses = candidate_result.get("batch_responses", []) or []
        questions = {q.get("query_id"): q.get("question", "") for q in (queries or candidate_result.get("queries") or [])}
        tools = EvidenceTools(manifest_path)
        t0 = time.time()
        # Exact checks first (GPU models, sequential), then the LLM judgements concurrently
        claims = {r.get("query_id"): tools.analyse_answer(r.get("answer", "")) for r in responses}

        def judge(r):
            qid = r.get("query_id")
            try:
                return self.judge_answer(qid, questions.get(qid, ""), r.get("answer", ""), tools, claims[qid])
            except Exception as e:
                from src.utils.llm_client import raise_if_fatal
                raise_if_fatal(e)
                return {"query_id": qid, "status": "JUDGE_ERROR", "issues": [], "error": str(e),
                        "tool_report": [], "tool_calls": []}

        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
            per_query = list(pool.map(judge, responses))

        errors = [p for p in per_query if p["status"] == "JUDGE_ERROR"]
        failed = [p for p in per_query if p["status"] == "FAIL"]
        if failed:
            overall = "FAIL"
        elif errors and len(errors) == len(per_query):
            overall = "AUDIT_ERROR"
        else:
            overall = "PASS"
        feedback = "\n".join(f"- [{p['query_id']}] {issue}" for p in failed for issue in p["issues"])
        print(f"     [Stage 4] Agentic judge: {len(per_query)} answers, {len(failed)} FAIL, "
              f"{len(errors)} judge errors, {sum(len(p.get('tool_calls', [])) for p in per_query)} tool calls, "
              f"{time.time() - t0:.1f}s")
        return {
            "overall_status": overall,
            "judge": "agentic",
            "judge_model": self.model_name,
            "prompt_version": PROMPT_VERSION,
            "per_query_audit": per_query,
            "contradictions_found": [i for p in failed for i, d in zip(p["issues"], p.get("issue_details", []))
                                     if d.get("type") in ("wrong_value", "contradicted")],
            "ungrounded_claims": [i for p in failed for i, d in zip(p["issues"], p.get("issue_details", []))
                                  if d.get("type") in ("invalid_citation", "unsupported", "uncited")],
            "evidence_conflicts": [],
            "feedback_for_agent": feedback,
            "error": f"{len(errors)} answer(s) could not be judged" if errors else None,
        }
