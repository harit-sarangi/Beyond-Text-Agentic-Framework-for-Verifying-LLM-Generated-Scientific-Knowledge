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

class ConsistencyAuditor:
    """Stage 4: Multi-Modality Evidence Consistency Auditor with Realistic Verification Thresholds."""

    def __init__(self, model_name: str = None):
        from src.utils.cost_tracker import normalize_model_name
        raw_model = (
            model_name 
            or os.getenv("AUDITOR_LLM_MODEL") 
            or os.getenv("DEFAULT_LLM_MODEL") 
            or "google/gemini-3.8-flash"
        )
        self.model_name = normalize_model_name(raw_model)
        self.cache = LLMCache(per_repeat=True)   # new answers per repeat (E7)
        self.client = LLMClientFactory.create(timeout=120.0)

    def audit(self, candidate_result: dict, manifest_path: str) -> dict:
        """Legacy single-query audit."""
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        query = candidate_result["query"]
        candidate_answer = candidate_result["candidate_answer"]

        auditor_evidence = {
            "tables": [
                {"id": t["id"], "caption": t.get("caption"), "markdown": t.get("markdown")}
                for t in manifest["modalities"].get("tables", [])
            ],
            "figures": [
                {"id": img["id"], "caption": img.get("caption")}
                for img in manifest["modalities"].get("images", [])
            ],
        }

        system_prompt = (
            "You are a Scientific Multi-Modality Consistency Auditor.\n"
            "Your objective is to verify whether the claims and metrics in the candidate answer are FACTUALLY CORRECT and CONSISTENT with the provided evidence.\n\n"
            "CRITICAL AUDIT RULES:\n"
            "1. PASS WHEN ACCURATE: If the metrics and statements cited by the candidate answer match the raw evidence (allowing for standard rounding/formatting), mark status as 'PASS'.\n"
            "2. DO NOT PENALIZE OMISSIONS UNLESS CONTRADICTORY: Representative metrics are valid. Do NOT fail an answer just because it didn't list every possible model or row.\n"
            "3. FAIL ONLY ON CONTRADICTION OR FABRICATION: Only return 'FAIL' if a number is demonstrably incorrect or an asset ID is completely fake.\n\n"
            "OUTPUT JSON SCHEMA:\n"
            "{\n"
            '  "status": "PASS" | "FAIL",\n'
            '  "contradictions_found": ["exact mismatch description if any"],\n'
            '  "ungrounded_claims": ["unsupported claim if any"],\n'
            '  "feedback_for_agent": "Concrete correction instructions if FAIL."\n'
            "}"
        )

        user_content = (
            f"USER QUERY: {query}\n\n"
            f"CANDIDATE ANSWER TO AUDIT:\n{candidate_answer}\n\n"
            f"RELEVANT EVIDENCE TABLES & FIGURES:\n{json.dumps(auditor_evidence, indent=2)}"
        )

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.0
        }

        req_str = json.dumps(payload, sort_keys=True)
        cached_res = self.cache.get(req_str)
        if cached_res:
            return json.loads(cached_res)

        response = self.client.chat.completions.create(**payload)
        tracker.log_call(self.model_name, response.usage, stage_name="Stage 4 Audit")

        raw_content = response.choices[0].message.content or "{}"
        audit_res = safe_parse_llm_json(raw_content)
        self.cache.set(req_str, json.dumps(audit_res))
        return audit_res

    def audit_batch(self, candidate_result: dict, manifest_path: str, queries: list = None) -> dict:
        """Audits all candidate answers across queries in a single LLM pass with auto-retry.
        (`queries` is accepted for interface parity with AgenticJudge and not used.)"""
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        # Gather cited text IDs from candidate answers for targeted text inclusion.
        # Uses the grounder's parser so grouped citations ([txt_a, txt_b]) and ranges
        # ([txt_p1_b15-b16]) are expanded the same way as in Stage 2.
        from src.stage2_evaluation.grounder import SpatialGrounder
        candidate_responses = candidate_result.get("batch_responses", [])
        import re
        cited_text_ids = set()
        for r in candidate_responses:
            ans = r.get("answer", "")
            for bracket in re.findall(r"\[([^\]]*(?:tbl_|img_|(?:docx_)?txt_)[^\]]*)\]", ans):
                for tag in SpatialGrounder._parse_bracket_content(bracket):
                    if "txt_" in tag:
                        cited_text_ids.add(tag)

        # Include all tables, all figures, and cited narrative text (plus up to 40 primary text blocks)
        text_modalities = manifest["modalities"].get("text", [])
        included_texts = []
        for t in text_modalities:
            if t["id"] in cited_text_ids or len(included_texts) < 40:
                included_texts.append({
                    "id": t["id"],
                    "page": t.get("page", 1),
                    "content": t.get("content", "")[:600]
                })

        auditor_evidence = {
            "tables": [
                {"id": t["id"], "caption": t.get("caption"), "markdown": t.get("markdown")}
                for t in manifest["modalities"].get("tables", [])
            ],
            "figures": [
                {"id": img["id"], "caption": img.get("caption"),
                 **({"description": img["parsed_vision"]} if img.get("parsed_vision") else {})}
                for img in manifest["modalities"].get("images", [])
            ],
            "text_blocks": included_texts
        }

        system_prompt = (
            "You are a Scientific Multi-Modality Consistency Auditor.\n"
            "Verify whether claims and metrics in each candidate answer match the provided raw evidence (tables, figures, and text).\n\n"
            "CRITICAL AUDIT RULES:\n"
            "1. PASS WHEN ACCURATE: If metrics match raw tables/figures/text, mark overall_status as 'PASS'.\n"
            "2. MULTIPLE/CONFLICTING EVIDENCE: If different modalities report different values for the same metric "
            "(e.g., text states 85% but table reports 83.2%), document this in 'evidence_conflicts' and do NOT fail "
            "the candidate if it faithfully cited one of the stated values.\n"
            "3. FAIL ONLY ON CONTRADICTION OR FABRICATION: Flag demonstrably incorrect numbers, false metric tags, or non-existent asset IDs.\n"
            "4. PER-QUERY AUDIT: Provide a status ('PASS' or 'FAIL') for each query individually.\n"
            "5. CONCISE REPORTING: In 'issues', provide at most 1 brief sentence if FAIL (leave empty if PASS). In 'feedback_for_agent', summarize top corrections in 2-4 concise bullet points. Do NOT write verbose essays or reproduce evidence tables.\n\n"
            "OUTPUT JSON SCHEMA:\n"
            "{\n"
            '  "overall_status": "PASS" | "FAIL",\n'
            '  "per_query_audit": [\n'
            '    {\n'
            '      "query_id": "query_id",\n'
            '      "status": "PASS" | "FAIL",\n'
            '      "issues": ["any specific errors found in this answer"]\n'
            '    }\n'
            '  ],\n'
            '  "contradictions_found": ["any factual mismatch across answers"],\n'
            '  "evidence_conflicts": [\n'
            '    {\n'
            '      "metric": "description of conflicting metric",\n'
            '      "values": [{"modality": "table/text/image", "source_id": "id", "value": "value"}],\n'
            '      "note": "explanation of difference (e.g., scoping, rounding)"\n'
            '    }\n'
            '  ],\n'
            '  "ungrounded_claims": ["any hallucinated claim or invalid asset ID"],\n'
            '  "feedback_for_agent": "Concrete correction instructions if FAIL."\n'
            "}\n"
        )

        user_content = (
            f"CANDIDATE RESPONSES TO AUDIT:\n{json.dumps(candidate_responses, indent=2)}\n\n"
            f"RAW EVIDENCE (TABLES, FIGURES & TEXT):\n{json.dumps(auditor_evidence, indent=2)}"
        )

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
            "max_tokens": 8192
        }
        # Reasoning models (incl. Gemini "thinking") spend completion tokens on thinking first;
        # cap it so the per-query JSON for a 10-query batch fits (with 3000 tokens, 7/26 audits
        # in run candidate-1 were cut off and every query after the cut-off counted as FAIL).
        payload["extra_body"] = {"reasoning": {"max_tokens": 1500}}

        query_ids = [resp.get("query_id") for resp in candidate_responses if resp.get("query_id")]

        req_str = json.dumps(payload, sort_keys=True)
        cached_res = self.cache.get(req_str)
        if cached_res:
            parsed_cached = json.loads(cached_res)
            # Log usage on cache hit if usage data was recorded
            if isinstance(parsed_cached, dict) and "usage" in parsed_cached:
                tracker.log_call(self.model_name, parsed_cached["usage"], stage_name="Stage 4 Batch Audit", query_ids=query_ids, cached=True)
            return parsed_cached

        print(f"     [Stage 4] Auditing batch responses with {self.model_name}...")
        t_start = time.time()

        try:
            from src.utils.pipeline_runner import pipeline_runner
            pipeline_runner.register_active_client(self.client)
        except Exception:
            pass

        query_ids = [resp.get("query_id") for resp in candidate_result.get("batch_responses", []) if resp.get("query_id")]
        audit_res = None
        try:
            # One retry with a doubled budget if the reply is cut off at max_tokens
            for budget_try in range(2):
                response = None
                # Resilient network retry loop
                for attempt in range(1, 4):
                    try:
                        response = self.client.chat.completions.create(**payload)
                        break
                    except Exception as e:
                        print(f"     ⚠️ Attempt {attempt}/3: Connection error ({e}). Retrying in 3s...")
                        if attempt == 3:
                            raise e
                        time.sleep(3)
                tracker.log_call(self.model_name, response.usage, stage_name="Stage 4 Batch Audit", query_ids=query_ids)
                truncated = getattr(response.choices[0], "finish_reason", None) == "length"
                audit_res = safe_parse_llm_json(response.choices[0].message.content or "{}")
                if not isinstance(audit_res, dict):
                    audit_res = {}
                if not truncated and audit_res.get("overall_status") in ("PASS", "FAIL"):
                    break
                print(f"     ⚠️ [Stage 4] Audit reply incomplete (truncated={truncated}); retrying with a larger budget")
                payload = {**payload, "max_tokens": payload["max_tokens"] * 2}
            else:
                # Still incomplete: an audit error, not a verdict on the answers
                elapsed = time.time() - t_start
                print(f"     [Stage 4] Audit could not be completed in {elapsed:.1f}s")
                return {"overall_status": "AUDIT_ERROR",
                        "feedback_for_agent": "",
                        "error": "auditor reply truncated or without overall_status after retry"}
        finally:
            try:
                pipeline_runner.unregister_active_client(self.client)
            except Exception:
                pass

        elapsed = time.time() - t_start
        print(f"     [Stage 4] Audit completed in {elapsed:.1f}s")
        if hasattr(response, "usage") and response.usage:
            audit_res["usage"] = {
                "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                "completion_tokens": getattr(response.usage, "completion_tokens", 0),
                "total_tokens": getattr(response.usage, "total_tokens", 0)
            }
        # Cached under the original request so the next run reuses this complete audit
        self.cache.set(req_str, json.dumps(audit_res))
        return audit_res