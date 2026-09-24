import os
import json
import time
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
        self.model_name = (
            model_name 
            or os.getenv("AUDITOR_LLM_MODEL") 
            or os.getenv("DEFAULT_LLM_MODEL") 
            or "google/gemini-3.8-flash"
        )
        self.cache = LLMCache()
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

    def audit_batch(self, candidate_result: dict, manifest_path: str) -> dict:
        """Audits all candidate answers across queries in a single LLM pass with auto-retry."""
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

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
            "Verify whether claims and metrics in each candidate answer match the provided raw evidence.\n\n"
            "CRITICAL AUDIT RULES:\n"
            "CRITICAL AUDIT RULES:\n"
            "1. PASS WHEN ACCURATE: If metrics match raw tables/figures/text, mark overall_status as 'PASS'.\n"
            "2. MULTIPLE/CONFLICTING EVIDENCE: If different modalities report different values for the same metric "
            "(e.g., text states 85% but table reports 83.2%), document this in 'evidence_conflicts' and do NOT fail "
            "the candidate if it faithfully cited one of the stated values.\n"
            "3. FAIL ONLY ON CONTRADICTION OR FABRICATION: Flag demonstrably incorrect numbers, false metric tags, or non-existent asset IDs.\n"
            "4. PER-QUERY AUDIT: Provide a status ('PASS' or 'FAIL') for each query individually.\n\n"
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
            "}"
        )

        user_content = (
            f"CANDIDATE RESPONSES TO AUDIT:\n{json.dumps(candidate_result.get('batch_responses', []), indent=2)}\n\n"
            f"RAW EVIDENCE TABLES & FIGURES:\n{json.dumps(auditor_evidence, indent=2)}"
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

        print(f"     [Stage 4] Auditing batch responses with {self.model_name}...")
        t_start = time.time()

        # Resilient network retry loop
        response = None
        for attempt in range(1, 4):
            try:
                response = self.client.chat.completions.create(**payload)
                break
            except Exception as e:
                print(f"     ⚠️ Attempt {attempt}/3: Connection error ({e}). Retrying in 3s...")
                if attempt == 3:
                    raise e
                time.sleep(3)

        elapsed = time.time() - t_start
        print(f"     [Stage 4] Audit completed in {elapsed:.1f}s")
        tracker.log_call(self.model_name, response.usage, stage_name="Stage 4 Batch Audit")

        raw_content = response.choices[0].message.content or "{}"
        audit_res = safe_parse_llm_json(raw_content)
        self.cache.set(req_str, json.dumps(audit_res))
        return audit_res