import re
import json
import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)

def safe_parse_llm_json(raw_text: str) -> Dict[str, Any]:
    """
    Safely parses JSON responses from LLMs with multi-tier error recovery.
    Handles Markdown code fences, unescaped newlines/tabs/quotes, trailing commas,
    single quotes, truncated outputs, and partial JSON structures.
    """
    if not raw_text or not isinstance(raw_text, str):
        logger.error("Empty or invalid string provided to safe_parse_llm_json")
        return {}

    clean = raw_text.strip()

    # Tier 1: Strip markdown code blocks anywhere in text
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", clean, re.IGNORECASE)
    if fence_match:
        fenced_content = fence_match.group(1).strip()
        try:
            return json.loads(fenced_content, strict=False)
        except Exception:
            clean = fenced_content

    # Tier 2: Direct parse with strict=False (allows unescaped newlines/control characters)
    try:
        return json.loads(clean, strict=False)
    except Exception:
        pass

    # Tier 3: Industry-standard json_repair library (heals truncated and malformed JSON)
    try:
        import json_repair
        repaired = json_repair.repair_json(clean, return_objects=True)
        if isinstance(repaired, dict):
            return repaired
        elif isinstance(repaired, list):
            return {"responses": repaired}
    except Exception as e_repair:
        logger.debug("json_repair tier failed: %s", e_repair)

    # Tier 4: Extract outermost {...} block via regex
    match = re.search(r"(\{[\s\S]*\})", clean)
    if match:
        extracted = match.group(1).strip()
        try:
            return json.loads(extracted, strict=False)
        except Exception:
            try:
                import json_repair
                repaired = json_repair.repair_json(extracted, return_objects=True)
                if isinstance(repaired, dict):
                    return repaired
                elif isinstance(repaired, list):
                    return {"responses": repaired}
            except Exception:
                clean = extracted

    # Tier 5: Clean trailing commas before closing braces/brackets
    cleaned_commas = re.sub(r",\s*([\]\}])", r"\1", clean)
    try:
        return json.loads(cleaned_commas, strict=False)
    except Exception:
        pass

    # Tier 6: Recover individual query response objects if list was truncated
    try:
        obj_matches = re.findall(r"\{\s*\"query_id\"[\s\S]*?\"answer\"[\s\S]*?\}", clean)
        if obj_matches:
            recovered_responses = []
            for om in obj_matches:
                try:
                    import json_repair
                    recovered_obj = json_repair.repair_json(om, return_objects=True)
                    if isinstance(recovered_obj, dict) and "query_id" in recovered_obj:
                        recovered_responses.append(recovered_obj)
                except Exception:
                    pass
            if recovered_responses:
                logger.warning("Recovered %d query responses from truncated LLM output via regex extraction.", len(recovered_responses))
                return {"responses": recovered_responses}
    except Exception:
        pass

    logger.error("Failed to safely parse LLM JSON response. Content snippet: %s", clean[:200])
    raise ValueError(f"Could not parse valid JSON from LLM response: {clean[:200]}...")
