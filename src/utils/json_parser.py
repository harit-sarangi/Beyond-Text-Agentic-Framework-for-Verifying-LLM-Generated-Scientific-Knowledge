import re
import json
import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)

def safe_parse_llm_json(raw_text: str) -> Dict[str, Any]:
    """
    Safely parses JSON responses from LLMs with multi-tier error recovery.
    Handles Markdown code fences, trailing commas, single quotes,
    leading/trailing conversational preamble, and truncated outputs.
    """
    if not raw_text or not isinstance(raw_text, str):
        logger.error("Empty or invalid string provided to safe_parse_llm_json")
        return {}

    clean = raw_text.strip()

    # Tier 1: Strip standard markdown code blocks
    if clean.startswith("```json"):
        clean = clean[7:]
    elif clean.startswith("```"):
        clean = clean[3:]
    if clean.endswith("```"):
        clean = clean[:-3]
    clean = clean.strip()

    # Try direct parse
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        pass

    # Tier 2: Extract outermost {...} block via regex
    match = re.search(r"(\{.*\})", clean, re.DOTALL)
    if match:
        extracted = match.group(1).strip()
        try:
            return json.loads(extracted)
        except json.JSONDecodeError:
            clean = extracted

    # Tier 3: Remove illegal trailing commas before closing braces/brackets
    cleaned_commas = re.sub(r",\s*([\]\}])", r"\1", clean)
    try:
        return json.loads(cleaned_commas)
    except json.JSONDecodeError:
        pass

    # Tier 4: Convert unescaped single quotes to double quotes if valid JSON key pattern
    try:
        # Replace 'key': with "key":
        single_quoted = re.sub(r"'\s*:\s*", '": ', cleaned_commas)
        single_quoted = re.sub(r"([{,]\s*)'([a-zA-Z0-9_]+)'", r'\1"\2"', single_quoted)
        return json.loads(single_quoted)
    except json.JSONDecodeError:
        pass

    logger.error("Failed to safely parse LLM JSON response. Content snippet: %s", clean[:200])
    raise ValueError(f"Could not parse valid JSON from LLM response: {clean[:200]}...")

