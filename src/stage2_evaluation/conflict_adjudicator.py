"""
LLM adjudicator for CMCI v2.1: confirms or rejects cross-modal conflict candidates
proposed by the NLI step.

Definition of a conflict used throughout the thesis:
    Two pieces of evidence conflict about a claim when they make incompatible statements
    about the SAME quantity, entity or relation under the SAME condition/setting
    (e.g. text: "latency stays below 1 ms under high load"; figure: "latency reaches 58 ms
    under high load").
Not a conflict:
    - scope or setting differences (different time window, dataset, configuration, figure)
    - one piece simply not mentioning the detail (coverage difference)
    - rounding / formatting differences of the same value
"""
import json

from config import config
from src.utils.cost_tracker import tracker
from src.utils.json_parser import safe_parse_llm_json
from src.utils.llm_cache import LLMCache

PROMPT_VERSION = "cmci-adjudicator-v1"
# v2 (Oct 17, F68): derived values are not conflicts. The remaining false alarms on real papers were
# differences, relative gains and averages stated in the text but not literally in the table.
PROMPT_VERSION_DERIVED = "cmci-adjudicator-v2"
DERIVED_RULE = (
    "- A value in one piece that is DERIVED from values in the other (a difference such as 'improves by "
    "2.7 points', a relative change, a ratio, a sum or an average) is NOT a conflict just because the "
    "derived number is not printed in the other piece. It is a CONFLICT only if the arithmetic clearly "
    "does not hold (e.g. 'improves by 10 points' when the cited values differ by 2).\n")
VERDICTS = ("CONFLICT", "SCOPE_DIFFERENCE", "NOT_ADDRESSED", "CONSISTENT")

SYSTEM_PROMPT = (
    "You are a careful scientific reviewer. You receive a CLAIM and two pieces of EVIDENCE from "
    "the same paper, each from a different modality (text, table, or figure description).\n"
    "Decide whether the two pieces of evidence CONFLICT with each other about the claim.\n\n"
    "Definitions:\n"
    "- CONFLICT: both pieces refer to the SAME quantity, entity or relation under the SAME condition "
    "or setting, and make incompatible statements (different values beyond rounding, opposite trends, "
    "different winners).\n"
    "- SCOPE_DIFFERENCE: they talk about different settings, conditions, subsets, time windows, "
    "experiments or figures, so their statements are compatible.\n"
    "- NOT_ADDRESSED: at least one piece does not state anything about the claim's content "
    "(e.g. a short caption without the details).\n"
    "- CONSISTENT: they state compatible things about the claim.\n"
    "Only answer CONFLICT if you can point to the two incompatible statements.\n\n"
    'Respond ONLY with JSON: {"verdict": "CONFLICT|SCOPE_DIFFERENCE|NOT_ADDRESSED|CONSISTENT", '
    '"statement_a": "quoted statement from A or empty", "statement_b": "quoted statement from B or empty", '
    '"rationale": "one sentence"}'
)


class ConflictAdjudicator:
    """LLM judge for CMCI v2.1 candidate conflicts (deterministic, cached, cost-tracked)."""

    def __init__(self, model_name: str = None, client=None, derived_rule: bool = True):
        """derived_rule: v2 prompt (derived values are not conflicts, F68); False = v1 as validated before."""
        self.derived_rule = derived_rule
        self.prompt_version = PROMPT_VERSION_DERIVED if derived_rule else PROMPT_VERSION
        self.system_prompt = SYSTEM_PROMPT.replace("Only answer CONFLICT if", DERIVED_RULE + "Only answer CONFLICT if") \
            if derived_rule else SYSTEM_PROMPT
        self.model_name = model_name or config.evaluation.cmci_judge_model
        self._client = client
        self.cache = LLMCache()

    @property
    def client(self):
        if self._client is None:
            from src.utils.llm_client import LLMClientFactory
            self._client = LLMClientFactory.create(timeout=60.0)
        return self._client

    def adjudicate(self, claim: str, modality_a: str, evidence_a: str, modality_b: str, evidence_b: str) -> dict:
        user = (
            f"CLAIM:\n{claim}\n\n"
            f"EVIDENCE A ({modality_a}):\n{evidence_a[:2000]}\n\n"
            f"EVIDENCE B ({modality_b}):\n{evidence_b[:2000]}"
        )
        payload = {
            "model": self.model_name,
            "messages": [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": user}],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
            # Reasoning models spend completion tokens on thinking first: cap the thinking and
            # leave room for the JSON (with 400 tokens the reply was cut after the verdict).
            "max_tokens": 2048,
            "extra_body": {"reasoning": {"max_tokens": 1024}},
        }
        key = json.dumps({"prompt_version": self.prompt_version, **payload}, sort_keys=True)
        cached = self.cache.get(key)
        if cached:
            result = json.loads(cached)
            if result.get("usage"):
                tracker.log_call(self.model_name, result["usage"], stage_name="Stage 2 CMCI Adjudication", cached=True)
            return result

        try:
            response = self.client.chat.completions.create(**payload)
            tracker.log_call(self.model_name, response.usage, stage_name="Stage 2 CMCI Adjudication")
            if getattr(response.choices[0], "finish_reason", None) == "length":
                # Truncated reply: not a verdict, not cached (a later run retries)
                return {"verdict": "ERROR", "rationale": "reply truncated at max_tokens", "model": self.model_name}
            parsed = safe_parse_llm_json(response.choices[0].message.content or "{}")
            verdict = str(parsed.get("verdict", "")).upper().strip() if isinstance(parsed, dict) else ""
            if verdict not in VERDICTS:
                return {"verdict": "ERROR", "rationale": f"Unparseable verdict: {parsed}", "model": self.model_name}
            result = {
                "verdict": verdict,
                "statement_a": parsed.get("statement_a", ""),
                "statement_b": parsed.get("statement_b", ""),
                "rationale": parsed.get("rationale", ""),
                "model": self.model_name,
                "prompt_version": self.prompt_version,
            }
            if getattr(response, "usage", None):
                result["usage"] = {
                    "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                    "completion_tokens": getattr(response.usage, "completion_tokens", 0),
                    "total_tokens": getattr(response.usage, "total_tokens", 0),
                }
            self.cache.set(key, json.dumps(result))
            return result
        except Exception as e:
            from src.utils.llm_client import raise_if_fatal
            raise_if_fatal(e)
            # Not cached, so a later run retries
            return {"verdict": "ERROR", "rationale": str(e), "model": self.model_name}
