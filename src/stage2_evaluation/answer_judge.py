"""
Reference-based answer correctness judge (LLM, binary), for datasets whose gold answers are short
free-text answers scored by an LLM in their own evaluation (DocBench).

The prompt is the one used by the supervisor's Doc-Agent DocBench evaluation (judge openai/gpt-4o),
so accuracies are comparable with that baseline. Citation brackets are removed from the answer
before judging (the baseline answers have none).
"""
import json
import re

from config import config
from src.utils.cost_tracker import tracker
from src.utils.json_parser import safe_parse_llm_json
from src.utils.llm_cache import LLMCache

PROMPT_VERSION = "docagent-correctness-v1"

SYSTEM_PROMPT = (
    "You are an expert evaluator for document question answering systems.\n\n"
    "Given a question, a ground-truth answer, and a predicted answer, determine whether the predicted "
    "answer is correct.\n\n"
    "Rules:\n"
    "- The predicted answer is CORRECT if it conveys the same essential information as the ground-truth, "
    "even if worded differently.\n"
    "- Minor differences in formatting, units, or phrasing are acceptable if the core content matches.\n"
    "- Numerical answers must be within a reasonable tolerance (±5%) to be considered correct.\n"
    "- If the predicted answer contains the correct information along with additional (non-contradicting) "
    "details, it is CORRECT.\n"
    "- If the predicted answer is partially correct but missing key information, it is INCORRECT.\n"
    "- If the predicted answer contradicts the ground-truth, it is INCORRECT.\n\n"
    "Respond with ONLY a JSON object (no markdown, no code blocks):\n"
    '{"correct": true/false, "confidence": 0.0-1.0, "reasoning": "brief explanation"}'
)
USER_TEMPLATE = ("QUESTION: {question}\n\nGROUND-TRUTH ANSWER: {gold}\n\nPREDICTED ANSWER: {pred}\n\n"
                 "Is the predicted answer correct?")
_CITATION_RE = re.compile(r"\s*\[[^\]]*(?:tbl_|img_|txt_|docx_txt_)[^\]]*\]")


def strip_citations(answer: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", _CITATION_RE.sub("", answer or "")).strip()


class AnswerCorrectnessJudge:
    """Binary correctness vs the gold answer (deterministic, cached, cost-tracked)."""

    def __init__(self, model_name: str = None, client=None):
        self.model_name = model_name or config.evaluation.answer_judge_model
        self._client = client
        self.cache = LLMCache()

    @property
    def client(self):
        if self._client is None:
            from src.utils.llm_client import LLMClientFactory
            self._client = LLMClientFactory.create(timeout=60.0)
        return self._client

    def judge(self, question: str, gold: str, predicted: str) -> dict:
        user = USER_TEMPLATE.format(question=question, gold=gold, pred=strip_citations(predicted))
        payload = {
            "model": self.model_name,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
            "temperature": 0.0,
            "max_tokens": 400,
        }
        key = json.dumps({"prompt_version": PROMPT_VERSION, **payload}, sort_keys=True)
        cached = self.cache.get(key)
        if cached:
            result = json.loads(cached)
            if result.get("usage"):
                tracker.log_call(self.model_name, result["usage"], stage_name="Stage 2 Answer Judge", cached=True)
            return result
        try:
            response = self.client.chat.completions.create(**payload)
            tracker.log_call(self.model_name, response.usage, stage_name="Stage 2 Answer Judge")
            parsed = safe_parse_llm_json(response.choices[0].message.content or "{}")
            correct = parsed.get("correct") if isinstance(parsed, dict) else None
            if isinstance(correct, str):
                correct = correct.strip().lower() == "true"
            if not isinstance(correct, bool):
                return {"correct": None, "error": f"Unparseable verdict: {parsed}", "model": self.model_name}
            result = {"correct": correct, "confidence": parsed.get("confidence"),
                      "reasoning": parsed.get("reasoning", ""), "model": self.model_name,
                      "prompt_version": PROMPT_VERSION}
            if getattr(response, "usage", None):
                result["usage"] = {"prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                                   "completion_tokens": getattr(response.usage, "completion_tokens", 0),
                                   "total_tokens": getattr(response.usage, "total_tokens", 0)}
            self.cache.set(key, json.dumps(result))
            return result
        except Exception as e:
            from src.utils.llm_client import raise_if_fatal
            raise_if_fatal(e)
            # Not cached, so a later run retries
            return {"correct": None, "error": str(e), "model": self.model_name}
