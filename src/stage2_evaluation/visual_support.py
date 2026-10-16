"""
Visual support check for faithfulness (finding F64): a claim that cites a figure or table and is
not supported by that item's TEXT (NLI, numbers) is checked against the item's original IMAGE.

Why: agents can now read values off figure/table images. The text of a figure (its description)
or table (the extracted Markdown) may not contain such a value, so a text-only metric counts a
correctly seen value as unsupported. The checker looks at the image and answers SUPPORTED,
CONTRADICTED or NOT_SHOWN.

The model is independent of the pipeline (default: the DocBench answer judge, gpt-4o; reasoner
GLM and judge Gemini come from other companies), so the metric does not grade the judge's own
reading. Cached and cost-tracked ("Stage 2 Visual Support"); evaluation cost, not system cost.
"""
import hashlib
import json

from src.utils.cost_tracker import tracker
from src.utils.json_parser import safe_parse_llm_json
from src.utils.llm_cache import LLMCache

PROMPT_VERSION = "visual-support-v1"
STAGE = "Stage 2 Visual Support"
VERDICTS = ("SUPPORTED", "CONTRADICTED", "NOT_SHOWN")

PROMPT = (
    "You check a claim against an image from a scientific paper (a figure or a table).\n"
    "SUPPORTED: the image shows what the claim states (values, labels, trends; rounding is fine).\n"
    "CONTRADICTED: the image shows something incompatible with the claim (a different value, the "
    "opposite trend, a different winner).\n"
    "NOT_SHOWN: the image does not show the claim's content.\n"
    'Respond ONLY with JSON: {{"verdict": "SUPPORTED|CONTRADICTED|NOT_SHOWN", "seen": "what the image shows, '
    'one sentence"}}\n\nCLAIM: {claim}'
)


class VisualSupportChecker:
    def __init__(self, model_name: str = None, client=None):
        from config import config
        self.model_name = model_name or config.evaluation.visual_support_model
        self._client = client
        self.cache = LLMCache()

    @property
    def client(self):
        if self._client is None:
            from src.utils.llm_client import LLMClientFactory
            self._client = LLMClientFactory.create(timeout=120.0)
        return self._client

    def check(self, claim: str, png: bytes, query_id: str = None) -> dict:
        """{"verdict": SUPPORTED|CONTRADICTED|NOT_SHOWN, "seen": ...} or {"verdict": None, "error": ...}."""
        from src.utils.vision import image_part
        text = PROMPT.format(claim=claim[:1000])
        key = json.dumps({"v": PROMPT_VERSION, "model": self.model_name, "image": hashlib.sha256(png).hexdigest(),
                          "prompt": text}, sort_keys=True)
        hit = self.cache.get(key)
        if hit:
            out = json.loads(hit)
            if out.get("usage"):
                tracker.log_call(self.model_name, out["usage"], stage_name=STAGE, query_id=query_id, cached=True)
            return out
        try:
            r = self.client.chat.completions.create(
                model=self.model_name, temperature=0.0, max_tokens=1500,
                extra_body={"reasoning": {"max_tokens": 600}},
                messages=[{"role": "user", "content": [{"type": "text", "text": text}, image_part(png)]}])
        except Exception as e:
            from src.utils.llm_client import raise_if_fatal
            raise_if_fatal(e)
            return {"verdict": None, "error": f"visual support call failed: {e}"}
        tracker.log_call(self.model_name, r.usage, stage_name=STAGE, query_id=query_id)
        parsed = safe_parse_llm_json(r.choices[0].message.content or "")
        verdict = str(parsed.get("verdict", "")).upper() if isinstance(parsed, dict) else ""
        out = {"verdict": verdict if verdict in VERDICTS else None,
               "seen": (parsed.get("seen", "") if isinstance(parsed, dict) else "")[:300]}
        if getattr(r, "usage", None):
            out["usage"] = {k: getattr(r.usage, k, 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
            if isinstance(getattr(r.usage, "cost", None), (int, float)):
                out["usage"]["cost"] = r.usage.cost
        if out["verdict"]:
            self.cache.set(key, json.dumps(out))
        return out
