import os
import json
import base64
import hashlib

from config import config
from src.utils.llm_cache import LLMCache
from src.utils.cost_tracker import tracker
from src.utils.json_parser import safe_parse_llm_json

_MIME_BY_EXT = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp"}

PROMPT_VERSION = "figure-verbalization-v1"


class VisionSidecarParser:
    """Turns a figure image into a structured text description (figure verbalization).

    Results are cached by (model, prompt version, figure identity, caption), so each figure is
    described once and re-runs are free and reproducible. The figure identity is `figure_key`
    when given (source-document hash + page + region: stable across operating systems, whose
    renderers produce slightly different PNG bytes for the same crop, finding F48), else the
    hash of the image bytes.
    """

    def __init__(self, model_name: str = None, client=None):
        self.model_name = model_name or config.llm.vision_model
        self._client = client
        self.cache = LLMCache()

    @property
    def client(self):
        if self._client is None:
            from src.utils.llm_client import LLMClientFactory
            self._client = LLMClientFactory.create(timeout=60.0)
        return self._client

    def parse_figure(self, image_path: str, existing_caption: str = "", figure_key: str = None) -> dict:
        if image_path and not os.path.exists(image_path):
            image_path = image_path.replace("\\", "/")     # stored on Windows, read on Linux (F76)
        if not image_path or not os.path.exists(image_path):
            return {"figure_type": "parse_error", "chart_labels": [], "key_trend": "File not found",
                    "numerical_data": [], "error": "image file not found"}

        with open(image_path, "rb") as f:
            image_bytes = f.read()
        mime = _MIME_BY_EXT.get(os.path.splitext(image_path)[1].lower(), "image/png")

        bytes_key = json.dumps({
            "model": self.model_name,
            "prompt": PROMPT_VERSION,
            "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
            "caption": existing_caption,
        }, sort_keys=True)
        stable_key = json.dumps({
            "model": self.model_name,
            "prompt": PROMPT_VERSION,
            "figure_key": figure_key,
            "caption": existing_caption,
        }, sort_keys=True) if figure_key else None
        cache_key = stable_key or bytes_key
        for key in filter(None, (stable_key, bytes_key)):
            cached = self.cache.get(key)
            if cached:
                if key != cache_key:
                    self.cache.set(cache_key, cached)  # migrate an older byte-keyed entry
                return json.loads(cached)

        prompt = (
            "Analyze this figure from a scientific paper. Describe only what is visibly shown; "
            "do not guess values that are not readable. Return JSON:\n"
            "{\n"
            '  "figure_type": "bar_chart | line_plot | scatter | table_image | architecture_diagram | heatmap | photo | other",\n'
            '  "chart_labels": ["axis labels", "legend keys"],\n'
            '  "key_trend": "1-2 sentence factual summary of the visual trend or depicted structure",\n'
            '  "numerical_data": ["explicit numerical values readable in the figure, with their labels"]\n'
            "}\n"
            f"Caption (context only): {existing_caption}"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(image_bytes).decode('utf-8')}"}},
                    ],
                }],
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            tracker.log_call(self.model_name, response.usage, stage_name="Stage 1 Figure Verbalization")
            parsed = safe_parse_llm_json(response.choices[0].message.content or "{}")
            if not isinstance(parsed, dict):
                parsed = {"key_trend": str(parsed)}
            parsed["model"] = self.model_name
            self.cache.set(cache_key, json.dumps(parsed))
            return parsed
        except Exception as e:
            from src.utils.llm_client import raise_if_fatal
            raise_if_fatal(e)   # key/credit problems stop the run (F60)
            # Not cached, so a later run retries
            return {
                "figure_type": "parse_error",
                "chart_labels": [],
                "key_trend": f"Vision extraction failed: {e}",
                "numerical_data": [],
            }
