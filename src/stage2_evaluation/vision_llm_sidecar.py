import os
import json
import base64
from openai import OpenAI

class VisionSidecarParser:
    """Generates structured sidecar summaries for figures with sparse captions."""

    def __init__(self, model_name: str = "google/gemini-2.0-flash-001"):
        api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL") or "https://openrouter.ai/api/v1"
        self.model_name = model_name
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=60.0,
            default_headers={
                "HTTP-Referer": "https://github.com/academic-research",
                "X-Title": "MultiModal-Vision-Sidecar"
            }
        )

    def parse_figure(self, image_path: str, existing_caption: str = "") -> dict:
        if not os.path.exists(image_path):
            return {"figure_type": "unknown", "chart_labels": [], "key_trend": "File not found", "numerical_data": []}

        # Encode image to base64
        with open(image_path, "rb") as f:
            b64_image = base64.b64encode(f.read()).decode("utf-8")

        prompt = (
            "Analyze this scientific figure or chart. Extract structured information in JSON format:\n"
            "{\n"
            '  "figure_type": "bar_chart | line_plot | scatter | architecture_diagram | heatmap | other",\n'
            '  "chart_labels": ["axis labels", "legend keys"],\n'
            '  "key_trend": "1-2 sentence factual summary of the visual trend or architectural flow",\n'
            '  "numerical_data": ["explicit numerical values, percentages, or metrics shown visually"]\n'
            "}\n"
            f"Existing Caption context: {existing_caption}"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}
                            }
                        ]
                    }
                ],
                response_format={"type": "json_object"},
                temperature=0.0
            )
            raw = response.choices[0].message.content or "{}"
            clean = raw.strip().replace("```json", "").replace("```", "").strip()
            return json.loads(clean)
        except Exception as e:
            return {
                "figure_type": "parse_error",
                "chart_labels": [],
                "key_trend": f"Vision extraction failed: {e}",
                "numerical_data": []
            }