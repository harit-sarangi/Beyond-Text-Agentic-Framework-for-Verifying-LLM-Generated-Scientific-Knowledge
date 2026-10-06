import json
from src.stage1_extraction.figure_verbalizer import enrich_manifest_figures


class FakeParser:
    def __init__(self):
        self.calls = 0

    def parse_figure(self, image_path, existing_caption="", figure_key=None):
        self.calls += 1
        return {"figure_type": "bar_chart", "key_trend": f"described {image_path}", "chart_labels": [], "numerical_data": []}


def test_enrich_manifest_figures_describes_once(tmp_path):
    manifest = {"doc_id": "d", "modalities": {"text": [], "tables": [], "images": [
        {"id": "img_p1_1", "image_path": "a.png", "caption": "Figure 1: A."},
        {"id": "img_p2_1", "image_path": "b.png", "caption": "Fallback stream extraction"},
    ]}}
    path = tmp_path / "extracted_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    parser = FakeParser()
    counts = enrich_manifest_figures(str(path), parser=parser)
    assert counts == {"figures": 2, "described": 2, "skipped": 0, "failed": 0}
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["modalities"]["images"][0]["parsed_vision"]["figure_type"] == "bar_chart"

    counts = enrich_manifest_figures(str(path), parser=parser)  # second run: nothing to do
    assert counts["skipped"] == 2 and parser.calls == 2


def test_figure_cache_survives_different_png_bytes(tmp_path):
    """The same PDF figure rendered on Windows and on Linux gives different PNG bytes; with a
    figure_key (document + page + region) the second rendering reuses the first description."""
    from types import SimpleNamespace
    from src.stage2_evaluation.vision_llm_sidecar import VisionSidecarParser

    class MemCache:
        def __init__(self): self.store = {}
        def get(self, k): return self.store.get(k)
        def set(self, k, v): self.store[k] = v

    calls = []
    def create(**payload):
        calls.append(payload)
        msg = SimpleNamespace(content='{"figure_type": "line_plot", "key_trend": "rises"}')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    parser = VisionSidecarParser(model_name="fake/vision", client=client)
    parser.cache = MemCache()

    win, linux = tmp_path / "win.png", tmp_path / "linux.png"
    win.write_bytes(b"PNG bytes as rendered on Windows")
    linux.write_bytes(b"PNG bytes as rendered on Linux")
    key = "dochash:p3:10.0,20.0,300.0,200.0:caption_graphics"
    a = parser.parse_figure(str(win), "Figure 1: X.", figure_key=key)
    b = parser.parse_figure(str(linux), "Figure 1: X.", figure_key=key)
    assert a["key_trend"] == b["key_trend"] == "rises" and len(calls) == 1
