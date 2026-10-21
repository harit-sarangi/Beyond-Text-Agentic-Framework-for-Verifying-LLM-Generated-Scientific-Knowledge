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
    (tmp_path / "a.png").write_bytes(b"png a")
    (tmp_path / "b.png").write_bytes(b"png b")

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


def _manifest(tmp_path, images):
    path = tmp_path / "extracted_manifest.json"
    path.write_text(json.dumps({"doc_id": "d", "modalities": {"text": [], "tables": [], "images": images}}),
                    encoding="utf-8")
    return path


def test_windows_paths_are_found(tmp_path):
    """F76: a manifest extracted on Windows stores backslashes; on Linux the figure must still be found."""
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "img_p1_1.png").write_bytes(b"png")
    path = _manifest(tmp_path, [{"id": "img_p1_1", "caption": "Figure 1: A.",
                                 "image_path": "data\extracted_modalities\d\images\img_p1_1.png"}])
    parser = FakeParser()
    counts = enrich_manifest_figures(str(path), parser=parser)
    assert counts["described"] == 1 and parser.calls == 1
    img = json.loads(path.read_text(encoding="utf-8"))["modalities"]["images"][0]
    import os
    used = img["parsed_vision"]["key_trend"].replace("described ", "", 1)
    assert img["parsed_vision"]["figure_type"] == "bar_chart" and os.path.exists(used)   # a real, readable path


def test_file_not_found_placeholder_is_described_again(tmp_path):
    """Runs before the F76 fix stored a "File not found" placeholder; it is not a description."""
    (tmp_path / "a.png").write_bytes(b"png")
    path = _manifest(tmp_path, [{"id": "img_p1_1", "image_path": "a.png", "caption": "Figure 1: A.",
                                 "parsed_vision": {"figure_type": "unknown", "chart_labels": [],
                                                   "key_trend": "File not found", "numerical_data": []}}])
    parser = FakeParser()
    counts = enrich_manifest_figures(str(path), parser=parser)
    assert counts == {"figures": 1, "described": 1, "skipped": 0, "failed": 0} and parser.calls == 1


def test_missing_image_is_a_failure_not_a_description(tmp_path):
    """A figure whose image cannot be found gets no parsed_vision (consumers would read it as evidence
    text), is counted as failed and is tried again on the next run."""
    path = _manifest(tmp_path, [{"id": "img_p1_1", "image_path": "missing.png", "caption": "Figure 1: A."}])
    parser = FakeParser()
    counts = enrich_manifest_figures(str(path), parser=parser)
    assert counts["failed"] == 1 and counts["described"] == 0 and parser.calls == 0
    img = json.loads(path.read_text(encoding="utf-8"))["modalities"]["images"][0]
    assert "parsed_vision" not in img and "not found" in img["parsed_vision_error"]
    (tmp_path / "missing.png").write_bytes(b"png")              # the image appears: described next time
    counts = enrich_manifest_figures(str(path), parser=parser)
    assert counts["described"] == 1 and parser.calls == 1
    img = json.loads(path.read_text(encoding="utf-8"))["modalities"]["images"][0]
    assert "parsed_vision_error" not in img
