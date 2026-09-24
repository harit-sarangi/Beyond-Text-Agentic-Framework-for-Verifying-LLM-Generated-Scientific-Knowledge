import os
import re
import json

class SpatialGrounder:
    """Resolves provenance tags to physical coordinates stored in extracted_manifest.json."""

    def __init__(self, manifest_path: str):
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        manifest_dir = os.path.dirname(manifest_path)
        self.asset_index = {}

        for mod_type, assets in self.manifest.get("modalities", {}).items():
            for a in assets:
                bbox = a.get("bbox", [0, 0, 0, 0])
                if not bbox or len(bbox) != 4:
                    bbox = [0.0, 0.0, 0.0, 0.0]

                rel_img_path = a.get("path") or a.get("image_path")
                full_img_path = os.path.join(manifest_dir, rel_img_path) if rel_img_path else None

                self.asset_index[a["id"]] = {
                    "modality": "table" if "tbl" in a["id"] else ("image" if "img" in a["id"] else "text"),
                    "page": a.get("page", 1),
                    "bbox": bbox,
                    "file_path": full_img_path,
                    "raw_content": a.get("markdown") or a.get("content") or a.get("caption", ""),
                    "caption": a.get("caption", "")
                }

    def resolve_citations(self, text: str) -> list[dict]:
        tag_matches = re.findall(r"\[(tbl_[^\]]+|img_[^\]]+|txt_[^\]]+)\]", text)
        resolved = []

        for tag in tag_matches:
            info = self.asset_index.get(tag)
            if info:
                b = info["bbox"]
                area = max(0.0, (b[2] - b[0])) * max(0.0, (b[3] - b[1]))
                resolved.append({
                    "asset_id": tag,
                    "modality": info["modality"],
                    "page": info["page"],
                    "bbox": b,
                    "bbox_area": round(area, 2),
                    "file_path": info["file_path"],
                    "raw_content": info["raw_content"],
                    "status": "GROUNDED"
                })
            else:
                resolved.append({
                    "asset_id": tag,
                    "modality": "unknown",
                    "page": None,
                    "bbox": [0, 0, 0, 0],
                    "bbox_area": 0.0,
                    "file_path": None,
                    "raw_content": "",
                    "status": "UNGROUNDED_HALLUCINATION"
                })
        return resolved

    def compute_spatial_precision(self, resolved_citations: list[dict]) -> dict:
        if not resolved_citations:
            return {
                "total_citations": 0,
                "grounded_citations": 0,
                "retrieval_precision": 0.0,
                "modality_breakdown": {"table": 0, "image": 0, "text": 0}
            }

        grounded = [c for c in resolved_citations if c["status"] == "GROUNDED"]
        precision = (len(grounded) / len(resolved_citations)) * 100.0

        breakdown = {"table": 0, "image": 0, "text": 0}
        for g in grounded:
            m = g["modality"]
            if m in breakdown:
                breakdown[m] += 1

        return {
            "total_citations": len(resolved_citations),
            "grounded_citations": len(grounded),
            "retrieval_precision": round(precision, 2),
            "modality_breakdown": breakdown
        }

    def verify_modality_alignment(
        self,
        query_id: str,
        expected_source: str,
        resolved_tags: list[dict],
        expected_assets: list[str] = None
    ) -> dict:
        cited_modalities = sorted(list({c["modality"] for c in resolved_tags if c["status"] == "GROUNDED"}))
        cited_assets = [c["asset_id"] for c in resolved_tags if c["status"] == "GROUNDED"]

        if not cited_modalities:
            cited_modalities = ["text"]

        expected = (expected_source or "text").lower().strip()
        
        # Check if any cited modality matches expected source (e.g., table, image, text, multi)
        if expected in ("multi", "multimodal", "any"):
            modality_match = len(cited_modalities) >= 1
        else:
            modality_match = any(m in expected for m in cited_modalities)

        # Asset-level matching if ground truth assets are specified
        expected_assets = expected_assets or []
        asset_match = True
        if expected_assets:
            asset_match = any(
                any(ea.lower() in ca.lower() for ca in cited_assets)
                for ea in expected_assets
            )

        status = "CORRECT" if (modality_match and asset_match) else "MISMATCH"
        explanation = (
            f"Ground truth source: '{expected}'. LLM cited modalities: {cited_modalities} "
            f"({status}) | Cited Assets: {cited_assets}"
        )

        return {
            "query_id": query_id,
            "expected_source": expected,
            "cited_modalities": cited_modalities,
            "expected_assets": expected_assets,
            "cited_assets": cited_assets,
            "modality_match": modality_match,
            "asset_match": asset_match,
            "status": status,
            "explanation": explanation
        }