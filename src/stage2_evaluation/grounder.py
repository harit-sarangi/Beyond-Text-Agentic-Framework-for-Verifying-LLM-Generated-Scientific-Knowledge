import os
import re
import json

def _verbalize_figure(parsed: dict) -> str:
    """Turns a vision-model figure description into evidence text."""
    if not isinstance(parsed, dict):
        return str(parsed)
    parts = []
    if parsed.get("figure_type"):
        parts.append(f"Figure type: {parsed['figure_type']}.")
    if parsed.get("key_trend"):
        parts.append(str(parsed["key_trend"]))
    if parsed.get("chart_labels"):
        parts.append("Labels: " + ", ".join(map(str, parsed["chart_labels"])) + ".")
    if parsed.get("numerical_data"):
        parts.append("Values shown: " + "; ".join(map(str, parsed["numerical_data"])) + ".")
    return " ".join(parts)


class SpatialGrounder:
    """Resolves provenance tags to physical coordinates stored in extracted_manifest.json."""

    @staticmethod
    def _resolve_asset_path(raw_path: str, manifest_dir: str) -> str:
        """Resolves asset file paths robustly, handling relative paths, project-root paths, and duplicate prefixes."""
        if not raw_path:
            return None
        clean = raw_path.replace("\\", "/")
        # 1. Absolute and exists
        if os.path.isabs(clean) and os.path.exists(clean):
            return os.path.normpath(clean)
        # 2. Exists relative to CWD (e.g. data/extracted_modalities/...)
        if os.path.exists(clean):
            return os.path.abspath(clean)
        # 3. Exists relative to manifest_dir (e.g. images/img_xxx.png)
        cand_manifest = os.path.join(manifest_dir, clean)
        if os.path.exists(cand_manifest):
            return os.path.abspath(cand_manifest)
        # 4. Check subdirectories under manifest_dir (images/ or tables/)
        base_name = os.path.basename(clean)
        for sub in ("images", "tables"):
            cand_sub = os.path.join(manifest_dir, sub, base_name)
            if os.path.exists(cand_sub):
                return os.path.abspath(cand_sub)
        # 5. Handle duplicate path prefix (e.g. data/extracted_modalities/.../data/extracted_modalities/...)
        parts = clean.split("/")
        for i in range(1, len(parts)):
            sub_path = "/".join(parts[i:])
            if os.path.exists(sub_path):
                return os.path.abspath(sub_path)
            cand_from_m = os.path.join(manifest_dir, sub_path)
            if os.path.exists(cand_from_m):
                return os.path.abspath(cand_from_m)
        # Fallback to normalized manifest candidate
        return os.path.normpath(cand_manifest)

    def __init__(self, manifest_path: str):
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        manifest_dir = os.path.dirname(manifest_path)
        self.asset_index = {}

        section_to_modality = {"text": "text", "tables": "table", "images": "image"}
        for mod_type, assets in self.manifest.get("modalities", {}).items():
            for a in assets:
                bbox = a.get("bbox")
                has_location = bool(bbox) and len(bbox) == 4 and (bbox[2] - bbox[0]) > 0 and (bbox[3] - bbox[1]) > 0
                if not has_location:
                    bbox = [0.0, 0.0, 0.0, 0.0]

                raw_path = a.get("path") or a.get("image_path") or a.get("csv_path")
                full_asset_path = self._resolve_asset_path(raw_path, manifest_dir)

                modality = section_to_modality.get(mod_type) or (
                    "table" if "tbl" in a["id"] else ("image" if "img" in a["id"] else "text")
                )
                # Figures are evidence through their caption plus, if available, a vision-model description
                raw_content = a.get("markdown") or a.get("content") or a.get("caption", "")
                if modality == "image" and a.get("parsed_vision"):
                    raw_content = (a.get("caption", "") + "\n" + _verbalize_figure(a["parsed_vision"])).strip()

                self.asset_index[a["id"]] = {
                    "modality": modality,
                    "page": a.get("page", 1),
                    "bbox": bbox,
                    "has_location": has_location,
                    "file_path": full_asset_path,
                    "raw_content": raw_content,
                    "caption": a.get("caption", "")
                }

    @staticmethod
    def _parse_bracket_content(content: str) -> list[str]:
        """Parse comma, semicolon, slash, and range-separated asset IDs inside a bracket."""
        raw_tokens = re.split(r"[,;/\s]+", content)
        expanded = []

        for tok in raw_tokens:
            tok = tok.strip()
            if not tok:
                continue

            # Full tag ranges: txt_p8_b94-txt_p8_b120 or docx_txt_p1_b10-docx_txt_p1_b20
            full_range = re.match(r"^((?:docx_)?txt_p\d+_b)(\d+)\s*[-–—]\s*(?:docx_)?txt_p\d+_b(\d+)$", tok)
            if full_range:
                prefix = full_range.group(1)
                start_idx = int(full_range.group(2))
                end_idx = int(full_range.group(3))
                if start_idx <= end_idx and (end_idx - start_idx) <= 50:
                    for idx in range(start_idx, end_idx + 1):
                        expanded.append(f"{prefix}{idx}")
                    continue

            # Abbreviated block ranges: txt_p1_b15-b16 or docx_txt_p1_b15-b16
            abbr_range = re.match(r"^((?:docx_)?txt_p\d+_b)(\d+)\s*[-–—]\s*(?:b)?(\d+)$", tok)
            if abbr_range:
                prefix = abbr_range.group(1)
                start_idx = int(abbr_range.group(2))
                end_idx = int(abbr_range.group(3))
                if start_idx <= end_idx and (end_idx - start_idx) <= 50:
                    for idx in range(start_idx, end_idx + 1):
                        expanded.append(f"{prefix}{idx}")
                    continue

            # Single asset ID starting with tbl_, img_, txt_, or docx_txt_
            if re.match(r"^(tbl_|img_|(?:docx_)?txt_)", tok):
                clean_tok = re.sub(r"[^\w\.\-].*$", "", tok)
                if clean_tok:
                    expanded.append(clean_tok)

        return expanded

    def resolve_citations(self, text: str) -> list[dict]:
        """Resolves provenance tags to physical coordinates stored in extracted_manifest.json.
        
        Supports single tags [tbl_p1_1], comma/semicolon lists [txt_p1_b1, txt_p1_b2],
        and block ranges [txt_p1_b15-b16] or [txt_p8_b94–txt_p8_b120].
        """
        # Find all brackets containing at least one asset prefix (including docx_txt_)
        bracket_matches = re.findall(r"\[([^\]]*(?:tbl_|img_|(?:docx_)?txt_)[^\]]*)\]", text)
        resolved = []

        for bracket in bracket_matches:
            tags = self._parse_bracket_content(bracket)
            for tag in tags:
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
                        "has_location": info["has_location"],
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
                        "has_location": False,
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
                "located_citations": 0,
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
            # Grounded citations that also resolve to a page region (bbox); text, tables and figures
            "located_citations": sum(1 for g in grounded if g.get("has_location")),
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

        expected = (expected_source or "text").lower().strip()
        
        # Normalize composite labels like 'text-table' into atomic set {'text', 'table'}
        def _split_modality_labels(labels: list[str]) -> set[str]:
            atoms = set()
            for label in labels:
                atoms.update(label.lower().replace("_", "-").split("-"))
            return atoms
        
        expected_atoms = _split_modality_labels([expected])
        cited_atoms = _split_modality_labels(cited_modalities)
        
        # Lenient match: at least one expected modality cited.
        # Strict coverage: every expected modality cited (e.g. both text and table for 'text-table').
        # An answer without grounded citations matches nothing.
        if expected in ("multi", "multimodal", "any"):
            modality_match = len(cited_modalities) >= 1
            modality_coverage = modality_match
        else:
            modality_match = bool(expected_atoms & cited_atoms)  # set intersection
            modality_coverage = bool(cited_atoms) and expected_atoms <= cited_atoms

        # Asset-level matching if real physical assets are specified
        expected_assets = expected_assets or []
        # Exclude synthetic section tags (e.g., 'section_11') from external benchmarks like Vectara
        physical_expected = [
            ea for ea in expected_assets 
            if not ea.lower().startswith("section_") and any(m in ea.lower() for m in ("tbl", "img", "txt"))
        ]
        
        asset_match = True
        if physical_expected:
            asset_match = any(
                any(ea.lower() in ca.lower() for ca in cited_assets)
                for ea in physical_expected
            )

        if not cited_modalities:
            status = "NO_CITATIONS"
        else:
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
            "modality_coverage": modality_coverage,
            "asset_match": asset_match,
            "status": status,
            "explanation": explanation
        }