import os
import json
import shutil
import pandas as pd
from typing import Dict, Any

from .text_extractor import TextExtractor
from .table_extractor import TableExtractor
from .image_extractor import ImageExtractor
from .docx_extractor import DocxExtractor

# Bumped whenever extraction logic changes, so manifests from older logic are recognisable
EXTRACTOR_VERSION = "2026-10-08.1"  # F57: one table per caption on multi-table pages

class ModalityExtractorEngine:
    """Main Orchestrator for Stage 1: Modality Extraction."""

    def __init__(self, base_output_dir: str = "data/extracted_modalities"):
        self.base_output_dir = base_output_dir
        os.makedirs(self.base_output_dir, exist_ok=True)

    def process_file(self, file_path: str) -> Dict[str, Any]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Input file not found: {file_path}")

        file_name = os.path.basename(file_path)
        doc_id = os.path.splitext(file_name)[0]
        ext = os.path.splitext(file_name)[1].lower()

        doc_output_dir = os.path.join(self.base_output_dir, doc_id)
        table_output_dir = os.path.join(doc_output_dir, "tables")
        image_output_dir = os.path.join(doc_output_dir, "images")

        # Asset files from an earlier extraction would otherwise linger under stale IDs
        for d in (table_output_dir, image_output_dir):
            shutil.rmtree(d, ignore_errors=True)
        os.makedirs(doc_output_dir, exist_ok=True)

        manifest = {
            "doc_id": doc_id,
            "source_file": file_path,
            "file_type": ext,
            "extractor_version": EXTRACTOR_VERSION,
            "extraction_errors": {},
            "modalities": {
                "text": [],
                "tables": [],
                "images": []
            }
        }

        print(f"[Stage 1] Processing Modalities for: {file_name}")

        if ext == ".pdf":
            # Order matters: tables bound the figure crops, and both (with their captions) are
            # removed from the text modality so each piece of evidence has exactly one modality.
            try:
                manifest["modalities"]["tables"] = TableExtractor.extract_from_pdf(file_path, table_output_dir)
            except Exception as e:
                manifest["extraction_errors"]["tables"] = repr(e)
                print(f"  ⚠️ Table extraction error for {file_name}: {e}")

            table_regions: Dict[int, list] = {}
            for t in manifest["modalities"]["tables"]:
                table_regions.setdefault(t["page"], []).append(t["bbox"])
            try:
                manifest["modalities"]["images"] = ImageExtractor.extract_from_pdf(
                    file_path, image_output_dir, table_regions=table_regions)
            except Exception as e:
                manifest["extraction_errors"]["images"] = repr(e)
                print(f"  ⚠️ Image extraction error for {file_name}: {e}")

            exclude: Dict[int, list] = {}
            for t in manifest["modalities"]["tables"]:
                exclude.setdefault(t["page"], []).append({"bbox": t["bbox"], "kind": "table"})
                if t.get("caption_bbox"):
                    exclude[t["page"]].append({"bbox": t["caption_bbox"], "kind": "caption"})
            for im in manifest["modalities"]["images"]:
                if im.get("bbox"):
                    exclude.setdefault(im["page"], []).append({"bbox": im["bbox"], "kind": "figure"})
                if im.get("caption_bbox"):
                    exclude.setdefault(im["page"], []).append({"bbox": im["caption_bbox"], "kind": "caption"})
            try:
                manifest["modalities"]["text"] = TextExtractor.extract_from_pdf(file_path, exclude_regions=exclude)
            except Exception as e:
                manifest["extraction_errors"]["text"] = repr(e)
                print(f"  ⚠️ Text extraction error for {file_name}: {e}")

        elif ext == ".docx":
            try:
                docx_results = DocxExtractor.extract_from_docx(file_path, table_output_dir, image_output_dir)
                manifest["modalities"]["text"] = docx_results["text"]
                manifest["modalities"]["tables"] = docx_results["tables"]
                manifest["modalities"]["images"] = docx_results["images"]
            except Exception as e:
                manifest["extraction_errors"]["docx"] = repr(e)
                print(f"  ⚠️ DOCX extraction error for {file_name}: {e}")

        elif ext == ".csv":
            df = pd.read_csv(file_path)
            table_id = "csv_table_1"
            os.makedirs(table_output_dir, exist_ok=True)
            csv_path = os.path.join(table_output_dir, f"{table_id}.csv")
            df.to_csv(csv_path, index=False)

            manifest["modalities"]["tables"].append({
                "id": table_id,
                "csv_path": csv_path,
                "markdown": df.to_markdown(index=False, disable_numparse=True),
                "row_count": len(df),
                "col_count": len(df.columns),
                "doubtful": False,
                "doubt_reasons": [],
                "source_modality": "table"
            })

        manifest_path = os.path.join(doc_output_dir, "extracted_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        print(f"Extracted: {len(manifest['modalities']['text'])} Text block(s), "
              f"{len(manifest['modalities']['tables'])} Table(s), "
              f"{len(manifest['modalities']['images'])} Image(s).")
        print(f"Manifest saved to: {manifest_path}\n")

        return manifest

if __name__ == "__main__":
    engine = ModalityExtractorEngine()
