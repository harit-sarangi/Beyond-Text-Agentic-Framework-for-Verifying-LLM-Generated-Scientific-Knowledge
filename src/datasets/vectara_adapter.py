import os
import json
import logging
import urllib.request
import argparse
from typing import Dict, List, Any, Optional
from collections import defaultdict

logger = logging.getLogger(__name__)

HF_VECTARA_BASE_URL = "https://huggingface.co/datasets/vectara/open_ragbench/raw/main/pdf/arxiv/"

class VectaraAdapter:
    """
    Adapter for the Vectara open_ragbench (arXiv) dataset.
    Downloads metadata, extracts queries & author golden answers,
    maps relevance labels, and downloads PDFs for stress-testing.
    """

    def __init__(self, cache_dir: str = "data/vectara/cache"):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        self.queries: Dict[str, Any] = {}
        self.answers: Dict[str, str] = {}
        self.qrels: Dict[str, Any] = {}
        self.pdf_urls: Dict[str, str] = {}

    def fetch_file(self, filename: str, force_download: bool = False) -> str:
        """Downloads a metadata file from Hugging Face if not cached."""
        local_path = os.path.join(self.cache_dir, filename)
        if os.path.exists(local_path) and not force_download:
            return local_path

        url = HF_VECTARA_BASE_URL + filename
        logger.info("Downloading %s from Hugging Face...", filename)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read()
            with open(local_path, "wb") as f:
                f.write(content)
        logger.info("Saved %s to %s", filename, local_path)
        return local_path

    def load_metadata(self, force_download: bool = False):
        """Loads queries, answers, qrels, and pdf_urls into memory."""
        for name in ["queries.json", "answers.json", "qrels.json", "pdf_urls.json"]:
            path = self.fetch_file(name, force_download=force_download)
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if name == "queries.json":
                    self.queries = data
                elif name == "answers.json":
                    self.answers = data
                elif name == "qrels.json":
                    self.qrels = data
                elif name == "pdf_urls.json":
                    self.pdf_urls = data
        logger.info(
            "Loaded Vectara metadata: %d queries, %d answers, %d qrels, %d pdf_urls",
            len(self.queries), len(self.answers), len(self.qrels), len(self.pdf_urls)
        )

    def get_document_query_map(self) -> Dict[str, List[str]]:
        """Groups query IDs by document ID based on qrels."""
        doc_map = defaultdict(list)
        for qid, rel in self.qrels.items():
            doc_id = rel.get("doc_id")
            if doc_id:
                doc_map[doc_id].append(qid)
        return dict(doc_map)

    def get_multimodal_documents(self, min_queries: int = 5) -> List[Dict[str, Any]]:
        """
        Ranks documents by multimodal density (presence of table and image queries).
        Returns a list of dicts with doc_id, query_count, and modality breakdown.
        """
        if not self.qrels:
            self.load_metadata()

        doc_queries = self.get_document_query_map()
        ranked = []

        for doc_id, qids in doc_queries.items():
            if len(qids) < min_queries:
                continue
            
            modalities = defaultdict(int)
            for qid in qids:
                q_info = self.queries.get(qid, {})
                src = q_info.get("source", "text").lower()
                if "table" in src:
                    modalities["table"] += 1
                elif "image" in src:
                    modalities["image"] += 1
                else:
                    modalities["text"] += 1

            multimodal_score = modalities["table"] * 2 + modalities["image"] * 2 + modalities["text"]
            ranked.append({
                "doc_id": doc_id,
                "total_queries": len(qids),
                "modalities": dict(modalities),
                "multimodal_score": multimodal_score,
                "pdf_url": self.pdf_urls.get(doc_id)
            })

        ranked.sort(key=lambda x: x["multimodal_score"], reverse=True)
        return ranked

    def download_paper_pdf(self, doc_id: str, output_dir: str = "data/raw_inputs/vectara") -> Optional[str]:
        """Downloads the source PDF paper from arXiv."""
        if not self.pdf_urls:
            self.load_metadata()

        url = self.pdf_urls.get(doc_id)
        if not url:
            # Fallback to standard arxiv url pattern
            url = f"https://arxiv.org/pdf/{doc_id}.pdf"

        os.makedirs(output_dir, exist_ok=True)
        target_path = os.path.join(output_dir, f"{doc_id}.pdf")
        if os.path.exists(target_path) and os.path.getsize(target_path) > 1000:
            logger.info("PDF %s already exists at %s", doc_id, target_path)
            return target_path

        logger.info("Downloading PDF for %s from %s...", doc_id, url)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                pdf_data = resp.read()
                with open(target_path, "wb") as f:
                    f.write(pdf_data)
            logger.info("Downloaded %s (%d bytes)", target_path, len(pdf_data))
            return target_path
        except Exception as e:
            logger.error("Failed downloading PDF for %s: %s", doc_id, e)
            return None

    def export_benchmark_queries(
        self,
        doc_ids: Optional[List[str]] = None,
        output_path: str = "data/benchmark_queries_vectara.json"
    ) -> List[Dict[str, Any]]:
        """
        Converts Vectara queries and golden answers into our unified BenchmarkQuery format.
        """
        if not self.queries:
            self.load_metadata()

        doc_queries = self.get_document_query_map()
        selected_docs = set(doc_ids) if doc_ids else set(doc_queries.keys())

        benchmark_items = []
        for doc_id in selected_docs:
            qids = doc_queries.get(doc_id, [])
            for qid in qids:
                q_info = self.queries.get(qid, {})
                ans = self.answers.get(qid, "")
                rel = self.qrels.get(qid, {})

                src = q_info.get("source", "text").lower()
                # Keep composite labels ('text-image', 'text-table-image'); the grounder
                # splits them into atoms for lenient match and strict coverage.
                expected_mod = src.replace("_", "-") or "text"

                benchmark_items.append({
                    "query_id": f"vectara_{qid[:8]}",
                    "doc_id": doc_id,
                    "question": q_info.get("query", ""),
                    "ground_truth": ans,
                    "expected_modality": expected_mod,
                    "expected_assets": [f"section_{rel.get('section_id', 'unknown')}"],
                    "raw_source_type": src,
                    "query_type": q_info.get("type", "abstractive"),
                    # long-form gold answers: similarity scores reward wording, so a correctness judge
                    # decides whether the answer is right (as for DocBench; added Oct 17)
                    "judge_correctness": True,
                    "dataset": "vectara",
                })

        # Merge into an existing question file: questions of other papers are kept (Oct 17 fix: the
        # file was overwritten with the selected papers only, deleting all other Vectara questions)
        written = benchmark_items
        if doc_ids and os.path.exists(output_path):
            try:
                with open(output_path, "r", encoding="utf-8") as f:
                    old = json.load(f)
                if isinstance(old, list):
                    written = [q for q in old if q.get("doc_id") not in selected_docs] + benchmark_items
            except (json.JSONDecodeError, OSError) as e:
                logger.warning("Could not merge into %s (%s); writing the selected papers only", output_path, e)
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(written, f, indent=2)

        logger.info("Exported %d Vectara benchmark queries to %s", len(benchmark_items), output_path)
        return benchmark_items

def main():
    parser = argparse.ArgumentParser(description="Vectara open_ragbench dataset adapter")
    parser.add_argument("--sample", type=int, default=5, help="Number of multimodal papers to sample")
    parser.add_argument("--download-pdfs", action="store_true", help="Download the sampled arXiv PDFs")
    parser.add_argument("--output-queries", type=str, default="data/benchmark_queries_vectara.json", help="Path to output queries JSON")
    parser.add_argument("--pdf-dir", type=str, default="data/raw_inputs/vectara", help="Directory to save downloaded PDFs")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    adapter = VectaraAdapter()
    adapter.load_metadata()

    print(f"\nScanning multimodal papers in Vectara open_ragbench...")
    ranked_docs = adapter.get_multimodal_documents(min_queries=5)
    sample_docs = ranked_docs[:args.sample]

    print(f"\nTop {len(sample_docs)} Multimodal Papers Selected:")
    for idx, d in enumerate(sample_docs, 1):
        print(f"  {idx}. {d['doc_id']} | Total Qs: {d['total_queries']} | Modalities: {d['modalities']}")

    sample_doc_ids = [d["doc_id"] for d in sample_docs]
    queries = adapter.export_benchmark_queries(doc_ids=sample_doc_ids, output_path=args.output_queries)
    print(f"\n[OK] Generated {len(queries)} benchmark queries in {args.output_queries}")

    if args.download_pdfs:
        print(f"\nDownloading {len(sample_doc_ids)} PDFs to {args.pdf_dir}...")
        for doc_id in sample_doc_ids:
            adapter.download_paper_pdf(doc_id, output_dir=args.pdf_dir)
        print("[OK] PDF downloads finished.")

if __name__ == "__main__":
    main()

