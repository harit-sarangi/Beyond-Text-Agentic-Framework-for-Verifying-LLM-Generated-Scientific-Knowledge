import os
import json
import tempfile
import pytest
from src.datasets.vectara_adapter import VectaraAdapter

def test_vectara_adapter_mapping_and_export():
    with tempfile.TemporaryDirectory() as tmpdir:
        adapter = VectaraAdapter(cache_dir=tmpdir)

        # Populate mock metadata
        adapter.queries = {
            "q1": {"query": "What is the primary methodology?", "type": "abstractive", "source": "text"},
            "q2": {"query": "What are the numerical results in Table 1?", "type": "extractive", "source": "text-table"},
            "q3": {"query": "What trend is shown in Figure 2?", "type": "extractive", "source": "image"}
        }
        adapter.answers = {
            "q1": "The methodology utilizes a dual-encoder transformer.",
            "q2": "Table 1 shows 92.4% accuracy.",
            "q3": "Figure 2 indicates monotonic growth."
        }
        adapter.qrels = {
            "q1": {"doc_id": "paper_alpha", "section_id": 0},
            "q2": {"doc_id": "paper_alpha", "section_id": 3},
            "q3": {"doc_id": "paper_alpha", "section_id": 5}
        }
        adapter.pdf_urls = {
            "paper_alpha": "https://arxiv.org/pdf/paper_alpha.pdf"
        }

        # 1. Test query mapping
        doc_map = adapter.get_document_query_map()
        assert "paper_alpha" in doc_map
        assert len(doc_map["paper_alpha"]) == 3

        # 2. Test multimodal ranking
        ranked = adapter.get_multimodal_documents(min_queries=2)
        assert len(ranked) == 1
        assert ranked[0]["doc_id"] == "paper_alpha"
        assert ranked[0]["modalities"]["table"] == 1
        assert ranked[0]["modalities"]["image"] == 1
        assert ranked[0]["modalities"]["text"] == 1

        # 3. Test export to BenchmarkQuery format
        out_json = os.path.join(tmpdir, "test_queries.json")
        exported = adapter.export_benchmark_queries(doc_ids=["paper_alpha"], output_path=out_json)
        assert len(exported) == 3
        assert os.path.exists(out_json)

        # Verify individual query attributes
        q2_item = next(item for item in exported if item["question"].startswith("What are the numerical"))
        assert q2_item["expected_modality"] == "text-table"  # composite label kept
        assert q2_item["ground_truth"] == "Table 1 shows 92.4% accuracy."
        assert q2_item["doc_id"] == "paper_alpha"

        q3_item = next(item for item in exported if item["question"].startswith("What trend"))
        assert q3_item["expected_modality"] == "image"
        assert q3_item["ground_truth"] == "Figure 2 indicates monotonic growth."



def test_export_keeps_questions_of_other_papers():
    with tempfile.TemporaryDirectory() as tmpdir:
        adapter = VectaraAdapter(cache_dir=tmpdir)
        adapter.queries = {"q1": {"query": "What is shown?", "type": "extractive", "source": "text"}}
        adapter.answers = {"q1": "A result."}
        adapter.qrels = {"q1": {"doc_id": "paper_new", "section_id": 0}}
        out_json = os.path.join(tmpdir, "bank.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump([{"doc_id": "paper_old", "query_id": "vectara_old", "question": "Kept?"},
                       {"doc_id": "paper_new", "query_id": "stale", "question": "Replaced"}], f)
        exported = adapter.export_benchmark_queries(doc_ids=["paper_new"], output_path=out_json)
        assert [q["doc_id"] for q in exported] == ["paper_new"]          # return value: new papers only
        bank = json.load(open(out_json, encoding="utf-8"))
        assert {q["query_id"] for q in bank} == {"vectara_old", "vectara_q1"}   # old kept, stale replaced
