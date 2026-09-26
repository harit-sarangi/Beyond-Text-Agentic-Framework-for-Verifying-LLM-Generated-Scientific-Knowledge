import pytest
from src.stage2_evaluation.evaluation_metrics import (
    run_track_1_em,
    run_track_2_token_f1,
    run_track_3_semantic_f1,
    compute_reference_free_grounding,
    compute_citation_quality,
    compute_cross_modal_conflict_index,
    compute_nli_faithfulness
)

def test_semantic_f1_high_similarity():
    pred = ["The experimental model achieves 95.2% accuracy on the test set."]
    ref = ["The architecture reaches 95.2% accuracy on benchmark test data."]
    res = run_track_3_semantic_f1(pred, ref, threshold=0.50)
    assert res["f1_float"] > 0.0
    assert float(res["quality"].replace("%", "")) > 50.0

def test_semantic_f1_empty_inputs():
    res = run_track_3_semantic_f1([], ["Some reference answer"])
    assert res["f1_float"] == 0.0
    assert res["precision"] == "0.00%"

def test_chunked_evidence_alignment():
    answer = "The system achieved 95.2% accuracy. It was evaluated on 500 samples."
    citations = [
        {
            "status": "GROUNDED",
            "modality": "table",
            "raw_content": "Accuracy reached 95.2% under standard settings."
        },
        {
            "status": "GROUNDED",
            "modality": "text",
            "raw_content": "The evaluation dataset consists of 500 samples."
        }
    ]
    res = compute_reference_free_grounding(answer, citations)
    assert res["status"] == "FAITHFULLY_GROUNDED"
    assert res["evidence_alignment_score"] > 35.0
    assert res["grounding_rate"] == 100.0

def test_citation_quality_alce():
    answer = "The model achieves 95.2% accuracy. Baseline obtains 80.0%."
    citations = [
        {
            "status": "GROUNDED",
            "modality": "table",
            "raw_content": "Model accuracy: 95.2%."
        },
        {
            "status": "GROUNDED",
            "modality": "table",
            "raw_content": "Baseline score is 80.0%."
        }
    ]
    res = compute_citation_quality(answer, citations)
    assert res["status"] in ("WELL_CITED", "WEAKLY_CITED")
    assert res["citation_precision"] > 0.0
    assert res["citation_recall"] > 0.0
    assert "citation_f1" in res

def test_cross_modal_conflict_index_single_modality():
    answer = "The result is 10."
    citations = [
        {"status": "GROUNDED", "modality": "text", "raw_content": "The result is 10."}
    ]
    res = compute_cross_modal_conflict_index(answer, citations)
    assert res["status"] == "SINGLE_MODALITY"
    assert res["cmci_score"] == 0.0

def test_cross_modal_conflict_index_multi_modality():
    answer = "Model achieves 95% in Table 1 and Figure 2."
    citations = [
        {"status": "GROUNDED", "modality": "table", "raw_content": "Model accuracy is 95%."},
        {"status": "GROUNDED", "modality": "image", "raw_content": "Figure shows model accuracy around 95%."}
    ]
    res = compute_cross_modal_conflict_index(answer, citations)
    assert res["cross_modal_pairs_checked"] >= 1
    assert "cmci_score" in res
    assert res["status"] in ("CONSISTENT", "CONFLICT_DETECTED")

def test_nli_faithfulness_structure():
    answer = "The framework integrates tables and figures."
    evidence = ["We combine table extraction with image parsing."]
    res = compute_nli_faithfulness(answer, evidence)
    assert "faithfulness_score" in res
    assert "contradiction_rate" in res
    assert "status" in res

