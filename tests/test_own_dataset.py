"""A new dataset needs no code change (README "Use your own dataset"): question files keep every field, and
reports name the dataset the questions give, with the old paper-ID convention only as a fallback."""
import json

from src.datasets import dataset_of


def test_dataset_named_by_the_questions_wins():
    assert dataset_of("1909.00694", {"dataset": "qasper"}) == "qasper"
    assert dataset_of("orkg_R1", {"dataset": "orkg_empire"}) == "orkg"          # one name per dataset
    assert dataset_of("docbench_3_x", {"dataset": "docbench"}) == "docbench"


def test_fallback_for_runs_without_the_field():
    assert dataset_of("orkg_R1") == "orkg" and dataset_of("docbench_3_x", {}) == "docbench"
    assert dataset_of("2401.03126v3") == "other"
    assert dataset_of("2401.03126v3", other="vectara/other") == "vectara/other"


def test_question_file_keeps_every_field(tmp_path):
    from evaluate_multi_papers import load_queries
    from src.pipeline_core import resolve_doc_queries
    q = {"query_id": "q1", "question": "Which corpus is used for training?", "ground_truth": "X",
         "judge_correctness": True, "none_gold": False, "question_type": "extractive", "dataset": "qasper",
         "expected_modality": "text"}
    f = tmp_path / "questions.json"
    f.write_text(json.dumps({"paper_001": [q]}), encoding="utf-8")
    bank = load_queries(custom_query_file=str(f))
    assert resolve_doc_queries("paper_001", bank) == [q]
    # a paper without questions in the file gets the general questions
    general = resolve_doc_queries("paper_without_questions", bank)
    assert general and all(g["query_id"].startswith("g") for g in general)
