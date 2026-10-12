"""Answer-type-aware scoring (label sets, single labels, abstentions) and the ORKG question builder."""
import json
import os

import pytest

from src.datasets.orkg_adapter import NONE_ANSWER, build_queries
from src.stage2_evaluation.label_metrics import extract_labels, is_abstention, score_label_answer

THREAT_VOCAB = {"construct validity": ["construct validity", "construct"],
                "external validity": ["external validity", "external"],
                "internal validity": ["internal validity", "internal"],
                "threats to validity without a category": ["threats to validity"]}


def test_abstention_detection():
    assert is_abstention("Not found in the paper.")
    assert is_abstention("The paper does not state explicit research questions.")
    assert not is_abstention("The paper uses interviews [txt_p3_b12]; it does not mention surveys.")
    assert not is_abstention("Case study: the authors studied two companies [txt_p2_b4].")


def test_longer_label_wins_over_contained_one():
    labels = extract_labels("Construct validity and external validity are discussed.", THREAT_VOCAB)
    assert set(labels) == {"construct validity", "external validity"}


def test_fallback_label_only_without_specific_ones():
    q = {"answer_type": "label_set", "gold_labels": ["construct validity"], "none_gold": False,
         "label_vocab": THREAT_VOCAB, "fallback_label": "threats to validity without a category"}
    r = score_label_answer("Threats to validity: construct validity is discussed [txt_p9_b80].", q)
    assert r["predicted_labels"] == ["construct validity"] and r["label_f1"] == 1.0


def test_label_set_scores():
    q = {"answer_type": "label_set", "gold_labels": ["construct validity", "internal validity"],
         "none_gold": False, "label_vocab": THREAT_VOCAB}
    r = score_label_answer("Construct validity [txt_p9_b80] and external validity [txt_p9_b81].", q)
    assert r["label_precision"] == 0.5 and r["label_recall"] == 0.5 and not r["abstained"]


def test_both_rule_for_data_type():
    q = {"answer_type": "label", "gold_labels": ["both"], "none_gold": False,
         "label_vocab": {"both": ["both"], "qualitative": ["qualitative"], "quantitative": ["quantitative"]}}
    r = score_label_answer("The data is qualitative (interviews [txt_p3_b2]) and quantitative (a survey [txt_p4_b9]).", q)
    assert r["predicted_labels"] == ["both"] and r["label_correct"] == 1.0


def test_abstention_scoring():
    none_q = {"answer_type": "text_list", "gold_labels": [], "none_gold": True}
    assert score_label_answer("Not found in the paper.", none_q)["label_correct"] == 1.0
    assert score_label_answer("RQ1: How do practitioners elicit requirements? [txt_p1_b3]", none_q)["label_correct"] == 0.0
    gold_q = {"answer_type": "label", "gold_labels": ["exploratory"], "none_gold": False,
              "label_vocab": {"exploratory": ["exploratory"]}}
    assert score_label_answer("Not found in the paper.", gold_q)["label_correct"] == 0.0


def test_orkg_questions_from_a_record():
    path = "data/orkg/orkg_empire_papers.json"
    if not os.path.exists(path):
        pytest.skip("ORKG data not available")
    data = json.load(open(path, encoding="utf-8"))
    rec = next(v for v in data.values() if isinstance(v, list))[0]   # R742443, 1993, "No question"
    qs = {q["question_key"]: q for q in build_queries(rec)}
    assert set(qs) == {"rq", "data_collection", "data_analysis", "data_type", "validity", "paradigm"}
    assert qs["rq"]["none_gold"] and qs["rq"]["ground_truth"] == NONE_ANSWER
    assert "interview" in qs["data_collection"]["gold_labels"]
    assert qs["data_type"]["gold_labels"] == ["both"]
    assert all(NONE_ANSWER in q["question"] for q in qs.values())


def test_labels_inside_quoted_evidence_are_ignored():
    q = {"answer_type": "label_set", "gold_labels": ["external validity"], "none_gold": False,
         "label_vocab": {"external validity": ["external validity"], "generalizability": ["generalizability"]}}
    ans = ("External validity: 'The loPo strategy was selected to showcase the generalizability of NoRBERT' "
           "[txt_p8_b109]; the paper's authors discuss it further.")
    assert score_label_answer(ans, q)["predicted_labels"] == ["external validity"]


def test_abstention_in_opening_sentence_with_justifying_citations():
    assert is_abstention("Section 3.6 is not present in the provided evidence. The retrieved subsections "
                         "cover 3.1 Background [txt_p2_b26] and 3.2 [txt_p4_b57].")
    assert is_abstention("The provided document evidence does not contain a reported score for this model. "
                         "Only BERT_BASE (65.1) is given [tbl_p8_1_table_2].")
    assert not is_abstention("Human accuracy is 88.9 [txt_p8_b90]. It is not reported per split.")


def test_qualified_negative_is_not_an_abstention():
    assert not is_abstention("The paper does not discuss threats to validity using the formal categories. "
                             "Threats are discussed informally [txt_p9_b80].")


def test_negated_labels_are_not_predicted():
    vocab = {"mean": ["mean"], "median": ["median"], "percentages": ["percentages", "percent"], "boxplot": ["boxplot"]}
    q = {"answer_type": "label_set", "gold_labels": ["percentages"], "none_gold": False, "label_vocab": vocab}
    ans = ("The paper does not report mean, median or boxplots. It uses percentages of changed items [tbl_p4_1_table_iv].")
    assert score_label_answer(ans, q)["predicted_labels"] == ["percentages"]


def test_numeric_support_in_faithfulness():
    from src.stage2_evaluation.evaluation_metrics import _numbers_supported, _extract_numbers
    claim = _extract_numbers("SCIIE reaches 58.6 F1, compared to 56.9 for Luan et al.")
    table = _extract_numbers("| Model | F1 |\n| SCIIE | 58.6 |\n| Luan 2017 | 56.9 |")
    assert _numbers_supported(claim, table)
    assert not _numbers_supported(_extract_numbers("SCIIE reaches 61.2 F1"), table)
    assert _numbers_supported({"70.4"}, {"0.704"})          # percentage vs fraction
    assert not _numbers_supported(set(), table)             # no numbers: no numeric support
