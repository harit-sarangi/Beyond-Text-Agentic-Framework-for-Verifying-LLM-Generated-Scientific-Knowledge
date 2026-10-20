import pytest
from src.stage2_evaluation.evaluation_metrics import (
    run_track_1_em,
    run_track_2_token_f1,
    run_track_3_semantic_f1,
    compute_reference_free_grounding,
    compute_citation_quality,
    compute_cross_modal_conflict_index,
    compute_nli_faithfulness,
    compute_cmci_v2,
    _extract_numbers,
    split_into_sentences,
    exact_match_score,
    answer_containment_score,
    token_f1_score,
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
    assert res["support_method"] in ("nli_entailment", "embedding_cosine_fallback")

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

def _cites(*pairs):
    return [{"status": "GROUNDED", "modality": m, "raw_content": t} for m, t in pairs]

TABLE = "| Model | Dataset | Accuracy |\n|---|---|---|\n| Ours | SQuAD | 91.2 |\n| BERT | SQuAD | 85.1 |"

def test_extract_numbers():
    assert _extract_numbers("Accuracy 91.2% on 1,000 samples, p17 ignored") == {"91.2", "1000"}
    # figure / table / equation numbers are references, not values
    assert _extract_numbers("Fig. 8 and Table 2 show 0.37 ms (Eq. 3)") == {"0.37"}

def test_sentence_split_keeps_scientific_abbreviations():
    sents = split_into_sentences("As shown in Fig. 4, loss drops. Smith et al. report 3 runs, e.g. on CIFAR.")
    assert sents == ["As shown in Fig. 4, loss drops.", "Smith et al. report 3 runs, e.g. on CIFAR."]

def test_reference_metrics_squad_style():
    assert exact_match_score("The BERT model.", "bert model") == 1.0
    assert exact_match_score("Our model uses BERT [txt_p1_b2].", "BERT") == 0.0
    assert answer_containment_score("Our model uses BERT [txt_p1_b2].", "BERT") == 1.0
    assert answer_containment_score("We use BERTology.", "BERT") == 0.0   # whole words only
    assert abs(token_f1_score("a cat sat on the mat", "the cat sat") - 2 / 3) < 1e-9  # articles dropped: P=2/4, R=2/2
    assert token_f1_score("x", "") == 0.0

def test_cmci_v2_single_modality_is_not_applicable():
    res = compute_cmci_v2("The result is 10.", _cites(("text", "The result is 10.")))
    assert res["status"] == "SINGLE_MODALITY"
    assert res["cmci_score"] is None

def test_cmci_v2_agreeing_modalities_are_consistent():
    res = compute_cmci_v2(
        "Our model reaches 91.2% accuracy on SQuAD.",
        _cites(("text", "Our model achieves 91.2% accuracy on SQuAD, outperforming BERT (85.1%)."), ("table", TABLE)),
    )
    assert res["status"] == "CONSISTENT"
    assert res["cmci_score"] < 25.0

def test_cmci_v2_detects_numeric_conflict():
    res = compute_cmci_v2(
        "Our model reaches 91.2% accuracy on SQuAD.",
        _cites(("text", "Our model achieves only 72.4% accuracy on SQuAD, underperforming BERT (85.1%)."), ("table", TABLE)),
    )
    assert res["status"] == "CONFLICT_DETECTED"
    assert res["cmci_score"] > 60.0
    assert res["conflict_details"][0]["modality_pair"] == "table vs text"

def test_cmci_v2_unrelated_modalities_are_not_comparable():
    res = compute_cmci_v2(
        "The code is released under the MIT license and the architecture has three layers.",
        _cites(("text", "The source code is released under the MIT license on GitHub."),
               ("image", "Figure 1: The three-layer system architecture with ingestion, processing and presentation layers.")),
    )
    assert res["status"] in ("NOT_COMPARABLE", "CONSISTENT")
    assert res["status"] != "CONFLICT_DETECTED"

def test_nli_faithfulness_structure():
    answer = "The framework integrates tables and figures."
    evidence = ["We combine table extraction with image parsing."]
    res = compute_nli_faithfulness(answer, evidence)
    assert "faithfulness_score" in res
    assert "faithfulness_lenient" in res
    assert res["faithfulness_lenient"] >= res["faithfulness_score"]
    assert "contradiction_rate" in res
    assert "status" in res


class _FakeJudge:
    def __init__(self, verdict):
        self.verdict, self.calls = verdict, 0

    def adjudicate(self, claim, mod_a, ev_a, mod_b, ev_b):
        self.calls += 1
        return {"verdict": self.verdict, "rationale": "fake"}

_CONFLICT_CITES = [
    ("text", "Our model achieves only 72.4% accuracy on SQuAD, underperforming BERT (85.1%)."),
    ("table", TABLE),
]

def test_cmci_v21_confirmed_conflict_is_kept():
    judge = _FakeJudge("CONFLICT")
    res = compute_cmci_v2("Our model reaches 91.2% accuracy on SQuAD.", _cites(*_CONFLICT_CITES), adjudicator=judge,
                          candidate_mode="v2.1")
    assert res["version"] == "v2.1" and judge.calls >= 1
    assert res["status"] == "CONFLICT_DETECTED" and res["cmci_score"] > 60.0
    assert res["conflict_details"][0]["adjudication"]["verdict"] == "CONFLICT"
    assert res["conflict_details"][0]["text"]["asset_id"] == ""   # asset ids are carried through

def test_cmci_v21_rejected_candidate_contributes_no_conflict():
    res = compute_cmci_v2("Our model reaches 91.2% accuracy on SQuAD.", _cites(*_CONFLICT_CITES),
                          adjudicator=_FakeJudge("SCOPE_DIFFERENCE"))
    assert res["status"] == "CONSISTENT"
    assert res["cmci_score"] == 0.0
    assert res["candidate_conflicts"] >= 1 and res["conflicts_detected"] == 0
    assert res["conflict_details"][0]["status"] == "REJECTED_BY_ADJUDICATOR"


def test_cmci_v22_finds_number_disagreement_in_a_long_paragraph():
    """v2.2: one changed number inside a long paragraph is proposed to the judge (v2.1 missed such
    cases: whole-paragraph NLI stays neutral and the claim's derived number is in no table)."""
    claim = "Our model achieves 22.36 BLEU and improves by 2.55 points over RoBERTa on code-to-text generation."
    text = ("We train for ten epochs with the AdamW optimizer and a batch size of 64. Model comparisons: our model "
            "achieves 30.66 BLEU and improves by 2.55 points over RoBERTa on code-to-text generation. "
            "Further ablations are reported in the appendix together with the hyper-parameter search.")
    table = "| Model | BLEU |\n|---|---|\n| RoBERTa | 19.81 |\n| Ours | 22.36 |"
    old = compute_cmci_v2(claim, _cites(("text", text), ("table", table)), adjudicator=_FakeJudge("CONFLICT"),
                          candidate_mode="v2.1")
    judge = _FakeJudge("CONFLICT")
    new = compute_cmci_v2(claim, _cites(("text", text), ("table", table)), adjudicator=judge)
    assert new["version"] == "v2.2" and judge.calls >= 1 and new["status"] == "CONFLICT_DETECTED"
    assert old["status"] != "CONFLICT_DETECTED"
    assert any(d["candidate_source"] != "nli" for d in new["conflict_details"])


def test_semantic_f1_is_continuous_not_binary():
    """One answer vs one gold: a close paraphrase scores higher than a loosely related answer,
    and neither collapses to exactly 0 or 1 (the old version returned 1.0 for both)."""
    gold = ["The proposed model reaches 91.2% accuracy on the test set."]
    close = run_track_3_semantic_f1(["Our model achieves an accuracy of 91.2% on the test data."], gold)["f1_float"]
    loose = run_track_3_semantic_f1(["Training used a learning rate schedule with warm-up. The dataset has five classes."], gold)["f1_float"]
    assert 0.0 < loose < close < 1.0


def test_faithfulness_counts_claim_supported_by_any_cited_chunk():
    from src.stage2_evaluation.evaluation_metrics import compute_nli_faithfulness, _get_nli_pipeline
    if not _get_nli_pipeline():
        import pytest
        pytest.skip("NLI model not available")
    answer = "The method reduces the error rate to 4.1 percent."
    chunks = [
        "The method and its error rate are discussed in detail in the following section of this paper.",  # similar wording, no support
        "The proposed method achieves an error rate of 4.1 percent on the test set.",                     # actual support
    ]
    res = compute_nli_faithfulness(answer, chunks)
    assert res["entailed_claims"] == 1


def test_citation_quality_credits_table_numbers_and_images():
    """Citation quality uses the same table/figure support as faithfulness (Oct 17): a claim whose numbers
    are in the cited table, or whose cited figure shows it, counts as supported."""
    from src.stage2_evaluation.evaluation_metrics import compute_citation_quality
    table = {"status": "GROUNDED", "modality": "table", "asset_id": "tbl_1",
             "raw_content": "Table 2: Results on the test set.\n| Model | Accuracy |\n|---|---|\n| Ours | 91.2 |\n| BERT | 85.1 |"}
    claim = "Our model reaches an accuracy of 91.2 on the test set, compared with 85.1 for BERT."
    with_numbers = compute_citation_quality(claim, [table])
    if with_numbers.get("support_method") != "nli_entailment":
        pytest.skip("NLI model not available")
    without = compute_citation_quality(claim, [table], numeric_support=False)
    assert with_numbers["citation_recall"] >= without["citation_recall"]
    assert with_numbers["citation_recall"] == 100.0
    figure = {"status": "GROUNDED", "modality": "image", "asset_id": "img_1",
              "raw_content": "Figure 3: Accuracy of the model over training on the test set."}
    seen = []
    out = compute_citation_quality("The accuracy of the model rises steadily during training on the test set.", [figure],
                                   visual_check=lambda c, eid: seen.append(eid) or "SUPPORTED")
    assert out["citation_recall"] == 100.0 and (seen == ["img_1"] or out["visual_supported_claims"] == 0)


def test_attribution_frames_are_recognised_but_not_noun_phrases():
    from src.stage2_evaluation.evaluation_metrics import strip_attribution_frame as f
    assert f("the document states: 'an israeli ground invasion appeared imminent' .") == "an israeli ground invasion appeared imminent ."
    assert f("according to table 2, the accuracy is 91.2% on the test set") == "the accuracy is 91.2% on the test set"
    assert f("table 3 shows that model b outperforms model a by 2.1 points") == "model b outperforms model a by 2.1 points"
    assert f("no. the document states that access should be limited to supervised activities") ==         "access should be limited to supervised activities"
    # frames that carry meaning stay: the rest would be a noun phrase, not a statement
    assert f("table 1 lists 51 known assembly factors .") is None
    assert f("the document presents ditto-tts, a latent diffusion text-to-speech model") is None
    assert f("they report an f1 of 38.40 in the open-domain setting") is None
    assert f("the authors use a survey with 120 participants") is None


def test_quoted_evidence_with_a_frame_is_faithful():
    """F77: an exact quote wrapped in 'The document states: ...' was scored unsupported (NLI 0.03)."""
    evidence = ["Diplomats were locked in frantic talks on Sunday to ease the humanitarian crisis in Gaza as an "
                "Israeli ground invasion appeared imminent."]
    answer = ("Yes. The document states: 'Diplomats were locked in frantic talks on Sunday to ease the humanitarian "
              "crisis in Gaza as an Israeli ground invasion appeared imminent' [txt_p1_b20].")
    res = compute_nli_faithfulness(answer, evidence)
    assert res["faithfulness_score"] == 100.0 and res["frame_supported_claims"] == 1
    plain = compute_nli_faithfulness("An Israeli ground invasion of Gaza appeared imminent.", evidence)
    assert plain["faithfulness_score"] == 100.0 and plain["framed_claims"] == 0


def test_a_frame_does_not_make_an_unsupported_claim_faithful():
    evidence = ["The model was trained for 10 epochs on the training split."]
    res = compute_nli_faithfulness("The paper states that the model was trained for 50 epochs.", evidence)
    assert res["faithfulness_score"] == 0.0
