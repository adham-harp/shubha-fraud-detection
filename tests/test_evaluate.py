import pytest

from shubha.ai.evaluate import choose_threshold, confusion_counts, evaluate_csv, precision_recall_f1
from shubha.ai.naive_bayes import NaiveBayes


def test_confusion_counts_and_metrics():
    assert confusion_counts([0, 0, 1, 1], [0, 1, 0, 1]) == {
        "tn": 1, "fp": 1, "fn": 1, "tp": 1
    }
    assert precision_recall_f1([0, 0, 1, 1], [0, 1, 0, 1]) == {
        "precision": 0.5, "recall": 0.5, "f1": 0.5,
        "tn": 1, "fp": 1, "fn": 1, "tp": 1
    }


def test_zero_denominators_are_safe():
    assert precision_recall_f1([0, 0], [0, 0]) == {
        "precision": 0.0, "recall": 0.0, "f1": 0.0,
        "tn": 2, "fp": 0, "fn": 0, "tp": 0
    }


def test_validation_threshold_meets_recall_goal():
    chosen = choose_threshold([0, 1, 1], [0.11, 0.71, 0.91], min_recall=0.8)
    assert chosen["threshold"] == 0.7
    assert chosen["recall"] == 1.0


def test_threshold_choice_prefers_precision_when_recall_target_is_met():
    chosen = choose_threshold([0, 1, 1], [0.7, 0.6, 0.8], min_recall=0.5)
    assert chosen["threshold"] == 0.8
    assert chosen["precision"] == 1.0


def test_threshold_choice_is_deterministic():
    truth = [0, 1, 0, 1]
    probabilities = [0.3, 0.8, 0.2, 0.7]
    assert choose_threshold(truth, probabilities) == choose_threshold(truth, probabilities)


def test_chunked_csv_evaluation_returns_all_systems(tmp_path):
    import pandas as pd

    rows = pd.DataFrame([
        {"step": 1, "type": "PAYMENT", "amount": 10, "oldbalanceOrg": 20,
         "oldbalanceDest": 10, "isFraud": 0},
        {"step": 27, "type": "TRANSFER", "amount": 20, "oldbalanceOrg": 20,
         "oldbalanceDest": 0, "isFraud": 1},
    ])
    path = tmp_path / "tiny.csv"
    rows.to_csv(path, index=False)
    model = NaiveBayes().fit([["PAYMENT", "low", "0-25", "no"],
                              ["TRANSFER", "low", "100", "yes"]], [0, 1])
    results, elapsed = evaluate_csv(path, model, threshold=0.5, chunksize=1)
    assert list(results) == ["Never fraud", "Rules only", "Naive Bayes", "Naive Bayes OR rules"]
    assert results["Never fraud"]["tp"] == 0
    assert results["Rules only"]["tp"] == 1
    assert elapsed >= 0


@pytest.mark.parametrize("truth,pred", [([0], [1, 0]), ([2], [0])])
def test_invalid_inputs_raise(truth, pred):
    with pytest.raises(ValueError):
        confusion_counts(truth, pred)
