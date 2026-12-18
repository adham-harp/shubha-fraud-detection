import pytest

from shubha.ai.evaluate import choose_threshold, confusion_counts, evaluate_csv, precision_recall_f1
from shubha.ai.naive_bayes import NaiveBayes
from tests.sim_helpers import EVERYDAY, sim_body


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


def sim_model():
    """A tiny Shubha-Sim (v3) model fitted on one everyday and one takeover-like row."""
    from shubha.ai.features_v3 import extract_features_v3

    model = NaiveBayes().fit([extract_features_v3(sim_body(features=EVERYDAY, kind="PAYMENT")),
                              extract_features_v3(sim_body())], [0, 1])
    model.feature_set = "v3"
    return model


def test_chunked_csv_evaluation_returns_all_systems(tmp_path):
    import pandas as pd

    rows = pd.DataFrame([{**sim_body(step=1, kind="PAYMENT", features=EVERYDAY), "isFraud": 0},
                         {**sim_body(step=27), "isFraud": 1}])
    path = tmp_path / "tiny.csv"
    rows.to_csv(path, index=False)
    results, elapsed = evaluate_csv(path, sim_model(), threshold=0.5, chunksize=1)
    assert list(results) == ["Never fraud", "Rules only", "Naive Bayes", "Naive Bayes OR rules"]
    assert results["Never fraud"]["tp"] == 0
    assert results["Rules only"]["tp"] == 1 and results["Rules only"]["fp"] == 0  # the takeover rule fires
    assert results["Naive Bayes"]["tp"] == 1
    assert elapsed >= 0


@pytest.mark.parametrize("truth,pred", [([0], [1, 0]), ([2], [0])])
def test_invalid_inputs_raise(truth, pred):
    with pytest.raises(ValueError):
        confusion_counts(truth, pred)


def test_csv_evaluation_can_be_limited_to_a_step_range(tmp_path):
    import pandas as pd

    rows = pd.DataFrame([
        {**sim_body(step=240), "isFraud": 1},
        {**sim_body(step=241, kind="PAYMENT", features=EVERYDAY), "isFraud": 0},
        {**sim_body(step=300), "isFraud": 1},
        {**sim_body(step=720, kind="PAYMENT", features=EVERYDAY), "isFraud": 0},
    ])
    path = tmp_path / "steps.csv"
    rows.to_csv(path, index=False)
    model = sim_model()
    held_out, _ = evaluate_csv(path, model, threshold=0.5, chunksize=2, step_range=(241, 720))
    counts = held_out["Never fraud"]
    assert counts["tn"] + counts["fn"] == 3 and counts["fn"] == 1  # the step-240 fraud row is left out
    everything, _ = evaluate_csv(path, model, threshold=0.5, chunksize=2)
    assert everything["Never fraud"]["fn"] == 2


@pytest.mark.parametrize("bad", [(10, 5), (0, 5), (1,)])
def test_step_range_is_validated(tmp_path, bad):
    with pytest.raises(ValueError):
        evaluate_csv(tmp_path / "unused.csv", NaiveBayes(), threshold=0.5, step_range=bad)


def test_threshold_ties_go_to_the_higher_f1_and_then_the_higher_threshold():
    """What choose_threshold's docstring says: best precision at recall >= min_recall, then F1, then threshold."""
    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    perfect = [0.95, 0.95, 0.95, 0.95, 0.05, 0.05, 0.05, 0.05]  # every threshold from 0.1 to 0.9 separates them
    assert choose_threshold(labels, perfect)["threshold"] == 0.9
    # precision ties at 1.0 for 0.5 and 0.6, but 0.6 loses a fraud (lower recall, lower F1): 0.5 wins
    scores = [0.95, 0.95, 0.95, 0.55, 0.05, 0.05, 0.05, 0.05]
    assert choose_threshold(labels, scores, min_recall=0.5)["threshold"] == 0.5
    # nothing reaches the recall goal: the highest F1 wins, then the higher recall, then the higher threshold
    weak = [0.95, 0.55, 0.15, 0.15, 0.05, 0.05, 0.05, 0.05]
    chosen = choose_threshold(labels, weak, min_recall=0.99)
    assert chosen["threshold"] == 0.1 and chosen["recall"] == 1.0
