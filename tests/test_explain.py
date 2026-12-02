"""Plain-words reasons from the Naive Bayes feature values (src/shubha/ai/explain.py)."""

import math
from pathlib import Path

import pytest

from shubha.ai.explain import FEATURE_NAMES, describe_feature, explain_reasons
from shubha.ai.naive_bayes import NaiveBayes

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "nb_v1.json"
EMPTIED = ["TRANSFER", "high", "100", "yes"]
ORDINARY = ["PAYMENT", "low", "0-25", "no"]


@pytest.fixture(scope="module")
def model():
    return NaiveBayes.load(MODEL_PATH)


def test_ratios_plus_prior_reproduce_predict_proba(model):
    """log P(fraud)/P(legit) + sum of the per-feature log ratios is exactly the model's log odds."""
    log_odds = math.log(model.class_counts_[1] / model.class_counts_[0]) + sum(model.log_likelihood_ratios(EMPTIED))
    assert 1 / (1 + math.exp(-log_odds)) == pytest.approx(model.predict_proba([EMPTIED])[0], rel=1e-9)


def test_account_emptied_is_the_top_reason(model):
    reasons = explain_reasons(model, EMPTIED)
    assert 1 <= len(reasons) <= 3
    assert "emptying the account" in reasons[0]
    assert "times more common among fraud" in reasons[0]


def test_reasons_follow_the_size_of_the_contribution(model):
    ratios = model.log_likelihood_ratios(EMPTIED)
    positive = sorted((r for r in ratios if r > 0), reverse=True)
    reasons = explain_reasons(model, EMPTIED, max_reasons=4)
    assert len(reasons) == len(positive)
    top_value_text = describe_feature(ratios.index(positive[0]), EMPTIED[ratios.index(positive[0])])
    assert reasons[0].startswith(top_value_text)


def test_a_flagged_transaction_always_gets_at_least_one_reason(model):
    assert model.log_likelihood_ratios(ORDINARY) and all(r < 0 for r in model.log_likelihood_ratios(ORDINARY))
    reasons = explain_reasons(model, ORDINARY)  # nothing looks fraud-like, but we were asked to explain an alert
    assert len(reasons) == 1 and "closest" in reasons[0]
    assert explain_reasons(model, ORDINARY, at_least_one=False) == []


def test_every_feature_value_has_plain_text():
    values = {"type": ["TRANSFER", "CASH_OUT", "PAYMENT"], "amount_band": ["low", "medium", "high", "very_high"],
              "balance_share": ["0-25", "25-75", "75-99", "100", "no_balance", "over_100"],
              "dest_was_zero": ["yes", "no"]}
    for index, name in enumerate(FEATURE_NAMES):
        for value in values[name]:
            text = describe_feature(index, value)
            assert text.endswith(".") and "None" not in text
    assert describe_feature(9, "x") == "feature 9 is x."


def test_ratio_methods_validate_input(model):
    with pytest.raises(RuntimeError):
        NaiveBayes().log_likelihood_ratios(EMPTIED)
    with pytest.raises(RuntimeError):
        NaiveBayes().fit([["a"]], [0]).log_likelihood_ratios(["a"])  # one class only
    with pytest.raises(ValueError):
        model.log_likelihood_ratios(["TRANSFER"])
