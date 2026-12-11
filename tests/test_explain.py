"""Plain-words reasons from the Naive Bayes feature values (src/shubha/ai/explain.py)."""

import math

import pytest

from shubha.ai.explain import FEATURE_NAMES, describe_feature, explain_reasons
from shubha.ai.features_v2 import FEATURE_NAMES_V2
from shubha.ai.naive_bayes import NaiveBayes
from tests.old_models import write_v1_model

EMPTIED = ["TRANSFER", "high", "100", "yes"]
ORDINARY = ["PAYMENT", "low", "0-25", "no"]


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """A 4-feature (feature set v1) model with the old file format, built with the project's own code:
    the repository keeps only models/nb_v3.json (feature set v2)."""
    path = write_v1_model(tmp_path_factory.mktemp("old_model") / "nb_v1.json")
    return NaiveBayes.load(path)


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


def test_a_small_ratio_is_not_shown_as_1_0_times():
    # P(a | fraud) = 51/102, P(a | legit) = 486/1002: ratio about 1.03
    X = [["a"]] * 50 + [["b"]] * 50 + [["a"]] * 485 + [["b"]] * 515
    y = [1] * 100 + [0] * 1000
    model = NaiveBayes().fit(X, y)
    assert 0 < model.log_likelihood_ratios(["a"])[0] < 0.05
    reasons = explain_reasons(model, ["a"])
    assert reasons and "about 1.0 times" not in reasons[0]


def test_every_v2_feature_value_has_plain_text():
    values = {"type": ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"],
              "amount_band": ["low", "medium", "high", "very_high"],
              "orig_state": ["no_balance", "exact_empty", "near_empty", "mostly_spent", "kept"]}
    for index, name in enumerate(FEATURE_NAMES_V2):
        for value in values[name]:
            text = describe_feature(index, value, "v2")
            assert text.endswith(".") and "None" not in text and f"{name} is" not in text, (name, value)
    assert describe_feature(1, "x", "v2") == "amount_band is x."


def test_an_unknown_feature_set_fails_clearly():
    with pytest.raises(ValueError, match="v9"):
        describe_feature(0, "TRANSFER", "v9")


def test_a_v1_model_given_a_v2_row_fails_with_a_clear_width_message(model):
    with pytest.raises(ValueError, match="expected 4 values per row, got 3"):
        explain_reasons(model, ["TRANSFER", "low", "exact_empty"])
