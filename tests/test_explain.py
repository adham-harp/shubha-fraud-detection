"""Plain-words reasons from the Naive Bayes feature values (src/shubha/ai/explain.py)."""

import math

import pytest

from shubha.ai.explain import _TEXT, describe_feature, explain_reasons
from shubha.ai.features_v3 import FEATURE_NAMES_V3, extract_features_v3
from shubha.ai.naive_bayes import NaiveBayes
from shubha.sim.generator import generate

TAKEOVER = ["TRANSFER", "very_high", "established", "new", "yes", "foreign", "burst", "yes", "several", "several",
            "app", "basic", "night"]


@pytest.fixture(scope="module")
def model():
    frame = generate(4000, 5)
    return NaiveBayes().fit([extract_features_v3(row) for row in frame.to_dict("records")],
                            frame["isFraud"].astype(int).tolist())


def test_ratios_plus_prior_reproduce_predict_proba(model):
    """log P(fraud)/P(legit) + sum of the per-feature log ratios is exactly the model's log odds."""
    log_odds = math.log(model.class_counts_[1] / model.class_counts_[0]) + sum(model.log_likelihood_ratios(TAKEOVER))
    assert 1 / (1 + math.exp(-log_odds)) == pytest.approx(model.predict_proba([TAKEOVER])[0], rel=1e-9)


def test_reasons_follow_the_size_of_the_contribution(model):
    ratios = model.log_likelihood_ratios(TAKEOVER)
    positive = sorted((r for r in ratios if r > 0), reverse=True)
    reasons = explain_reasons(model, TAKEOVER, max_reasons=20)
    assert len(reasons) == len(positive) and "times more common among fraud" in reasons[0]
    top = ratios.index(positive[0])
    assert reasons[0].startswith(describe_feature(top, TAKEOVER[top]))
    assert len(explain_reasons(model, TAKEOVER)) <= 3


def test_a_flagged_transaction_always_gets_at_least_one_reason(model):
    calm = ["PAYMENT", "normal", "old", "old", "no", "same_city", "none", "no", "none", "none", "app", "verified",
            "afternoon"]
    ratios = model.log_likelihood_ratios(calm)
    if all(r <= 0 for r in ratios):
        reasons = explain_reasons(model, calm)
        assert len(reasons) == 1 and "closest" in reasons[0]
        assert explain_reasons(model, calm, at_least_one=False) == []
    else:
        assert explain_reasons(model, calm)


def test_every_feature_value_has_plain_text():
    for index, name in enumerate(FEATURE_NAMES_V3):
        for value in _TEXT[name]:
            text = describe_feature(index, value)
            assert text.endswith(".") and "None" not in text and f"{name} is" not in text, (name, value)
    assert describe_feature(1, "x") == "amount_rel_band is x."
    assert describe_feature(99, "x") == "feature 99 is x."


def test_ratio_methods_validate_input(model):
    with pytest.raises(RuntimeError):
        NaiveBayes().log_likelihood_ratios(TAKEOVER)
    with pytest.raises(RuntimeError):
        NaiveBayes().fit([["a"]], [0]).log_likelihood_ratios(["a"])  # one class only
    with pytest.raises(ValueError):
        model.log_likelihood_ratios(["TRANSFER"])


def test_a_small_ratio_is_not_shown_as_1_0_times():
    # P(a | fraud) = 51/102, P(a | legit) = 486/1002: ratio about 1.03
    X = [["a"]] * 50 + [["b"]] * 50 + [["a"]] * 485 + [["b"]] * 515
    y = [1] * 100 + [0] * 1000
    small = NaiveBayes().fit(X, y)
    assert 0 < small.log_likelihood_ratios(["a"])[0] < 0.05
    reasons = explain_reasons(small, ["a"])
    assert reasons and "about 1.0 times" not in reasons[0]


def test_an_unknown_feature_set_fails_clearly():
    with pytest.raises(ValueError, match="v9"):
        describe_feature(0, "TRANSFER", "v9")
