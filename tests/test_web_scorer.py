import pytest

from shubha.ai.naive_bayes import NaiveBayes
from shubha.ai.features_v3 import extract_features_v3
from shubha.web.scorer import ScoringModel
from tests.sim_helpers import EVERYDAY, sim_body


def tx(**updates):
    """A takeover-like Shubha-Sim transaction (the account_takeover_signs rule fires)."""
    return {**sim_body(), **updates}


@pytest.fixture
def scorer():
    # tiny training data in the shape extract_features_v3 produces: takeover-like rows are fraud
    X = [extract_features_v3(tx())] * 3 + [extract_features_v3(tx(**EVERYDAY, type="PAYMENT"))] * 6
    y = [1] * 3 + [0] * 6
    classifier = NaiveBayes(model_version="nb-test").fit(X, y)
    classifier.feature_set = "v3"
    return ScoringModel(classifier, threshold=0.5)


def test_scorer_exposes_what_the_app_needs(scorer):
    assert scorer.model_name == "naive_bayes"
    assert scorer.model_version == "nb-test"
    assert scorer.threshold == 0.5


def test_scorer_returns_probability_and_rule_reasons(scorer):
    probability, reasons = scorer.score_transaction(tx())
    assert 0 <= probability <= 1
    assert reasons and all(isinstance(r, str) for r in reasons)


def test_flagged_transaction_gets_rule_and_model_reasons_labelled_by_source(scorer):
    probability, reasons = scorer.score_transaction(tx())
    assert probability >= scorer.threshold
    rule = [r for r in reasons if r.startswith("Rule: ")]
    model = [r for r in reasons if r.startswith("Model: ")]
    assert rule and model and len(rule) + len(model) == len(reasons)
    assert reasons.index(model[0]) > reasons.index(rule[-1])  # rule reasons come first


def test_flagged_transaction_without_a_rule_still_gets_a_model_reason(scorer):
    # the same row with no failed sign-in: the takeover rule does not fire, but the model still flags it
    probability, reasons = scorer.score_transaction(tx(failed_logins_24h=0, tx_count_1h=0, recipient_reports=0))
    assert probability >= scorer.threshold
    assert reasons and all(r.startswith("Model: ") for r in reasons)


def test_unflagged_transaction_gets_no_model_reasons(scorer):
    probability, reasons = scorer.score_transaction(tx(**EVERYDAY, type="PAYMENT", amount=5, step=14))
    assert probability < scorer.threshold
    assert not any(r.startswith("Model: ") for r in reasons)


def test_scorer_returns_empty_reasons_when_no_rule_fires(scorer):
    _, reasons = scorer.score_transaction(tx(**EVERYDAY, type="PAYMENT", amount=5, step=14))
    assert reasons == []


def test_scorer_uses_the_feature_set_recorded_in_the_model_and_needs_no_balance(scorer):
    row = tx()
    assert not any(key in row for key in ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"))
    assert scorer.classifier.feature_set == "v3"
    assert 0 <= scorer.score_transaction(row)[0] <= 1


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_scorer_rejects_a_threshold_outside_0_1(bad):
    with pytest.raises(ValueError):
        ScoringModel(NaiveBayes().fit([["a"]], [0]), threshold=bad)
