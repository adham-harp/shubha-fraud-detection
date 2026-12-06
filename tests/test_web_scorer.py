from shubha.ai.naive_bayes import NaiveBayes
from shubha.web.scorer import ScoringModel

import pytest


def tx(**updates):
    row = {"step": 27, "type": "TRANSFER", "amount": 100, "oldbalanceOrg": 100, "newbalanceOrig": 0,
           "oldbalanceDest": 0, "newbalanceDest": 0, "nameOrig": "C1", "nameDest": "C2"}
    row.update(updates)
    return row


@pytest.fixture
def scorer():
    # tiny training data in the shape extract_features produces: [type, amount band, share of balance, empty dest]
    X = [["TRANSFER", "high", "100", "yes"]] * 3 + [["PAYMENT", "low", "0-25", "no"]] * 6
    y = [1] * 3 + [0] * 6
    return ScoringModel(NaiveBayes(model_version="nb-test").fit(X, y), threshold=0.5)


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
    # a TRANSFER of half the balance, small amount, at step 1: no rule fires, but the model flags it
    probability, reasons = scorer.score_transaction(tx(amount=100, oldbalanceOrg=200, step=1))
    assert probability >= scorer.threshold
    assert reasons and all(r.startswith("Model: ") for r in reasons)


def test_unflagged_transaction_gets_no_model_reasons(scorer):
    probability, reasons = scorer.score_transaction(tx(type="PAYMENT", amount=5, step=1, oldbalanceOrg=1000,
                                                       oldbalanceDest=0))
    assert probability < scorer.threshold
    assert not any(r.startswith("Model: ") for r in reasons)


def test_scorer_returns_empty_reasons_when_no_rule_fires(scorer):
    _, reasons = scorer.score_transaction(tx(type="PAYMENT", amount=5, step=1, oldbalanceOrg=1000, oldbalanceDest=50))
    assert reasons == []


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_scorer_rejects_a_threshold_outside_0_1(bad):
    with pytest.raises(ValueError):
        ScoringModel(NaiveBayes().fit([["a"]], [0]), threshold=bad)
