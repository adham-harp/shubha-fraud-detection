"""The committed model file models/nb_v1.json loads and scores known PaySim transactions."""

from pathlib import Path

import pytest

from shubha.ai.naive_bayes import NaiveBayes
from shubha.ai.rules import RULE_ACCOUNT_EMPTIED, RULE_REASONS
from shubha.web.scorer import ScoringModel

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "nb_v1.json"

# Two transactions from the first rows of PaySim (step, type, amount and the two "before" balances).
FRAUD_TRANSFER = {"step": 1, "type": "TRANSFER", "amount": 181.0, "oldbalanceOrg": 181.0, "oldbalanceDest": 0.0}
LEGIT_PAYMENT = {"step": 1, "type": "PAYMENT", "amount": 9839.64, "oldbalanceOrg": 170136.0, "oldbalanceDest": 0.0}


@pytest.fixture(scope="module")
def scorer():
    return ScoringModel(NaiveBayes.load(MODEL_PATH), threshold=0.5)


def test_saved_model_has_the_trained_version_and_counts(scorer):
    model = scorer.classifier
    assert model.model_version == "nb-v1"
    assert model.class_counts_ == {0: 100_000, 1: 6_570}  # the train sample: 100,000 legit + 6,570 fraud
    assert model.n_features_ == 4


def test_saved_model_flags_an_account_emptying_transfer(scorer):
    probability, reasons = scorer.score_transaction(FRAUD_TRANSFER)
    assert probability == pytest.approx(0.9919968091880284, rel=1e-9)  # value from running the saved model
    assert probability >= scorer.threshold
    # rule reasons first, then the Naive Bayes reasons (largest contribution first), labelled by source
    assert reasons == [
        "Rule: " + RULE_REASONS[RULE_ACCOUNT_EMPTIED],
        "Model: The sender moved 99% to 100% of their balance, emptying the account. "
        "This value is about 1,220 times more common among fraud than among legitimate transactions.",
        "Model: The transaction is a TRANSFER to another account. "
        "This value is about 5.9 times more common among fraud than among legitimate transactions.",
        "Model: The receiver's balance before the transaction was zero. "
        "This value is about 1.5 times more common among fraud than among legitimate transactions.",
    ]


def test_saved_model_clears_a_small_payment(scorer):
    probability, reasons = scorer.score_transaction(LEGIT_PAYMENT)
    assert probability == pytest.approx(3.6725454582940137e-08, rel=1e-9)
    assert probability < scorer.threshold
    assert reasons == []
