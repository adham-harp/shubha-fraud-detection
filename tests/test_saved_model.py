"""The committed model file models/nb_v4.json (the saved Shubha-Sim model) loads and scores two everyday cases.
No probability value is pinned: the model may be retrained on regenerated data."""

from pathlib import Path

import pytest

from shubha.ai.naive_bayes import NaiveBayes
from shubha.ai.rules import RULE_ACCOUNT_TAKEOVER, RULE_REASONS
from shubha.web.scorer import ScoringModel

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "nb_v4.json"

TAKEOVER = {"step": 3, "type": "TRANSFER", "amount": 2400.0, "sender_account_age_days": 300,
            "recipient_account_age_days": 12, "new_device": 1, "location_change": "foreign", "tx_count_1h": 3,
            "amount_vs_avg": 3.1, "new_recipient": 1, "recipient_reports": 3, "failed_logins_24h": 2,
            "channel": "app", "kyc_level": "basic"}
EVERYDAY = {"step": 14, "type": "PAYMENT", "amount": 180.0, "sender_account_age_days": 600,
            "recipient_account_age_days": 900, "new_device": 0, "location_change": "same_city", "tx_count_1h": 0,
            "amount_vs_avg": 0.9, "new_recipient": 0, "recipient_reports": 0, "failed_logins_24h": 0,
            "channel": "app", "kyc_level": "verified"}


@pytest.fixture(scope="module")
def scorer():
    classifier = NaiveBayes.load(MODEL_PATH)
    return ScoringModel(classifier, threshold=classifier.threshold)


def test_saved_model_records_the_sim_feature_set_and_a_threshold(scorer):
    model = scorer.classifier
    assert model.model_version.startswith("nb-v")
    assert model.n_features_ == 13 and model.feature_set == "v3"
    assert set(model.class_counts_) == {0, 1} and min(model.class_counts_.values()) > 0
    assert 0 < model.threshold <= 1 and scorer.threshold == model.threshold


def test_saved_model_flags_a_takeover_like_transaction_with_labelled_reasons(scorer):
    probability, reasons = scorer.score_transaction(TAKEOVER)
    assert probability >= scorer.threshold
    assert reasons[0] == "Rule: " + RULE_REASONS[RULE_ACCOUNT_TAKEOVER]
    assert len(reasons) > 1 and all(r.startswith(("Rule: ", "Model: ")) for r in reasons)


def test_saved_model_clears_an_everyday_payment(scorer):
    probability, reasons = scorer.score_transaction(EVERYDAY)
    assert probability < scorer.threshold
    assert reasons == []
