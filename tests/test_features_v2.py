import pytest

from shubha.ai.features_v2 import FEATURE_NAMES_V2, extract_features_v2, orig_state


def row(**kw):
    base = {"type": "TRANSFER", "amount": 181.0, "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0,
            "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
    base.update(kw)
    return base


def test_names_match_output_length():
    assert len(extract_features_v2(row())) == len(FEATURE_NAMES_V2)


def test_account_exactly_emptied():
    assert extract_features_v2(row()) == ["TRANSFER", "low", "exact_empty"]


@pytest.mark.parametrize("amount,old,new,expected", [
    (100.0, 0.0, 0.0, "no_balance"),
    (100.0, 100.0, 0.0, "exact_empty"),
    (99.0, 100.0, 1.0, "near_empty"),          # 1% left: not exactly emptied
    (60.0, 100.0, 40.0, "mostly_spent"),
    (10.0, 100.0, 90.0, "kept"),
    (50.0, 100.0, 0.0, "mostly_spent"),        # new balance zero but amount differs from old balance
])
def test_orig_state(amount, old, new, expected):
    assert orig_state(amount, old, new) == expected


def test_amount_bands():
    assert extract_features_v2(row(amount=9_999.0))[1] == "low"
    assert extract_features_v2(row(amount=10_000.0))[1] == "medium"
    assert extract_features_v2(row(amount=1_000_000.0))[1] == "very_high"


def test_works_with_naive_bayes():
    from shubha.ai.naive_bayes import NaiveBayes
    rows = [row(), row(amount=10.0, oldbalanceOrg=500.0, newbalanceOrig=490.0, type="PAYMENT")]
    model = NaiveBayes().fit([extract_features_v2(r) for r in rows], [1, 0])
    fraud_p, legit_p = model.predict_proba([extract_features_v2(r) for r in rows])
    assert fraud_p > legit_p
