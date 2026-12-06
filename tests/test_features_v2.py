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


@pytest.mark.parametrize("amount,old,new,expected", [
    (100.0, 100.005, 0.0, "exact_empty"),       # within the 0.01 tolerance
    (100.0, 100.01, 0.0, "mostly_spent"),       # exactly on the tolerance: not emptied
    (100.0, 99.995, 0.0, "exact_empty"),
    (98.0, 100.0, 2.0, "mostly_spent"),         # exactly 2% left is not "near empty"
    (98.1, 100.0, 1.9, "near_empty"),
    (50.0, 100.0, 50.0, "kept"),                # exactly half left is kept
    (50.1, 100.0, 49.9, "mostly_spent"),
    (100.0, 0.0, 30.0, "no_balance"),           # no balance before, whatever comes after
    (100.0, 100.0, 1.0, "near_empty"),          # inconsistent row: amount equals balance but money is left
    (100.0, 100.0, 5.0, "mostly_spent"),        # same, with 5% left (not under 2%)
    (100.0, 50.0, 0.0, "mostly_spent"),         # overdraft rows land in mostly_spent (documented behaviour)
    (1e300, 1e300, 0.0, "exact_empty"),
])
def test_orig_state_boundaries(amount, old, new, expected):
    assert orig_state(amount, old, new) == expected


@pytest.mark.parametrize("amount,band", [(0, "low"), (9_999.99, "low"), (10_000, "medium"), (99_999.99, "medium"),
                                         (100_000, "high"), (999_999.99, "high"), (1_000_000, "very_high"),
                                         (9.2e7, "very_high")])
def test_amount_band_boundaries(amount, band):
    assert extract_features_v2(row(amount=amount))[1] == band


def test_a_row_without_the_new_sender_balance_fails_with_a_key_error():
    incomplete = row()
    del incomplete["newbalanceOrig"]
    with pytest.raises(KeyError, match="newbalanceOrig"):
        extract_features_v2(incomplete)
