"""The v2 behaviour features: hand-checked values, no look into the future, file order does not matter."""
import numpy as np
import pandas as pd
import pytest

from shubha.ai import real_features as rf


def frame():
    return pd.DataFrame({
        "TransactionID": [10, 11, 12, 13, 14, 15],
        "TransactionDT": [100, 200, 300, 400, 500, 600],
        "TransactionAmt": [10.0, 30.0, 20.0, 5.5, 100.0, 7.0],
        "card1": [1, 1, 2, 1, 2, 1],
        "addr1": [5, 5, 5, 5, 5, np.nan],
        "D1": [0, 0, 0, 0, 0, 0],
        "P_emaildomain": ["a", "a", "b", "b", "b", None],
    })


def test_hand_checked_card_history():
    f = rf.engineered_features(frame())
    assert list(f["card_count_before"]) == [0, 1, 0, 2, 1, 3]
    assert np.isnan(f["card_seconds_since_last"][0]) and f["card_seconds_since_last"][1] == 100
    assert f["card_seconds_since_last"][3] == 200                       # card 1: 200 -> 400
    assert f["card_amount_mean_before"][1] == 10.0 and f["card_amount_mean_before"][3] == 20.0
    assert f["card_amount_ratio"][1] == 3.0
    assert np.isnan(f["card_amount_mean_before"][0]) and np.isnan(f["card_amount_ratio"][0])
    assert f["amount_cents"][3] == 50.0


def test_client_key_needs_the_address():
    f = rf.engineered_features(frame())
    assert np.isnan(f["client_count_before"][5])                      # no addr1
    assert f["client_count_before"][3] == 2                           # same card, address and account day


def test_missing_d1_makes_client_features_missing_but_card_features_work():
    df = frame()
    df["D1"] = np.nan
    f = rf.engineered_features(df)
    assert np.isnan(f["client_count_before"]).all() and not np.isnan(f["card_count_before"]).any()


def test_the_future_never_changes_the_past():
    base = frame()
    changed = frame()
    changed.loc[5, ["TransactionAmt", "card1"]] = [9999.0, 1]
    changed.loc[4, "TransactionAmt"] = 1.0
    a, b = rf.engineered_features(base), rf.engineered_features(changed)
    for name in rf.ENGINEERED:
        assert np.array_equal(a[name][:4], b[name][:4], equal_nan=True), name


def test_file_order_does_not_matter():
    base = frame()
    shuffled = base.sample(frac=1.0, random_state=4)
    a, b = rf.engineered_features(base), rf.engineered_features(shuffled)
    for name in rf.ENGINEERED:
        assert np.array_equal(a[name], b[name].reshape(-1)[np.argsort(shuffled.index.to_numpy())], equal_nan=True), name


def test_ties_in_time_are_broken_by_transaction_id():
    df = frame()
    df["TransactionDT"] = 100
    f = rf.engineered_features(df)
    assert list(f["card_count_before"]) == [0, 1, 0, 2, 1, 3]


def test_output_is_finite_or_nan_never_infinite():
    df = frame()
    df["TransactionAmt"] = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    f = rf.engineered_features(df)
    assert all(not np.isinf(v).any() for v in f.values())


def test_missing_required_column_is_refused():
    with pytest.raises(ValueError):
        rf.engineered_features(frame().drop(columns=["card1"]))
