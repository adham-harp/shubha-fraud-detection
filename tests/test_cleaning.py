import pandas as pd
import pytest

from shubha.cleaning import EXPECTED_COLUMNS, clean, find_raw_csv


def make_df():
    """Three valid PaySim-like rows (one fraud)."""
    return pd.DataFrame({
        "step": [1, 1, 2],
        "type": ["PAYMENT", "TRANSFER", "CASH_OUT"],
        "amount": [10.0, 500.0, 500.0],
        "nameOrig": ["C1", "C2", "C2"],
        "oldbalanceOrg": [100.0, 500.0, 0.0],
        "newbalanceOrig": [90.0, 0.0, 0.0],
        "nameDest": ["M1", "C3", "C4"],
        "oldbalanceDest": [0.0, 0.0, 0.0],
        "newbalanceDest": [0.0, 500.0, 500.0],
        "isFraud": [0, 1, 1],
        "isFlaggedFraud": [0, 0, 0],
    })


def test_removes_exact_duplicates_only():
    df = pd.concat([make_df(), make_df().iloc[[0]]], ignore_index=True)
    out = clean(df)
    assert len(out) == 3  # the repeated row is gone, the others stay


def test_keeps_column_names_and_order():
    assert list(clean(make_df()).columns) == EXPECTED_COLUMNS


def test_keeps_zero_amount_rows():
    df = make_df()
    df.loc[0, "amount"] = 0.0  # zero is strange but not negative: must NOT be deleted
    assert len(clean(df)) == 3


def test_negative_amount_raises():
    df = make_df()
    df.loc[1, "amount"] = -5.0
    with pytest.raises(ValueError, match="amount"):
        clean(df)


def test_negative_balance_raises():
    df = make_df()
    df.loc[2, "newbalanceDest"] = -1.0
    with pytest.raises(ValueError, match="newbalanceDest"):
        clean(df)


def test_label_becomes_integer_zero_or_one():
    df = make_df()
    df["isFraud"] = df["isFraud"].astype(float).astype(str)  # "0.0", "1.0"
    out = clean(df)
    assert pd.api.types.is_integer_dtype(out["isFraud"])
    assert set(out["isFraud"]) <= {0, 1}


def test_bad_label_value_raises():
    df = make_df()
    df.loc[0, "isFraud"] = 2
    with pytest.raises(ValueError, match="isFraud"):
        clean(df)


def test_missing_column_raises():
    with pytest.raises(ValueError, match="missing columns"):
        clean(make_df().drop(columns=["step"]))


def test_input_table_is_not_changed():
    df = make_df()
    df["isFraud"] = df["isFraud"].astype(float)
    clean(df)
    assert df["isFraud"].dtype == float  # clean() worked on a copy


def test_find_raw_csv_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_raw_csv(tmp_path)  # empty folder
    (tmp_path / "a.csv").write_text("x")
    assert find_raw_csv(tmp_path).name == "a.csv"
    (tmp_path / "b.csv").write_text("x")
    with pytest.raises(FileNotFoundError):
        find_raw_csv(tmp_path)  # two files: ambiguous
