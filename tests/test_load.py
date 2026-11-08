import sqlite3

import pandas as pd
import pytest

from shubha.db.load import load_csv

COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
           "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]

ROWS = [
    [1, "TRANSFER", 100.0, "C1", 100.0, 0.0, "C2", 0.0, 100.0, 1, 0],
    [1, "CASH_OUT", 50.0, "C2", 100.0, 50.0, "M1", 0.0, 50.0, 0, 0],
    [2, "PAYMENT", 20.0, "C1", 80.0, 60.0, "M1", 0.0, 20.0, 0, 0],
    [3, "TRANSFER", 10.0, "C3", 500.0, 490.0, "C1", 5.0, 15.0, 0, 0],
]


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "tiny.csv"
    pd.DataFrame(ROWS, columns=COLUMNS).to_csv(path, index=False)
    return path


def query(db_path, sql):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def test_row_counts_match_the_csv(csv_file, tmp_path):
    db = tmp_path / "t.db"
    counts = load_csv(csv_file, db, chunksize=2)  # 2 chunks, to test chunking
    assert counts["transactions"] == 4
    assert counts["fraud_labels"] == 4
    assert counts["transaction_types"] == 3   # TRANSFER, CASH_OUT, PAYMENT
    assert counts["accounts"] == 4            # C1, C2, C3, M1


def test_every_transaction_points_to_real_type_and_accounts(csv_file, tmp_path):
    db = tmp_path / "t.db"
    load_csv(csv_file, db)
    joined = query(db, """
        SELECT COUNT(*) FROM transactions t
        JOIN transaction_types ty ON ty.type_id = t.type_id
        JOIN accounts s ON s.account_id = t.sender_id
        JOIN accounts r ON r.account_id = t.receiver_id
    """)[0][0]
    assert joined == 4
    # the fraud row keeps its label and its type name
    fraud = query(db, """
        SELECT ty.type_name FROM fraud_labels f
        JOIN transactions t ON t.transaction_id = f.transaction_id
        JOIN transaction_types ty ON ty.type_id = t.type_id
        WHERE f.is_fraud = 1
    """)
    assert fraud == [("TRANSFER",)]


def test_loading_twice_does_not_duplicate_rows(csv_file, tmp_path):
    db = tmp_path / "t.db"
    load_csv(csv_file, db)
    counts = load_csv(csv_file, db)
    assert counts["transactions"] == 4


def test_missing_column_raises_clear_error(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame(ROWS, columns=COLUMNS).drop(columns=["isFraud"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="isFraud"):
        load_csv(path, tmp_path / "t.db")
