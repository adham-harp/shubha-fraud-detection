import sqlite3
from pathlib import Path

import pytest

SCHEMA = Path(__file__).resolve().parents[1] / "src" / "shubha" / "db" / "schema.sql"

TABLES = {"transaction_types", "accounts", "transactions", "fraud_labels", "predictions_log"}


@pytest.fixture
def conn():
    """A fresh in-memory database built from schema.sql, with foreign keys switched on."""
    connection = sqlite3.connect(":memory:")
    connection.executescript(SCHEMA.read_text(encoding="utf-8"))
    connection.execute("PRAGMA foreign_keys = ON")  # SQLite ignores foreign keys unless this is on
    yield connection
    connection.close()


def test_all_five_tables_exist(conn):
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    assert {name for (name,) in rows} == TABLES


def test_sample_rows_can_be_inserted_and_read_back(conn):
    conn.execute("INSERT INTO transaction_types (type_name) VALUES ('TRANSFER')")
    conn.execute("INSERT INTO accounts (account_name) VALUES ('C1'), ('C2')")
    conn.execute(
        "INSERT INTO transactions (step, type_id, amount, sender_id, receiver_id,"
        " old_balance_orig, new_balance_orig, old_balance_dest, new_balance_dest)"
        " VALUES (1, 1, 100.0, 1, 2, 100.0, 0.0, 0.0, 100.0)"
    )
    conn.execute("INSERT INTO fraud_labels (transaction_id, is_fraud) VALUES (1, 1)")
    conn.execute(
        "INSERT INTO predictions_log (transaction_id, model_name, model_version,"
        " fraud_probability, verdict) VALUES (1, 'naive_bayes', 'nb-v1', 0.93, 'FRAUD')"
    )

    row = conn.execute(
        "SELECT ty.type_name, s.account_name, r.account_name, f.is_fraud,"
        "       p.model_version, p.analyst_decision"
        " FROM transactions t"
        " JOIN transaction_types ty ON ty.type_id = t.type_id"
        " JOIN accounts s ON s.account_id = t.sender_id"
        " JOIN accounts r ON r.account_id = t.receiver_id"
        " JOIN fraud_labels f ON f.transaction_id = t.transaction_id"
        " JOIN predictions_log p ON p.transaction_id = t.transaction_id"
    ).fetchone()
    # analyst_decision is empty until an analyst reviews the alert
    assert row == ("TRANSFER", "C1", "C2", 1, "nb-v1", None)


def test_foreign_key_is_enforced(conn):
    # type_id 99 does not exist, so the database must refuse this transaction
    conn.execute("INSERT INTO accounts (account_name) VALUES ('C1')")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO transactions (step, type_id, amount, sender_id, receiver_id,"
            " old_balance_orig, new_balance_orig, old_balance_dest, new_balance_dest)"
            " VALUES (1, 99, 10.0, 1, 1, 0, 0, 0, 0)"
        )
