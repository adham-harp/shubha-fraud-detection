import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest

from shubha.db.load import load_csv

REAL_SCHEMA = Path(__file__).resolve().parents[1] / "src" / "shubha" / "db" / "schema.sql"

COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
           "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]

# A small schema owned by the tests, so they do not depend on the team's schema.sql.
# (Column names follow the plan in the database issue; update them if the real schema differs.)
TEST_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS transaction_types (
    type_id   INTEGER PRIMARY KEY,
    type_name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS accounts (
    account_id   INTEGER PRIMARY KEY,
    account_name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id   INTEGER PRIMARY KEY,
    step             INTEGER NOT NULL,
    type_id          INTEGER NOT NULL REFERENCES transaction_types(type_id),
    amount           REAL NOT NULL,
    sender_id        INTEGER NOT NULL REFERENCES accounts(account_id),
    receiver_id      INTEGER NOT NULL REFERENCES accounts(account_id),
    old_balance_orig REAL NOT NULL,
    new_balance_orig REAL NOT NULL,
    old_balance_dest REAL NOT NULL,
    new_balance_dest REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_transactions_type ON transactions(type_id);

CREATE TABLE IF NOT EXISTS fraud_labels (
    transaction_id   INTEGER PRIMARY KEY REFERENCES transactions(transaction_id),
    is_fraud         INTEGER NOT NULL CHECK (is_fraud IN (0, 1)),
    is_flagged_fraud INTEGER NOT NULL CHECK (is_flagged_fraud IN (0, 1))
);

CREATE TABLE IF NOT EXISTS predictions_log (
    prediction_id    INTEGER PRIMARY KEY,
    transaction_id   INTEGER REFERENCES transactions(transaction_id),
    created_at       TEXT NOT NULL,
    model_name       TEXT NOT NULL,
    model_version    TEXT NOT NULL,
    fraud_probability REAL NOT NULL,
    verdict          TEXT NOT NULL,
    reasons          TEXT,
    analyst_decision TEXT,
    reviewed_at      TEXT
);
"""

ROWS = [
    [1, "TRANSFER", 100.0, "C1", 100.0, 0.0, "C2", 0.0, 100.0, 1, 0],
    [1, "CASH_OUT", 50.0, "C2", 100.0, 50.0, "M1", 0.0, 50.0, 0, 0],
    [2, "PAYMENT", 20.0, "C1", 80.0, 60.0, "M1", 0.0, 20.0, 0, 0],
    [3, "TRANSFER", 10.0, "C3", 500.0, 490.0, "C1", 5.0, 15.0, 0, 0],
]


@pytest.fixture(params=["test_schema", "real_schema"])
def schema_file(request, tmp_path):
    """Every loader test runs twice: on the small test schema and on the real schema.sql."""
    if request.param == "real_schema":
        return REAL_SCHEMA
    path = tmp_path / "test_schema.sql"
    path.write_text(TEST_SCHEMA, encoding="utf-8")
    return path


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "tiny.csv"
    pd.DataFrame(ROWS, columns=COLUMNS).to_csv(path, index=False)
    return path


def query(db_path, sql):
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute(sql).fetchall()


def test_row_counts_match_the_csv(csv_file, schema_file, tmp_path):
    db = tmp_path / "t.db"
    counts = load_csv(csv_file, db, schema_file, chunksize=2)  # 2 chunks, to test chunking
    assert counts["transactions"] == 4
    assert counts["fraud_labels"] == 4
    assert counts["transaction_types"] == 3   # TRANSFER, CASH_OUT, PAYMENT
    assert counts["accounts"] == 4            # C1, C2, C3, M1


def test_every_transaction_points_to_real_type_and_accounts(csv_file, schema_file, tmp_path):
    db = tmp_path / "t.db"
    load_csv(csv_file, db, schema_file)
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


def test_loading_twice_does_not_duplicate_rows(csv_file, schema_file, tmp_path):
    db = tmp_path / "t.db"
    load_csv(csv_file, db, schema_file)
    counts = load_csv(csv_file, db, schema_file, overwrite=True)  # explicit full rebuild
    assert counts["transactions"] == 4


def add_reviewed_prediction(db_path):
    """Store one prediction with an analyst decision, as the web app would."""
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO predictions_log (transaction_id, created_at, model_name, model_version,"
            " fraud_probability, verdict, reasons, analyst_decision, reviewed_at)"
            " VALUES (1, '2026-11-30 10:00:00', 'naive_bayes', 'nb-v1', 0.9, 'FRAUD', '[]',"
            " 'fraud', '2026-11-30 10:05:00')"
        )


def test_default_load_refuses_existing_database_and_keeps_decisions(csv_file, schema_file, tmp_path):
    db = tmp_path / "t.db"
    load_csv(csv_file, db, schema_file)
    add_reviewed_prediction(db)
    with pytest.raises(FileExistsError, match="--rebuild"):
        load_csv(csv_file, db, schema_file)  # safe default: nothing is deleted
    assert query(db, "SELECT analyst_decision FROM predictions_log") == [("fraud",)]
    assert query(db, "SELECT COUNT(*) FROM transactions") == [(4,)]


def test_rebuild_flag_recreates_the_database(csv_file, schema_file, tmp_path):
    db = tmp_path / "t.db"
    load_csv(csv_file, db, schema_file)
    add_reviewed_prediction(db)
    counts = load_csv(csv_file, db, schema_file, overwrite=True)
    assert counts["transactions"] == 4
    assert query(db, "SELECT COUNT(*) FROM predictions_log") == [(0,)]


def test_cli_without_rebuild_keeps_existing_database(csv_file, tmp_path, monkeypatch, capsys):
    from shubha.db import load

    db = tmp_path / "t.db"
    load_csv(csv_file, db)
    add_reviewed_prediction(db)
    monkeypatch.setattr("sys.argv", ["load", "--input", str(csv_file), "--db", str(db)])
    with pytest.raises(SystemExit) as exc:
        load.main()
    assert exc.value.code != 0
    assert "--rebuild" in capsys.readouterr().err
    assert query(db, "SELECT COUNT(*) FROM predictions_log") == [(1,)]


def test_cli_rebuild_reports_what_it_deletes(csv_file, tmp_path, monkeypatch, capsys):
    from shubha.db import load

    db = tmp_path / "t.db"
    load_csv(csv_file, db)
    add_reviewed_prediction(db)
    monkeypatch.setattr("sys.argv", ["load", "--input", str(csv_file), "--db", str(db), "--rebuild"])
    load.main()
    out = capsys.readouterr().out
    assert "1 predictions_log rows" in out and "1 analyst decisions" in out
    assert "transactions: 4 rows" in out


def test_missing_column_raises_clear_error(schema_file, tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame(ROWS, columns=COLUMNS).drop(columns=["isFraud"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="isFraud"):
        load_csv(path, tmp_path / "t.db", schema_file)

def test_rebuild_with_bad_input_keeps_the_old_database(csv_file, schema_file, tmp_path):
    db = tmp_path / "t.db"
    load_csv(csv_file, db, schema_file)
    add_reviewed_prediction(db)
    bad = tmp_path / "bad.csv"
    pd.DataFrame(ROWS, columns=COLUMNS).drop(columns=["isFraud"]).to_csv(bad, index=False)
    for wrong_input in (tmp_path / "typo.csv", bad):
        with pytest.raises((FileNotFoundError, ValueError)):
            load_csv(wrong_input, db, schema_file, overwrite=True)
        assert query(db, "SELECT analyst_decision FROM predictions_log") == [("fraud",)]


def test_failed_load_leaves_no_partial_database(schema_file, tmp_path):
    path = tmp_path / "broken.csv"
    rows = ROWS + [[4, "TRANSFER", "not a number", "C9", 1.0, 0.0, "C8", 0.0, 1.0, 0, 0]]
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)
    db = tmp_path / "t.db"
    with pytest.raises(ValueError):
        load_csv(path, db, schema_file, chunksize=2)
    assert not db.exists()


def test_rebuild_with_a_bad_value_keeps_the_old_database(csv_file, schema_file, tmp_path):
    db = tmp_path / "t.db"
    load_csv(csv_file, db, schema_file)
    add_reviewed_prediction(db)
    broken = tmp_path / "broken.csv"
    rows = ROWS + [[4, "TRANSFER", "not a number", "C9", 1.0, 0.0, "C8", 0.0, 1.0, 0, 0]]
    pd.DataFrame(rows, columns=COLUMNS).to_csv(broken, index=False)
    with pytest.raises(ValueError):
        load_csv(broken, db, schema_file, chunksize=2, overwrite=True)
    assert query(db, "SELECT analyst_decision FROM predictions_log") == [("fraud",)]
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith("t.db")] == ["t.db"]  # no temp file left


def test_bad_schema_leaves_no_database_file(csv_file, tmp_path):
    db = tmp_path / "t.db"
    with pytest.raises(FileNotFoundError):
        load_csv(csv_file, db, tmp_path / "missing.sql")
    assert not any(p.name.startswith("t.db") for p in tmp_path.iterdir())


def test_cli_rebuild_on_a_folder_gives_a_clear_error(csv_file, tmp_path, monkeypatch, capsys):
    from shubha.db import load

    folder = tmp_path / "data"
    folder.mkdir()
    monkeypatch.setattr("sys.argv", ["load", "--input", str(csv_file), "--db", str(folder), "--rebuild"])
    with pytest.raises(SystemExit) as exc:
        load.main()
    assert exc.value.code != 0
    assert "not a database file" in capsys.readouterr().err
