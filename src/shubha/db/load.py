"""Load the PaySim sample into the SQLite database.

Why this file exists
- The project needs a relational database that is created AND loaded (milestone M2).
- The web app will read its numbers from this database, not from CSV files.

How it works
1. Create an empty database from schema.sql.
2. Read the CSV in chunks (so memory stays small).
3. Give every transaction type and every account a small integer id, and store
   each transaction with those ids (this is what keeps the tables normalized).

Usage (from the project root):
    python -m shubha.db.load --input data/processed/train_sample.csv --db data/shubha.db
"""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

DEFAULT_SCHEMA = Path(__file__).with_name("schema.sql")

REQUIRED_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
]


def check_columns(df: pd.DataFrame) -> None:
    """Stop early with a clear message if the CSV is missing a column."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")


def create_database(db_path: Path, schema_path: Path = DEFAULT_SCHEMA,
                    overwrite: bool = True) -> sqlite3.Connection:
    """Create a new database from the schema file and return the connection."""
    db_path = Path(db_path)
    if db_path.exists():
        if not overwrite:
            raise FileExistsError(f"{db_path} already exists")
        db_path.unlink()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(Path(schema_path).read_text(encoding="utf-8"))
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _ids_for(values, known: dict) -> list:
    """Return [(id, value)] for values not seen yet, and add them to `known`."""
    new_rows = []
    for value in values:
        if value not in known:
            known[value] = len(known) + 1
            new_rows.append((known[value], value))
    return new_rows


def load_csv(csv_path, db_path, schema_path: Path = DEFAULT_SCHEMA,
             chunksize: int = 50_000, overwrite: bool = True) -> dict:
    """Load the CSV into a fresh database. Returns the row counts per table."""
    conn = create_database(db_path, schema_path, overwrite)
    type_ids: dict = {}
    account_ids: dict = {}
    next_transaction_id = 1

    for chunk in pd.read_csv(csv_path, chunksize=chunksize):
        check_columns(chunk)

        conn.executemany(
            "INSERT INTO transaction_types (type_id, type_name) VALUES (?, ?)",
            _ids_for(chunk["type"].unique(), type_ids),
        )
        names = pd.concat([chunk["nameOrig"], chunk["nameDest"]]).unique()
        conn.executemany(
            "INSERT INTO accounts (account_id, account_name) VALUES (?, ?)",
            _ids_for(names, account_ids),
        )

        n = len(chunk)
        ids = range(next_transaction_id, next_transaction_id + n)
        next_transaction_id += n

        conn.executemany(
            "INSERT INTO transactions (transaction_id, step, type_id, amount, sender_id,"
            " receiver_id, old_balance_orig, new_balance_orig, old_balance_dest,"
            " new_balance_dest) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            zip(
                ids,
                chunk["step"].astype(int),
                chunk["type"].map(type_ids),
                chunk["amount"].astype(float),
                chunk["nameOrig"].map(account_ids),
                chunk["nameDest"].map(account_ids),
                chunk["oldbalanceOrg"].astype(float),
                chunk["newbalanceOrig"].astype(float),
                chunk["oldbalanceDest"].astype(float),
                chunk["newbalanceDest"].astype(float),
            ),
        )
        conn.executemany(
            "INSERT INTO fraud_labels (transaction_id, is_fraud, is_flagged_fraud)"
            " VALUES (?, ?, ?)",
            zip(ids, chunk["isFraud"].astype(int), chunk["isFlaggedFraud"].astype(int)),
        )
        conn.commit()

    counts = {
        table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in ("transaction_types", "accounts", "transactions", "fraud_labels")
    }
    conn.close()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", required=True, help="path to the sample CSV")
    parser.add_argument("--db", default="data/shubha.db", help="database file to create")
    parser.add_argument("--chunksize", type=int, default=50_000)
    args = parser.parse_args()

    counts = load_csv(args.input, args.db, chunksize=args.chunksize)
    for table, count in counts.items():
        print(f"{table}: {count:,} rows")


if __name__ == "__main__":
    main()
