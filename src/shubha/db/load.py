"""Load the PaySim sample into the SQLite database.

Why this file exists
- The project needs a relational database that is created AND loaded (milestone M2).
- The web app will read its numbers from this database, not from CSV files.

How it works
1. Create an empty database from schema.sql.
2. Read the CSV in chunks (so memory stays small).
3. Give every transaction type and every account a small integer id, and store
   each transaction with those ids (this is what keeps the tables normalized).

Safety: by default the loader only creates a NEW database. If the file already exists it
stops, so predictions_log and the analyst decisions are never deleted by accident. A full
rebuild (delete and recreate everything) needs the explicit --rebuild flag.

Usage (from the project root):
    python -m shubha.db.load --input data/processed/train_sample.csv --db data/shubha.db
    python -m shubha.db.load --input data/processed/train_sample.csv --db data/shubha.db --rebuild
"""

import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

DEFAULT_SCHEMA = Path(__file__).with_name("schema.sql")

# Fixed SQL text for the row counts (table names cannot be ? placeholders, so no f-string).
COUNT_QUERIES = {
    "transaction_types": "SELECT COUNT(*) FROM transaction_types",
    "accounts": "SELECT COUNT(*) FROM accounts",
    "transactions": "SELECT COUNT(*) FROM transactions",
    "fraud_labels": "SELECT COUNT(*) FROM fraud_labels",
}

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
                    overwrite: bool = False) -> sqlite3.Connection:
    """Create a new database from the schema file and return the connection.

    An existing file is only deleted when overwrite=True (the --rebuild flag).
    """
    db_path = Path(db_path)
    if db_path.exists():
        if not overwrite:
            raise FileExistsError(
                f"{db_path} already exists; nothing was changed. Use --rebuild to delete it and "
                "load again (this also deletes predictions_log and every analyst decision)."
            )
        db_path.unlink()
    schema_sql = Path(schema_path).read_text(encoding="utf-8")  # read first: a missing schema creates no file
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(schema_sql)
        conn.execute("PRAGMA foreign_keys = ON")
    except sqlite3.Error:
        conn.close()
        raise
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
             chunksize: int = 50_000, overwrite: bool = False) -> dict:
    """Load the CSV into a new database (or rebuild it if overwrite=True). Returns the row counts per table."""
    db_path = Path(db_path)
    if db_path.exists() and not overwrite:
        raise FileExistsError(
            f"{db_path} already exists; nothing was changed. Use --rebuild to delete it and "
            "load again (this also deletes predictions_log and every analyst decision)."
        )
    # check the input BEFORE touching any database, so a wrong path or file never costs the old one
    check_columns(pd.read_csv(csv_path, nrows=0))
    # build into a temporary file next to the target; the old database is replaced only after
    # the whole load succeeded, so a failure at any point (schema, bad value) keeps it intact
    tmp_path = db_path.with_name(db_path.name + ".loading")
    conn = None
    try:
        conn = create_database(tmp_path, schema_path, overwrite=True)
        counts = _fill(conn, csv_path, chunksize)
        conn.close()
        conn = None
        os.replace(tmp_path, db_path)
    except BaseException:
        if conn is not None:
            conn.close()
        tmp_path.unlink(missing_ok=True)  # never leave a half-loaded database behind
        raise
    return counts


def _fill(conn: sqlite3.Connection, csv_path, chunksize: int) -> dict:
    """Insert every chunk of the CSV into the open database and return the row counts per table."""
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

    return {table: conn.execute(sql).fetchone()[0] for table, sql in COUNT_QUERIES.items()}


def logged_predictions(db_path) -> tuple:
    """Return (rows in predictions_log, rows with an analyst decision); (0, 0) if there is no such table."""
    try:
        with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            return conn.execute(
                "SELECT COUNT(*), COUNT(analyst_decision) FROM predictions_log"
            ).fetchone()
    except sqlite3.DatabaseError:  # no predictions_log table, not a SQLite file, or cannot be opened
        return 0, 0


def main() -> None:
    """Command line entry point: create the database and load the sample CSV."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", required=True, help="path to the sample CSV")
    parser.add_argument("--db", default="data/shubha.db", help="database file to create")
    parser.add_argument("--chunksize", type=int, default=50_000)
    parser.add_argument("--rebuild", action="store_true",
                        help="delete an existing database first (also deletes predictions_log and analyst decisions)")
    args = parser.parse_args()

    if Path(args.db).exists():
        if not Path(args.db).is_file():
            parser.error(f"{args.db} is not a database file (it is a folder); nothing was changed.")
        if not args.rebuild:
            parser.error(f"{args.db} already exists; nothing was changed. "
                         "Add --rebuild to delete it and load again.")
        n_logged, n_decided = logged_predictions(args.db)
        print(f"--rebuild: replacing {args.db} with {n_logged:,} predictions_log rows "
              f"and {n_decided:,} analyst decisions (kept if the new load fails)")

    counts = load_csv(args.input, args.db, chunksize=args.chunksize, overwrite=args.rebuild)
    for table, count in counts.items():
        print(f"{table}: {count:,} rows")


if __name__ == "__main__":
    main()
