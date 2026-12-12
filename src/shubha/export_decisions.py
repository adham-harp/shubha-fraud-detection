"""Write the analyst decisions of one model version to a CSV file, so the next model version can learn from them.

Why this file exists
- The console saves every analyst decision (fraud or legitimate) next to the prediction it was made on. This offline
  tool turns those decisions into a plain file with two columns, transaction_id and decision.
- It is a tool for the person who trains the next model. The console never imports it or runs it.

Safety
- The database is opened read-only, and the connection refuses to read any table except predictions_log and
  transactions, so the answer key can never end up in the file or be read by mistake.
- The output file is created only if it does not exist (an existing file, even a link, is never overwritten). A run
  that fails leaves no half-written file behind.
- Only transactions of the console range (steps 1 to 250) are exported: a held-out step never leaves the database.
- When a transaction was scored and decided more than once, the decision on its latest decided prediction is used,
  so every transaction appears once.

Why the file can differ from the Overview
- The Overview, the alert queue and the other pages count the latest prediction of each transaction only, so a
  re-score can lower their alert and decided counts. This file keeps every decision an analyst ever made (the latest
  decided prediction of each transaction), including one made on a prediction that a later re-score replaced.

Careful before training on the file
- The decisions are made on rows of the test split (the console range, steps 1 to 250). If they are used for
  training, those rows are no longer unseen: use a fresh split, or keep them out of any later final
  evaluation.

Usage (from the project root):
    python -m shubha.export_decisions --db data/console.db --model-version nb-v3 --out decisions-nb-v3.csv

Exit codes: 0 done, 2 bad arguments or a database that cannot be read.
"""
import argparse
import csv
import os
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from shubha.replay import CONSOLE_LAST_STEP

CONSOLE_FIRST_STEP = 1
VERSION_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,100}", re.ASCII)
ALLOWED_TABLES = ("predictions_log", "transactions")
HEADER = ("transaction_id", "decision")
DECISIONS = ("fraud", "legitimate")
TEST_SPLIT_NOTE = (
    "These decisions are made on rows of the test split (the console range, steps 1 to 250). "
    "If they are used for training, those rows are no longer unseen: use a fresh split, "
    "or keep them out of any later final evaluation.")
RESCORE_NOTE = (
    "The console pages count the latest prediction of each transaction only; this file keeps the decision on the "
    "latest decided prediction of each transaction, so after a re-score it can hold more decisions than the Overview "
    "shows.")
DECISIONS_SQL = (
    "SELECT p.transaction_id, p.analyst_decision FROM predictions_log p "
    "JOIN transactions t ON t.transaction_id = p.transaction_id "
    "WHERE p.model_version = ? AND p.analyst_decision IN ('fraud', 'legitimate') AND t.step BETWEEN ? AND ? "
    "AND p.prediction_id = (SELECT MAX(q.prediction_id) FROM predictions_log q "
    "WHERE q.transaction_id = p.transaction_id AND q.model_version = p.model_version "
    "AND q.analyst_decision IS NOT NULL) "
    "ORDER BY p.transaction_id"
)


class UsageError(Exception):
    """A bad argument or an unreadable database; the message is safe to print."""


def _allow_only_the_two_tables(action, arg1, arg2, db_name, source):
    if action == sqlite3.SQLITE_READ and arg1 not in ALLOWED_TABLES and not str(arg1).startswith("sqlite_"):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def check_version(text):
    """The model version if it is 1 to 100 letters, digits, dots, dashes or underscores. Raises UsageError."""
    if not isinstance(text, str) or VERSION_PATTERN.fullmatch(text) is None:
        raise UsageError("--model-version must be 1 to 100 letters, digits, dots, dashes or underscores.")
    return text


def read_decisions(db_path, version):
    """[(transaction_id, decision), ...] of one model version, one per transaction, ordered by transaction_id."""
    path = Path(db_path)
    if not path.is_file():
        raise UsageError("--db is not an existing file.")
    uri = path.resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=2)) as conn:
            conn.set_authorizer(_allow_only_the_two_tables)
            return conn.execute(DECISIONS_SQL, (version, CONSOLE_FIRST_STEP, CONSOLE_LAST_STEP)).fetchall()
    except sqlite3.Error:
        raise UsageError("--db could not be read as a Shubha database.") from None


def write_csv(out_path, rows):
    """Create out_path (never overwrite) and write the header and the rows. Removes the file again if writing fails."""
    try:
        handle = open(out_path, "x", newline="", encoding="utf-8")
    except FileExistsError:
        raise UsageError("--out already exists; this tool never overwrites a file. Choose a new name.") from None
    except OSError:
        raise UsageError("--out could not be created (does its folder exist?).") from None
    try:
        with handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows(rows)
    except BaseException:                       # also Ctrl-C: never leave a half-written file behind
        try:
            os.unlink(out_path)
        except OSError:
            pass
        raise


def main(argv=None):
    """Command line entry point; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--db", required=True, help="the console database (opened read-only)")
    parser.add_argument("--model-version", required=True, help="the model version whose decisions to export")
    parser.add_argument("--out", required=True, help="the new CSV file (an existing file is never overwritten)")
    args = parser.parse_args(argv)
    try:
        version = check_version(args.model_version)
        rows = read_decisions(args.db, version)
        write_csv(args.out, rows)
    except UsageError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    fraud = sum(1 for _, decision in rows if decision == "fraud")
    print(f"model version: {version}")
    print(f"decisions exported: {len(rows)}")
    print(f"fraud: {fraud}")
    print(f"legitimate: {len(rows) - fraud}")
    print(f"file: {args.out}")
    print(f"Note: {TEST_SPLIT_NOTE}")
    print(f"Note: {RESCORE_NOTE}")
    if not rows:
        print("Note: no analyst decision of this model version was found, so the file holds only the header.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
