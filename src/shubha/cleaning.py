"""Clean the raw PaySim data and save it as data/processed/clean.csv.

What this file does (and, just as important, what it does NOT do)
- It removes exact duplicate rows (if any).
- It CHECKS that no amount or balance is negative, and stops with an error if one is.
- It makes sure the label isFraud is an integer, 0 or 1.
- It never renames columns and never drops a row without a written reason,
  because the sampling code and the database loader depend on the original names.

Usage (from the project root):
    python -m shubha.cleaning
    python -m shubha.cleaning --input data/raw/some_file.csv --out data/processed/clean.csv
"""

import argparse
from pathlib import Path

import pandas as pd

# The 11 PaySim columns. We only check they exist; we never rename or reorder them.
EXPECTED_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
]

# Columns that hold money. A real balance or amount can never be below zero.
MONEY_COLUMNS = ["amount", "oldbalanceOrg", "newbalanceOrig",
                 "oldbalanceDest", "newbalanceDest"]

LABEL_COLUMN = "isFraud"


def check_columns(df: pd.DataFrame) -> None:
    """Stop early with a clear message if a PaySim column is missing."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Data is missing columns: {missing}")


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that are identical in all 11 columns, keeping the first one."""
    # Reason: two rows equal in EVERY column (same step, same sender, same receiver,
    # same amount and balances) are the same transaction loaded twice. Keeping both
    # would count one event two times in the fraud rate and in training.
    # We keep the FIRST copy so one real transaction is still there.
    return df.drop_duplicates(keep="first")


def check_no_negative_money(df: pd.DataFrame) -> None:
    """Raise an error if any amount or balance is below zero."""
    # Reason: money in PaySim cannot be negative, so a negative value means the file
    # is damaged. We raise an error instead of deleting those rows: deleting silently
    # could hide a problem and could remove fraud rows without anyone noticing.
    for column in MONEY_COLUMNS:
        n_negative = int((df[column] < 0).sum())
        if n_negative > 0:
            raise ValueError(f"Column '{column}' has {n_negative} negative values")


def fix_label(df: pd.DataFrame) -> pd.DataFrame:
    """Make isFraud an integer column that contains only 0 and 1."""
    # Reason: the model and the SQL schema expect a clean 0/1 label. Text such as
    # "1" or a float such as 1.0 is converted. A value that is not 0 or 1 (or is
    # missing) cannot be guessed, so we stop instead of changing or deleting it.
    labels = pd.to_numeric(df[LABEL_COLUMN], errors="coerce")
    bad = labels.isna() | ~labels.isin([0, 1])
    if bad.any():
        raise ValueError(f"'{LABEL_COLUMN}' has {int(bad.sum())} values that are not 0 or 1")
    df[LABEL_COLUMN] = labels.astype("int64")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean copy of the PaySim DataFrame (the input is not changed)."""
    check_columns(df)
    # Reason for NOT deleting more: rows with amount 0 and rows with zero balances
    # are strange but they come from the simulator. In the full data all 16 rows with
    # amount 0 are CASH_OUT rows labelled fraud (see notebooks/00_data_inspection.ipynb),
    # so removing them would remove fraud examples. We keep them.
    out = remove_duplicates(df).copy()  # .copy() so we never edit the caller's table
    check_no_negative_money(out)
    out = fix_label(out)
    return out


def find_raw_csv(raw_dir: Path) -> Path:
    """Return the one CSV file inside raw_dir, or explain what is wrong."""
    files = sorted(Path(raw_dir).glob("*.csv"))
    if len(files) == 0:
        raise FileNotFoundError(f"No CSV file in {raw_dir}. Download PaySim first (see data/README.md).")
    if len(files) > 1:
        raise FileNotFoundError(f"More than one CSV in {raw_dir}; choose one with --input.")
    return files[0]


def main() -> None:
    """Read the raw CSV, clean it, and write data/processed/clean.csv."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", default=None, help="raw CSV (default: the only CSV in data/raw)")
    parser.add_argument("--out", default="data/processed/clean.csv", help="output CSV")
    args = parser.parse_args()

    in_path = Path(args.input) if args.input else find_raw_csv(Path("data/raw"))
    df = pd.read_csv(in_path)  # about 470 MB: needs a few GB of free memory
    rows_before = len(df)

    cleaned = clean(df)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(out_path, index=False)  # index=False keeps the original 11 columns only

    print(f"read    : {rows_before:,} rows from {in_path.name}")
    print(f"removed : {rows_before - len(cleaned):,} duplicate rows")
    print(f"wrote   : {len(cleaned):,} rows to {out_path}")


if __name__ == "__main__":
    main()
