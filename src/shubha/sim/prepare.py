"""Prepare Shubha-Sim for modelling (docs/sim_spec.md, section "Data use").

Order of work: check the columns, cut the TEST set first (20%, stratified on isFraud, seed 42, natural
fraud rate); the TRAIN sample is every remaining row (the data set itself is balanced, nothing is re-balanced).
The test set is also cut into the console range (steps 1-240) and the held-out range (steps 241-720).
The held-out file is for the final evaluation only.

Usage (from the project root):
    python -m shubha.sim.prepare --input data/raw/shubha_sim.csv --out data/processed/sim
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from shubha.sim.generator import COLUMNS

LABEL = "isFraud"
MONEY_COLUMNS = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
NON_NEGATIVE = MONEY_COLUMNS + ["sender_account_age_days", "recipient_account_age_days", "tx_count_1h",
                                "recipient_reports", "failed_logins_24h", "amount_vs_avg"]
CONSOLE_STEPS = (1, 240)
HELD_OUT_STEPS = (241, 720)
OUTPUT_FILES = ("train_sample.csv", "test_natural.csv", "console_range.csv", "held_out.csv")


def check_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Check the 22 Sim columns and return a copy with exact duplicate rows removed (if any)."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = df[COLUMNS].copy()
    labels = set(df[LABEL].dropna().unique().tolist())
    if df[LABEL].isna().any() or not labels <= {0, 1}:
        raise ValueError("isFraud must be 0 or 1 in every row")
    for col in NON_NEGATIVE:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any():
            raise ValueError(f"column {col} has a missing or non-numeric value")
        if (values < 0).any():
            raise ValueError(f"column {col} has a negative value")
    return df.drop_duplicates().reset_index(drop=True)


def stratified_split(df: pd.DataFrame, test_fraction: float, seed: int):
    """Split df into (pool, test) with the same fraud share in both parts (each class is split separately)."""
    if LABEL not in df.columns:
        raise ValueError(f"column {LABEL!r} not found in the data")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    if not df.index.is_unique:  # the pool is df minus the test rows, found by index label
        raise ValueError("the index of df must be unique (call reset_index(drop=True) first)")
    rng = np.random.default_rng(seed)
    test_parts = []
    for _, group in df.groupby(LABEL):
        chosen = rng.choice(len(group), size=int(round(len(group) * test_fraction)), replace=False)
        test_parts.append(group.iloc[chosen])
    test = pd.concat(test_parts).sort_index()
    return df.drop(index=test.index), test


def split_test_ranges(test: pd.DataFrame) -> tuple:
    """Return (console_range, held_out): steps 1-240 and steps 241-720 of the natural-rate test set."""
    step = test["step"]
    console = test[(step >= CONSOLE_STEPS[0]) & (step <= CONSOLE_STEPS[1])]
    held_out = test[(step >= HELD_OUT_STEPS[0]) & (step <= HELD_OUT_STEPS[1])]
    return console, held_out


def prepare(df: pd.DataFrame, test_fraction: float = 0.2, seed: int = 42) -> dict:
    """Return {'train_sample', 'test_natural', 'console_range', 'held_out'} (test is cut FIRST)."""
    df = check_and_clean(df)
    pool, test = stratified_split(df, test_fraction, seed)
    console, held_out = split_test_ranges(test)
    return {"train_sample": pool, "test_natural": test, "console_range": console, "held_out": held_out}


def main(argv=None) -> int:
    """Command line entry point; refuses to overwrite any output file."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    out = Path(args.out)
    existing = [name for name in OUTPUT_FILES if (out / name).exists()]
    if existing:
        print(f"error: {existing} already exist in {out}; refusing to overwrite", file=sys.stderr)
        return 2
    try:
        parts = prepare(pd.read_csv(args.input), seed=args.seed)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in parts.items():
        frame.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(frame):,} rows, {int(frame[LABEL].sum()):,} fraud ({frame[LABEL].mean():.4%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
