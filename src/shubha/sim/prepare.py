"""Prepare Shubha-Sim for modelling (docs/sim_spec.md, section "Data use").

Order of work: check the columns, cut the TEST set first (20%, stratified on isFraud, seed 42, natural
fraud rate), then build the TRAIN sample from the remaining pool with 40% fraud and 60% legitimate rows.
The test set is also cut into the console range (steps 1-240) and the held-out range (steps 241-720).
The held-out file is for the final evaluation only.

Usage (from the project root):
    python -m shubha.sim.prepare --input data/raw/shubha_sim.csv --out data/processed/sim
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from shubha.sampling import stratified_split
from shubha.sim.generator import COLUMNS

LABEL = "isFraud"
MONEY_COLUMNS = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
NON_NEGATIVE = MONEY_COLUMNS + ["sender_account_age_days", "recipient_account_age_days", "tx_count_1h",
                                "recipient_reports", "failed_logins_24h", "amount_vs_avg"]
FRAUD_SHARE = 0.4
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


def build_train_sample(pool: pd.DataFrame, fraud_share: float = FRAUD_SHARE, seed: int = 42) -> pd.DataFrame:
    """Keep ALL pool fraud rows and enough legitimate rows to make fraud exactly `fraud_share` of the sample.

    If the pool has too few legitimate rows, fraud rows are sampled down instead."""
    if not 0 < fraud_share < 1:
        raise ValueError("fraud_share must be between 0 and 1")
    fraud = pool[pool[LABEL] == 1]
    legit = pool[pool[LABEL] == 0]
    if fraud.empty or legit.empty:
        raise ValueError("both classes must be present in the pool")
    n_legit = round(len(fraud) * (1 - fraud_share) / fraud_share)
    if n_legit > len(legit):
        n_legit = len(legit)
        fraud = fraud.sample(n=round(n_legit * fraud_share / (1 - fraud_share)), random_state=seed)
    legit = legit.sample(n=n_legit, random_state=seed)
    return pd.concat([fraud, legit]).sort_index()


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
    train = build_train_sample(pool, FRAUD_SHARE, seed)
    console, held_out = split_test_ranges(test)
    return {"train_sample": train, "test_natural": test, "console_range": console, "held_out": held_out}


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
