"""DEMO DATA generator: a small, invented, PaySim-SHAPED data set for the Docker demo.

Nothing made here is PaySim and nothing made here may be quoted as a result. The file has the same 11 columns as
``clean.csv`` so the real loader (``python -m shubha.db.load``) and ``python -m shubha.replay_score`` accept it, and
it only holds steps 1 to 250 (the console range), so no held-out step can ever appear.

The generating model (every number is a hand-picked demo setting, none is measured from PaySim). A fixed share of
the rows (3%) are fraud, half TRANSFER and half CASH_OUT; fraud amounts are log-normal with a much higher centre
than normal amounts, and each fraud empties the sender (old balance equals the amount, new balance 0). All other
rows are legitimate: the type mix is PAYMENT 34%, CASH_OUT 30%, CASH_IN 22%, TRANSFER 12%, DEBIT 2%; amounts are
log-normal with a centre and spread per type; the sender holds the amount times a random extra (a few legitimate
rows spend the whole balance or start from a zero balance, so "empties the sender" is not a perfect giveaway); the
receiver's balances are zero for PAYMENT (merchant) and random otherwise. Rows get steps 1 to 250 in turn (every
step has rows) and are written in step order; ``isFlaggedFraud`` is always 0. Everything comes from one numpy
random generator seeded with ``--seed``, so the same ``--rows`` and ``--seed`` always give the same file.

Safety: an existing output file is never overwritten, the file is written to ``<out>.part`` first and renamed when
complete, and the names of real data files (``clean.csv``, ``train_sample.csv``, ``test_natural.csv``,
``console_range.csv``) are refused so a demo file can never take their place.

Usage (from the project root; the Docker image runs it while it is built):
    python -m shubha.demo_data --out demo.csv --rows 5000 --seed 7
Exit codes: 0 done, 2 bad arguments or a refused output.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from shubha.db.load import REQUIRED_COLUMNS
from shubha.replay import CONSOLE_LAST_STEP

FIRST_STEP = 1
LAST_STEP = CONSOLE_LAST_STEP
MIN_ROWS = 1_000
MAX_ROWS = 200_000
DEFAULT_ROWS = 5_000
DEFAULT_SEED = 7
FRAUD_SHARE = 0.03
REFUSED_OUTPUT_NAMES = ("clean.csv", "train_sample.csv", "test_natural.csv", "console_range.csv")

# legitimate rows: type -> (share, log-amount centre, log-amount spread)
LEGIT_TYPES = {
    "PAYMENT": (0.34, 8.7, 1.0),
    "CASH_OUT": (0.30, 11.4, 1.0),
    "CASH_IN": (0.22, 11.6, 0.9),
    "TRANSFER": (0.12, 11.9, 1.2),
    "DEBIT": (0.02, 7.0, 1.0),
}
FRAUD_TYPES = ("TRANSFER", "CASH_OUT")
FRAUD_AMOUNT_CENTRE, FRAUD_AMOUNT_SPREAD = 13.0, 1.0
EMPTYING_LEGIT_SHARE = 0.02   # legitimate TRANSFER/CASH_OUT rows that spend the whole balance
ZERO_BALANCE_SHARE = 0.03     # legitimate rows whose sender starts with a zero balance
ACCOUNT_BASE = 100_000_000


class RefusedError(Exception):
    """The arguments or the output path were refused before anything was written (exit code 2)."""


def _account_names(rng, prefix: str, count: int) -> np.ndarray:
    """Return `count` different account names such as C123456789."""
    numbers = rng.choice(900_000_000, size=count, replace=False) + ACCOUNT_BASE
    return np.char.add(prefix, numbers.astype(str))


def generate(rows: int = DEFAULT_ROWS, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Return the demo transactions as a DataFrame with the 11 clean-CSV columns, sorted by step."""
    if isinstance(rows, bool) or not isinstance(rows, (int, np.integer)) or not MIN_ROWS <= rows <= MAX_ROWS:
        raise ValueError(f"rows must be a whole number from {MIN_ROWS} to {MAX_ROWS}.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a whole number of 0 or more.")
    rows = int(rows)
    rng = np.random.default_rng(int(seed))

    n_fraud = int(round(rows * FRAUD_SHARE))
    n_legit = rows - n_fraud
    names = list(LEGIT_TYPES)
    shares = np.array([LEGIT_TYPES[name][0] for name in names])
    legit_type = rng.choice(names, size=n_legit, p=shares / shares.sum())
    fraud_type = np.array([FRAUD_TYPES[i % 2] for i in range(n_fraud)])
    types = np.concatenate([legit_type, fraud_type])
    is_fraud = np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)])

    centre = np.array([LEGIT_TYPES[t][1] for t in legit_type])
    spread = np.array([LEGIT_TYPES[t][2] for t in legit_type])
    amount = np.concatenate([
        np.exp(centre + spread * rng.standard_normal(n_legit)),
        np.exp(FRAUD_AMOUNT_CENTRE + FRAUD_AMOUNT_SPREAD * rng.standard_normal(n_fraud)),
    ])
    amount = np.round(amount, 2)

    # sender: normally holds the amount times a random extra; some rows spend all of it or start at zero
    old_orig = np.round(amount * (1.0 + np.exp(1.2 * rng.standard_normal(rows))), 2)
    risky = np.isin(types, FRAUD_TYPES)
    emptying = (is_fraud == 1) | (risky & (rng.random(rows) < EMPTYING_LEGIT_SHARE))
    old_orig = np.where(emptying, amount, old_orig)
    cash_in = types == "CASH_IN"
    zero_start = (is_fraud == 0) & ~emptying & (rng.random(rows) < ZERO_BALANCE_SHARE)
    old_orig = np.where(zero_start, 0.0, old_orig)
    new_orig = np.where(cash_in, old_orig + amount, np.where(zero_start, 0.0, old_orig - amount))
    new_orig = np.where(emptying, 0.0, new_orig)

    # receiver: a merchant (zero balances) for PAYMENT, a customer otherwise
    merchant = types == "PAYMENT"
    old_dest = np.where(rng.random(rows) < 0.4, 0.0, np.exp(11.0 + 1.5 * rng.standard_normal(rows)))
    old_dest = np.round(np.where(merchant, 0.0, old_dest), 2)
    receives = np.isin(types, ["TRANSFER", "CASH_OUT", "DEBIT"])
    kept_back = (is_fraud == 1) & (rng.random(rows) < 0.5)   # some fraud money never shows in the receiver
    new_dest = np.where(receives, old_dest + amount, np.where(merchant, 0.0, np.maximum(old_dest - amount, 0.0)))
    new_dest = np.round(np.where(kept_back, 0.0, new_dest), 2)
    old_dest = np.where(kept_back, 0.0, old_dest)

    senders = _account_names(rng, "C", rows)
    customer_pool = _account_names(rng, "C", max(rows // 2, 10))
    merchant_pool = _account_names(rng, "M", max(rows // 5, 10))
    pool_index = rng.integers(0, 10**9, size=rows)
    receivers = np.where(merchant, merchant_pool[pool_index % len(merchant_pool)],
                         customer_pool[pool_index % len(customer_pool)])

    steps = FIRST_STEP + (rng.permutation(rows) % (LAST_STEP - FIRST_STEP + 1))
    frame = pd.DataFrame({
        "step": steps.astype(int), "type": types, "amount": amount, "nameOrig": senders,
        "oldbalanceOrg": np.round(old_orig, 2), "newbalanceOrig": np.round(new_orig, 2),
        "nameDest": receivers, "oldbalanceDest": old_dest, "newbalanceDest": new_dest,
        "isFraud": is_fraud, "isFlaggedFraud": 0,
    })
    frame = frame.sort_values("step", kind="stable").reset_index(drop=True)
    return frame[REQUIRED_COLUMNS]


def check_output(out_path: Path) -> Path:
    """Return the `.part` path to write to. Raises RefusedError for an unsafe output path."""
    if out_path.name.lower() in REFUSED_OUTPUT_NAMES:
        raise RefusedError(f"{out_path.name} is the name of a real data file; give the demo file another name.")
    if out_path.exists() or out_path.is_symlink():
        raise RefusedError(f"{out_path} already exists; nothing was changed. Choose another --out.")
    if not out_path.parent.is_dir():
        raise RefusedError(f"The folder {out_path.parent} does not exist; create it first.")
    part_path = out_path.with_name(out_path.name + ".part")
    if part_path.exists() or part_path.is_symlink():
        raise RefusedError(f"{part_path} already exists (left by an earlier run); nothing was changed. "
                           "Remove it or choose another --out.")
    return part_path


def write_demo(out_path, rows: int = DEFAULT_ROWS, seed: int = DEFAULT_SEED) -> int:
    """Write the demo CSV to a new file (never over an existing one) and return the number of rows written."""
    out_path = Path(out_path)
    frame = generate(rows, seed)  # arguments are checked before any file is touched
    part_path = check_output(out_path)
    try:
        with open(part_path, "x", encoding="utf-8", newline="") as handle:  # "x": never opens an existing file
            frame.to_csv(handle, index=False, float_format="%.2f", lineterminator="\n")
        try:
            os.link(part_path, out_path)  # fails if another run created out_path meanwhile; never overwrites
        except OSError as error:
            if isinstance(error, FileExistsError) or out_path.exists():
                raise FileExistsError from None
            raise RefusedError(f"Could not create {out_path} (no hard links here?); nothing was changed.") from None
    except FileExistsError:
        raise RefusedError(f"{out_path} already exists; nothing was changed. Choose another --out.") from None
    finally:
        part_path.unlink(missing_ok=True)
    return len(frame)


def main(argv=None) -> int:
    """Command line entry point; returns the exit code."""
    parser = argparse.ArgumentParser(description="Write a small invented PaySim-shaped DEMO csv (steps 1-250).")
    parser.add_argument("--out", required=True, help="the new CSV file (an existing file is never overwritten)")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS, help=f"{MIN_ROWS} to {MAX_ROWS} rows")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed (same seed, same file)")
    args = parser.parse_args(argv)
    try:
        written = write_demo(args.out, args.rows, args.seed)
    except (RefusedError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {written:,} DEMO rows to {args.out} (invented data, not PaySim; steps {FIRST_STEP}-{LAST_STEP}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
