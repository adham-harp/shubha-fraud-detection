"""DEMO DATA generator: a small, invented Shubha-Sim-shaped data set for screenshots and the Docker demo.

Nothing made here is a result and nothing made here may be quoted as one. The file has the 22 columns of
``shubha.sim.generator`` (docs/sim_spec.md), so the real loader (``python -m shubha.db.load``) and
``python -m shubha.replay_score`` accept it. It is made by calling the project's own generator with a DIFFERENT
seed from the real data set (the real data uses seed 2026; the demo default is 7), keeping only steps 1 to 240
(the console range), so no held-out step can ever appear. The same ``--rows`` and ``--seed`` always give the same
file. The fraud share is the one of the generator (see docs/sim_spec.md).

Safety: an existing output file is never overwritten, the file is written to ``<out>.part`` first and renamed when
complete, and the names of real data files (``clean.csv``, ``train_sample.csv``, ``test_natural.csv``,
``console_range.csv``, ``held_out.csv``) are refused so a demo file can never take their place.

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

from shubha.replay import CONSOLE_LAST_STEP
from shubha.sim.generator import COLUMNS as DEMO_COLUMNS
from shubha.sim.generator import MIN_FUNCTION_ROWS
from shubha.sim.generator import generate as generate_sim

FIRST_STEP = 1
LAST_STEP = CONSOLE_LAST_STEP
MIN_ROWS = 1_000
MAX_ROWS = 100_000
DEFAULT_ROWS = 5_000
DEFAULT_SEED = 7
REAL_DATA_SEED = 2026   # the seed of the real Shubha-Sim data set; a demo file never uses it
OVERSAMPLE = 3.6        # 240 of 720 steps are kept, so about one third of what is generated
REFUSED_OUTPUT_NAMES = ("clean.csv", "train_sample.csv", "test_natural.csv", "console_range.csv", "held_out.csv")


class RefusedError(Exception):
    """The arguments or the output path were refused before anything was written (exit code 2)."""


def generate(rows: int = DEFAULT_ROWS, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Return the demo transactions as a DataFrame with the 22 Shubha-Sim columns, steps 1 to 240, sorted by step."""
    if isinstance(rows, bool) or not isinstance(rows, (int, np.integer)) or not MIN_ROWS <= rows <= MAX_ROWS:
        raise ValueError(f"rows must be a whole number from {MIN_ROWS} to {MAX_ROWS}.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a whole number of 0 or more.")
    if seed == REAL_DATA_SEED:
        raise ValueError(f"seed {REAL_DATA_SEED} makes the real data set; use another seed for demo data.")
    rows = int(rows)
    full = generate_sim(max(MIN_FUNCTION_ROWS, int(rows * OVERSAMPLE) + 500), int(seed))
    console = full[(full["step"] >= FIRST_STEP) & (full["step"] <= LAST_STEP)]
    if len(console) > rows:   # a seeded random subset in step order, with at least one row for every step
        rng = np.random.default_rng(int(seed))
        steps = console["step"].to_numpy()
        first = np.array([rng.choice(np.flatnonzero(steps == step)) for step in np.unique(steps)])
        rest = np.setdiff1d(np.arange(len(console)), first)
        extra = rng.choice(rest, size=max(0, rows - len(first)), replace=False)
        console = console.iloc[np.sort(np.concatenate([first, extra]))]
    return console.reset_index(drop=True)[DEMO_COLUMNS]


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
            frame.to_csv(handle, index=False, lineterminator="\n")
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
    parser = argparse.ArgumentParser(description="Write a small invented Shubha-Sim-shaped DEMO csv (steps 1-240).")
    parser.add_argument("--out", required=True, help="the new CSV file (an existing file is never overwritten)")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS, help=f"{MIN_ROWS} to {MAX_ROWS} rows")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed (same seed, same file)")
    args = parser.parse_args(argv)
    try:
        written = write_demo(args.out, args.rows, args.seed)
    except (RefusedError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {written:,} DEMO rows to {args.out} (invented data, not a result; steps {FIRST_STEP}-{LAST_STEP}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
