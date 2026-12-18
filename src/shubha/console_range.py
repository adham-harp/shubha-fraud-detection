"""Cut the console range (steps 1 to 240) out of the natural-rate test set.

Why this file exists
- docs/data_split.md: the analyst console may only show steps 1-240 of test_natural.csv.
  The held-out steps (241-720) are for the final evaluation and must never reach the console database.
- This tool writes a separate CSV that holds ONLY the console range, so the console database cannot
  contain a held-out row by mistake.

Safety
- Training files (train_sample.csv, clean.csv) and the held-out file (held_out.csv) are refused as input.
- An existing output file is never overwritten; a missing output folder is never created.
- The output is written to `<out>.part`, checked, and only then renamed. A bad file never gets the final name.

Usage (from the project root):
    python -m shubha.console_range --out data/processed/sim/console_range_new.csv
    python -m shubha.console_range --input data/processed/sim/test_natural.csv
    --out data/processed/sim/console_range_new.csv

Exit codes: 0 done, 1 failure while processing, 2 bad arguments or a refused input/output.
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from shubha.db.load import REQUIRED_COLUMNS
from shubha.replay import CONSOLE_LAST_STEP

CONSOLE_FIRST_STEP = 1
DEFAULT_INPUT = "data/processed/sim/test_natural.csv"
REFUSED_INPUT_NAMES = ("train_sample.csv", "clean.csv", "held_out.csv")  # training rows must never reach the console
CHUNKSIZE = 200_000


class RefusedError(Exception):
    """The arguments, input or output were refused before any row was processed (exit code 2)."""


class ProcessingError(Exception):
    """The data or the written file is bad (exit code 1)."""


def check_paths(input_path: Path, out_path: Path) -> None:
    """Refuse unsafe input and output paths. Raises RefusedError."""
    if input_path.name.lower() in REFUSED_INPUT_NAMES or input_path.resolve().name.lower() in REFUSED_INPUT_NAMES:
        raise RefusedError(f"{input_path.name} holds training rows; the console range comes from the test set only.")
    if not input_path.is_file():
        raise RefusedError(f"Input file {input_path} does not exist.")
    if out_path.resolve() == input_path.resolve():
        raise RefusedError("--out must not be the same file as --input.")
    if out_path.exists():
        raise RefusedError(f"{out_path} already exists; nothing was changed. Choose another --out.")
    if not out_path.parent.is_dir():
        raise RefusedError(f"The folder {out_path.parent} does not exist; create it first.")
    part_path = part_path_for(out_path)
    if part_path.exists() or part_path.is_symlink():
        raise RefusedError(f"{part_path} already exists (left by an earlier run, or it is the input); "
                           "nothing was changed. Remove it or choose another --out.")


def part_path_for(out_path: Path) -> Path:
    """The temporary name the output is written to before it is renamed."""
    return out_path.with_name(out_path.name + ".part")


def check_header(input_path: Path) -> None:
    """Stop early if a required column is missing. Raises RefusedError."""
    try:
        columns = list(pd.read_csv(input_path, nrows=0).columns)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise RefusedError(f"{input_path} cannot be read as a CSV file ({type(exc).__name__}).") from None
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        raise RefusedError(f"{input_path} is missing columns: {missing}")


def numeric_steps(chunk: pd.DataFrame) -> pd.Series:
    """Return the step column as numbers. Raises ProcessingError for NaN, text or non-whole values."""
    steps = pd.to_numeric(chunk["step"], errors="coerce")
    if steps.isna().any():
        raise ProcessingError("The step column holds a value that is not a number.")
    if ((steps % 1) != 0).any():
        raise ProcessingError("The step column holds a value that is not a whole number.")
    return steps


def verify_output(part_path: Path) -> int:
    """Re-read the written file; every step must be within the console range and there must be rows.
    Returns the number of rows. Raises ProcessingError."""
    rows = 0
    try:
        for chunk in pd.read_csv(part_path, usecols=["step"], chunksize=CHUNKSIZE):
            steps = numeric_steps(chunk)
            if ((steps < CONSOLE_FIRST_STEP) | (steps > CONSOLE_LAST_STEP)).any():
                raise ProcessingError("The written file holds a step outside the console range.")
            rows += len(chunk)
    except pd.errors.EmptyDataError:
        rows = 0
    if rows == 0:
        raise ProcessingError(f"No row of the input is in steps {CONSOLE_FIRST_STEP} to {CONSOLE_LAST_STEP}")
    return rows


def write_range(input_path: Path, handle) -> dict:
    """Copy the console-range rows to handle (text kept exactly as read). Returns the counts."""
    counts = {"read": 0, "kept": 0, "fraud": 0}
    first = True
    with handle:
        reader = pd.read_csv(input_path, dtype=str, keep_default_na=False, chunksize=CHUNKSIZE)
        for chunk in reader:
            steps = numeric_steps(chunk)
            keep = (steps >= CONSOLE_FIRST_STEP) & (steps <= CONSOLE_LAST_STEP)
            kept = chunk[keep]
            counts["read"] += len(chunk)
            counts["kept"] += len(kept)
            counts["fraud"] += int((pd.to_numeric(kept["isFraud"], errors="coerce") == 1).sum())
            kept.to_csv(handle, header=first, index=False, lineterminator="\n")
            first = False
        if first:  # header-only input: nothing was written, verify_output will refuse it
            handle.write("")
    return counts


def build_console_range(input_path, out_path) -> dict:
    """Write the console-range CSV and return the counts. Raises RefusedError or ProcessingError."""
    input_path, out_path = Path(input_path), Path(out_path)
    check_paths(input_path, out_path)
    check_header(input_path)
    part_path = part_path_for(out_path)
    try:
        handle = open(part_path, "x", encoding="utf-8", newline="")  # never truncates or reuses a file
    except FileExistsError:
        raise RefusedError(f"{part_path} already exists; nothing was changed.") from None
    try:
        counts = write_range(input_path, handle)
        written = verify_output(part_path)
        if written != counts["kept"]:
            raise ProcessingError(f"{written} rows were written but {counts['kept']} were kept")
        os.replace(part_path, out_path)
    except BaseException:
        part_path.unlink(missing_ok=True)  # a bad file never stays behind
        raise
    return counts


def print_summary(counts: dict) -> None:
    """Print rows read, kept, skipped, fraud rows kept and their rate."""
    kept = counts["kept"]
    print(f"rows read: {counts['read']:,}")
    print(f"rows kept (steps {CONSOLE_FIRST_STEP}-{CONSOLE_LAST_STEP}): {kept:,}")
    print(f"rows skipped: {counts['read'] - kept:,}")
    print(f"fraud rows kept: {counts['fraud']:,}")
    print(f"fraud rate of kept rows: {counts['fraud'] / kept:.4%}")


def main(argv=None) -> int:
    """Command line entry point; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", default=DEFAULT_INPUT, help="the natural-rate test set (default %(default)s)")
    parser.add_argument("--out", required=True, help="new CSV file to write (must not exist yet)")
    args = parser.parse_args(argv)  # bad arguments: argparse exits with code 2
    try:
        counts = build_console_range(args.input, args.out)
    except RefusedError as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 2
    except (ProcessingError, OSError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        message = str(exc) if isinstance(exc, ProcessingError) else type(exc).__name__
        print(f"Failed: {message}. No output file was created.", file=sys.stderr)
        return 1
    print_summary(counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
