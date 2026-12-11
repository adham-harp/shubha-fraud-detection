"""Step 1 of the feature search: build the development set from TRAINING data only.

    python experiments/feature_search/prep.py            (from the project root, on Windows or Linux)

- fit / val: the usual stratified 80/20 split of data/processed/train_sample.csv (seed 42, the same
  split shubha.ai.train uses), made with shubha.sampling.stratified_split.
- dev = val + a 25% sample of the legitimate rows of clean.csv that are in neither train_sample.csv
  nor test_natural.csv (the model never saw them). It has a natural fraud rate, so precision means
  something. The threshold is still chosen on val only (see run.py).

data/processed/test_natural.csv is read ONLY for the four columns that identify a row (step, nameOrig,
nameDest, amount), to leave those rows OUT of the development set. Its labels are never read and
nothing is ever scored on it.

The three frames are written to experiments/feature_search/cache/ (pickles are git-ignored), and one
summary run is added to experiments/runs.jsonl.
"""

import argparse
from pathlib import Path

import pandas as pd

from shubha.sampling import stratified_split
from shubha.tracking import log_run

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(__file__).resolve().parent / "cache"
RUNS = ROOT / "experiments" / "runs.jsonl"
CLEAN, TRAIN, TEST = (ROOT / "data" / "processed" / name for name in ("clean.csv", "train_sample.csv",
    "test_natural.csv"))

COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
           "oldbalanceDest", "newbalanceDest", "isFraud"]
KEY_COLUMNS = ["step", "nameOrig", "nameDest", "amount"]
SEED = 42
LEGIT_SAMPLE = 0.25
CHUNK_ROWS = 1_000_000


def row_key(frame: pd.DataFrame) -> pd.Series:
    """One text key per transaction (PaySim has no id column)."""
    return (frame["step"].astype(str) + "|" + frame["nameOrig"] + "|" + frame["nameDest"] + "|"
            + frame["amount"].astype(str))


def main() -> None:
    """Build the cached fit, validation and development sets and log a summary run."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-log", action="store_true", help="do not append the summary run to runs.jsonl")
    args = parser.parse_args()

    train = pd.read_csv(TRAIN, usecols=COLUMNS)
    fit, val = stratified_split(train, test_fraction=0.2, seed=SEED)
    test_keys = row_key(pd.read_csv(TEST, usecols=KEY_COLUMNS))  # identifiers only, to exclude them
    excluded = set(row_key(train)) | set(test_keys)
    del test_keys
    print("excluded row keys:", len(excluded), flush=True)

    parts = []
    for chunk in pd.read_csv(CLEAN, usecols=COLUMNS, chunksize=CHUNK_ROWS):
        chunk = chunk[chunk["isFraud"] == 0]
        chunk = chunk[~row_key(chunk).isin(excluded)]
        parts.append(chunk.sample(frac=LEGIT_SAMPLE, random_state=SEED))
        print("legitimate rows kept in this chunk before sampling:", len(chunk), flush=True)
    pool = pd.concat(parts)
    dev = pd.concat([val, pool])

    summary = {
        "fit_rows": len(fit), "validation_rows": len(val),
        "validation_fraud": int(val["isFraud"].sum()), "validation_legit": int((val["isFraud"] == 0).sum()),
        "pool_sample_legit": len(pool), "excluded_keys": len(excluded),
        "dev_rows": len(dev), "dev_fraud": int(dev["isFraud"].sum()), "dev_legit": int((dev["isFraud"] == 0).sum()),
    }
    summary["dev_fraud_rate"] = summary["dev_fraud"] / summary["dev_rows"]
    for key, value in summary.items():
        print(f"{key}: {value}")

    CACHE.mkdir(parents=True, exist_ok=True)
    fit.to_pickle(CACHE / "fit.pkl")
    val.to_pickle(CACHE / "val.pkl")
    dev.to_pickle(CACHE / "dev.pkl")
    if not args.no_log:
        log_run("feature-search-devset", {"seed": SEED, "legit_sample": LEGIT_SAMPLE, "chunk_rows": CHUNK_ROWS,
                                          "source": ("train_sample.csv + clean.csv minus train_sample "
                                                     "and test_natural rows")},
                summary, path=RUNS)


if __name__ == "__main__":
    main()
