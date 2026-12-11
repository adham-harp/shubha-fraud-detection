"""Time scoring through the API path, for NFR4 (scoring one transaction takes under one second).

Each timed request is a full POST /score: JSON parsing, input checks, feature extraction,
Naive Bayes, rules, reasons and the INSERT into predictions_log. It runs in-process with Flask's
test client (no network), on a NEW temporary database built from schema.sql, so the project
database is never touched.

    python -m shubha.web.benchmark --model models/nb_v3.json --n 2000
"""

import argparse
import sqlite3
import statistics
import tempfile
from contextlib import closing
from pathlib import Path
from time import perf_counter

from shubha.ai.naive_bayes import NaiveBayes
from shubha.tracking import DEFAULT_PATH, log_run
from shubha.web.app import create_app
from shubha.web.scorer import ScoringModel

SCHEMA = Path(__file__).resolve().parents[1] / "db" / "schema.sql"
SAMPLE_BODIES = [
    {"step": 1, "type": "TRANSFER", "amount": 181.0, "nameOrig": "C1", "oldbalanceOrg": 181.0,
     "newbalanceOrig": 0.0, "nameDest": "C2", "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
    {"step": 1, "type": "PAYMENT", "amount": 9839.64, "nameOrig": "C3", "oldbalanceOrg": 170136.0,
     "newbalanceOrig": 160296.36, "nameDest": "M4", "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
    {"step": 300, "type": "CASH_OUT", "amount": 229133.94, "nameOrig": "C5", "oldbalanceOrg": 15325.0,
     "newbalanceOrig": 0.0, "nameDest": "C6", "oldbalanceDest": 5083.0, "newbalanceDest": 51513.44},
]


def build_timing_app(model_path, folder, threshold=None):
    """Return (app, db_path) with the real ScoringModel and a new database file in `folder`."""
    db_path = Path(folder) / "timing.db"
    if db_path.exists():
        raise FileExistsError(f"{db_path} already exists; the timing database is always new")
    with closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
    classifier = NaiveBayes.load(model_path)
    chosen = classifier.threshold if threshold is None else threshold
    if chosen is None:
        raise ValueError(f"{model_path} has no saved threshold; pass one")
    return create_app(db_path, ScoringModel(classifier, chosen)), db_path


def time_scoring(client, bodies, repeats: int) -> dict:
    """POST each body `repeats` times in turn; return n, mean, median, p95 and max seconds per request."""
    if repeats < 1 or not bodies:
        raise ValueError("need at least one body and one repeat")
    times = []
    for i in range(repeats):
        body = bodies[i % len(bodies)]
        started = perf_counter()
        response = client.post("/score", json=body)
        times.append(perf_counter() - started)
        if response.status_code != 200:
            raise RuntimeError(f"request {i} failed with status {response.status_code}")
    times.sort()
    return {"n": len(times), "mean_s": statistics.fmean(times), "median_s": statistics.median(times),
            "p95_s": times[min(len(times) - 1, int(0.95 * len(times)))], "max_s": times[-1]}


def main() -> None:
    """Command line entry point: time POST /score and log the result."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, help="saved NaiveBayes JSON")
    parser.add_argument("--threshold", type=float, default=None, help="default: the threshold saved in the model")
    parser.add_argument("--n", type=int, default=2000, help="number of timed requests")
    parser.add_argument("--runs", default=str(DEFAULT_PATH), help="experiment log (JSON lines)")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as folder:
        app, _ = build_timing_app(args.model, folder, args.threshold)
        client = app.test_client()
        time_scoring(client, SAMPLE_BODIES, repeats=20)  # warm-up, not reported
        stats = time_scoring(client, SAMPLE_BODIES, repeats=args.n)
    stats["nfr4_limit_s"] = 1.0
    stats["meets_nfr4"] = stats["max_s"] < 1.0
    version = NaiveBayes.load(args.model).model_version
    log_run("nfr4-timing", {"model": args.model, "path": "POST /score via Flask test client, temp SQLite DB",
                            "warmup_requests": 20}, stats, path=args.runs, model_version=version)
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
