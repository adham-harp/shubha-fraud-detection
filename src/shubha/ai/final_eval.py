"""FINAL check on the natural-rate test set: run once, after the model and threshold are frozen.

Each model is scored on the whole test set and on the held-out range (steps 241 to 720,
see docs/data_split.md). Nothing here chooses or tunes anything; results are only logged.

    python -m shubha.ai.final_eval --test data/processed/sim/test_natural.csv \
        --model models/nb_v4.json
"""

import argparse
from pathlib import Path

from shubha.ai.evaluate import evaluate_csv
from shubha.ai.naive_bayes import NaiveBayes
from shubha.tracking import DEFAULT_PATH, load_runs, log_run

RANGES = {"all steps (1-720)": None, "held-out (241-720)": (241, 720)}
SYSTEM = "Naive Bayes"


def final_evaluation(test_path, models, runs_path=DEFAULT_PATH, chunksize: int = 50_000,
                     allow_repeat: bool = False) -> list:
    """models: list of model file paths; each model is scored with the threshold saved inside it (a file without
    one is refused, so no threshold is ever chosen while looking at the test set).
    Returns one row per (model, range) with the Naive Bayes and rules-only metrics.

    The test set is for ONE final look per model. If the log already holds a final-test run of the same
    model version on the same file, this raises (before scoring anything) unless allow_repeat is True.
    """
    test_file = str(Path(test_path).resolve())
    done = {(run["model_version"], str(Path(run["params"]["test_path"]).resolve()))
            for run in load_runs(runs_path)
            if run["name"].startswith("final-test-")
            and run["params"].get("test_path")} if runs_path is not None else set()
    loaded, versions = [], set()
    for path in models:  # check every model before the slow part
        model = NaiveBayes.load(path)
        threshold = model.threshold
        if threshold is None:
            raise ValueError(f"{path} has no saved threshold; train a model with shubha.ai.train")
        if not 0 <= threshold <= 1:
            raise ValueError(f"threshold for {path} must be between 0 and 1, got {threshold}")
        if model.model_version in versions:
            raise ValueError(f"{model.model_version} is listed twice; each model gets one look at the test set")
        versions.add(model.model_version)
        if not allow_repeat and (model.model_version, test_file) in done:
            raise ValueError(f"{model.model_version} was already evaluated on {test_path} (see {runs_path}); "
                             "the test set is for one final look. Pass allow_repeat=True only on purpose.")
        loaded.append((path, model, float(threshold)))
    table = []
    for path, model, threshold in loaded:
        for name, step_range in RANGES.items():
            results, elapsed = evaluate_csv(test_path, model, threshold, chunksize, step_range)
            row = {"model_version": model.model_version, "range": name, "threshold": threshold,
                   **results[SYSTEM], "rules_only": results["Rules only"],
                   "nb_or_rules": results["Naive Bayes OR rules"], "seconds": elapsed}
            table.append(row)
            if runs_path is not None:
                log_run(f"final-test-{model.model_version}", {
                    "test_path": test_file, "model": str(path), "threshold": threshold,
                    "range": name, "step_range": list(step_range) if step_range else None},
                    {k: v for k, v in row.items() if k not in ("model_version", "range", "threshold")},
                    path=runs_path, model_version=model.model_version)
    return table


def main() -> None:
    """Command line entry point: score the saved models on the natural-rate test set once and log the result."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--test", required=True, help="natural-rate test CSV")
    parser.add_argument("--model", action="append", required=True,
                        help="model JSON with a saved threshold (repeat for each model)")
    parser.add_argument("--runs", default=str(DEFAULT_PATH))
    parser.add_argument("--allow-repeat", action="store_true",
                        help="score a model that already has a final-test run (only on purpose)")
    args = parser.parse_args()
    for row in final_evaluation(args.test, args.model, args.runs, allow_repeat=args.allow_repeat):
        print(f"{row['model_version']:>6} | {row['range']:<20} | t={row['threshold']:.2f} | "
              f"precision={row['precision']:.4f} recall={row['recall']:.4f} f1={row['f1']:.4f} | "
              f"tp={row['tp']} fp={row['fp']} fn={row['fn']} tn={row['tn']}")


if __name__ == "__main__":
    main()
