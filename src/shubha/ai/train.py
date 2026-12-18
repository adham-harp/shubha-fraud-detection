"""Train the categorical Naive Bayes model: compare balancing strategies and choose the threshold
on a validation split of the TRAINING sample only, then fit the chosen setup on all training rows.

Every validation run and the final model are written to the experiment log (shubha.tracking),
so each number in docs/experiments.md can be traced back to the run that produced it.
The test set is never read here.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from shubha.ai.balancing import STRATEGIES, resample
from shubha.ai.evaluate import choose_threshold, precision_recall_f1
from shubha.ai.feature_sets import DEFAULT_SET, FEATURE_SETS, get_extractor
from shubha.ai.naive_bayes import NaiveBayes
from shubha.ai.thresholds import best_f1_threshold, cost_threshold
from shubha.sampling import stratified_split
from shubha.tracking import DEFAULT_PATH, load_runs, log_run

LABEL = "isFraud"
# numeric columns SMOTE may interpolate; text columns (type, names) are copied from the anchor row
SMOTE_COLUMNS = ("step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest")
METRIC_KEYS = ("threshold", "precision", "recall", "f1", "tp", "fp", "fn", "tn")


def _fit(rows: pd.DataFrame, version: str = "nb-v1", feature_set: str = DEFAULT_SET) -> NaiveBayes:
    extract_features = get_extractor(feature_set)
    model = NaiveBayes(model_version=version).fit(
        [extract_features(row) for row in rows.to_dict("records")], rows[LABEL].astype(int).tolist()
    )
    model.feature_set = feature_set
    return model


def _threshold_table(labels, probabilities) -> list:
    table = []
    for step in range(1, 10):
        threshold = step / 10
        metrics = precision_recall_f1(labels, [int(prob >= threshold) for prob in probabilities])
        table.append({"threshold": threshold, **metrics})
    return table


def _resample(rows: pd.DataFrame, strategy: str, seed: int) -> pd.DataFrame:
    columns = [c for c in SMOTE_COLUMNS if c in rows.columns]
    return resample(rows, strategy, numeric_columns=columns, seed=seed)


def select_threshold(train_sample: pd.DataFrame, seed: int = 42,
                     min_recall: float = 0.8, feature_set: str = DEFAULT_SET) -> tuple:
    """Use a stratified 80/20 split and return threshold plus validation table (no balancing)."""
    fit_rows, validation_rows = stratified_split(train_sample, test_fraction=0.2, seed=seed)
    model = _fit(fit_rows, feature_set=feature_set)
    extract_features = get_extractor(feature_set)
    probabilities = model.predict_proba([extract_features(row) for row in validation_rows.to_dict("records")])
    labels = validation_rows[LABEL].astype(int).tolist()
    return choose_threshold(labels, probabilities, min_recall=min_recall), _threshold_table(labels, probabilities)


def choose_strategy(results, min_recall: float = 0.8) -> dict:
    """Pick the best validation result: highest precision among those with recall >= min_recall,
    then higher F1, then the strategy listed first (the simpler one). If none reaches min_recall,
    the highest F1 wins."""
    order = {row["strategy"]: i for i, row in enumerate(results)}
    eligible = [row for row in results if row["recall"] >= min_recall]
    if eligible:
        return max(eligible, key=lambda r: (r["precision"], r["f1"], -order[r["strategy"]]))
    return max(results, key=lambda r: (r["f1"], -order[r["strategy"]]))


def compare_strategies(train_sample: pd.DataFrame, strategies=STRATEGIES, seed: int = 42,
                       min_recall: float = 0.8, cost_missed: float = 100.0, cost_alert: float = 1.0,
                       runs_path=DEFAULT_PATH, feature_set: str = DEFAULT_SET) -> tuple:
    """Return (one result per strategy, chosen result).

    The training sample is split ONCE (stratified 80/20). Only the 80% fit part is rebalanced;
    every strategy is scored on the same untouched 20% validation rows. With runs_path=None
    nothing is logged.
    """
    fit_rows, validation_rows = stratified_split(train_sample, test_fraction=0.2, seed=seed)
    extract_features = get_extractor(feature_set)
    validation_features = [extract_features(row) for row in validation_rows.to_dict("records")]
    labels = validation_rows[LABEL].astype(int).tolist()
    results = []
    for strategy in strategies:
        balanced = _resample(fit_rows, strategy, seed)
        probabilities = _fit(balanced, feature_set=feature_set).predict_proba(validation_features)
        chosen = choose_threshold(labels, probabilities, min_recall=min_recall)
        result = {
            "strategy": strategy,
            "fit_rows": len(balanced),
            "fit_fraud_share": float(balanced[LABEL].mean()),
            "validation_rows": len(labels),
            **{key: chosen[key] for key in METRIC_KEYS},
            "best_f1_threshold": best_f1_threshold(labels, probabilities),
            "cost_threshold": cost_threshold(labels, probabilities, cost_missed, cost_alert),
            "table": _threshold_table(labels, probabilities),
        }
        results.append(result)
        if runs_path is not None:
            params = {"strategy": strategy, "seed": seed, "min_recall": min_recall,
                      "cost_missed_fraud": cost_missed, "cost_false_alert": cost_alert,
                      "split": "train_sample stratified 80/20 (fit/validation)",
                      "feature_set": feature_set}
            metrics = {k: v for k, v in result.items() if k not in ("strategy", "table")}
            log_run(f"validation-{strategy}", params, metrics, path=runs_path)
    return results, choose_strategy(results, min_recall)


def train_model(train_path, output_path, seed: int = 42, min_recall: float = 0.8, *, version: str,
                strategies=STRATEGIES, cost_missed: float = 100.0, cost_alert: float = 1.0,
                runs_path=DEFAULT_PATH, feature_set: str = DEFAULT_SET) -> tuple:
    """Compare strategies on validation data, then fit the chosen one on ALL training rows and save it
    with its threshold. Refuses to overwrite an existing model file, and refuses an empty version or one that
    the experiment log already knows (a train-* or final-test-* run), because two models must never share a version.
    `version` has no default and must be given by name: a model never gets a version by accident.
    Returns (model, selected, table)."""
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose a new --out (models are never overwritten)")
    if not version.strip():
        raise ValueError("version must not be empty")
    if runs_path is not None:
        used = {run["model_version"] for run in load_runs(runs_path) if run["name"].startswith(("train-",
            "final-test-"))}
        if version in used:
            raise ValueError(f"version {version!r} is already used in {runs_path}; give the new model its own version")
    train_sample = pd.read_csv(train_path)
    if LABEL not in train_sample.columns:
        raise ValueError("Training CSV must contain an 'isFraud' column")
    results, chosen = compare_strategies(train_sample, strategies, seed, min_recall, cost_missed, cost_alert,
                                         runs_path, feature_set)
    final_rows = _resample(train_sample, chosen["strategy"], seed)
    final_model = _fit(final_rows, version, feature_set)
    final_model.threshold = chosen["threshold"]
    output.parent.mkdir(parents=True, exist_ok=True)
    final_model.save(output)
    selected = {key: chosen[key] for key in ("strategy", *METRIC_KEYS)}
    if runs_path is not None:
        log_run(f"train-{version}",
                {"strategy": chosen["strategy"], "seed": seed, "min_recall": min_recall,
                 "train_path": str(train_path), "output": str(output), "train_rows": len(final_rows),
                 "train_fraud_share": float(final_rows[LABEL].mean()),
                 "feature_set": feature_set},
                {f"validation_{key}": chosen[key] for key in METRIC_KEYS},
                path=runs_path, model_version=version)
    return final_model, selected, chosen["table"]


def main() -> None:
    """Command line entry point: compare balancing strategies on validation, then fit and save a new model."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--train", required=True, help="training sample CSV")
    parser.add_argument("--out", required=True, help="model JSON output path (must not exist), e.g. models/nb_v4.json")
    parser.add_argument("--version", required=True,
                        help="model version saved in the file, e.g. nb-v4; give a NEW version for every new model")
    parser.add_argument("--features", default=DEFAULT_SET, choices=sorted(FEATURE_SETS),
                        help="feature set: v3 (13 Shubha-Sim features) for Shubha-Sim data; v1 and v2 need PaySim balance columns")
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=STRATEGIES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-recall", type=float, default=0.8)
    parser.add_argument("--cost-missed", type=float, default=100.0, help="cost of one missed fraud")
    parser.add_argument("--cost-alert", type=float, default=1.0, help="cost of one false alert")
    parser.add_argument("--runs", default=str(DEFAULT_PATH), help="experiment log (JSON lines)")
    args = parser.parse_args()

    try:
        model, selected, table = train_model(args.train, args.out, args.seed, args.min_recall, version=args.version,
                                             strategies=args.strategies, cost_missed=args.cost_missed,
                                             cost_alert=args.cost_alert, runs_path=args.runs, feature_set=args.features)
    except (FileExistsError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"Chosen strategy: {selected['strategy']}")
    print("Validation threshold table for that strategy (training split only):")
    print(pd.DataFrame(table)[["threshold", "precision", "recall", "f1"]].to_string(index=False))
    print(f"Selected threshold: {selected['threshold']:.1f}")
    print(f"Validation precision={selected['precision']:.4f}, recall={selected['recall']:.4f}, F1={selected['f1']:.4f}")
    print(f"Saved {args.out} ({Path(args.out).stat().st_size:,} bytes); version={model.model_version}")
    print(f"Runs logged to {args.runs}")
    if Path(args.out).stat().st_size >= 1_000_000:
        print("WARNING: model JSON is at least 1 MB; ask Adham before committing it.")


if __name__ == "__main__":
    main()
