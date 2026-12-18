"""Train the categorical Naive Bayes model: choose the threshold on a validation split (stratified 80/20) of the
TRAINING sample only, then fit all training rows. The data set is balanced, so nothing is re-balanced.

The validation result and the final model are written to the experiment log (shubha.tracking),
so each number in a document can be traced back to the run that produced it.
The test set is never read here.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from shubha.ai.evaluate import choose_threshold, precision_recall_f1
from shubha.ai.feature_sets import DEFAULT_SET, FEATURE_SETS, get_extractor
from shubha.ai.naive_bayes import NaiveBayes
from shubha.sim.prepare import stratified_split
from shubha.tracking import DEFAULT_PATH, load_runs, log_run

LABEL = "isFraud"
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


def select_threshold(train_sample: pd.DataFrame, seed: int = 42,
                     min_recall: float = 0.8, feature_set: str = DEFAULT_SET) -> tuple:
    """Use a stratified 80/20 split and return threshold plus validation table (nothing is re-balanced)."""
    fit_rows, validation_rows = stratified_split(train_sample, test_fraction=0.2, seed=seed)
    model = _fit(fit_rows, feature_set=feature_set)
    extract_features = get_extractor(feature_set)
    probabilities = model.predict_proba([extract_features(row) for row in validation_rows.to_dict("records")])
    labels = validation_rows[LABEL].astype(int).tolist()
    return choose_threshold(labels, probabilities, min_recall=min_recall), _threshold_table(labels, probabilities)


def train_model(train_path, output_path, seed: int = 42, min_recall: float = 0.8, *, version: str,
                runs_path=DEFAULT_PATH, feature_set: str = DEFAULT_SET) -> tuple:
    """Choose the threshold on the validation split, then fit ALL training rows and save the model with it.

    Refuses to overwrite an existing model file, and refuses an empty version or one that the experiment log
    already knows (a train-* or final-test-* run), because two models must never share a version.
    `version` has no default and must be given by name: a model never gets a version by accident.
    Two runs are logged: `validation-<version>` (chosen threshold and the table of all nine thresholds, key
    `table`) and `train-<version>`. Returns (model, selected, table)."""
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
    selected, table = select_threshold(train_sample, seed, min_recall, feature_set)
    model = _fit(train_sample, version, feature_set)
    model.threshold = selected["threshold"]
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    if runs_path is not None:
        log_run(f"validation-{version}",
                {"seed": seed, "min_recall": min_recall, "feature_set": feature_set,
                 "split": "train_sample stratified 80/20 (fit/validation)"},
                {**{key: selected[key] for key in METRIC_KEYS}, "table": table},
                path=runs_path, model_version=version)
        log_run(f"train-{version}",
                {"seed": seed, "min_recall": min_recall, "train_path": str(train_path), "output": str(output),
                 "train_rows": len(train_sample), "train_fraud_share": float(train_sample[LABEL].mean()),
                 "feature_set": feature_set},
                {f"validation_{key}": selected[key] for key in METRIC_KEYS},
                path=runs_path, model_version=version)
    return model, selected, table


def main() -> None:
    """Command line entry point: choose the threshold on validation, then fit and save a new model."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--train", required=True, help="training sample CSV")
    parser.add_argument("--out", required=True, help="model JSON output path (must not exist), e.g. models/nb_v5.json")
    parser.add_argument("--version", required=True,
                        help="model version saved in the file, e.g. nb-v5; give a NEW version for every new model")
    parser.add_argument("--features", default=DEFAULT_SET, choices=sorted(FEATURE_SETS),
                        help="feature set (only v3, the 13 Shubha-Sim features)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-recall", type=float, default=0.8)
    parser.add_argument("--runs", default=str(DEFAULT_PATH), help="experiment log (JSON lines)")
    args = parser.parse_args()

    try:
        model, selected, table = train_model(args.train, args.out, args.seed, args.min_recall, version=args.version,
                                             runs_path=args.runs, feature_set=args.features)
    except (FileExistsError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    print("Validation threshold table (training split only):")
    print(pd.DataFrame(table)[["threshold", "precision", "recall", "f1"]].to_string(index=False))
    print(f"Selected threshold: {selected['threshold']:.1f}")
    print(f"Validation precision={selected['precision']:.4f}, recall={selected['recall']:.4f}, F1={selected['f1']:.4f}")
    print(f"Saved {args.out} ({Path(args.out).stat().st_size:,} bytes); version={model.model_version}")
    print(f"Runs logged to {args.runs}")


if __name__ == "__main__":
    main()
