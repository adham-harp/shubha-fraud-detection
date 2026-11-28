"""Train the categorical Naive Bayes model and choose its threshold on validation data."""

import argparse
from pathlib import Path

import pandas as pd

from shubha.ai.evaluate import choose_threshold, precision_recall_f1
from shubha.ai.features import extract_features
from shubha.ai.naive_bayes import NaiveBayes
from shubha.sampling import stratified_split


def select_threshold(train_sample: pd.DataFrame, seed: int = 42,
                     min_recall: float = 0.8) -> tuple:
    """Use a stratified 80/20 split and return threshold plus validation table."""
    fit_rows, validation_rows = stratified_split(train_sample, test_fraction=0.2, seed=seed)
    fit_records = fit_rows.to_dict("records")
    validation_records = validation_rows.to_dict("records")
    model = NaiveBayes().fit(
        [extract_features(row) for row in fit_records],
        fit_rows["isFraud"].astype(int).tolist(),
    )
    probabilities = model.predict_proba([extract_features(row) for row in validation_records])
    labels = validation_rows["isFraud"].astype(int).tolist()
    table = []
    for step in range(1, 10):
        threshold = step / 10
        metrics = precision_recall_f1(labels, [int(prob >= threshold) for prob in probabilities])
        table.append({"threshold": threshold, **metrics})
    selected = choose_threshold(labels, probabilities, min_recall=min_recall)
    return selected, table


def train_model(train_path, output_path, seed: int = 42, min_recall: float = 0.8) -> tuple:
    """Select threshold using validation data, then fit and save on all training rows."""
    train_sample = pd.read_csv(train_path)
    if "isFraud" not in train_sample.columns:
        raise ValueError("Training CSV must contain an 'isFraud' column")
    selected, table = select_threshold(train_sample, seed=seed, min_recall=min_recall)
    records = train_sample.to_dict("records")
    final_model = NaiveBayes(model_version="nb-v1").fit(
        [extract_features(row) for row in records],
        train_sample["isFraud"].astype(int).tolist(),
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    final_model.save(output)
    return final_model, selected, table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--train", required=True, help="training sample CSV")
    parser.add_argument("--out", default="models/nb_v1.json", help="model JSON output path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-recall", type=float, default=0.8)
    args = parser.parse_args()

    model, selected, table = train_model(args.train, args.out, args.seed, args.min_recall)
    print("Validation threshold table (training split only):")
    print(pd.DataFrame(table)[["threshold", "precision", "recall", "f1"]].to_string(index=False))
    print(f"Selected threshold: {selected['threshold']:.1f}")
    print(f"Validation precision={selected['precision']:.4f}, recall={selected['recall']:.4f}, F1={selected['f1']:.4f}")
    print(f"Saved {args.out} ({Path(args.out).stat().st_size:,} bytes); version={model.model_version}")
    if Path(args.out).stat().st_size >= 1_000_000:
        print("WARNING: model JSON is at least 1 MB; ask Adham before committing it.")


if __name__ == "__main__":
    main()
