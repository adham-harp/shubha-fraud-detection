"""Small, dependency-free classification metrics for binary fraud labels."""

from time import perf_counter


def confusion_counts(y_true, y_pred) -> dict:
    """Return true-negative, false-positive, false-negative and true-positive counts.

    Inputs must be equally sized sequences containing only binary labels (0 or 1).
    """
    actual = [int(value) for value in y_true]
    predicted = [int(value) for value in y_pred]
    if len(actual) != len(predicted):
        raise ValueError("y_true and y_pred must have the same length")
    if any(value not in (0, 1) for value in actual + predicted):
        raise ValueError("y_true and y_pred must contain only 0 or 1")

    tn = sum(a == 0 and p == 0 for a, p in zip(actual, predicted))
    fp = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
    fn = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))
    tp = sum(a == 1 and p == 1 for a, p in zip(actual, predicted))
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def precision_recall_f1(y_true, y_pred) -> dict:
    """Calculate positive-class precision, recall and F1; zero on empty denominators."""
    counts = confusion_counts(y_true, y_pred)
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, **counts}


def choose_threshold(y_true, probabilities, min_recall: float = 0.8) -> dict:
    """Choose the best-precision threshold at recall >= min_recall.

    Thresholds are checked from 0.1 to 0.9 in steps of 0.1. Among those that reach ``min_recall``
    the highest precision wins; ties go to the higher F1 and then to the HIGHER threshold, so a
    validation set that every threshold separates equally well ends on 0.9, the edge of the grid.
    If none reaches ``min_recall``, the highest F1 wins; ties go to the higher recall and then
    to the higher threshold.
    """
    scores = [float(value) for value in probabilities]
    actual = [int(value) for value in y_true]
    if len(scores) != len(actual) or not scores:
        raise ValueError("y_true and probabilities must have the same non-zero length")
    if not 0 <= min_recall <= 1:
        raise ValueError("min_recall must be between 0 and 1")
    if any(value not in (0, 1) for value in actual):
        raise ValueError("y_true must contain only 0 or 1")
    if any(not 0 <= score <= 1 for score in scores):
        raise ValueError("probabilities must be between 0 and 1")

    candidates = [step / 10 for step in range(1, 10)]
    scored = []
    for threshold in candidates:
        metrics = precision_recall_f1(actual, [int(score >= threshold) for score in scores])
        scored.append({"threshold": threshold, **metrics})
    eligible = [row for row in scored if row["recall"] >= min_recall]
    if eligible:
        return max(eligible, key=lambda row: (row["precision"], row["f1"], row["threshold"]))
    return max(scored, key=lambda row: (row["f1"], row["recall"], row["threshold"]))


def evaluate_csv(path, model, threshold: float, chunksize: int = 50_000, step_range=None) -> tuple:
    """Evaluate the four requested systems by reading a CSV in bounded chunks.

    Returns ``(results_by_system, elapsed_seconds)``. The optional ensemble
    combines Naive Bayes and rules with logical OR. ``step_range=(first, last)`` keeps only rows
    with first <= step <= last, e.g. (251, 743) for the held-out range in docs/data_split.md.
    """
    import pandas as pd

    from shubha.ai.feature_sets import extractor_for
    from shubha.ai.rules import apply_rules

    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if chunksize < 1:
        raise ValueError("chunksize must be at least 1")
    if step_range is not None:
        if len(step_range) != 2 or not 1 <= step_range[0] <= step_range[1]:
            raise ValueError("step_range must be (first, last) with 1 <= first <= last")
    extract_features = extractor_for(model)
    names = ("Never fraud", "Rules only", "Naive Bayes", "Naive Bayes OR rules")
    totals = {name: {"tn": 0, "fp": 0, "fn": 0, "tp": 0} for name in names}
    started = perf_counter()
    for chunk in pd.read_csv(path, chunksize=chunksize):
        if step_range is not None:
            chunk = chunk[chunk["step"].between(step_range[0], step_range[1])]
            if chunk.empty:
                continue
        records = chunk.to_dict("records")
        actual = chunk["isFraud"].astype(int).tolist()
        nb_predictions = [int(score >= threshold) for score in model.predict_proba(
            [extract_features(row) for row in records]
        )]
        rules_predictions = [apply_rules(row)[0] for row in records]
        systems = {
            "Never fraud": [0] * len(actual),
            "Rules only": rules_predictions,
            "Naive Bayes": nb_predictions,
            "Naive Bayes OR rules": [int(nb or rule) for nb, rule in zip(nb_predictions, rules_predictions)],
        }
        for name, predictions in systems.items():
            counts = confusion_counts(actual, predictions)
            for key, value in counts.items():
                totals[name][key] += value
    elapsed = perf_counter() - started
    results = {name: precision_recall_f1_from_counts(counts) for name, counts in totals.items()}
    return results, elapsed


def precision_recall_f1_from_counts(counts: dict) -> dict:
    """Calculate precision, recall and F1 when confusion counts are already summed."""
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {**counts, "precision": precision, "recall": recall, "f1": f1}
