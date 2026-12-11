"""Naive Bayes classifier for Shubha, written from scratch (no sklearn).

Idea in one line:
    P(fraud | features) is proportional to P(fraud) x P(feature1 | fraud) x P(feature2 | fraud) x ...

- "Naive" means we treat the features as independent, so we can multiply their chances.
- Multiplying many small numbers gives numbers too tiny for the computer, so we ADD
  their logarithms instead (log(a x b) = log a + log b).
- If a value never appeared with a class, its chance would be 0 and would kill the whole
  product, so we use Laplace smoothing: add `alpha` (normally 1) to every count.
"""

import json
import math
from collections import Counter
from pathlib import Path


class NaiveBayes:
    """Categorical Naive Bayes: rows are lists of category values, labels are 0 (legit) or 1 (fraud)."""

    def __init__(self, alpha: float = 1.0, model_version: str = "nb-v1") -> None:
        """Create an empty model. alpha is the Laplace smoothing amount."""
        if alpha <= 0:
            raise ValueError("alpha must be greater than zero")
        self.alpha = float(alpha)
        self.model_version = model_version  # stored by the database with every prediction
        self.classes_ = ()          # labels seen in training, for example (0, 1)
        self.n_features_ = 0        # number of values in each row
        self.class_counts_ = {}     # label -> number of training rows with that label
        self.feature_values_ = []   # for each feature: list of the values seen in training
        self.feature_counts_ = {}   # label -> one Counter per feature (value -> how many times)
        self.threshold = None       # alert threshold chosen on validation data; saved with the model
        self.feature_set = "v1"     # which feature function the rows came from (shubha.ai.feature_sets)

    def fit(self, X, y) -> "NaiveBayes":
        """Learn from training rows X and labels y by counting (no other training is needed)."""
        # str(): every value becomes text, so a model saved to JSON and loaded back
        # sees exactly the same values (JSON keys are always text).
        rows = [tuple(str(value) for value in row) for row in X]
        labels = [int(label) for label in y]
        if not rows or len(rows) != len(labels):
            raise ValueError("X and y must contain the same non-zero number of rows")
        width = len(rows[0])
        if width == 0 or any(len(row) != width for row in rows):
            raise ValueError("every row in X must have the same non-zero number of values")
        if any(label not in (0, 1) for label in labels):
            raise ValueError("labels in y must be 0 or 1")

        self.n_features_ = width
        self.classes_ = tuple(sorted(set(labels)))
        self.class_counts_ = dict(Counter(labels))
        self.feature_values_ = [sorted({row[i] for row in rows}) for i in range(width)]
        self.feature_counts_ = {label: [Counter() for _ in range(width)] for label in self.classes_}
        for row, label in zip(rows, labels):
            for i, value in enumerate(row):
                self.feature_counts_[label][i][value] += 1
        return self

    def _check_row(self, row) -> tuple:
        """Return the row as text values after checking the model is trained and the width is right."""
        if not self.classes_:
            raise RuntimeError("call fit (or load) before predicting")
        row = tuple(str(value) for value in row)
        if len(row) != self.n_features_:
            raise ValueError(f"expected {self.n_features_} values per row, got {len(row)}")
        return row

    def _log_likelihood(self, label, i, value) -> float:
        """Return log P(feature i = value | class label), with Laplace smoothing."""
        n_class = self.class_counts_[label]
        n_values = len(self.feature_values_[i])
        if value not in self.feature_values_[i]:
            n_values += 1  # an unseen value counts as one more possible value
        count = self.feature_counts_[label][i].get(value, 0)
        # Laplace smoothing: (count + alpha) / (rows in class + alpha x number of values)
        return math.log((count + self.alpha) / (n_class + self.alpha * n_values))

    def _log_scores(self, row) -> dict:
        """Return log P(class) + sum of log P(value | class) for each class, for one row."""
        row = self._check_row(row)
        total_rows = sum(self.class_counts_.values())
        scores = {}
        for label in self.classes_:
            score = math.log(self.class_counts_[label] / total_rows)  # log P(class), the "prior"
            for i, value in enumerate(row):
                score += self._log_likelihood(label, i, value)
            scores[label] = score
        return scores

    def log_likelihood_ratios(self, row) -> list:
        """Return, for each feature, log P(value | fraud) - log P(value | legit).

        A positive number means the value is more common among fraud; the prior log odds plus
        the sum of these numbers is exactly the log odds behind predict_proba.
        """
        row = self._check_row(row)
        if set(self.classes_) != {0, 1}:
            raise RuntimeError("the model needs both classes (0 and 1) to compare them")
        return [self._log_likelihood(1, i, value) - self._log_likelihood(0, i, value)
                for i, value in enumerate(row)]

    def predict_proba(self, X) -> list:
        """Return the probability of fraud (class 1) for each row in X."""
        probabilities = []
        for row in X:
            scores = self._log_scores(row)
            peak = max(scores.values())
            # subtract the biggest score before exp() so exp never overflows,
            # then divide by the sum so the chances of all classes add up to 1
            weights = {label: math.exp(score - peak) for label, score in scores.items()}
            probabilities.append(weights.get(1, 0.0) / sum(weights.values()))
        return probabilities

    def predict(self, X, threshold: float = 0.5) -> list:
        """Return 1 (fraud) when the fraud probability is at least threshold, else 0."""
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

    def save(self, path) -> None:
        """Write the learned counts to a JSON file (plain dictionaries, no pickle)."""
        if not self.classes_:
            raise RuntimeError("call fit before save")
        if self.threshold is not None and not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        data = {
            "model_version": self.model_version,
            "alpha": self.alpha,
            "n_features": self.n_features_,
            "classes": list(self.classes_),
            # JSON keys must be text, so labels 0/1 are written as "0"/"1"
            "class_counts": {str(label): n for label, n in self.class_counts_.items()},
            "feature_values": self.feature_values_,
            "feature_counts": {str(label): [dict(counter) for counter in counters]
                               for label, counters in self.feature_counts_.items()},
        }
        if self.threshold is not None:  # older files (such as the retired nb-v1) have no threshold key
            data["threshold"] = float(self.threshold)
        if self.feature_set != "v1":  # older files (nb-v1, nb-v2) have no key and mean "v1"
            data["feature_set"] = self.feature_set
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "NaiveBayes":
        """Rebuild a trained model from a JSON file written by save (no retraining)."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(alpha=data["alpha"], model_version=data["model_version"])
        model.n_features_ = data["n_features"]
        model.classes_ = tuple(int(label) for label in data["classes"])
        # turn the text keys "0"/"1" back into the integer labels 0/1
        model.class_counts_ = {int(label): n for label, n in data["class_counts"].items()}
        model.feature_values_ = data["feature_values"]
        model.feature_counts_ = {int(label): [Counter(counts) for counts in counters]
                                 for label, counters in data["feature_counts"].items()}
        model.threshold = data.get("threshold")
        model.feature_set = data.get("feature_set", "v1")
        widths = [len(model.feature_values_)] + [len(c) for c in model.feature_counts_.values()]
        if any(width != model.n_features_ for width in widths):
            raise ValueError("the saved value lists and counts do not match n_features")
        return model
