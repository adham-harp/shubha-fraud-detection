"""Choosing the alert threshold: by F1, by money cost, and per client company.

A threshold turns a fraud probability into an alert. A low threshold catches more fraud but
raises more false alerts that analysts must review; a high one does the opposite.
Pick thresholds on VALIDATION data, never on the test set.
"""

import json
from pathlib import Path


def confusion(y_true, probabilities, threshold: float):
    """Return (tp, fp, fn, tn) when every probability >= threshold is called fraud."""
    if len(y_true) != len(probabilities):
        raise ValueError("y_true and probabilities must have the same length")
    tp = fp = fn = tn = 0
    for truth, p in zip(y_true, probabilities):
        alert = p >= threshold
        if alert and truth == 1:
            tp += 1
        elif alert:
            fp += 1
        elif truth == 1:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def _sweep(y_true, probabilities):
    """Yield (threshold, tp, fp, fn) for every distinct probability, highest first.

    One sort plus one pass, so it stays fast on the 1.27 million-row test set.
    """
    if len(y_true) != len(probabilities):
        raise ValueError("y_true and probabilities must have the same length")
    if len(y_true) == 0:
        raise ValueError("y_true must not be empty")
    pairs = sorted(zip(probabilities, y_true), key=lambda pair: pair[0], reverse=True)
    total_fraud = sum(1 for _, truth in pairs if truth == 1)
    tp = fp = 0
    for i, (p, truth) in enumerate(pairs):
        if truth == 1:
            tp += 1
        else:
            fp += 1
        # report only after the last row with this probability (ties share one threshold)
        if i + 1 == len(pairs) or pairs[i + 1][0] != p:
            yield p, tp, fp, total_fraud - tp


def best_f1_threshold(y_true, probabilities) -> float:
    """Return the threshold with the highest F1 (the highest such threshold if there is a tie)."""
    best, best_f1 = 0.5, -1.0
    for t, tp, fp, fn in _sweep(y_true, probabilities):
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f1:
            best, best_f1 = t, f1
    return best


def cost_threshold(y_true, probabilities, cost_missed_fraud: float, cost_false_alert: float) -> float:
    """Return the threshold with the lowest total cost.

    cost_missed_fraud: what one missed fraud costs (the money lost).
    cost_false_alert:  what one wrongly flagged transaction costs (analyst time).
    """
    if cost_missed_fraud < 0 or cost_false_alert < 0:
        raise ValueError("costs must not be negative")
    best, best_cost = 0.5, float("inf")
    for t, _, fp, fn in _sweep(y_true, probabilities):
        cost = fn * cost_missed_fraud + fp * cost_false_alert
        if cost < best_cost:
            best, best_cost = t, cost
    return best


class ClientThresholds:
    """One threshold per client company, with a default for clients we have no setting for."""

    def __init__(self, default: float = 0.5, per_client: dict = None) -> None:
        self.default = self._check(default)
        self.per_client = {str(k): self._check(v) for k, v in (per_client or {}).items()}

    @staticmethod
    def _check(value) -> float:
        if not 0 <= value <= 1:
            raise ValueError("a threshold must be between 0 and 1")
        return float(value)

    def get(self, client: str) -> float:
        """Return the threshold of one client, or the default when the client has none."""
        return self.per_client.get(str(client), self.default)

    def set(self, client: str, value: float) -> None:
        """Set the threshold of one client (checked to be between 0 and 1)."""
        self.per_client[str(client)] = self._check(value)

    def save(self, path) -> None:
        """Write the thresholds to a JSON file."""
        Path(path).write_text(json.dumps({"default": self.default, "per_client": self.per_client}, indent=2),
                              encoding="utf-8")

    @classmethod
    def load(cls, path) -> "ClientThresholds":
        """Read thresholds from a JSON file written by save()."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["default"], data["per_client"])
