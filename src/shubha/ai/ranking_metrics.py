"""Ranking and alert metrics without scikit-learn: PR-AUC (average precision), ROC-AUC, top-share and alert metrics.

All functions take plain lists or numpy arrays of labels (0 or 1) and scores. A metric that cannot be worked out
(only one class, no rows, a score that is not finite) raises ValueError with a fixed sentence; nothing here guesses.
"""
import math

import numpy as np

from shubha.stats import wilson_interval

ONE_CLASS = "the labels need both classes (0 and 1) for this metric"
BAD_INPUT = "labels and scores must be equal-length, non-empty, finite and labels must be 0 or 1"


def _clean(labels, scores):
    """(labels as int8 array, scores as float64 array) after the checks, or ValueError."""
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s) or len(y) == 0:
        raise ValueError(BAD_INPUT)
    if not np.isfinite(s).all() or not np.isin(y, (0, 1)).all():
        raise ValueError(BAD_INPUT)
    return y.astype(np.int8), s


def average_precision(labels, scores) -> float:
    """PR-AUC as average precision: the sum over distinct scores of (recall step) x precision, ties share one step."""
    y, s = _clean(labels, scores)
    positives = int(y.sum())
    if positives == 0:
        raise ValueError(ONE_CLASS)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    tp = np.cumsum(y, dtype=np.float64)
    seen = np.arange(1, len(y) + 1, dtype=np.float64)
    last = np.r_[s[1:] != s[:-1], True]               # the end of each run of equal scores
    tp, seen = tp[last], seen[last]
    recall = tp / positives
    previous = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - previous) * (tp / seen)))


def roc_auc(labels, scores) -> float:
    """ROC-AUC from the rank sum with midranks for ties (the Mann-Whitney U statistic)."""
    y, s = _clean(labels, scores)
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        raise ValueError(ONE_CLASS)
    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    starts = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1, len(s)]
    for begin, end in zip(starts[:-1], starts[1:]):
        ranks[order[begin:end]] = (begin + 1 + end) / 2.0          # midrank of a tie group (ranks start at 1)
    rank_sum = ranks[y == 1].sum()
    return float((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def alert_metrics(labels, alerts) -> dict:
    """Counts and precision, recall and F1 when alerts (booleans) are raised; undefined ratios are None."""
    y = np.asarray(labels).astype(np.int8)
    a = np.asarray(alerts).astype(bool)
    if len(y) != len(a) or len(y) == 0:
        raise ValueError(BAD_INPUT)
    tp = int(np.sum(a & (y == 1)))
    fp = int(np.sum(a & (y == 0)))
    fn = int(np.sum(~a & (y == 1)))
    tn = int(np.sum(~a & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "alerts": tp + fp, "precision": precision, "recall": recall,
            "f1": f1}


def top_share_metrics(labels, scores, share: float = 0.01) -> dict:
    """Precision and recall among the highest-scored `share` of rows (at least one row); ties broken by position."""
    y, s = _clean(labels, scores)
    if not 0 < share <= 1:
        raise ValueError("share must be above 0 and at most 1")
    k = max(1, int(math.ceil(len(y) * share)))
    top = np.argsort(-s, kind="mergesort")[:k]
    found = int(y[top].sum())
    positives = int(y.sum())
    return {"rows": k, "precision": found / k, "recall": found / positives if positives else None}


def intervals(tp: int, fp: int, fn: int) -> dict:
    """95% Wilson intervals of precision and recall as (low, high), or None where the denominator is zero."""
    return {"precision": wilson_interval(tp, tp + fp) if tp + fp else None,
            "recall": wilson_interval(tp, tp + fn) if tp + fn else None}
