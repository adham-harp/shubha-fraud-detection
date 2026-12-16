"""Ranking metrics against scikit-learn (used only here, in tests) and their edge cases."""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from shubha.ai import ranking_metrics as rm


@pytest.mark.parametrize("seed", range(8))
def test_pr_and_roc_match_sklearn_with_ties(seed):
    r = np.random.default_rng(seed)
    y = (r.random(400) < 0.12).astype(int)
    s = np.round(r.random(400) + y * 0.4, 1)          # many tied scores
    assert rm.average_precision(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)
    assert rm.roc_auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_perfect_and_constant_scores():
    y = [0, 0, 1, 1]
    assert rm.roc_auc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert rm.average_precision(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert rm.roc_auc(y, [0.5] * 4) == 0.5


def test_single_class_and_bad_input_raise_fixed_errors():
    with pytest.raises(ValueError, match="both classes"):
        rm.roc_auc([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="both classes"):
        rm.average_precision([0, 0, 0], [0.1, 0.2, 0.3])
    for labels, scores in (([], []), ([0, 1], [0.1]), ([0, 2], [0.1, 0.2]), ([0, 1], [0.1, float("nan")])):
        with pytest.raises(ValueError, match="equal-length"):
            rm.roc_auc(labels, scores)


def test_alert_metrics_and_none_for_undefined():
    m = rm.alert_metrics([1, 1, 0, 0], [True, False, True, False])
    assert (m["tp"], m["fp"], m["fn"], m["tn"], m["alerts"]) == (1, 1, 1, 1, 2)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5
    none = rm.alert_metrics([0, 0], [False, False])
    assert none["precision"] is None and none["recall"] is None and none["f1"] is None


def test_top_share():
    y = [0] * 98 + [1, 1]
    s = list(np.linspace(0, 1, 98)) + [2.0, 0.0]
    t = rm.top_share_metrics(y, s, 0.01)
    assert t["rows"] == 1 and t["precision"] == 1.0 and t["recall"] == 0.5
    with pytest.raises(ValueError):
        rm.top_share_metrics(y, s, 0)


def test_intervals():
    out = rm.intervals(8, 2, 2)
    assert out["precision"][0] < 0.8 < out["precision"][1]
    assert rm.intervals(0, 0, 0) == {"precision": None, "recall": None}
