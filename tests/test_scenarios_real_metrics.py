"""ranking_metrics against scikit-learn on random data, ties and degenerate inputs."""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

from shubha.ai import ranking_metrics as rm


def rand_case(seed):
    r = np.random.default_rng(seed)
    n = int(r.integers(2, 400))
    y = (r.random(n) < r.choice([0.02, 0.1, 0.5, 0.9])).astype(int)
    y[0], y[-1] = 0, 1
    kind = seed % 4
    if kind == 0:
        s = r.random(n)
    elif kind == 1:
        s = np.round(r.random(n), 1)                    # heavy ties
    elif kind == 2:
        s = r.integers(0, 3, n).astype(float)           # three values
    else:
        s = y * 0.5 + r.normal(size=n)                  # informative
    return y, s


@pytest.mark.parametrize("seed", range(60))
def test_ap_and_auc_match_sklearn(seed):
    y, s = rand_case(seed)
    assert rm.average_precision(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)
    assert rm.roc_auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_all_scores_equal():
    y = np.array([0, 1, 0, 0, 1])
    s = np.zeros(5)
    assert rm.roc_auc(y, s) == 0.5
    assert rm.average_precision(y, s) == pytest.approx(y.mean())


def test_perfect_and_inverted_rankings():
    y = np.array([0, 0, 1, 1])
    assert rm.roc_auc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0 and rm.average_precision(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert rm.roc_auc(y, [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_scale_and_shift_invariance():
    y, s = rand_case(7)
    base = (rm.average_precision(y, s), rm.roc_auc(y, s))
    for f in (lambda v: v * 1e6, lambda v: v - 1e3, lambda v: v * 1e-9, lambda v: -v * -2):
        assert (rm.average_precision(y, f(s)), rm.roc_auc(y, f(s))) == pytest.approx(base)


def test_input_order_does_not_matter():
    y, s = rand_case(11)
    p = np.random.default_rng(0).permutation(len(y))
    assert rm.average_precision(y[p], s[p]) == pytest.approx(rm.average_precision(y, s))
    assert rm.roc_auc(y[p], s[p]) == pytest.approx(rm.roc_auc(y, s))


@pytest.mark.parametrize("fn", [rm.average_precision, rm.roc_auc])
def test_one_class_gives_fixed_sentence(fn):
    cases = ([0, 0, 0], [1, 1]) if fn is rm.roc_auc else ([0, 0, 0],)   # AP with only positives is 1.0
    for y in cases:
        with pytest.raises(ValueError) as e:
            fn(y, [0.1] * len(y))
        assert str(e.value) == rm.ONE_CLASS


@pytest.mark.parametrize("fn", [rm.average_precision, rm.roc_auc, rm.top_share_metrics])
@pytest.mark.parametrize("labels,scores", [
    ([], []), ([0, 1], [0.5]), ([0, 2], [0.1, 0.2]), ([0, 1], [np.nan, 0.2]), ([0, 1], [np.inf, 0.2]),
    ([[0, 1]], [[0.1, 0.2]]), ([0, -1], [0.1, 0.2]), ([0.5, 1], [0.1, 0.2]),
])
def test_bad_inputs_give_fixed_sentence(fn, labels, scores):
    with pytest.raises(ValueError) as e:
        fn(labels, scores)
    assert str(e.value) in (rm.BAD_INPUT, rm.ONE_CLASS)


def test_bool_labels_accepted():
    assert rm.roc_auc([False, True, True], [0.1, 0.9, 0.5]) == 1.0


def test_string_scores_refused_not_crash():
    with pytest.raises(ValueError):
        rm.roc_auc([0, 1], ["a", "b"])


@pytest.mark.parametrize("seed", range(20))
def test_alert_metrics_match_sklearn(seed):
    y, s = rand_case(seed)
    a = s >= np.median(s)
    out = rm.alert_metrics(y, a)
    assert out["tp"] + out["fp"] + out["fn"] + out["tn"] == len(y) and out["alerts"] == a.sum()
    if a.any():
        assert out["precision"] == pytest.approx(precision_score(y, a, zero_division=0))
    else:
        assert out["precision"] is None
    assert out["recall"] == pytest.approx(recall_score(y, a, zero_division=0))


def test_alert_metrics_degenerate():
    z = rm.alert_metrics([0, 0], [False, False])
    assert z["precision"] is None and z["recall"] is None and z["f1"] is None
    allp = rm.alert_metrics([0, 1], [True, True])
    assert allp["precision"] == 0.5 and allp["recall"] == 1.0
    with pytest.raises(ValueError):
        rm.alert_metrics([0, 1], [True])
    with pytest.raises(ValueError):
        rm.alert_metrics([], [])


def test_top_share_ties_and_bounds():
    y = np.array([1, 0, 0, 0] * 25)
    out = rm.top_share_metrics(y, np.zeros(100), 0.01)
    assert out["rows"] == 1 and out["precision"] in (0.0, 1.0)
    full = rm.top_share_metrics(y, np.random.default_rng(0).random(100), 1.0)
    assert full["rows"] == 100 and full["recall"] == 1.0 and full["precision"] == 0.25
    for bad in (0, -0.1, 1.01, float("nan")):
        with pytest.raises(ValueError):
            rm.top_share_metrics(y, np.zeros(100), bad)
    assert rm.top_share_metrics([0, 0], [0.1, 0.2])["recall"] is None


def test_top_share_ceil_rows():
    out = rm.top_share_metrics([0, 1] * 55, np.arange(110.0), 0.01)
    assert out["rows"] == 2


def test_intervals_bounds_and_none():
    out = rm.intervals(5, 5, 5)
    for lo, hi in (out["precision"], out["recall"]):
        assert 0 <= lo <= 0.5 <= hi <= 1
    z = rm.intervals(0, 0, 0)
    assert z == {"precision": None, "recall": None}
    full = rm.intervals(10, 0, 0)
    assert full["precision"][1] == pytest.approx(1.0)
    wide = rm.intervals(1, 1, 1)
    narrow = rm.intervals(100, 100, 100)
    assert wide["precision"][1] - wide["precision"][0] > narrow["precision"][1] - narrow["precision"][0]


def test_large_input_speed_and_exactness():
    r = np.random.default_rng(0)
    y = (r.random(200_000) < 0.03).astype(int)
    s = np.round(r.random(200_000), 3)
    assert rm.roc_auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert rm.average_precision(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)
