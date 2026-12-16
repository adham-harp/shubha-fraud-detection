"""Gradient boosting from scratch: binning, trees, NaN, determinism, sklearn sanity, save/load, contributions."""
import json
import time

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from shubha.ai import gbm
from shubha.ai.gbm import GradientBoosting


def make_data(n=3000, f=8, seed=0, nan_share=0.1):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, f))
    logit = 1.5 * X[:, 0] - 1.0 * X[:, 1] + 0.8 * (X[:, 2] > 0.5) + X[:, 3] * X[:, 4] - 1.5
    y = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    X[r.random(X.shape) < nan_share] = np.nan
    return X, y


def test_edges_use_data_values_and_cap():
    col = np.r_[np.arange(10, dtype=float), [np.nan] * 3]
    assert list(gbm._edges(col, 64)) == list(range(9))
    big = np.random.default_rng(1).normal(size=5000)
    e = gbm._edges(big, 64)
    assert len(e) <= 62 and np.all(np.diff(e) > 0) and set(e) <= set(big)
    assert len(gbm._edges(np.array([np.nan, np.nan]), 64)) == 0


def test_learns_a_simple_rule_and_respects_depth():
    r = np.random.default_rng(3)
    X = r.normal(size=(2000, 3))
    y = (X[:, 1] > 0.2).astype(int)
    m = GradientBoosting(n_trees=30, max_depth=2, min_samples_leaf=5).fit(X, y)
    assert roc_auc_score(y, m.predict_raw(X)) > 0.99
    assert all(len(t["feature"]) <= 7 for t in m.trees_)
    assert m.class_counts_ == {0: int((y == 0).sum()), 1: int(y.sum())} and m.classes_ == (0, 1)


def test_depth_one_stump_and_min_samples_leaf():
    X = np.array([[0.0], [1.0], [2.0], [3.0]] * 10)
    y = np.array([0, 0, 1, 1] * 10)
    m = GradientBoosting(n_trees=3, max_depth=1, min_samples_leaf=5).fit(X, y)
    assert len(m.trees_[0]["feature"]) == 3
    big = GradientBoosting(n_trees=2, max_depth=3, min_samples_leaf=25).fit(X, y)
    assert all(len(t["feature"]) == 1 for t in big.trees_)       # no split can leave 25 rows on both sides


def test_nan_rows_are_scored_and_missingness_is_learned():
    r = np.random.default_rng(4)
    X = r.normal(size=(3000, 2))
    y = (r.random(3000) < 0.5).astype(int)
    X[y == 1, 0] = np.where(r.random((y == 1).sum()) < 0.9, np.nan, X[y == 1, 0])
    m = GradientBoosting(n_trees=20, max_depth=2).fit(X, y)
    assert roc_auc_score(y, m.predict_raw(X)) > 0.65
    assert np.isfinite(m.predict_raw(np.full((3, 2), np.nan))).all()
    assert m.predict_proba([[None, 0.1]])[0] == pytest.approx(m.predict_proba([[np.nan, 0.1]])[0])


def test_deterministic_with_seed_and_sampling():
    X, y = make_data()
    kw = dict(n_trees=15, max_depth=3, subsample=0.7, colsample_bytree=0.5, seed=7)
    a = GradientBoosting(**kw).fit(X, y)
    b = GradientBoosting(**kw).fit(X, y)
    c = GradientBoosting(**{**kw, "seed": 8}).fit(X, y)
    assert json.dumps(a.to_dict()) == json.dumps(b.to_dict())
    assert json.dumps(a.to_dict()) != json.dumps(c.to_dict())


def test_early_stopping_truncates_and_progress_runs():
    X, y = make_data(4000)
    lines = []
    m = GradientBoosting(n_trees=300, max_depth=4, learning_rate=0.3, early_stopping_rounds=5).fit(
        X[:3000], y[:3000], X[3000:], y[3000:], progress=lines.append, progress_every=5)
    assert 1 <= len(m.trees_) < 300 and m.best_iteration == len(m.trees_)
    assert lines and lines[0]["tree"] == 5 and "val_logloss" in lines[0]
    losses = [h["val_logloss"] for h in m.history_]
    assert min(losses) == pytest.approx(losses[m.best_iteration - 1])


def test_sanity_against_sklearn_hist_gradient_boosting():
    X, y = make_data(6000, 10, seed=5)
    Xt, yt, Xv, yv = X[:4500], y[:4500], X[4500:], y[4500:]
    ours = GradientBoosting(n_trees=60, learning_rate=0.1, max_depth=4, min_samples_leaf=20, l2=1.0).fit(Xt, yt)
    ref = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.1, max_depth=4, min_samples_leaf=20,
                                         l2_regularization=1.0, max_bins=63, random_state=0).fit(Xt, yt)
    a, b = roc_auc_score(yv, ours.predict_raw(Xv)), roc_auc_score(yv, ref.predict_proba(Xv)[:, 1])
    assert abs(a - b) < 0.03
    assert a > 0.7


def test_input_validation():
    X, y = make_data(100)
    with pytest.raises(ValueError):
        GradientBoosting(max_depth=7)
    with pytest.raises(ValueError):
        GradientBoosting(subsample=0)
    with pytest.raises(ValueError, match="both classes"):
        GradientBoosting().fit(X, np.zeros(100))
    with pytest.raises(ValueError, match="infinite"):
        GradientBoosting().fit(np.full((4, 1), np.inf), [0, 1, 0, 1])
    m = GradientBoosting(n_trees=2).fit(X, y)
    with pytest.raises(ValueError, match="columns"):
        m.predict_raw(X[:, :3])
    for bad in (-0.1, 1.1, float("nan"), True, "0.5"):
        with pytest.raises(ValueError):
            m.threshold = bad
    m.threshold = 0.25
    assert m.threshold == 0.25


def test_benchmark_50k_by_50_has_a_loose_bound():
    r = np.random.default_rng(9)
    X = r.normal(size=(50_000, 50)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] * X[:, 2] + r.normal(size=50_000) > 1.5).astype(int)
    start = time.time()
    GradientBoosting(n_trees=20, max_depth=4, colsample_bytree=0.5, subsample=0.5).fit(X, y)
    assert time.time() - start < 120


# save and load ---------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def trained():
    X, y = make_data(1500, 5)
    m = GradientBoosting(n_trees=6, max_depth=3, model_version="gbm-t", feature_set="t", feature_names=list("abcde"))
    m.fit(X, y)
    m.threshold = 0.4
    return m, X


def test_round_trip_is_exact_and_never_overwrites(trained, tmp_path):
    m, X = trained
    p = tmp_path / "m.json"
    m.save(p)
    back = GradientBoosting.load(p)
    assert np.array_equal(back.predict_raw(X), m.predict_raw(X))
    assert back.threshold == 0.4 and back.feature_names == list("abcde") and back.class_counts_ == m.class_counts_
    assert back.model_version == "gbm-t" and back.classes_ == (0, 1)
    with pytest.raises(FileExistsError):
        m.save(p)
    assert "pickle" not in p.read_text()


def _mutate(trained, tmp_path, fn):
    m, _ = trained
    d = json.loads(json.dumps(m.to_dict()))
    fn(d)
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    return p


def _loads_bad(p):
    with pytest.raises(ValueError) as e:
        GradientBoosting.load(p)
    assert str(e.value) == gbm.BAD_MODEL


@pytest.mark.parametrize("name,fn", [
    ("type", lambda d: d.update(model_type="x")),
    ("version bool", lambda d: d.update(model_version=True)),
    ("long string", lambda d: d.update(feature_set="a" * 101)),
    ("n_features bool", lambda d: d.update(n_features=True)),
    ("n_features huge", lambda d: d.update(n_features=5000)),
    ("names mismatch", lambda d: d.update(feature_names=["a"])),
    ("base nan-like", lambda d: d.update(base_score="1")),
    ("base bool", lambda d: d.update(base_score=True)),
    ("threshold high", lambda d: d.update(threshold=1.5)),
    ("threshold bool", lambda d: d.update(threshold=True)),
    ("classes", lambda d: d.update(classes=[1, 0])),
    ("counts", lambda d: d.update(class_counts={"0": 1})),
    ("counts negative", lambda d: d.update(class_counts={"0": -1, "1": 1})),
    ("params unknown", lambda d: d["params"].update(evil=1)),
    ("no trees", lambda d: d.update(trees=[])),
    ("too many trees", lambda d: d.update(trees=d["trees"][:1] * (gbm.MAX_TREES + 1))),
    ("tree keys", lambda d: d["trees"][0].pop("value")),
    ("lengths", lambda d: d["trees"][0]["value"].append(0.0)),
    ("child before parent", lambda d: d["trees"][0]["left"].__setitem__(0, 0)),
    ("feature out of range", lambda d: d["trees"][0]["feature"].__setitem__(0, 99)),
    ("shared child", lambda d: d["trees"][0]["right"].__setitem__(0, d["trees"][0]["left"][0])),
    ("leaf with child", lambda d: d["trees"][0]["left"].__setitem__(len(d["trees"][0]["left"]) - 1, 1)),
    ("threshold string", lambda d: d["trees"][0]["threshold"].__setitem__(0, "x")),
    ("value bool", lambda d: d["trees"][0]["value"].__setitem__(0, True)),
    ("nan_left 2", lambda d: d["trees"][0]["nan_left"].__setitem__(0, 2)),
    ("too deep", lambda d: d.update(trees=[{"feature": [0] * 8 + [-1] * 9, "threshold": [0.0] * 17,
                                            "nan_left": [0] * 17, "left": [i + 1 for i in range(8)] + [-1] * 9,
                                            "right": [i + 9 for i in range(8)] + [-1] * 9,
                                            "value": [0.0] * 17}])),
])
def test_hostile_json_is_refused_with_a_fixed_sentence(trained, tmp_path, name, fn):
    _loads_bad(_mutate(trained, tmp_path, fn))


def test_nan_infinity_non_json_and_oversize_are_refused(trained, tmp_path, monkeypatch):
    m, _ = trained
    text = json.dumps(m.to_dict())
    for i, bad in enumerate(("NaN", "Infinity", "-Infinity")):
        p = tmp_path / f"c{i}.json"
        p.write_text(text.replace('"base_score": ', f'"base_score": {bad}, "x": ', 1), encoding="utf-8")
        _loads_bad(p)
    p = tmp_path / "junk.json"
    p.write_bytes(b"\xff\xfe not json")
    _loads_bad(p)
    p.write_text("[1, 2]")
    _loads_bad(p)
    p.write_text("[" * 100000)
    _loads_bad(p)
    monkeypatch.setattr(gbm, "MAX_BYTES", 100)
    _loads_bad(_mutate(trained, tmp_path, lambda d: None))


def test_error_text_never_echoes_the_file(trained, tmp_path):
    p = _mutate(trained, tmp_path, lambda d: d.update(model_version="SECRET-" + "x" * 200))
    with pytest.raises(ValueError) as e:
        GradientBoosting.load(p)
    assert "SECRET" not in str(e.value)


# contributions ---------------------------------------------------------------------------------------------------
def test_contributions_sum_to_the_raw_score_including_nan_and_depth_one():
    X, y = make_data(1500, 6, nan_share=0.2)
    for depth in (1, 3, 6):
        m = GradientBoosting(n_trees=10, max_depth=depth, min_samples_leaf=5).fit(X, y)
        bias, contrib = m.contributions(X)
        assert np.max(np.abs(bias + contrib.sum(1) - m.predict_raw(X))) < 1e-9
    all_nan = np.full((4, 6), np.nan)
    bias, contrib = m.contributions(all_nan)
    assert np.max(np.abs(bias + contrib.sum(1) - m.predict_raw(all_nan))) < 1e-9


def test_unused_feature_has_zero_contribution():
    r = np.random.default_rng(2)
    X = r.normal(size=(1000, 3))
    y = (X[:, 0] > 0).astype(int)
    m = GradientBoosting(n_trees=5, max_depth=1).fit(X, y)
    _, contrib = m.contributions(X)
    assert np.all(contrib[:, 1:] == 0) and np.any(contrib[:, 0] != 0)
