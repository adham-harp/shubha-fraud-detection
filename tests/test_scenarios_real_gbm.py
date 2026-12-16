"""Scenario tests for the from-scratch gradient boosting: data shapes, seeds, round trips, contributions."""
import json

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from shubha.ai.gbm import GradientBoosting, as_matrix


def fit(X, y, **kw):
    kw = {"n_trees": 5, "max_depth": 3, "min_samples_leaf": 2, **kw}
    return GradientBoosting(**kw).fit(X, y)


def balanced_y(n, seed=0):
    y = np.random.default_rng(seed).integers(0, 2, n)
    y[0], y[1] = 0, 1
    return y


# ---------- data shapes ----------
def test_all_nan_column_is_ignored_and_scores_finite():
    r = np.random.default_rng(1)
    X = r.normal(size=(200, 3))
    X[:, 1] = np.nan
    y = (X[:, 0] > 0).astype(int)
    m = fit(X, y)
    assert np.isfinite(m.predict_raw(X)).all()
    assert all(1 not in t["feature"].tolist() for t in m.trees_)
    assert roc_auc_score(y, m.predict_raw(X)) > 0.95


def test_constant_columns_make_stump_free_trees():
    X = np.full((100, 4), 3.0)
    y = balanced_y(100)
    m = fit(X, y)
    for t in m.trees_:
        assert len(t["feature"]) == 1
    p = np.array(m.predict_proba(X.tolist()))
    assert np.allclose(p, y.mean(), atol=0.05)


@pytest.mark.parametrize("uniq", [1, 2, 3, 10, 62, 63, 64, 65, 200])
def test_columns_with_few_or_many_unique_values(uniq):
    r = np.random.default_rng(uniq)
    X = r.integers(0, uniq, size=(500, 2)).astype(float)
    y = (X[:, 0] > uniq / 2).astype(int)
    y[:2] = (0, 1)
    m = fit(X, y, n_trees=10)
    assert np.isfinite(m.predict_raw(X)).all()
    if uniq >= 3:
        assert roc_auc_score(y, m.predict_raw(X)) > 0.9


@pytest.mark.parametrize("n", [2, 3, 4, 5, 10, 30, 63, 64, 65])
def test_tiny_n_and_n_around_bin_count(n):
    r = np.random.default_rng(n)
    X = r.normal(size=(n, 3))
    y = np.array([0, 1] * n)[:n]
    m = GradientBoosting(n_trees=3, max_depth=2, min_samples_leaf=1).fit(X, y)
    out = m.predict_proba(X.tolist())
    assert len(out) == n and all(0 <= v <= 1 for v in out)


def test_huge_outliers_do_not_break_binning():
    r = np.random.default_rng(2)
    X = r.normal(size=(400, 2))
    X[0, 0], X[1, 0], X[2, 1] = 1e300, -1e300, 1e15
    y = (X[:, 1] > 0).astype(int)
    m = fit(X, y, n_trees=10)
    p = m.predict_proba_array(X)
    assert np.isfinite(p).all()
    assert np.isfinite(m.predict_raw(np.array([[1.7e308, -1.7e308]]))).all()


@pytest.mark.parametrize("n_pos", [1, 2, 5])
def test_heavy_imbalance_down_to_one_positive(n_pos):
    r = np.random.default_rng(3)
    X = r.normal(size=(1000, 3))
    y = np.zeros(1000, dtype=int)
    y[:n_pos] = 1
    m = GradientBoosting(n_trees=5, max_depth=3, min_samples_leaf=1).fit(X, y)
    p = m.predict_proba_array(X)
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    assert m.class_counts_ == {0: 1000 - n_pos, 1: n_pos}


def test_single_class_labels_refused_either_way():
    X = np.random.default_rng(0).normal(size=(50, 2))
    for y in (np.zeros(50), np.ones(50)):
        with pytest.raises(ValueError, match="both classes"):
            GradientBoosting().fit(X, y)


@pytest.mark.parametrize("bad_y", [[0, 1, 2, 0], [0, 1, np.nan, 1], [-1, 1, 0, 1], [0.5, 1, 0, 1]])
def test_bad_labels_refused(bad_y):
    with pytest.raises(ValueError):
        GradientBoosting().fit(np.zeros((4, 2)), bad_y)


def test_length_mismatch_and_empty_refused():
    with pytest.raises(ValueError):
        GradientBoosting().fit(np.zeros((4, 2)), [0, 1, 0])
    with pytest.raises(ValueError):
        GradientBoosting().fit(np.zeros((0, 2)), [])
    with pytest.raises(ValueError):
        GradientBoosting().fit(np.zeros((4, 0)), [0, 1, 0, 1])
    with pytest.raises(ValueError):
        GradientBoosting().fit(np.zeros(4), [0, 1, 0, 1])


def test_wide_500_columns():
    r = np.random.default_rng(4)
    X = r.normal(size=(600, 500)).astype(np.float32)
    y = (X[:, 17] + 0.5 * X[:, 400] > 0).astype(int)
    m = GradientBoosting(n_trees=10, max_depth=3, colsample_bytree=0.3, min_samples_leaf=5, seed=1).fit(X, y)
    assert m.n_features_ == 500
    used = {int(f) for t in m.trees_ for f in t["feature"] if f >= 0}
    assert used and max(used) < 500
    assert roc_auc_score(y, m.predict_raw(X)) > 0.9


def test_too_many_columns_refused():
    with pytest.raises(ValueError, match="columns"):
        GradientBoosting(n_trees=1).fit(np.zeros((4, 2001)), [0, 1, 0, 1])


def test_duplicated_rows_give_identical_scores():
    r = np.random.default_rng(5)
    base = r.normal(size=(50, 3))
    X = np.vstack([base] * 6)
    y = np.tile((base[:, 0] > 0).astype(int), 6)
    m = fit(X, y)
    s = m.predict_raw(X).reshape(6, 50)
    assert np.allclose(s, s[0])


@pytest.mark.parametrize("share", [0.5, 0.9, 0.99])
def test_nan_heavy_columns(share):
    r = np.random.default_rng(6)
    X = r.normal(size=(800, 4))
    y = (X[:, 0] > 0).astype(int)
    X[r.random(X.shape) < share] = np.nan
    X[:, 3] = np.nan
    m = fit(X, y, n_trees=8)
    assert np.isfinite(m.predict_raw(X)).all()


def test_nan_rows_follow_learned_default_direction_same_as_none():
    r = np.random.default_rng(7)
    X = r.normal(size=(300, 2))
    y = (r.random(300) < 0.4).astype(int)
    m = fit(X, y)
    a = m.predict_proba([[None, None]])
    b = m.predict_proba([[float("nan"), float("nan")]])
    assert a == b


def test_infinite_inputs_refused_consistently_everywhere():
    X = np.zeros((6, 2))
    y = [0, 1, 0, 1, 0, 1]
    for bad in (np.inf, -np.inf):
        Xb = X.copy()
        Xb[2, 1] = bad
        with pytest.raises(ValueError, match="infinite"):
            GradientBoosting().fit(Xb, y)
        m = fit(np.random.default_rng(0).normal(size=(30, 2)), balanced_y(30))
        for fn in (m.predict_raw, m.predict_proba_array, m.predict_proba, m.contributions):
            arg = Xb[:3] if fn is not m.predict_proba else Xb[:3].tolist()
            with pytest.raises(ValueError, match="infinite"):
                fn(arg)
        with pytest.raises(ValueError):
            GradientBoosting().fit(X, y, X_val=Xb, y_val=y)


def test_negative_values_are_ordinary():
    r = np.random.default_rng(8)
    X = -np.abs(r.normal(size=(300, 2))) * 1000
    y = (X[:, 0] > -700).astype(int)
    m = fit(X, y, n_trees=10)
    assert roc_auc_score(y, m.predict_raw(X)) > 0.98


def test_ragged_rows_and_strings_rejected_not_crash():
    with pytest.raises(ValueError):
        as_matrix([[1, 2], [3]])
    with pytest.raises(ValueError):
        as_matrix([["a", "b"]])


def test_flat_list_is_a_value_error():
    with pytest.raises(ValueError):
        as_matrix([1, 2, 3])


def test_float32_and_int_input_work():
    r = np.random.default_rng(9)
    X = r.integers(0, 50, size=(300, 3))
    y = (X[:, 0] > 25).astype(int)
    a = fit(X, y).predict_raw(X)
    b = fit(X.astype(np.float32), y).predict_raw(X.astype(np.float32))
    assert np.allclose(a, b)


def test_validation_mismatch_refused():
    X = np.random.default_rng(0).normal(size=(40, 3))
    y = balanced_y(40)
    with pytest.raises(ValueError):
        GradientBoosting().fit(X, y, X_val=X[:, :2], y_val=y)
    with pytest.raises(ValueError):
        GradientBoosting().fit(X, y, X_val=X, y_val=y[:5])


def test_feature_names_length_checked():
    X = np.zeros((6, 2))
    with pytest.raises(ValueError, match="feature_names"):
        GradientBoosting(feature_names=["a"]).fit(X, [0, 1, 0, 1, 0, 1])


@pytest.mark.parametrize("kw", [{"n_trees": 0}, {"n_trees": 3001}, {"max_depth": 0}, {"max_depth": 7},
                                {"learning_rate": 0}, {"learning_rate": 1.5}, {"l2": -1}, {"min_samples_leaf": 0},
                                {"subsample": 0}, {"subsample": 1.1}, {"colsample_bytree": 0}])
def test_constructor_matrix_refused(kw):
    with pytest.raises(ValueError):
        GradientBoosting(**kw)


# ---------- determinism and round trip ----------
def data(n=800, f=6, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, f))
    y = (r.random(n) < 1 / (1 + np.exp(-(1.5 * X[:, 0] - X[:, 1] * X[:, 2] - 1)))).astype(int)
    X[r.random(X.shape) < 0.1] = np.nan
    return X, y


@pytest.mark.parametrize("seed", [0, 1, 99])
def test_same_seed_same_model_different_seed_differs_with_sampling(seed):
    X, y = data()
    kw = dict(n_trees=6, max_depth=3, subsample=0.6, colsample_bytree=0.5)
    a = GradientBoosting(seed=seed, **kw).fit(X, y)
    b = GradientBoosting(seed=seed, **kw).fit(X, y)
    c = GradientBoosting(seed=seed + 1, **kw).fit(X, y)
    assert json.dumps(a.to_dict()) == json.dumps(b.to_dict())
    assert json.dumps(a.to_dict()) != json.dumps(c.to_dict())


def test_without_sampling_the_seed_does_not_matter():
    X, y = data()
    a = GradientBoosting(n_trees=5, seed=1).fit(X, y)
    b = GradientBoosting(n_trees=5, seed=2).fit(X, y)
    assert np.array_equal(a.predict_raw(X), b.predict_raw(X))


def test_row_order_does_not_change_model_without_subsample():
    X, y = data(400)
    perm = np.random.default_rng(3).permutation(len(y))
    a = GradientBoosting(n_trees=4, max_depth=3).fit(X, y)
    b = GradientBoosting(n_trees=4, max_depth=3).fit(X[perm], y[perm])
    assert np.allclose(a.predict_raw(X), b.predict_raw(X), atol=1e-9)


@pytest.mark.parametrize("seed", range(4))
def test_save_load_round_trip_equality(tmp_path, seed):
    X, y = data(500, 5, seed)
    m = GradientBoosting(n_trees=8, max_depth=4, seed=seed, subsample=0.8, model_version="v-rt",
                         feature_set="fs").fit(X, y)
    m.threshold = 0.37
    path = tmp_path / "m.json"
    m.save(path)
    n = GradientBoosting.load(path)
    assert np.array_equal(m.predict_raw(X), n.predict_raw(X))
    assert m.predict_proba(X.tolist()) == n.predict_proba(X.tolist())
    assert (n.threshold, n.model_version, n.feature_set, n.class_counts_, n.classes_) == (
        0.37, "v-rt", "fs", m.class_counts_, (0, 1))
    assert n.feature_names == m.feature_names
    assert n.to_dict()["trees"] == m.to_dict()["trees"] and n.base_score == m.base_score


def test_loaded_model_keeps_its_saved_params(tmp_path):
    X, y = data(300, 4, 0)
    m = GradientBoosting(n_trees=4, seed=7, subsample=0.8, learning_rate=0.3).fit(X, y)
    m.save(tmp_path / "m.json")
    n = GradientBoosting.load(tmp_path / "m.json")
    assert n.to_dict()["params"] == m.to_dict()["params"]


def test_save_never_overwrites(tmp_path):
    X, y = data(100)
    m = fit(X, y)
    m.save(tmp_path / "a.json")
    before = (tmp_path / "a.json").read_bytes()
    with pytest.raises(FileExistsError):
        m.save(tmp_path / "a.json")
    assert (tmp_path / "a.json").read_bytes() == before


def test_threshold_none_round_trips(tmp_path):
    X, y = data(100)
    m = fit(X, y)
    m.save(tmp_path / "a.json")
    assert GradientBoosting.load(tmp_path / "a.json").threshold is None


# ---------- contributions ----------
@pytest.mark.parametrize("seed", range(6))
def test_contributions_identity_on_random_models(seed):
    r = np.random.default_rng(seed)
    n, f = int(r.integers(100, 400)), int(r.integers(1, 9))
    X = r.normal(size=(n, f)) * 10.0 ** r.integers(-2, 4)
    y = (r.random(n) < 0.3).astype(int)
    y[:2] = (0, 1)
    X[r.random(X.shape) < r.random() * 0.5] = np.nan
    m = GradientBoosting(n_trees=int(r.integers(1, 12)), max_depth=int(r.integers(1, 7)), min_samples_leaf=3,
                         subsample=0.8, colsample_bytree=0.8, seed=seed).fit(X, y)
    Q = r.normal(size=(150, f)) * 10.0 ** r.integers(-2, 4)
    Q[r.random(Q.shape) < 0.3] = np.nan
    bias, contrib = m.contributions(Q)
    assert np.allclose(bias + contrib.sum(1), m.predict_raw(Q), atol=1e-9, rtol=0)
    assert contrib.shape == Q.shape


def test_contribution_of_unused_feature_is_zero():
    r = np.random.default_rng(1)
    X = r.normal(size=(300, 3))
    y = (X[:, 0] > 0).astype(int)
    m = fit(X, y, n_trees=4, max_depth=1)
    used = {int(f) for t in m.trees_ for f in t["feature"] if f >= 0}
    _, c = m.contributions(r.normal(size=(20, 3)))
    for f in set(range(3)) - used:
        assert not c[:, f].any()


def test_contributions_wrong_width_refused():
    X, y = data(100)
    m = fit(X, y)
    with pytest.raises(ValueError, match="columns"):
        m.contributions(np.zeros((2, 99)))


# ---------- against sklearn ----------
def _problems():
    def linear(r):
        X = r.normal(size=(4000, 8))
        return X, 2 * X[:, 0] - X[:, 1] + r.normal(size=4000)

    def interaction(r):
        X = r.normal(size=(4000, 6))
        return X, 2 * X[:, 0] * X[:, 1] + X[:, 2] + 0.5 * r.normal(size=4000)

    def stepwise(r):
        X = r.uniform(-1, 1, size=(4000, 5))
        return X, 3 * (X[:, 0] > 0.3) - 2 * (X[:, 1] < -0.4) + r.normal(size=4000) * 0.7

    def missing(r):
        X = r.normal(size=(4000, 6))
        s = X[:, 0] + X[:, 3] ** 2 + r.normal(size=4000)
        X[r.random(X.shape) < 0.2] = np.nan
        return X, s

    return [linear, interaction, stepwise, missing]


@pytest.mark.parametrize("make", _problems(), ids=lambda f: f.__name__)
@pytest.mark.parametrize("rate", [0.5, 0.1])
def test_auc_close_to_sklearn_hist_gbm(make, rate):
    # Tolerance 0.04: same loss and similar bins, but different tie handling, split gains and regularisation
    # details; on 1000 held-out rows the AUC noise alone is about 0.01-0.02.
    r = np.random.default_rng(11)
    X, s = make(r)
    y = (s > np.quantile(s, 1 - rate)).astype(int)
    tr, te = slice(0, 3000), slice(3000, 4000)
    ours = GradientBoosting(n_trees=60, max_depth=4, min_samples_leaf=20, l2=1.0).fit(X[tr], y[tr])
    ref = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.1, max_depth=4, min_samples_leaf=20,
                                         l2_regularization=1.0, max_bins=63, random_state=0).fit(X[tr], y[tr])
    a = roc_auc_score(y[te], ours.predict_raw(X[te]))
    b = roc_auc_score(y[te], ref.predict_proba(X[te])[:, 1])
    assert abs(a - b) < 0.04, (a, b)
    assert a > 0.75


def test_early_stopping_with_validation_never_worse_than_all_trees_on_val():
    X, y = data(3000, 6, 3)
    m = GradientBoosting(n_trees=200, learning_rate=0.4, max_depth=5, early_stopping_rounds=3, min_samples_leaf=5)
    m.fit(X[:2000], y[:2000], X[2000:], y[2000:])
    assert m.best_iteration == len(m.trees_) < 200
    best = min(h["val_logloss"] for h in m.history_)
    assert m.history_[m.best_iteration - 1]["val_logloss"] == pytest.approx(best)
