"""Tests that each fail when one specific line of the real-data code is broken (checked by hand with a mutant)."""
import json
import math
import shutil

import numpy as np
import pandas as pd
import pytest

from shubha.ai import gbm
from shubha.ai import ranking_metrics as rm
from shubha.ai import real_data as rd
from shubha.ai.gbm import GradientBoosting
from shubha.ai.registry import load_model
from shubha.ai.train_real import main
from tests.ieee_fixture import make_ieee

FAST = ["--n-trees", "8", "--max-depth", "3"]


def cli(t, i, out, runs, version="gbm-ieee-m", extra=()):
    return main(["--dataset", "ieee-cis", "--transaction", str(t), "--identity", str(i), "--out", str(out),
                 "--version", version, "--runs", str(runs), *FAST, *extra])


def late_only_tables(tmp_path):
    """Tables where a category, a V column and a huge amount range exist only in rows after the 72% mark."""
    t, i = make_ieee(tmp_path, n=3000, name="late")
    df = pd.read_csv(t).sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)
    late = df.index >= int(len(df) * 0.72)
    df.loc[late, "P_emaildomain"] = "valonly.example"
    df["V6"] = np.where(late, np.random.default_rng(3).normal(size=len(df)), np.nan)
    df["V6"] = df["V6"].where(late | (df.index % 20 == 0))                    # train is more than 90% missing
    df.loc[late, "TransactionAmt"] = df.loc[late, "TransactionAmt"] * 1000.0
    df.sample(frac=1.0, random_state=2).to_csv(t, index=False)
    return t, i, df


def test_nothing_learned_from_validation_or_test_rows(tmp_path):
    t, i, df = late_only_tables(tmp_path)
    assert cli(t, i, tmp_path / "gbm_m.json", tmp_path / "r.jsonl") == 0
    report = json.loads((tmp_path / "gbm_m.report.json").read_text())
    assert "valonly.example" not in report["preprocessing"]["categories"]["P_emaildomain"]
    assert "V6" not in report["features"]
    frame, _, _ = rd.read_tables(t, i)
    train, _, _ = rd.time_split(frame["TransactionDT"].to_numpy(), frame["TransactionID"].to_numpy())
    train_amounts = frame["TransactionAmt"].to_numpy(dtype=np.float64)[train]
    assert report["preprocessing"]["amount_band_edges"] == rd.amount_edges(train_amounts)
    assert max(report["preprocessing"]["amount_band_edges"]) <= train_amounts.max()


def test_saved_threshold_is_the_best_f1_threshold_on_validation(tmp_path, monkeypatch):
    calls = []
    real = rd.best_f1_threshold

    def spy(y, p):
        value = real(y, p)
        calls.append((list(y), list(p), value))
        return value

    monkeypatch.setattr(rd, "best_f1_threshold", spy)
    t, i = make_ieee(tmp_path)
    assert cli(t, i, tmp_path / "gbm_m.json", tmp_path / "r.jsonl") == 0
    report = json.loads((tmp_path / "gbm_m.report.json").read_text())
    y, p, expected = calls[1]                                   # the second call is the gradient boosting model
    assert len(y) == report["rows"]["validation"]
    assert load_model(tmp_path / "gbm_m.json").threshold == expected
    assert report["results"]["gbm"]["validation"]["threshold"] == expected
    assert expected == real(y, p)


def _stump_data():
    X = np.array([[0.0]] * 50 + [[1.0]] * 50)
    y = np.array([1] * 10 + [0] * 40 + [1] * 30 + [0] * 20)
    return X, y


def test_l2_and_learning_rate_give_the_hand_computed_leaf_value():
    X, y = _stump_data()
    for l2, lr in ((3.0, 0.5), (0.0, 1.0)):
        m = GradientBoosting(n_trees=1, max_depth=1, min_samples_leaf=1, l2=l2, learning_rate=lr).fit(X, y)
        # prevalence 0.4: gradient sum G = 50 * 0.4 - positives, hessian sum H = 50 * 0.24
        expected_left = -(50 * 0.4 - 10) / (50 * 0.24 + l2) * lr
        expected_right = -(50 * 0.4 - 30) / (50 * 0.24 + l2) * lr
        assert m.trees_[0]["feature"][0] == 0
        assert m.trees_[0]["value"][1] == pytest.approx(expected_left, abs=1e-9)
        assert m.trees_[0]["value"][2] == pytest.approx(expected_right, abs=1e-9)


def test_subsample_limits_the_rows_a_tree_sees():
    X, y = _stump_data()
    full = GradientBoosting(n_trees=2, max_depth=1, min_samples_leaf=40, subsample=1.0).fit(X, y)
    half = GradientBoosting(n_trees=2, max_depth=1, min_samples_leaf=40, subsample=0.5, seed=1).fit(X, y)
    assert all(len(t["feature"]) == 3 for t in full.trees_)
    assert all(len(t["feature"]) == 1 for t in half.trees_)      # 50 rows cannot leave 40 on both sides


def test_colsample_limits_the_features_each_tree_may_use():
    r = np.random.default_rng(0)
    X = r.normal(size=(600, 20))
    y = (X[:, :10].sum(1) + r.normal(size=600) > 0).astype(int)
    m = GradientBoosting(n_trees=25, max_depth=3, colsample_bytree=0.2, seed=3).fit(X, y)
    used = [set(t["feature"][t["feature"] >= 0].tolist()) for t in m.trees_]
    assert all(len(u) <= 4 for u in used) and len(set().union(*used)) > 4


def test_missing_values_learn_their_own_direction():
    """Missing means fraud; only 'missing goes left' separates the classes, so the learned direction must be left."""
    X = np.array([[np.nan]] * 50 + [[0.0]] * 50 + [[5.0]] * 100)
    y = np.array([1] * 100 + [0] * 100)
    m = GradientBoosting(n_trees=10, max_depth=1, min_samples_leaf=5, learning_rate=0.5).fit(X, y)
    assert m.trees_[0]["nan_left"][0] == 1
    raw = m.predict_raw(np.array([[np.nan], [0.0], [5.0]]))
    assert raw[0] > 1 > -1 > raw[2] and raw[1] > 1
    # the mirror case: missing means legitimate, and only 'missing goes right' separates the classes
    X2 = np.array([[np.nan]] * 50 + [[0.0]] * 50 + [[5.0]] * 100)
    y2 = np.array([0] * 50 + [1] * 150)
    n = GradientBoosting(n_trees=10, max_depth=1, min_samples_leaf=5, learning_rate=0.5).fit(X2, y2)
    assert n.trees_[0]["nan_left"][0] == 0


def test_early_stopping_stops_after_exactly_the_patience(monkeypatch):
    scripted = iter([0.5, 0.4, 0.45, 0.46, 0.47, 0.3, 0.3, 0.3])
    calls = {"n": 0}

    def fake(y, p):
        calls["n"] += 1
        return 1.0 if calls["n"] % 2 == 1 else next(scripted)           # odd calls are train, even are validation

    monkeypatch.setattr(gbm, "_logloss", fake)
    X, y = _stump_data()
    m = GradientBoosting(n_trees=8, max_depth=1, min_samples_leaf=1, early_stopping_rounds=2).fit(X, y, X, y)
    assert len(m.history_) == 4 and len(m.trees_) == 2 and m.best_iteration == 2


def test_gbm_matrix_hour_weekday_and_identity_columns():
    dt = np.array([86400.0 * 6 + 3600 * 5, 86400.0 * 7 + 3600 * 23, 86400.0 * 13])
    frame = pd.DataFrame({"TransactionDT": dt, "TransactionAmt": [1.0, 2.0, 3.0]})
    matrix, names = rd.build_gbm_matrix(frame, np.array([1, 0, 1]), np.arange(3), {}, [])
    assert names[:4] == ["hour", "weekday", "has_identity", "TransactionAmt"]
    assert matrix[:, 0].tolist() == [5.0, 23.0, 0.0]
    assert matrix[:, 1].tolist() == [6.0, 0.0, 6.0]                      # day 6 stays 6; day 7 wraps to 0 (modulo 7)
    assert matrix[:, 2].tolist() == [1.0, 0.0, 1.0]


def test_top_share_rounds_up_and_intervals_use_the_right_denominators():
    y = [0] * 247 + [1, 1, 1]
    scores = list(np.linspace(0, 0.5, 247)) + [0.9, 0.8, 0.7]
    top = rm.top_share_metrics(y, scores, 0.01)
    assert top["rows"] == 3 and top["precision"] == 1.0 and top["recall"] == 1.0   # 2.5 rounds up to 3

    def wilson(k, n, z=1.959963984540054):
        p = k / n
        den = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / den
        spread = z / den * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return centre - spread, centre + spread

    got = rm.intervals(3, 1, 2)                                          # precision 3 of 4, recall 3 of 5
    assert got["precision"] == pytest.approx(wilson(3, 4), abs=1e-9)
    assert got["recall"] == pytest.approx(wilson(3, 5), abs=1e-9)


def test_time_split_breaks_ties_by_transaction_id():
    r = np.random.default_rng(5)
    dt = np.repeat(np.arange(50, dtype=float), 2)
    ids = r.permutation(100) + 1000
    order = sorted(range(100), key=lambda k: (dt[k], ids[k]))
    train, val, test = rd.time_split(dt, ids)
    # the 85% cut would fall inside a tie pair, so it moves to 86
    assert list(train) == order[:70] and list(val) == order[70:86] and list(test) == order[86:]
    shuffle = r.permutation(100)                                         # the file order must not matter
    t2, v2, s2 = rd.time_split(dt[shuffle], ids[shuffle])
    assert [int(ids[shuffle][k]) for k in t2] == [int(ids[k]) for k in train]


def test_same_content_under_another_name_is_the_same_file_but_new_content_is_not(tmp_path):
    t, i = make_ieee(tmp_path)
    runs = tmp_path / "r.jsonl"
    assert cli(t, i, tmp_path / "gbm_a.json", runs) == 0
    copy = tmp_path / "copy.csv"
    shutil.copy(t, copy)
    assert cli(copy, i, tmp_path / "gbm_b.json", runs) == 2                  # renamed copy: same hash, refused
    assert cli(t, i, tmp_path / "gbm_c.json", runs, version="  GBM-IEEE-M ") == 2   # name compared stripped, lower-case
    other = pd.read_csv(t)
    other.loc[0, "TransactionAmt"] += 1
    other.to_csv(tmp_path / "other.csv", index=False)
    assert cli(tmp_path / "other.csv", i, tmp_path / "gbm_d.json", runs) == 0
