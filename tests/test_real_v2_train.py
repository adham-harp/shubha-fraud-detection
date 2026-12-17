"""Feature set v2 and the validation-only mode of the IEEE-CIS pipeline (synthetic tables)."""
import numpy as np
import pytest

from shubha.ai import real_data, real_features, train_real
from shubha.ai.gbm import GradientBoosting
from tests.test_scenarios_real_train import go, make_tables, write


def test_v1_is_unchanged_and_v2_adds_the_behaviour_columns(tmp_path):
    df, ident = make_tables(seed=3)
    t, i = write(tmp_path, df, ident)
    report1, _ = go(tmp_path, t, i, version="a1")
    report2, out2 = go(tmp_path, t, i, version="a2", features="v2")
    assert not set(real_features.ENGINEERED) & set(report1["features"])
    assert set(real_features.ENGINEERED) <= set(report2["features"])
    assert len(report2["features"]) == len(report1["features"]) + len(real_features.ENGINEERED)
    assert GradientBoosting.load(out2).feature_set == "ieee-cis-v2"


def test_unknown_feature_set_is_refused(tmp_path):
    df, ident = make_tables(seed=3)
    t, i = write(tmp_path, df, ident)
    with pytest.raises(real_data.DataError):
        go(tmp_path, t, i, features="v9")


def test_validation_only_never_scores_or_logs_the_test_slice(tmp_path):
    df, ident = make_tables(seed=5)
    t, i = write(tmp_path, df, ident)
    report, out = go(tmp_path, t, i, version="v", features="v2", validation_only=True)
    assert report["validation_only"] is True and "test" not in report["results"]["gbm"]
    assert not (tmp_path / "runs.jsonl").exists()
    # the same version name can be tried again: it was never a look at the test slice
    again, _ = go(tmp_path, t, i, version="v", features="v2", validation_only=True,
                  out=tmp_path / "out" / "gbm_v_again.json")
    assert again["results"]["gbm"]["validation"] == report["results"]["gbm"]["validation"]


def test_validation_only_results_do_not_depend_on_the_test_labels(tmp_path):
    df, ident = make_tables(seed=7)
    flipped = df.copy()
    cut = int(len(df) * 0.86)
    flipped.loc[flipped.index[cut:], "isFraud"] = 1 - flipped.loc[flipped.index[cut:], "isFraud"]
    a_dir, b_dir = tmp_path / "a", tmp_path / "b"
    a_dir.mkdir(), b_dir.mkdir()
    ta, ia = write(a_dir, df, ident)
    tb, ib = write(b_dir, flipped, ident)
    ra, _ = go(a_dir, ta, ia, features="v2", validation_only=True)
    rb, _ = go(b_dir, tb, ib, features="v2", validation_only=True)
    assert ra["results"]["gbm"]["validation"] == rb["results"]["gbm"]["validation"]


def test_command_line_options(tmp_path, capsys):
    df, ident = make_tables(seed=9)
    t, i = write(tmp_path, df, ident)
    out = tmp_path / "out"
    out.mkdir()
    code = train_real.main(["--dataset", "ieee-cis", "--transaction", str(t), "--identity", str(i),
                            "--out", str(out / "gbm_cli.json"), "--version", "cli", "--runs", str(tmp_path / "r.jsonl"),
                            "--n-trees", "3", "--max-depth", "3", "--features", "v2", "--validation-only"])
    assert code == 0 and "validation only" in capsys.readouterr().out
    assert not (tmp_path / "r.jsonl").exists()


def test_the_engineered_values_do_not_use_labels():
    df, _ = make_tables(seed=11)
    other = df.copy()
    other["isFraud"] = 1 - other["isFraud"]
    a, b = real_features.engineered_features(df), real_features.engineered_features(other)
    assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)
