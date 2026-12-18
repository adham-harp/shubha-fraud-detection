"""Tests for the training script shubha.ai.train, on a tiny CSV in a temporary folder."""

import json

import pandas as pd
import pytest

from shubha.ai import train
from shubha.ai.naive_bayes import NaiveBayes
from shubha.sim.generator import generate
from shubha.tracking import load_runs


@pytest.fixture(autouse=True)
def work_in_tmp(tmp_path, monkeypatch):
    """Run every test in a temporary folder, so experiments/runs.jsonl of the project is never touched."""
    monkeypatch.chdir(tmp_path)


def tiny_train_csv(path, n_fraud=80, n_legit=120):
    """A small Shubha-Sim training sample cut from the project's own generator (fixed seed)."""
    full = generate(4000, 3)
    fraud = full[full["isFraud"] == 1].head(n_fraud)
    legit = full[full["isFraud"] == 0].head(n_legit)
    pd.concat([fraud, legit]).sample(frac=1.0, random_state=1).to_csv(path, index=False)
    return path


def test_select_threshold_uses_a_validation_split_and_the_0_1_grid(tmp_path):
    sample = pd.read_csv(tiny_train_csv(tmp_path / "train.csv"))
    selected, table = train.select_threshold(sample, seed=42)
    assert [row["threshold"] for row in table] == [step / 10 for step in range(1, 10)]
    assert selected["threshold"] in {row["threshold"] for row in table}
    # the validation part is 20% of the rows (stratified): 16 fraud + 24 legit
    assert selected["tp"] + selected["fn"] == 16
    assert selected["tn"] + selected["fp"] == 24


def test_train_model_saves_a_loadable_model_fit_on_all_rows(tmp_path):
    out = tmp_path / "models" / "nb.json"
    model, selected, table = train.train_model(tiny_train_csv(tmp_path / "train.csv"), out, version="nb-v1")
    loaded = NaiveBayes.load(out)
    assert loaded.model_version == "nb-v1"
    assert loaded.class_counts_ == {0: 120, 1: 80}  # final fit uses every training row, not only the fit split
    assert json.loads(out.read_text(encoding="utf-8"))["n_features"] == 13
    assert len(table) == 9


def test_train_model_requires_the_label_column(tmp_path):
    path = tmp_path / "no_label.csv"
    pd.read_csv(tiny_train_csv(tmp_path / "train.csv")).drop(columns=["isFraud"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="isFraud"):
        train.train_model(path, tmp_path / "nb.json", version="nb-v1")


def test_main_prints_the_selected_threshold(tmp_path, monkeypatch, capsys):
    out = tmp_path / "nb.json"
    monkeypatch.setattr("sys.argv", ["train", "--train", str(tiny_train_csv(tmp_path / "train.csv")),
                                     "--out", str(out), "--version", "nb-v1"])
    train.main()
    captured = capsys.readouterr()
    assert "Selected threshold:" in captured.out
    assert "version=nb-v1" in captured.out
    assert "WARNING" not in captured.err  # an explicit version needs no warning
    assert out.exists()


# ---- Phase 1: versions, no overwrite, threshold inside the model, every run logged ----

def test_train_model_refuses_to_overwrite_an_existing_model(tmp_path):
    out = tmp_path / "nb.json"
    out.write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        train.train_model(tiny_train_csv(tmp_path / "train.csv"), out, version="nb-v1")
    assert out.read_text(encoding="utf-8") == "keep me"
    assert load_runs(tmp_path / "experiments" / "runs.jsonl") == []  # refused before any work


def test_version_and_threshold_are_saved_inside_the_model(tmp_path):
    out = tmp_path / "nb_v9.json"
    _, selected, _ = train.train_model(tiny_train_csv(tmp_path / "train.csv"), out, version="nb-v9")
    loaded = NaiveBayes.load(out)
    assert loaded.model_version == "nb-v9"
    assert loaded.threshold == selected["threshold"]
    assert loaded.feature_set == "v3"


def test_the_validation_table_and_the_final_model_are_logged(tmp_path):
    runs_path = tmp_path / "runs.jsonl"
    _, selected, table = train.train_model(tiny_train_csv(tmp_path / "train.csv"), tmp_path / "nb.json",
                                           version="nb-v9", runs_path=runs_path)
    runs = load_runs(runs_path)
    assert [r["name"] for r in runs] == ["validation-nb-v9", "train-nb-v9"]
    validation = runs[0]
    assert {"seed", "min_recall", "feature_set"} <= set(validation["params"])
    assert validation["metrics"]["threshold"] == selected["threshold"]
    assert [row["threshold"] for row in validation["metrics"]["table"]] == [step / 10 for step in range(1, 10)]
    assert validation["metrics"]["table"] == table
    assert runs[1]["model_version"] == "nb-v9" and runs[1]["params"]["train_rows"] == 200


def test_the_threshold_rule_is_the_one_in_evaluate(tmp_path):
    sample = pd.read_csv(tiny_train_csv(tmp_path / "train.csv"))
    selected, table = train.select_threshold(sample)
    eligible = [row for row in table if row["recall"] >= 0.8]
    if eligible:
        best = max(eligible, key=lambda row: (row["precision"], row["f1"], row["threshold"]))
        assert selected["threshold"] == best["threshold"]


def test_main_with_version_and_refusal(tmp_path, monkeypatch, capsys):
    csv = str(tiny_train_csv(tmp_path / "train.csv"))
    out = tmp_path / "nb_v2.json"
    monkeypatch.setattr("sys.argv", ["train", "--train", csv, "--out", str(out), "--version", "nb-v2"])
    train.main()
    assert "version=nb-v2" in capsys.readouterr().out
    assert len(load_runs(tmp_path / "experiments" / "runs.jsonl")) == 2
    with pytest.raises(SystemExit) as stop:
        train.main()  # same --out again
    assert stop.value.code != 0
    assert "already exists" in capsys.readouterr().err


def test_main_needs_an_explicit_output_path(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["train", "--train", str(tiny_train_csv(tmp_path / "train.csv"))])
    with pytest.raises(SystemExit) as stop:
        train.main()
    assert stop.value.code != 0


def test_main_requires_an_explicit_version(tmp_path, monkeypatch, capsys):
    """A model must never get a version by accident: without --version nothing is trained or saved."""
    out = tmp_path / "nb.json"
    monkeypatch.setattr("sys.argv", ["train", "--train", str(tiny_train_csv(tmp_path / "train.csv")),
                                     "--out", str(out)])
    with pytest.raises(SystemExit) as stop:
        train.main()
    assert stop.value.code == 2
    assert "--version" in capsys.readouterr().err
    assert not out.exists()
    assert load_runs(tmp_path / "experiments" / "runs.jsonl") == []


def test_train_model_rejects_an_empty_version(tmp_path):
    csv = tiny_train_csv(tmp_path / "train.csv")
    for bad in ("", "   "):
        with pytest.raises(ValueError, match="version"):
            train.train_model(csv, tmp_path / "nb.json", version=bad, runs_path=None)
    assert not (tmp_path / "nb.json").exists()


def test_train_model_rejects_a_version_that_is_already_in_the_log(tmp_path):
    """Two models with one version would share predictions_log rows and final-test-* rows."""
    from shubha.tracking import log_run

    csv, runs = tiny_train_csv(tmp_path / "train.csv"), tmp_path / "runs.jsonl"
    train.train_model(csv, tmp_path / "a.json", version="nb-v9", runs_path=runs)
    with pytest.raises(ValueError, match="already"):
        train.train_model(csv, tmp_path / "b.json", version="nb-v9", runs_path=runs)
    assert not (tmp_path / "b.json").exists()
    log_run("final-test-nb-v1", {}, {}, path=runs, model_version="nb-v1")  # a version that was only ever evaluated
    with pytest.raises(ValueError, match="already"):
        train.train_model(csv, tmp_path / "c.json", version="nb-v1", runs_path=runs)
    train.train_model(csv, tmp_path / "d.json", version="nb-v10", runs_path=runs)  # a new version is fine


def test_main_refuses_a_reused_version_with_a_clear_message(tmp_path, monkeypatch, capsys):
    csv = str(tiny_train_csv(tmp_path / "train.csv"))
    monkeypatch.setattr("sys.argv", ["train", "--train", csv, "--out", str(tmp_path / "a.json"), "--version", "nb-v2"])
    train.main()
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["train", "--train", csv, "--out", str(tmp_path / "b.json"), "--version", "nb-v2"])
    with pytest.raises(SystemExit) as stop:
        train.main()
    assert stop.value.code == 1
    assert "already" in capsys.readouterr().err
    assert not (tmp_path / "b.json").exists()


def test_train_model_has_no_default_version():
    """A model must always be given its version on purpose, from code as well as from the command line."""
    import inspect

    parameter = inspect.signature(train.train_model).parameters["version"]
    assert parameter.default is inspect.Parameter.empty
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_train_model_without_a_version_fails_before_any_work(tmp_path):
    out = tmp_path / "nb.json"
    with pytest.raises(TypeError, match="version"):
        train.train_model(tiny_train_csv(tmp_path / "train.csv"), out)
    assert not out.exists()
    assert load_runs(tmp_path / "experiments" / "runs.jsonl") == []
