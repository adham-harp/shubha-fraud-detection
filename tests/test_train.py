"""Tests for the training script shubha.ai.train, on a tiny CSV in a temporary folder."""

import json

import pandas as pd
import pytest

from shubha.ai import train
from shubha.ai.naive_bayes import NaiveBayes


def tiny_train_csv(path, n_fraud=20, n_legit=180):
    """Write a small PaySim-like training sample: fraud empties the sender's account, legit does not."""
    fraud = [{"step": 1 + i % 24, "type": "TRANSFER" if i % 2 else "CASH_OUT", "amount": 200_000.0,
              "oldbalanceOrg": 200_000.0, "oldbalanceDest": 0.0, "isFraud": 1} for i in range(n_fraud)]
    legit = [{"step": 1 + i % 24, "type": ("PAYMENT", "CASH_IN", "CASH_OUT")[i % 3], "amount": 500.0 + i,
              "oldbalanceOrg": 50_000.0, "oldbalanceDest": 1_000.0, "isFraud": 0} for i in range(n_legit)]
    pd.DataFrame(fraud + legit).to_csv(path, index=False)
    return path


def test_select_threshold_uses_a_validation_split_and_the_0_1_grid(tmp_path):
    sample = pd.read_csv(tiny_train_csv(tmp_path / "train.csv"))
    selected, table = train.select_threshold(sample, seed=42)
    assert [row["threshold"] for row in table] == [step / 10 for step in range(1, 10)]
    assert selected["threshold"] in {row["threshold"] for row in table}
    # the validation part is 20% of the rows (stratified): 4 fraud + 36 legit
    assert selected["tp"] + selected["fn"] == 4
    assert selected["tn"] + selected["fp"] == 36
    assert selected["recall"] == 1.0  # the toy fraud is perfectly separable


def test_train_model_saves_a_loadable_model_fit_on_all_rows(tmp_path):
    out = tmp_path / "models" / "nb.json"
    model, selected, table = train.train_model(tiny_train_csv(tmp_path / "train.csv"), out)
    loaded = NaiveBayes.load(out)
    assert loaded.model_version == "nb-v1"
    assert loaded.class_counts_ == {0: 180, 1: 20}  # final fit uses every training row, not only the fit split
    assert json.loads(out.read_text(encoding="utf-8"))["n_features"] == 4
    assert len(table) == 9


def test_train_model_requires_the_label_column(tmp_path):
    path = tmp_path / "no_label.csv"
    pd.read_csv(tiny_train_csv(tmp_path / "train.csv")).drop(columns=["isFraud"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="isFraud"):
        train.train_model(path, tmp_path / "nb.json")


def test_main_prints_the_selected_threshold(tmp_path, monkeypatch, capsys):
    out = tmp_path / "nb.json"
    monkeypatch.setattr("sys.argv", ["train", "--train", str(tiny_train_csv(tmp_path / "train.csv")),
                                     "--out", str(out)])
    train.main()
    printed = capsys.readouterr().out
    assert "Selected threshold:" in printed
    assert "version=nb-v1" in printed
    assert out.exists()
