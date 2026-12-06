"""Tests for balancing, synthetic fraud, experiment tracking, thresholds and replay."""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from shubha.ai.balancing import LABEL, resample, smote
from shubha.ai.thresholds import ClientThresholds, best_f1_threshold, confusion, cost_threshold
from shubha.replay import replay, replay_by_step
from shubha.tracking import best_run, load_runs, log_run


def toy(n_fraud=20, n_legit=400):
    rng = np.random.default_rng(0)
    fraud = pd.DataFrame({"amount": rng.normal(500, 50, n_fraud), "type": "TRANSFER", LABEL: 1})
    legit = pd.DataFrame({"amount": rng.normal(100, 30, n_legit), "type": "PAYMENT", LABEL: 0})
    return pd.concat([fraud, legit], ignore_index=True)


def test_balanced_is_half_fraud_and_keeps_all_fraud():
    out = resample(toy(), "balanced")
    assert out[LABEL].mean() == pytest.approx(0.5)
    assert out[LABEL].sum() == 20


def test_oversample_reaches_target_share():
    out = resample(toy(), "oversample", fraud_share=0.5)
    assert out[LABEL].mean() == pytest.approx(0.5, abs=0.01)


def test_synthetic_rows_lie_between_real_fraud_rows():
    df = toy()
    df["step"] = np.arange(len(df)) % 24 + 1
    out = resample(df, "synthetic", fraud_share=0.5)
    real = df[df[LABEL] == 1]
    new = out[out[LABEL] == 1]
    assert len(new) > len(real)
    assert new["amount"].min() >= real["amount"].min() - 1e-9
    assert new["amount"].max() <= real["amount"].max() + 1e-9
    assert set(new["type"]) == {"TRANSFER"}              # text copied from real fraud rows
    assert pd.api.types.is_integer_dtype(new["step"])    # whole hours stay whole


def test_smote_is_repeatable_and_validates_input():
    X = np.arange(20, dtype=float).reshape(10, 2)
    assert np.allclose(smote(X, 5, seed=1), smote(X, 5, seed=1))
    with pytest.raises(ValueError):
        smote(X[:1], 3)


def test_resample_rejects_unknown_strategy():
    with pytest.raises(ValueError):
        resample(toy(), "magic")


def test_tracking_roundtrip_and_best(tmp_path):
    path = tmp_path / "runs.jsonl"
    assert load_runs(path) == []
    log_run("a", {"strategy": "natural"}, {"f1": 0.2}, path)
    log_run("b", {"strategy": "balanced"}, {"f1": 0.7}, path, model_version="nb-v1")
    runs = load_runs(path)
    assert [r["name"] for r in runs] == ["a", "b"]
    assert best_run("f1", path)["name"] == "b"
    with pytest.raises(ValueError):
        log_run("", {}, {}, path)


def test_confusion_and_best_f1():
    y = [1, 1, 0, 0]
    p = [0.9, 0.6, 0.4, 0.1]
    assert confusion(y, p, 0.5) == (2, 0, 0, 2)
    assert best_f1_threshold(y, p) == 0.6
    with pytest.raises(ValueError):
        best_f1_threshold([], [])


def test_cost_threshold_moves_with_costs():
    y = [1, 1, 0, 0, 0, 0]
    p = [0.9, 0.3, 0.35, 0.2, 0.1, 0.05]
    cheap_miss = cost_threshold(y, p, cost_missed_fraud=1, cost_false_alert=10)
    dear_miss = cost_threshold(y, p, cost_missed_fraud=100, cost_false_alert=1)
    assert dear_miss < cheap_miss


def test_client_thresholds_default_override_save_load(tmp_path):
    t = ClientThresholds(0.5, {"bank_a": 0.2})
    assert t.get("bank_a") == 0.2 and t.get("other") == 0.5
    t.set("other", 0.8)
    t.save(tmp_path / "t.json")
    assert ClientThresholds.load(tmp_path / "t.json").get("other") == 0.8
    with pytest.raises(ValueError):
        t.set("x", 1.5)


def test_replay_in_step_order(tmp_path):
    schema = (Path(__file__).resolve().parents[1] / "src/shubha/db/schema.sql").read_text(encoding="utf-8")
    db = tmp_path / "t.db"
    conn = sqlite3.connect(db)
    conn.executescript(schema)
    conn.execute("INSERT INTO transaction_types (type_name) VALUES ('TRANSFER')")
    conn.execute("INSERT INTO accounts (account_name) VALUES ('C1'), ('C2')")
    for step in (3, 1, 2, 2):
        conn.execute("INSERT INTO transactions (step,type_id,amount,sender_id,receiver_id,old_balance_orig,"
                     "new_balance_orig,old_balance_dest,new_balance_dest) VALUES (?,1,10,1,2,0,0,0,0)", (step,))
    conn.commit()
    conn.close()
    assert [t["step"] for t in replay(db)] == [1, 2, 2, 3]
    assert [(s, len(b)) for s, b in replay_by_step(db)] == [(1, 1), (2, 2), (3, 1)]
    assert [t["step"] for t in replay(db, 2, 2)] == [2, 2]


def test_runs_table_builds_a_markdown_table_from_logged_runs(tmp_path):
    from shubha.tracking import log_run, runs_table

    path = tmp_path / "runs.jsonl"
    log_run("validation-natural", {"strategy": "natural"}, {"precision": 0.81234, "recall": 0.9, "tp": 7}, path=path)
    log_run("other", {"strategy": "x"}, {"precision": 0.1}, path=path)
    log_run("validation-balanced", {"strategy": "balanced"}, {"precision": 0.5, "recall": 1.0, "tp": 9}, path=path)
    text = runs_table(path, prefix="validation-", columns=[("Strategy", "params.strategy"),
                                                           ("Precision", "metrics.precision"),
                                                           ("TP", "metrics.tp")])
    assert text.splitlines() == [
        "| Strategy | Precision | TP |",
        "| --- | --- | --- |",
        "| natural | 81.23% | 7 |",
        "| balanced | 50.00% | 9 |",
    ]


def test_runs_table_without_matching_runs_says_so(tmp_path):
    from shubha.tracking import runs_table

    assert runs_table(tmp_path / "none.jsonl", prefix="x", columns=[("A", "metrics.a")]) == "(no runs logged)"


def test_runs_table_shows_any_share_or_rate_as_a_percentage(tmp_path):
    from shubha.tracking import log_run, runs_table

    path = tmp_path / "runs.jsonl"
    log_run("r", {}, {"validation_fit_fraud_share": 0.06165, "seconds": 0.5}, path=path)
    text = runs_table(path, columns=[("S", "metrics.validation_fit_fraud_share"), ("T", "metrics.seconds")])
    assert text.splitlines()[-1] == "| 6.17% | 0.5 |"


def _replay_db(tmp_path, steps):
    schema = (Path(__file__).resolve().parents[1] / "src/shubha/db/schema.sql").read_text(encoding="utf-8")
    db = tmp_path / "r.db"
    conn = sqlite3.connect(db)
    conn.executescript(schema)
    conn.execute("INSERT INTO transaction_types (type_name) VALUES ('TRANSFER')")
    conn.execute("INSERT INTO accounts (account_name) VALUES ('C1'), ('C2')")
    for step in steps:
        conn.execute("INSERT INTO transactions (step,type_id,amount,sender_id,receiver_id,old_balance_orig,"
                     "new_balance_orig,old_balance_dest,new_balance_dest) VALUES (?,1,10,1,2,0,0,0,0)", (step,))
    conn.commit()
    conn.close()
    return db


def test_replay_stops_at_the_console_range_by_default(tmp_path):
    """docs/data_split.md: steps 251 to 743 are held out and are never replayed."""
    from shubha.replay import CONSOLE_LAST_STEP

    db = _replay_db(tmp_path, [1, 250, 251, 743])
    assert CONSOLE_LAST_STEP == 250
    assert [t["step"] for t in replay(db)] == [1, 250]
    assert [step for step, _ in replay_by_step(db)] == [1, 250]


def test_replay_of_a_missing_database_fails_and_creates_nothing(tmp_path):
    missing = tmp_path / "missing.db"
    with pytest.raises(sqlite3.Error):
        list(replay(missing))
    assert not missing.exists()


def test_replay_start_after_end_is_refused(tmp_path):
    with pytest.raises(ValueError):
        list(replay(_replay_db(tmp_path, [1]), 5, 2))
