"""Tests for experiment tracking and replay."""

import sqlite3
from pathlib import Path

import pytest

from shubha.replay import replay
from shubha.tracking import load_runs, log_run


def test_tracking_roundtrip_and_best(tmp_path):
    path = tmp_path / "runs.jsonl"
    assert load_runs(path) == []
    log_run("a", {"strategy": "natural"}, {"f1": 0.2}, path)
    log_run("b", {"strategy": "balanced"}, {"f1": 0.7}, path, model_version="nb-v1")
    runs = load_runs(path)
    assert [r["name"] for r in runs] == ["a", "b"]
    with pytest.raises(ValueError):
        log_run("", {}, {}, path)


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
    """docs/data_split.md: steps 241 to 720 are held out and are never replayed."""
    from shubha.replay import CONSOLE_LAST_STEP

    db = _replay_db(tmp_path, [1, 240, 241, 720])
    assert CONSOLE_LAST_STEP == 240
    assert [t["step"] for t in replay(db)] == [1, 240]


def test_replay_of_a_missing_database_fails_and_creates_nothing(tmp_path):
    missing = tmp_path / "missing.db"
    with pytest.raises(sqlite3.Error):
        list(replay(missing))
    assert not missing.exists()


def test_replay_start_after_end_is_refused(tmp_path):
    with pytest.raises(ValueError):
        list(replay(_replay_db(tmp_path, [1]), 5, 2))
