"""Timing of the API path (NFR4: scoring one transaction takes under one second)."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from shubha.web.benchmark import build_timing_app, time_scoring

ROOT = Path(__file__).resolve().parents[1]
REAL_MODEL = ROOT / "models" / "nb_v3.json"
BODY = {"step": 1, "type": "TRANSFER", "amount": 181.0, "nameOrig": "C1", "oldbalanceOrg": 181.0,
        "newbalanceOrig": 0.0, "nameDest": "C2", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}


def test_time_scoring_reports_every_request_through_the_api(tmp_path):
    app, db_path = build_timing_app(REAL_MODEL, tmp_path, threshold=0.5)
    stats = time_scoring(app.test_client(), [BODY], repeats=25)
    assert stats["n"] == 25
    assert 0 < stats["median_s"] <= stats["p95_s"] <= stats["max_s"]
    assert stats["max_s"] < 1.0  # NFR4
    with closing(sqlite3.connect(db_path)) as conn:  # every timed request went through the full path
        assert conn.execute("SELECT COUNT(*) FROM predictions_log").fetchone()[0] == 25


def test_time_scoring_fails_loudly_on_a_bad_request(tmp_path):
    app, _ = build_timing_app(REAL_MODEL, tmp_path, threshold=0.5)
    with pytest.raises(RuntimeError):
        time_scoring(app.test_client(), [{"type": "TRANSFER"}], repeats=1)


def test_timing_database_is_a_new_file_in_the_given_folder(tmp_path):
    _, db_path = build_timing_app(REAL_MODEL, tmp_path, threshold=0.5)
    assert db_path.parent == tmp_path and db_path.is_file()
    with pytest.raises(FileExistsError):
        build_timing_app(REAL_MODEL, tmp_path, threshold=0.5)  # never reuses or overwrites a database
