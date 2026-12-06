"""Start-up checks for the API: settings come from SHUBHA_DB, SHUBHA_MODEL and SHUBHA_THRESHOLD."""

import importlib
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from shubha.web.settings import ConfigError, app_from_env, read_settings

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "src" / "shubha" / "db" / "schema.sql"
REAL_MODEL = ROOT / "models" / "nb_v1.json"


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "shubha.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
    return path


@pytest.fixture
def env(db_path):
    return {"SHUBHA_DB": str(db_path), "SHUBHA_MODEL": str(REAL_MODEL), "SHUBHA_THRESHOLD": "0.5"}


def test_valid_settings_are_read(env, db_path):
    settings = read_settings(env)
    assert settings == (db_path, REAL_MODEL, 0.5)


@pytest.mark.parametrize("value", ["", "abc", "0,5", "nan", "inf", "-0.1", "1.01"])
def test_bad_threshold_gives_clear_error(env, value):
    with pytest.raises(ConfigError, match="SHUBHA_THRESHOLD"):
        read_settings({**env, "SHUBHA_THRESHOLD": value})


def test_missing_threshold_gives_clear_error(env):
    del env["SHUBHA_THRESHOLD"]
    with pytest.raises(ConfigError, match="SHUBHA_THRESHOLD"):
        read_settings(env)


def test_missing_model_file_gives_clear_error(env, tmp_path):
    with pytest.raises(ConfigError, match="SHUBHA_MODEL"):
        read_settings({**env, "SHUBHA_MODEL": str(tmp_path / "nope.json")})


def test_broken_model_file_gives_clear_error(env, tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="SHUBHA_MODEL"):
        app_from_env({**env, "SHUBHA_MODEL": str(broken)})


def test_missing_database_is_refused_and_not_created(env, tmp_path):
    missing = tmp_path / "missing.db"
    with pytest.raises(ConfigError, match="SHUBHA_DB"):
        read_settings({**env, "SHUBHA_DB": str(missing)})
    assert not missing.exists()


def test_database_default_path_is_used_when_unset(env, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no data/shubha.db here
    del env["SHUBHA_DB"]
    with pytest.raises(ConfigError, match="data"):
        read_settings(env)
    assert not (tmp_path / "data").exists()


def test_database_without_predictions_log_is_refused(env, tmp_path):
    empty = tmp_path / "empty.db"
    sqlite3.connect(empty).close()
    with pytest.raises(ConfigError, match="predictions_log"):
        read_settings({**env, "SHUBHA_DB": str(empty)})


def test_folder_instead_of_database_is_refused(env, tmp_path):
    with pytest.raises(ConfigError, match="SHUBHA_DB"):
        read_settings({**env, "SHUBHA_DB": str(tmp_path)})


def test_app_from_env_scores_with_the_real_model(env):
    client = app_from_env(env).test_client()
    body = {"step": 1, "type": "TRANSFER", "amount": 181.0, "nameOrig": "C1", "oldbalanceOrg": 181.0,
            "newbalanceOrig": 0.0, "nameDest": "C2", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
    response = client.post("/score", json=body)
    assert response.status_code == 200
    assert response.get_json()["model_version"] == "nb-v1"


def test_wsgi_module_builds_the_app_from_environment(env, monkeypatch):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    sys.modules.pop("shubha.web.wsgi", None)
    wsgi = importlib.import_module("shubha.web.wsgi")
    assert wsgi.app.test_client().get("/health").status_code == 200


def test_wsgi_module_refuses_to_start_without_database(env, monkeypatch, tmp_path):
    for name, value in {**env, "SHUBHA_DB": str(tmp_path / "missing.db")}.items():
        monkeypatch.setenv(name, value)
    sys.modules.pop("shubha.web.wsgi", None)
    with pytest.raises(ConfigError, match="SHUBHA_DB"):
        importlib.import_module("shubha.web.wsgi")
    assert not (tmp_path / "missing.db").exists()
