"""Start-up checks for the API: settings come from SHUBHA_DB, SHUBHA_MODEL and SHUBHA_THRESHOLD."""

import importlib
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from shubha.web.settings import ConfigError, app_from_env, read_api_key, read_settings
from tests.old_models import write_v1_model

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "src" / "shubha" / "db" / "schema.sql"
REAL_MODEL = ROOT / "models" / "nb_v3.json"  # the only model kept in the repository
API_KEY = "settings-key-0123456789"
AUTH = {"Authorization": f"Bearer {API_KEY}"}


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "shubha.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
    return path


@pytest.fixture
def old_model(tmp_path):
    """An old-format file (4 features, no saved threshold) like the retired nb_v1.json,
    built with the project's code."""
    return write_v1_model(tmp_path / "old_nb_v1.json")


@pytest.fixture
def env(db_path, old_model):
    """Most tests use the old-format file: it has no saved threshold, so SHUBHA_THRESHOLD is needed."""
    return {"SHUBHA_DB": str(db_path), "SHUBHA_MODEL": str(old_model), "SHUBHA_THRESHOLD": "0.5",
            "SHUBHA_API_KEY": API_KEY}


def test_valid_settings_are_read(env, db_path, old_model):
    settings = read_settings(env)
    assert settings == (db_path, old_model, 0.5)


def test_the_real_model_needs_no_threshold_variable(env, db_path):
    """models/nb_v3.json saves its threshold (0.9), so SHUBHA_THRESHOLD may be left out."""
    del env["SHUBHA_THRESHOLD"]
    assert read_settings({**env, "SHUBHA_MODEL": str(REAL_MODEL)}) == (db_path, REAL_MODEL, 0.9)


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


def test_app_from_env_scores_with_an_old_format_model(env):
    client = app_from_env(env).test_client()
    body = {"step": 1, "type": "TRANSFER", "amount": 181.0, "nameOrig": "C1", "oldbalanceOrg": 181.0,
            "newbalanceOrig": 0.0, "nameDest": "C2", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
    response = client.post("/score", json=body, headers=AUTH)
    assert response.status_code == 200
    assert response.get_json()["model_version"] == "nb-v1"


def test_app_from_env_scores_with_the_real_model(env):
    client = app_from_env({**env, "SHUBHA_MODEL": str(REAL_MODEL)}).test_client()
    body = {"step": 1, "type": "TRANSFER", "amount": 181.0, "nameOrig": "C1", "oldbalanceOrg": 181.0,
            "newbalanceOrig": 0.0, "nameDest": "C2", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
    response = client.post("/score", json=body, headers=AUTH)
    assert response.status_code == 200
    assert response.get_json()["model_version"] == "nb-v3"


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


# ---- threshold saved inside the model file (every model since nb-v2); SHUBHA_THRESHOLD is an override ----

@pytest.fixture
def model_with_threshold(tmp_path, old_model):
    from shubha.ai.naive_bayes import NaiveBayes

    model = NaiveBayes.load(old_model)
    model.model_version = "nb-saved"
    model.threshold = 0.7
    path = tmp_path / "nb_saved.json"
    model.save(path)
    return path


def test_threshold_is_read_from_the_model_file_when_not_set(env, model_with_threshold):
    del env["SHUBHA_THRESHOLD"]
    _, _, threshold = read_settings({**env, "SHUBHA_MODEL": str(model_with_threshold)})
    assert threshold == 0.7


def test_empty_threshold_counts_as_unset(env, model_with_threshold):
    _, _, threshold = read_settings({**env, "SHUBHA_THRESHOLD": "  ", "SHUBHA_MODEL": str(model_with_threshold)})
    assert threshold == 0.7


def test_threshold_variable_overrides_the_model_file(env, model_with_threshold):
    _, _, threshold = read_settings({**env, "SHUBHA_THRESHOLD": "0.3", "SHUBHA_MODEL": str(model_with_threshold)})
    assert threshold == 0.3


def test_broken_model_without_threshold_variable_names_the_model(env, tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    del env["SHUBHA_THRESHOLD"]
    with pytest.raises(ConfigError, match="SHUBHA_MODEL"):
        read_settings({**env, "SHUBHA_MODEL": str(broken)})


def test_app_uses_the_saved_threshold(env, model_with_threshold):
    del env["SHUBHA_THRESHOLD"]
    app = app_from_env({**env, "SHUBHA_MODEL": str(model_with_threshold)})
    body = {"step": 1, "type": "PAYMENT", "amount": 5.0, "nameOrig": "C1", "oldbalanceOrg": 1000.0,
            "newbalanceOrig": 995.0, "nameDest": "M2", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
    data = app.test_client().post("/score", json=body, headers=AUTH).get_json()
    assert data["model_version"] == "nb-saved" and data["verdict"] == "NOT_FRAUD"


# ---- optional prior correction ----

def test_true_prior_is_optional_and_validated(env):
    from shubha.web.settings import read_true_prior

    assert read_true_prior(env) is None
    assert read_true_prior({**env, "SHUBHA_TRUE_PRIOR": "0.00129"}) == 0.00129
    for bad in ["abc", "0", "1", "-0.1", "nan"]:
        with pytest.raises(ConfigError, match="SHUBHA_TRUE_PRIOR"):
            read_true_prior({**env, "SHUBHA_TRUE_PRIOR": bad})


def test_app_with_true_prior_returns_smaller_probabilities_and_same_verdict(env):
    body = {"step": 1, "type": "TRANSFER", "amount": 181.0, "nameOrig": "C1", "oldbalanceOrg": 181.0,
            "newbalanceOrig": 0.0, "nameDest": "C2", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
    plain = app_from_env(env).test_client().post("/score", json=body, headers=AUTH).get_json()
    fixed = app_from_env({**env, "SHUBHA_TRUE_PRIOR": "0.0012907"}).test_client().post("/score", json=body,
        headers=AUTH).get_json()
    assert fixed["probability"] < plain["probability"]
    assert fixed["verdict"] == plain["verdict"] == "FRAUD"


@pytest.mark.parametrize("saved", [1.5, -0.1, "abc", float("nan"), True])
def test_bad_threshold_saved_in_the_model_names_the_model(env, tmp_path, old_model, saved):
    import json

    data = json.loads(old_model.read_text(encoding="utf-8"))
    data["threshold"] = saved
    path = tmp_path / "bad_threshold.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    del env["SHUBHA_THRESHOLD"]
    with pytest.raises(ConfigError, match="SHUBHA_MODEL") as error:
        app_from_env({**env, "SHUBHA_MODEL": str(path)})
    assert "SHUBHA_TRUE_PRIOR" not in str(error.value)


# ---- a model file that cannot score must stop the start-up, not fail on every request ----

def _edited_model(tmp_path, base, **changes):
    import json

    data = json.loads(base.read_text(encoding="utf-8"))
    data.update(changes)
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.parametrize("changes", [
    {"feature_set": "v9"},               # no such feature set
    {"feature_set": "v2"},               # v2 builds 3 values, this file has 4 features
    {"n_features": 3},                   # width does not match the saved value lists
    {"feature_values": [["a"]]},         # fewer value lists than features
])
def test_unusable_model_file_stops_the_start_with_a_clear_error(env, tmp_path, old_model, changes):
    with pytest.raises(ConfigError, match="SHUBHA_MODEL"):
        app_from_env({**env, "SHUBHA_MODEL": str(_edited_model(tmp_path, old_model, **changes))})


@pytest.mark.parametrize("kind", ["old_no_threshold", "old_with_threshold", "nb_v3.json"])
def test_every_kind_of_model_file_loads_and_scores_through_the_api(env, tmp_path, kind):
    """The shipped nb_v3.json, and the two old formats (nb-v1: no threshold; nb-v2: threshold, 4 features)
    built in tmp_path, because the repository keeps only the latest model."""
    import json

    path = ROOT / "models" / kind if kind.endswith(".json") else write_v1_model(
        tmp_path / f"{kind}.json", threshold=None if kind == "old_no_threshold" else 0.5)
    saved = json.loads(path.read_text(encoding="utf-8")).get("threshold")
    env = {**env, "SHUBHA_MODEL": str(path)}
    if saved is None:
        assert kind == "old_no_threshold"  # then SHUBHA_THRESHOLD supplies the 0.5
    else:
        del env["SHUBHA_THRESHOLD"]
    fraud = {"step": 1, "type": "TRANSFER", "amount": 181.0, "nameOrig": "C1", "oldbalanceOrg": 181.0,
             "newbalanceOrig": 0.0, "nameDest": "C2", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
    normal = {**fraud, "type": "PAYMENT", "amount": 9839.64, "oldbalanceOrg": 170136.0,
              "newbalanceOrig": 160296.36}
    client = app_from_env(env).test_client()
    first, second = client.post("/score", json=fraud, headers=AUTH), client.post("/score", json=normal, headers=AUTH)
    assert (first.status_code, first.get_json()["verdict"]) == (200, "FRAUD")
    assert (second.status_code, second.get_json()["verdict"]) == (200, "NOT_FRAUD")
    assert first.get_json()["reasons"] and not second.get_json()["reasons"]


# ---- SHUBHA_API_KEY ----

def test_the_api_key_is_required(env):
    del env["SHUBHA_API_KEY"]
    with pytest.raises(ConfigError, match="SHUBHA_API_KEY"):
        app_from_env(env)


def test_a_blank_api_key_counts_as_missing(env):
    with pytest.raises(ConfigError, match="SHUBHA_API_KEY"):
        read_api_key({**env, "SHUBHA_API_KEY": "   "})


@pytest.mark.parametrize("bad", ["short", "a" * 15, "has space in the key 123", "tab\tin-the-key-0123456",
                                 "caf\u00e9-key-0123456789"])
def test_a_weak_or_unusable_api_key_is_refused_without_printing_it(env, bad):
    with pytest.raises(ConfigError) as caught:
        read_api_key({**env, "SHUBHA_API_KEY": bad})
    assert bad not in str(caught.value)


def test_the_key_is_read_and_the_app_asks_for_it(env):
    assert read_api_key(env) == API_KEY
    client = app_from_env(env).test_client()
    body = {"step": 1, "type": "PAYMENT", "amount": 5.0, "nameOrig": "C1", "oldbalanceOrg": 1000.0,
            "newbalanceOrig": 995.0, "nameDest": "M2", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
    assert client.post("/score", json=body).status_code == 401
    assert client.post("/score", json=body, headers={"Authorization": "Bearer wrong-key-0123456789"}).status_code == 401
    assert client.post("/score", json=body, headers=AUTH).status_code == 200
    assert client.get("/health").status_code == 200


def test_no_key_is_allowed_only_when_asked_for_explicitly(env):
    del env["SHUBHA_API_KEY"]
    assert read_api_key({**env, "SHUBHA_ALLOW_NO_AUTH": "1"}) is None
    for bad in ["0", "true", "yes", "off"]:
        with pytest.raises(ConfigError, match="SHUBHA_ALLOW_NO_AUTH"):
            read_api_key({**env, "SHUBHA_ALLOW_NO_AUTH": bad})
    client = app_from_env({**env, "SHUBHA_ALLOW_NO_AUTH": "1"}).test_client()
    body = {"step": 1, "type": "PAYMENT", "amount": 5.0, "nameOrig": "C1", "oldbalanceOrg": 1000.0,
            "newbalanceOrig": 995.0, "nameDest": "M2", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
    assert client.post("/score", json=body).status_code == 200


def test_a_key_wins_over_allow_no_auth(env):
    client = app_from_env({**env, "SHUBHA_ALLOW_NO_AUTH": "1"}).test_client()
    assert client.post("/score", json={}).status_code == 401


def test_wsgi_module_refuses_to_start_without_a_key(env, monkeypatch):
    del env["SHUBHA_API_KEY"]
    monkeypatch.delenv("SHUBHA_API_KEY", raising=False)
    monkeypatch.delenv("SHUBHA_ALLOW_NO_AUTH", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    sys.modules.pop("shubha.web.wsgi", None)
    with pytest.raises(ConfigError, match="SHUBHA_API_KEY"):
        importlib.import_module("shubha.web.wsgi")
