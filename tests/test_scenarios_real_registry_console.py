"""Registry and API settings with the real nb_v3 and hostile model files; the dashboard Real data check panel."""
import json
import re
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from shubha.ai.gbm import GradientBoosting
from shubha.ai.naive_bayes import NaiveBayes
from shubha.ai.registry import UNKNOWN, load_model, model_type_of
from shubha.web.settings import ConfigError, app_from_env

ROOT = Path(__file__).resolve().parents[1]
NB_V3 = ROOT / "models" / "nb_v3.json"
SCHEMA = ROOT / "src" / "shubha" / "db" / "schema.sql"
API_KEY = "scenario-api-key-0123456789"
SECRET = "console-secret-0123456789abcdef0123456789"
PASSWORD = "analyst-password-1"


def make_db(tmp_path):
    db = tmp_path / "s.db"
    if db.exists():
        return db
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
        conn.executemany("INSERT INTO transaction_types (type_name) VALUES (?)",
                         [(t,) for t in ("PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT")])
        conn.commit()
    return db


def env_for(tmp_path, model, **extra):
    return {"SHUBHA_DB": str(make_db(tmp_path)), "SHUBHA_MODEL": str(model), "SHUBHA_API_KEY": API_KEY, **extra}


def gbm_file(tmp_path, name="g.json"):
    r = np.random.default_rng(0)
    X = r.normal(size=(200, 3))
    m = GradientBoosting(n_trees=2, model_version="gbm-sc").fit(X, (X[:, 0] > 0).astype(int))
    m.threshold = 0.5
    path = tmp_path / name
    m.save(path)
    return path


# ---------- registry with the real file ----------
def test_real_nb_v3_file_is_untouched_and_identical_through_the_registry():
    before = NB_V3.read_bytes()
    viaregistry, direct = load_model(NB_V3), NaiveBayes.load(NB_V3)
    assert NB_V3.read_bytes() == before
    assert type(viaregistry) is NaiveBayes
    rows = [["TRANSFER", "high", "empty"], ["PAYMENT", "low", "other"], ["CASH_OUT", "high", "empty"]]
    data = json.loads(before)
    assert (viaregistry.threshold, viaregistry.feature_set, viaregistry.model_version) == (
        data["threshold"], data["feature_set"], data["model_version"])
    assert viaregistry.class_counts_ == direct.class_counts_ and viaregistry.classes_ == direct.classes_
    for row in rows:
        try:
            a, b = viaregistry.predict_proba([row]), direct.predict_proba([row])
        except (KeyError, ValueError):
            continue
        assert a == b


def test_model_type_defaults_and_values(tmp_path):
    assert model_type_of(NB_V3) == "naive_bayes"
    assert model_type_of(gbm_file(tmp_path)) == "gbm"


@pytest.mark.parametrize("mt", [None, 1, True, [], {}, "GBM", "gbm ", "pickle", "", "naive_bayes\x00"])
def test_odd_model_type_values_are_unknown_not_a_crash(tmp_path, mt):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"model_type": mt}))
    with pytest.raises(ValueError) as e:
        load_model(p)
    assert str(e.value) == UNKNOWN


def test_missing_file_raises_oserror_family(tmp_path):
    with pytest.raises(OSError):
        load_model(tmp_path / "nope.json")
    with pytest.raises(OSError):
        load_model(tmp_path)


def test_huge_file_refused_by_registry(tmp_path, monkeypatch):
    import shubha.ai.registry as reg
    monkeypatch.setattr(reg, "MAX_BYTES", 10)
    p = tmp_path / "h.json"
    p.write_text("{" + " " * 50 + "}")
    with pytest.raises(ValueError) as e:
        load_model(p)
    assert str(e.value) == UNKNOWN


# ---------- settings ----------
def test_settings_start_with_the_real_nb_v3(tmp_path):
    app = app_from_env(env_for(tmp_path, NB_V3))
    assert app.test_client().get("/health").status_code == 200


def test_settings_refuse_a_gbm_file_and_leak_nothing(tmp_path):
    env = env_for(tmp_path, gbm_file(tmp_path), SHUBHA_THRESHOLD="0.5")
    with pytest.raises(ConfigError) as e:
        app_from_env(env)
    msg = str(e.value)
    assert "not a NaiveBayes model" in msg and API_KEY not in msg and "gbm-sc" not in msg
    # also without a threshold in the environment (different code path: read_settings)
    env.pop("SHUBHA_THRESHOLD")
    with pytest.raises(ConfigError, match="not a NaiveBayes model"):
        app_from_env(env)


def test_gbm_file_padded_beyond_the_peek_size_is_still_a_config_error(tmp_path):
    p = gbm_file(tmp_path)
    d = json.loads(p.read_text())
    d["padding"] = "x" * 2_100_000
    big = tmp_path / "big.json"
    big.write_text(json.dumps(d))
    with pytest.raises(ConfigError):
        app_from_env(env_for(tmp_path, big, SHUBHA_THRESHOLD="0.5"))


@pytest.mark.parametrize("content", ["", "{", "[]", "null", "42", '"naive_bayes"', '{"model_type": "naive_bayes"}',
                                     '{"model_type": null}', '{"model_type": 5}', '{"model_type": "pickle"}',
                                     b"\xff\xfe\x00bad", '{"alpha": NaN}'])
def test_hostile_model_files_give_config_error_only(tmp_path, content):
    p = tmp_path / "m.json"
    if isinstance(content, bytes):
        p.write_bytes(content)
    else:
        p.write_text(content)
    with pytest.raises(ConfigError) as e:
        app_from_env(env_for(tmp_path, p, SHUBHA_THRESHOLD="0.5"))
    assert API_KEY not in str(e.value) and "Traceback" not in str(e.value)


def test_deeply_nested_model_file_gives_config_error(tmp_path):
    p = tmp_path / "m.json"
    p.write_text("[" * 100000)
    with pytest.raises(ConfigError):
        app_from_env(env_for(tmp_path, p, SHUBHA_THRESHOLD="0.5"))


def test_model_missing_and_directory(tmp_path):
    for target in (tmp_path / "nope.json", tmp_path):
        with pytest.raises(ConfigError, match="SHUBHA_MODEL"):
            app_from_env(env_for(tmp_path, target))


def test_real_nb_with_hostile_threshold_env(tmp_path):
    for bad in ("nan", "inf", "-1", "2", "abc", "0.5; DROP", "1e999"):
        with pytest.raises(ConfigError) as e:
            app_from_env(env_for(tmp_path, NB_V3, SHUBHA_THRESHOLD=bad))
        assert API_KEY not in str(e.value)


@pytest.mark.parametrize("model_type", ["gbm", "svm", "xgboost"])
def test_nb_v3_copy_with_added_foreign_model_type_is_refused(tmp_path, model_type):
    d = json.loads(NB_V3.read_text())
    d["model_type"] = model_type
    p = tmp_path / "x.json"
    p.write_text(json.dumps(d))
    with pytest.raises(ConfigError, match="not a NaiveBayes"):
        app_from_env(env_for(tmp_path, p))


def test_nb_v3_copy_declaring_naive_bayes_explicitly_still_serves(tmp_path):
    d = json.loads(NB_V3.read_text())
    d["model_type"] = "naive_bayes"
    p = tmp_path / "x.json"
    p.write_text(json.dumps(d))
    try:
        app_from_env(env_for(tmp_path, p))
    except ConfigError as exc:
        pytest.fail(f"explicit naive_bayes marker refused: {exc}")


def test_registry_does_not_modify_files_or_write_beside_them(tmp_path):
    p = tmp_path / "n.json"
    shutil.copy(NB_V3, p)
    before = sorted(x.name for x in tmp_path.iterdir())
    load_model(p)
    assert sorted(x.name for x in tmp_path.iterdir()) == before and p.read_bytes() == NB_V3.read_bytes()


# ---------- the Dashboard page and the layers ----------
def test_console_pages_do_not_import_the_model_layer():
    for name in ("dashboard.py", "app.py"):
        src = (ROOT / "src" / "shubha" / "console" / name).read_text()
        assert not re.search(r"^\s*(from|import) (shubha\.ai|numpy|sklearn)", src, re.M), name
