"""The model registry: dispatch, the real nb_v3 file, old formats, and the API refusing a GBM file."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from shubha.ai.gbm import GradientBoosting
from shubha.ai.naive_bayes import NaiveBayes
from shubha.ai.registry import UNKNOWN, load_model, model_type_of
from shubha.web.settings import ConfigError, app_from_env
from tests.old_models import write_v1_model

ROOT = Path(__file__).resolve().parents[1]
NB_V3 = ROOT / "models" / "nb_v3.json"


def _gbm_file(tmp_path):
    r = np.random.default_rng(0)
    X = r.normal(size=(300, 3))
    m = GradientBoosting(n_trees=3, model_version="gbm-r").fit(X, (X[:, 0] > 0).astype(int))
    path = tmp_path / "gbm_test.json"
    m.save(path)
    return path


def test_real_nb_v3_loads_unchanged():
    model = load_model(NB_V3)
    direct = NaiveBayes.load(NB_V3)
    assert isinstance(model, NaiveBayes) and model_type_of(NB_V3) == "naive_bayes"
    assert model.threshold == 0.9 and model.feature_set == "v2"
    row = [["TRANSFER", "high", "state"]][0]
    assert model.predict_proba([row]) == direct.predict_proba([row])
    assert "model_type" not in json.loads(NB_V3.read_text(encoding="utf-8"))


def test_old_format_file_loads_as_naive_bayes(tmp_path):
    path = write_v1_model(tmp_path / "old.json")
    model = load_model(path)
    assert isinstance(model, NaiveBayes) and model.threshold is None


def test_gbm_file_loads_as_gbm(tmp_path):
    model = load_model(_gbm_file(tmp_path))
    assert isinstance(model, GradientBoosting) and model.model_version == "gbm-r"


@pytest.mark.parametrize("content", ['{"model_type": "pickle"}', "[1]", "{broken", '"gbm"'])
def test_unknown_or_broken_files_get_a_fixed_sentence(tmp_path, content):
    path = tmp_path / "x.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError) as err:
        load_model(path)
    assert str(err.value) == UNKNOWN


def test_api_refuses_a_gbm_file_and_never_starts(tmp_path):
    db = tmp_path / "s.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript((ROOT / "src" / "shubha" / "db" / "schema.sql").read_text(encoding="utf-8"))
    env = {"SHUBHA_DB": str(db), "SHUBHA_MODEL": str(_gbm_file(tmp_path)), "SHUBHA_THRESHOLD": "0.5",
           "SHUBHA_API_KEY": "settings-key-0123456789"}
    with pytest.raises(ConfigError, match="not a NaiveBayes model") as err:
        app_from_env(env)
    assert "gbm-r" not in str(err.value)
