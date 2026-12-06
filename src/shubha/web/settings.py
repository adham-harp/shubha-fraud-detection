"""Read and check the API settings before the app starts.

The API refuses to start with a clear message instead of failing later:
  SHUBHA_DB         an existing SQLite file that has the predictions_log table (default data/shubha.db);
                    it is never created here, so a wrong path cannot leave an empty database behind
  SHUBHA_MODEL      an existing NaiveBayes JSON file (required)
  SHUBHA_THRESHOLD  a number from 0 to 1 (required)
"""

import math
import sqlite3
from contextlib import closing
from pathlib import Path

from shubha.ai.naive_bayes import NaiveBayes
from shubha.web.app import create_app
from shubha.web.scorer import ScoringModel

DEFAULT_DB = "data/shubha.db"


class ConfigError(RuntimeError):
    """A setting is missing or wrong, so the API must not start."""


def _required(env, name: str) -> str:
    """Return the value of a required environment variable or raise ConfigError."""
    value = env.get(name, "").strip()
    if not value:
        raise ConfigError(f"Set the environment variable {name} before starting the API.")
    return value


def _read_threshold(env) -> float:
    """Return SHUBHA_THRESHOLD as a finite number from 0 to 1."""
    raw = _required(env, "SHUBHA_THRESHOLD")
    try:
        threshold = float(raw)
    except ValueError:
        raise ConfigError(f"SHUBHA_THRESHOLD must be a number from 0 to 1, got {raw!r}.") from None
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ConfigError(f"SHUBHA_THRESHOLD must be a number from 0 to 1, got {raw!r}.")
    return threshold


def _read_db(env) -> Path:
    """Return the database path after checking, read-only, that it exists and has predictions_log."""
    db_path = Path(env.get("SHUBHA_DB", "").strip() or DEFAULT_DB)
    if not db_path.is_file():
        raise ConfigError(
            f"SHUBHA_DB: database file {db_path} does not exist. Create it first with "
            "python -m shubha.db.load (the API never creates an empty database)."
        )
    try:
        # mode=ro: open read-only, so this check can never create or change the file
        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            found = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", ("predictions_log",)
            ).fetchone()
    except sqlite3.Error:
        raise ConfigError(f"SHUBHA_DB: {db_path} is not a readable SQLite database.") from None
    if not found:
        raise ConfigError(f"SHUBHA_DB: {db_path} has no predictions_log table; load it with python -m shubha.db.load.")
    return db_path


def _read_model_path(env) -> Path:
    """Return SHUBHA_MODEL as a path to an existing file."""
    model_path = Path(_required(env, "SHUBHA_MODEL"))
    if not model_path.is_file():
        raise ConfigError(f"SHUBHA_MODEL: model file {model_path} does not exist.")
    return model_path


def read_settings(env) -> tuple:
    """Return (db_path, model_path, threshold) from an environment mapping, or raise ConfigError."""
    threshold = _read_threshold(env)
    model_path = _read_model_path(env)
    db_path = _read_db(env)
    return db_path, model_path, threshold


def app_from_env(env):
    """Build the Flask app from the environment; raise ConfigError with a clear message if a setting is wrong."""
    db_path, model_path, threshold = read_settings(env)
    try:
        classifier = NaiveBayes.load(model_path)
    except (OSError, ValueError, KeyError, TypeError):
        raise ConfigError(f"SHUBHA_MODEL: {model_path} is not a valid saved NaiveBayes model.") from None
    return create_app(db_path, ScoringModel(classifier, threshold))
