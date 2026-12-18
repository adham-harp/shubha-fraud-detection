"""Read and check the API settings before the app starts.

The API refuses to start with a clear message instead of failing later:
  SHUBHA_DB         an existing SQLite file that has the predictions_log table (default data/shubha.db);
                    it is never created here, so a wrong path cannot leave an empty database behind
  SHUBHA_MODEL      an existing NaiveBayes JSON file (required)
  SHUBHA_THRESHOLD  optional override, a number from 0 to 1; when unset the threshold saved inside
                    the model file is used. An older file without a saved threshold needs this variable.
  SHUBHA_API_KEY    required: the secret that POST /score callers send as "Authorization: Bearer <key>"
                    (at least 16 characters, no spaces). /health needs no key. For local development only,
                    SHUBHA_ALLOW_NO_AUTH=1 starts the API without a key.
  SHUBHA_TRUE_PRIOR optional, a fraud rate strictly between 0 and 1; when set, probabilities are moved
                    from the training fraud rate to this one (shubha.ai.calibration). Alerts do not change.
"""

import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

from shubha.ai.feature_sets import extractor_for
from shubha.ai.naive_bayes import NaiveBayes
from shubha.web.app import create_app
from shubha.web.scorer import ScoringModel

DEFAULT_DB = "data/shubha.db"
MIN_API_KEY_LENGTH = 16
# a valid transaction, only used to count how many feature values a model's feature set builds
PROBE_TRANSACTION = {"step": 1, "type": "TRANSFER", "amount": 1.0, "sender_account_age_days": 100,
                     "recipient_account_age_days": 100, "new_device": 0, "location_change": "same_city",
                     "tx_count_1h": 0, "amount_vs_avg": 1.0, "new_recipient": 0, "recipient_reports": 0,
                     "failed_logins_24h": 0, "channel": "app", "kyc_level": "verified",
                     # balances: not used by Shubha-Sim, only so that an older saved model can still be checked
                     "oldbalanceOrg": 1.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0}


class ConfigError(RuntimeError):
    """A setting is missing or wrong, so the API must not start."""


def _required(env, name: str) -> str:
    """Return the value of a required environment variable or raise ConfigError."""
    value = env.get(name, "").strip()
    if not value:
        raise ConfigError(f"Set the environment variable {name} before starting the API.")
    return value


def _declares_other_model_type(model_path: Path) -> bool:
    """True when the file is a small JSON object whose model_type is something other than naive_bayes."""
    try:
        with open(model_path, "rb") as fh:
            raw = fh.read(64 * 1024 * 1024)       # the largest gradient boosting file the loader accepts
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, RecursionError):
        return False
    return isinstance(data, dict) and "model_type" in data and data["model_type"] != "naive_bayes"


def _load_model(model_path: Path) -> NaiveBayes:
    """Load the saved model or raise ConfigError naming SHUBHA_MODEL. Only NaiveBayes files can be served."""
    if _declares_other_model_type(model_path):
        raise ConfigError(f"SHUBHA_MODEL: {model_path} is not a NaiveBayes model; this API serves NaiveBayes models "
                          "only (other model types are for offline evaluation).")
    try:
        model = NaiveBayes.load(model_path)
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        raise ConfigError(f"SHUBHA_MODEL: {model_path} is not a valid saved NaiveBayes model.") from None
    try:  # the model's feature set must exist and build as many values as the model was trained on
        width = len(extractor_for(model)(PROBE_TRANSACTION))
    except ValueError as exc:
        raise ConfigError(f"SHUBHA_MODEL: {model_path} cannot be scored: {exc}") from None
    if width != model.n_features_:
        raise ConfigError(f"SHUBHA_MODEL: {model_path} was trained on {model.n_features_} features but its "
                          f"feature set {model.feature_set!r} builds {width}.")
    return model


def _read_threshold(env, model_path: Path) -> float:
    """Return SHUBHA_THRESHOLD if set, else the threshold saved in the model file, as a number from 0 to 1."""
    raw = env.get("SHUBHA_THRESHOLD", "").strip()
    if not raw:
        saved = _load_model(model_path).threshold
        if saved is None:
            raise ConfigError(
                f"{model_path} has no saved threshold; set the environment variable SHUBHA_THRESHOLD "
                "(a number from 0 to 1) before starting the API."
            )
        if (isinstance(saved, bool) or not isinstance(saved, (int, float))
                or not math.isfinite(saved) or not 0 <= saved <= 1):
            raise ConfigError(f"SHUBHA_MODEL: {model_path} has an invalid saved threshold {saved!r} "
                              "(it must be a number from 0 to 1).")
        return float(saved)
    try:
        threshold = float(raw)
    except ValueError:
        raise ConfigError(f"SHUBHA_THRESHOLD must be a number from 0 to 1, got {raw!r}.") from None
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ConfigError(f"SHUBHA_THRESHOLD must be a number from 0 to 1, got {raw!r}.")
    return threshold


def read_true_prior(env):
    """Return SHUBHA_TRUE_PRIOR as a number strictly between 0 and 1, or None when it is not set."""
    raw = env.get("SHUBHA_TRUE_PRIOR", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or not 0 < value < 1:
        raise ConfigError(f"SHUBHA_TRUE_PRIOR must be a number strictly between 0 and 1, got {raw!r}.")
    return value


def read_api_key(env):
    """Return SHUBHA_API_KEY, or None only when SHUBHA_ALLOW_NO_AUTH=1 says to run without one.
    The key itself is never put into an error message."""
    key = env.get("SHUBHA_API_KEY", "").strip()
    allow = env.get("SHUBHA_ALLOW_NO_AUTH", "").strip()
    if allow not in ("", "1"):
        raise ConfigError("SHUBHA_ALLOW_NO_AUTH must be 1 or unset.")
    if not key:
        if allow == "1":
            return None
        raise ConfigError(
            "Set the environment variable SHUBHA_API_KEY (at least 16 characters) before starting the API. "
            "For local development only, SHUBHA_ALLOW_NO_AUTH=1 starts it without a key."
        )
    if len(key) < MIN_API_KEY_LENGTH or any(ch.isspace() or not ch.isprintable() or ord(ch) > 126 for ch in key):
        raise ConfigError(f"SHUBHA_API_KEY must be at least {MIN_API_KEY_LENGTH} characters of letters, digits "
                          "or symbols, with no spaces.")
    return key


def _is_file(path: Path) -> bool:
    """True for an existing file; a name over the file-system limit (or with a NUL character) is simply not a file."""
    try:
        return path.is_file()
    except (OSError, ValueError):
        return False


def _shown(path: Path) -> str:
    """The path as shown in a message, cut so a very long name does not fill the screen."""
    text = str(path)
    return text if len(text) <= 120 else text[:117] + "..."


def _read_db(env) -> Path:
    """Return the database path after checking, read-only, that it exists and has predictions_log."""
    db_path = Path(env.get("SHUBHA_DB", "").strip() or DEFAULT_DB)
    if not _is_file(db_path):
        raise ConfigError(
            f"SHUBHA_DB: database file {_shown(db_path)} does not exist. Create it first with "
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
    if not _is_file(model_path):
        raise ConfigError(f"SHUBHA_MODEL: model file {_shown(model_path)} does not exist.")
    return model_path


def read_settings(env) -> tuple:
    """Return (db_path, model_path, threshold) from an environment mapping, or raise ConfigError."""
    model_path = _read_model_path(env)
    threshold = _read_threshold(env, model_path)
    db_path = _read_db(env)
    return db_path, model_path, threshold


def app_from_env(env):
    """Build the Flask app from the environment; raise ConfigError with a clear message if a setting is wrong."""
    db_path, model_path, threshold = read_settings(env)
    true_prior = read_true_prior(env)
    api_key = read_api_key(env)
    classifier = _load_model(model_path)
    try:
        model = ScoringModel(classifier, threshold, true_prior=true_prior)
    except ValueError:
        if true_prior is None:
            raise ConfigError(f"SHUBHA_MODEL: {model_path} cannot be used for scoring.") from None
        raise ConfigError(f"SHUBHA_MODEL: {model_path} cannot be used with SHUBHA_TRUE_PRIOR.") from None
    return create_app(db_path, model, api_key=api_key)
