"""Read and check the console settings before it starts (environment variables):
  SHUBHA_DB                an existing SQLite file with the predictions_log and transactions tables
                           (never created here); the same file the API writes
  SHUBHA_API_URL           the scoring API, default http://127.0.0.1:5000 (http only for this computer unless
                           SHUBHA_CONSOLE_ALLOW_REMOTE_API=1)
  SHUBHA_API_KEY           the API's key (16+ characters); the console sends it in POST /decisions, it never reaches
                           the browser. Do not use the console with an API started with SHUBHA_ALLOW_NO_AUTH=1
                           (decisions would still be saved, but so could anyone who reaches that API).
  SHUBHA_CONSOLE_SECRET    signs the session cookie, 32+ characters
  SHUBHA_CONSOLE_PASSWORD  the analysts' shared password, 12+ characters
  SHUBHA_RUNS_LOG          optional: an experiment log path, default experiments/runs.jsonl. No page reads it any
                           more (the Dashboard reads data/processed/real_dashboard.json); the setting is still
                           checked so that an old start script keeps working. It must be a file path, not a folder.
  SHUBHA_CONSOLE_INSECURE_COOKIE=1  lets the session cookie travel over plain http (local development only)
  SHUBHA_DEMO              optional, 1 or 0 (default 0): 1 shows the banner "DEMO DATA - not PaySim" on every page
                           (set by the Docker demo, whose database holds invented rows)
The three secrets must differ from each other. A wrong setting stops the start; messages never contain a secret.
"""
import sqlite3
from contextlib import closing
from pathlib import Path

from shubha.console.app import create_console
from shubha.replay_score import CONNECTION_ERRORS, ApiAnswerError, UsageError, check_api_url, make_opener, request_json

DEFAULT_API_URL = "http://127.0.0.1:5000"
MAX_PATH_CHARS = 4096
MIN_KEY, MIN_SECRET, MIN_PASSWORD = 16, 32, 12
NEEDED_TABLES = ("predictions_log", "transactions", "transaction_types", "accounts")
DEFAULT_RUNS_LOG = "experiments/runs.jsonl"


class ConfigError(RuntimeError):
    """A setting is missing or wrong, so the console must not start."""


def _text(env, name, minimum=None):
    value = env.get(name, "").strip()
    if not value:
        raise ConfigError(f"{name} is not set.")
    if minimum and len(value) < minimum:
        raise ConfigError(f"{name} must be at least {minimum} characters.")
    return value


def check_database(path):
    """Return the database path when it is an existing file, else raise ConfigError with a fixed message."""
    db = Path(path)
    try:
        exists = db.is_file()
    except (OSError, ValueError):   # a name over the file-system limit, or a NUL character
        exists = False
    if not exists:
        raise ConfigError("SHUBHA_DB does not point to an existing file.")
    try:
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as conn:
            names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    except sqlite3.Error:
        raise ConfigError("SHUBHA_DB is not a readable SQLite database.") from None
    missing = [t for t in NEEDED_TABLES if t not in names]
    if missing:
        raise ConfigError("SHUBHA_DB has no table " + ", ".join(missing) + ".")
    return db


def check_runs_log(text):
    """The experiment log path: a non-empty file path (a missing file is allowed), never an existing folder."""
    value = (text or "").strip() or DEFAULT_RUNS_LOG
    if "\x00" in value or len(value) > MAX_PATH_CHARS:
        raise ConfigError("SHUBHA_RUNS_LOG is not a usable file path.")
    path = Path(value)
    if path.is_dir():
        raise ConfigError("SHUBHA_RUNS_LOG must be a file, not a folder.")
    return path


def load_runs_log(env):
    """The optional SHUBHA_RUNS_LOG setting as a Path (kept apart from load_settings: it is not needed to start)."""
    return check_runs_log(env.get("SHUBHA_RUNS_LOG"))


def load_settings(env):
    """Read and check every console setting from the environment; return the keyword arguments of create_console."""
    db = check_database(_text(env, "SHUBHA_DB"))
    key = _text(env, "SHUBHA_API_KEY", MIN_KEY)
    secret = _text(env, "SHUBHA_CONSOLE_SECRET", MIN_SECRET)
    password = _text(env, "SHUBHA_CONSOLE_PASSWORD", MIN_PASSWORD)
    if len({key, secret, password}) != 3:
        raise ConfigError("SHUBHA_API_KEY, SHUBHA_CONSOLE_SECRET and SHUBHA_CONSOLE_PASSWORD must all be different.")
    try:
        url = check_api_url(env.get("SHUBHA_API_URL", "").strip() or DEFAULT_API_URL,
                            env.get("SHUBHA_CONSOLE_ALLOW_REMOTE_API") == "1")
    except UsageError as e:
        text = str(e).replace("--api-url", "the address").replace("add --allow-remote",
                                                                  "set SHUBHA_CONSOLE_ALLOW_REMOTE_API=1")
        raise ConfigError("SHUBHA_API_URL: " + text) from None
    return {"db_path": db, "api_url": url, "api_key": key, "secret_key": secret, "password": password,
            "secure_cookie": env.get("SHUBHA_CONSOLE_INSECURE_COOKIE") != "1"}


def read_demo(env):
    """SHUBHA_DEMO: True for 1, False for 0 or unset;
    anything else stops the start (a typo must not hide the banner)."""
    value = env.get("SHUBHA_DEMO", "").strip()
    if value not in ("", "0", "1"):
        raise ConfigError("SHUBHA_DEMO must be 1 or 0 (or unset).")
    return value == "1"


def warn_if_api_down(api_url, log):
    """One GET /health with a short wait: log a warning and go on. The queue still works without the API."""
    try:
        status, _ = request_json(make_opener(), "GET", api_url + "/health", timeout=2)
        if status == 200:
            return
    except (ApiAnswerError, ValueError) + CONNECTION_ERRORS:
        pass
    log.warning("The scoring API at %s is not answering; decisions cannot be saved until it is running.", api_url)


def app_from_env(env):
    """Build the console from the environment (raises ConfigError for a missing or unusable setting)."""
    settings = load_settings(env)
    app = create_console(**settings, runs_log=load_runs_log(env), demo=read_demo(env))
    warn_if_api_down(settings["api_url"], app.logger)
    return app
