"""Scenario 4: the configuration matrix of the console and the API. A wrong setting stops the start with a fixed
ConfigError message that never contains a secret value, and nothing is created or written on a refusal."""
import hashlib
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest

from shubha.console import settings as console_settings
from shubha.console.settings import ConfigError as ConsoleConfigError
from shubha.db.load import load_csv
from shubha.web import settings as api_settings
from shubha.web.settings import ConfigError as ApiConfigError
from tests.test_scenarios_final_helpers import MODEL_V3, Served

KEY = "KEYVALUE-0123456789abcdef"
SECRET = "SECRETVALUE-0123456789abcdef0123456789"
PASSWORD = "PASSWORDVALUE-123"
SECRETS = (KEY, SECRET, PASSWORD)


@pytest.fixture(scope="module")
def small_db(tmp_path_factory):
    folder = tmp_path_factory.mktemp("config")
    pd.DataFrame([{"step": 1, "type": "TRANSFER", "amount": 10.0, "nameOrig": "C1", "oldbalanceOrg": 10.0,
                   "newbalanceOrig": 0.0, "nameDest": "D1", "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
                   "isFraud": 1, "isFlaggedFraud": 0}]).to_csv(folder / "x.csv", index=False)
    load_csv(folder / "x.csv", folder / "small.db")
    return folder / "small.db"


def console_env(db, **change):
    env = {"SHUBHA_DB": str(db), "SHUBHA_API_KEY": KEY, "SHUBHA_CONSOLE_SECRET": SECRET,
           "SHUBHA_CONSOLE_PASSWORD": PASSWORD, "SHUBHA_CONSOLE_INSECURE_COOKIE": "1"}
    env.update(change)
    return env


def api_env(db, **change):
    env = {"SHUBHA_DB": str(db), "SHUBHA_MODEL": MODEL_V3, "SHUBHA_API_KEY": KEY}
    env.update(change)
    return env


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def refuse(builder, env, error=ConsoleConfigError):
    with pytest.raises(error) as caught:
        builder(env)
    message = str(caught.value)
    for secret in SECRETS:
        assert secret not in message, message
    assert "Traceback" not in message
    return message


# ------------------------------------------------------------------ console: good settings

def test_the_good_console_settings_start_an_app_that_serves_the_login_page(small_db):
    app = console_settings.app_from_env(console_env(small_db))
    assert app.test_client().get("/login").status_code == 200


def test_default_api_url_is_the_local_port_5000(small_db):
    assert console_settings.load_settings(console_env(small_db))["api_url"] == "http://127.0.0.1:5000"


@pytest.mark.parametrize("url,expected", [
    ("http://127.0.0.1:5000/", "http://127.0.0.1:5000"), ("http://localhost:8000", "http://localhost:8000"),
    ("http://[::1]:5000", "http://[::1]:5000"), ("https://api.example.com", "https://api.example.com"),
    ("  http://127.0.0.1:5000  ", "http://127.0.0.1:5000"), ("", "http://127.0.0.1:5000"), ("   ", "http://127.0.0.1:5000")])
def test_api_url_accepts_local_http_any_https_and_empty_means_default(small_db, url, expected):
    assert console_settings.load_settings(console_env(small_db, SHUBHA_API_URL=url))["api_url"] == expected


# ------------------------------------------------------------------ console: every refusal

BAD_CONSOLE = [
    ("SHUBHA_DB", ""), ("SHUBHA_DB", "   "), ("SHUBHA_DB", "/no/such/file.db"), ("SHUBHA_DB", "\x00"),
    ("SHUBHA_DB", "a\x00b.db"), ("SHUBHA_DB", "/"), ("SHUBHA_DB", "üñî.db"),
    ("SHUBHA_API_KEY", ""), ("SHUBHA_API_KEY", " " * 20), ("SHUBHA_API_KEY", "SHORTKEY123"),
    ("SHUBHA_API_KEY", "k" * 15), ("SHUBHA_CONSOLE_SECRET", ""), ("SHUBHA_CONSOLE_SECRET", "SHORTSECRET"),
    ("SHUBHA_CONSOLE_SECRET", "s" * 31), ("SHUBHA_CONSOLE_PASSWORD", ""), ("SHUBHA_CONSOLE_PASSWORD", "SHORTPASS"),
    ("SHUBHA_CONSOLE_PASSWORD", "p" * 11), ("SHUBHA_CONSOLE_PASSWORD", " " * 30),
    ("SHUBHA_API_URL", "ftp://127.0.0.1"), ("SHUBHA_API_URL", "file:///etc/passwd"), ("SHUBHA_API_URL", "127.0.0.1:5000"),
    ("SHUBHA_API_URL", "http://"), ("SHUBHA_API_URL", "http://user:topsecretpw@127.0.0.1:5000"),
    ("SHUBHA_API_URL", "http://127.0.0.1:99999"), ("SHUBHA_API_URL", "http://127.0.0.1:abc"),
    ("SHUBHA_API_URL", "http://127.0.0.1:5000?key=1"), ("SHUBHA_API_URL", "http://127.0.0.1:5000#x"),
    ("SHUBHA_API_URL", "http://evil.example.com:5000"), ("SHUBHA_API_URL", "javascript:alert(1)"),
    ("SHUBHA_API_URL", "http://127.0.0.1:5000;x"), ("SHUBHA_API_URL", "//127.0.0.1"),
    ("SHUBHA_DEMO", "true"), ("SHUBHA_DEMO", "yes"), ("SHUBHA_DEMO", "2"), ("SHUBHA_DEMO", "01"), ("SHUBHA_DEMO", "-1"),
    ("SHUBHA_DEMO", "on"), ("SHUBHA_RUNS_LOG", "a\x00b"), ("SHUBHA_RUNS_LOG", "x" * 5000),
]


@pytest.mark.parametrize("name,value", BAD_CONSOLE)
def test_a_bad_console_setting_stops_the_start_with_a_fixed_message(small_db, name, value):
    env = console_env(small_db, **{name: value})
    message = refuse(console_settings.app_from_env, env)
    assert message and "topsecretpw" not in message
    if name == "SHUBHA_API_URL" and len(value.strip()) > 12:
        assert value.strip() not in message
    if value.strip() and len(value) > 8 and name in ("SHUBHA_API_KEY", "SHUBHA_CONSOLE_SECRET", "SHUBHA_CONSOLE_PASSWORD"):
        assert value not in message


@pytest.mark.parametrize("name", ["SHUBHA_DB", "SHUBHA_API_KEY", "SHUBHA_CONSOLE_SECRET", "SHUBHA_CONSOLE_PASSWORD"])
def test_a_missing_required_console_variable_names_it(small_db, name):
    env = console_env(small_db)
    del env[name]
    assert name in refuse(console_settings.app_from_env, env)


@pytest.mark.parametrize("pair", [("SHUBHA_API_KEY", "SHUBHA_CONSOLE_SECRET"),
                                  ("SHUBHA_API_KEY", "SHUBHA_CONSOLE_PASSWORD"),
                                  ("SHUBHA_CONSOLE_SECRET", "SHUBHA_CONSOLE_PASSWORD")])
def test_two_secrets_that_are_equal_are_refused_without_printing_them(small_db, pair):
    shared = "SHARED-VALUE-" + "z" * 40
    env = console_env(small_db, **{pair[0]: shared, pair[1]: shared})
    message = refuse(console_settings.app_from_env, env)
    assert shared not in message and "must all be different" in message


def test_secrets_that_differ_only_by_surrounding_whitespace_count_as_equal(small_db):
    env = console_env(small_db, SHUBHA_CONSOLE_PASSWORD="  " + KEY + "  ")
    assert "different" in refuse(console_settings.app_from_env, env)


def test_surrounding_whitespace_in_a_secret_is_stripped_not_kept(small_db):
    loaded = console_settings.load_settings(console_env(small_db, SHUBHA_API_KEY="  " + KEY + "\n"))
    assert loaded["api_key"] == KEY


@pytest.mark.parametrize("length,ok", [(15, False), (16, True), (17, True), (4096, True)])
def test_api_key_length_boundary_on_the_console(small_db, length, ok):
    key = "k" * length
    if ok:
        assert console_settings.load_settings(console_env(small_db, SHUBHA_API_KEY=key))["api_key"] == key
    else:
        refuse(console_settings.app_from_env, console_env(small_db, SHUBHA_API_KEY=key))


@pytest.mark.parametrize("length,ok", [(31, False), (32, True)])
def test_secret_length_boundary_on_the_console(small_db, length, ok):
    env = console_env(small_db, SHUBHA_CONSOLE_SECRET="s" * length)
    if ok:
        assert console_settings.load_settings(env)
    else:
        refuse(console_settings.app_from_env, env)


@pytest.mark.parametrize("length,ok", [(11, False), (12, True)])
def test_password_length_boundary_on_the_console(small_db, length, ok):
    env = console_env(small_db, SHUBHA_CONSOLE_PASSWORD="p" * length)
    if ok:
        assert console_settings.load_settings(env)
    else:
        refuse(console_settings.app_from_env, env)


def test_unicode_secrets_are_accepted_and_the_login_works_with_them(small_db):
    password = "pässwörd-✓-1234"
    env = console_env(small_db, SHUBHA_CONSOLE_PASSWORD=password, SHUBHA_CONSOLE_SECRET="é" * 40)
    app = console_settings.app_from_env(env)
    app.config["TESTING"] = False
    client = app.test_client()
    assert client.post("/login", data={"password": password}).status_code == 302


def test_the_database_must_be_a_file_with_the_four_tables(tmp_path, small_db):
    empty = tmp_path / "empty.db"
    sqlite3.connect(empty).close()
    junk = tmp_path / "junk.db"
    junk.write_bytes(b"junk" * 1000)
    folder = tmp_path / "folder.db"
    folder.mkdir()
    for path in (empty, junk, folder):
        before = sorted(p.name for p in tmp_path.iterdir())
        refuse(console_settings.app_from_env, console_env(path))
        assert sorted(p.name for p in tmp_path.iterdir()) == before
    partial = tmp_path / "partial.db"
    with closing(sqlite3.connect(partial)) as conn:
        conn.execute("CREATE TABLE predictions_log (a)")
    assert "transactions" in refuse(console_settings.app_from_env, console_env(partial))


def test_a_refused_start_creates_no_file_and_changes_no_database(tmp_path, small_db):
    ghost = tmp_path / "ghost.db"
    refuse(console_settings.app_from_env, console_env(ghost))
    assert not ghost.exists() and not list(tmp_path.glob("ghost*"))
    before = digest(small_db)
    refuse(console_settings.app_from_env, console_env(small_db, SHUBHA_API_KEY="short"))
    assert digest(small_db) == before


def test_a_good_start_does_not_write_to_the_database_either(small_db):
    before = digest(small_db)
    console_settings.app_from_env(console_env(small_db))
    assert digest(small_db) == before


def test_runs_log_may_be_missing_but_not_a_folder(small_db, tmp_path):
    assert console_settings.load_runs_log({"SHUBHA_RUNS_LOG": str(tmp_path / "missing.jsonl")}) == tmp_path / "missing.jsonl"
    with pytest.raises(ConsoleConfigError):
        console_settings.load_runs_log({"SHUBHA_RUNS_LOG": str(tmp_path)})
    assert console_settings.load_runs_log({}) == Path("experiments/runs.jsonl")
    assert console_settings.load_runs_log({"SHUBHA_RUNS_LOG": "  "}) == Path("experiments/runs.jsonl")


def test_a_missing_runs_log_gives_a_dashboard_that_says_nothing_is_logged(small_db, tmp_path):
    app = console_settings.app_from_env(console_env(small_db, SHUBHA_RUNS_LOG=str(tmp_path / "none.jsonl")))
    client = app.test_client()
    login_response = client.post("/login", data={"password": PASSWORD})
    assert login_response.status_code == 302
    assert "No usable final test result" in client.get("/dashboard").get_data(as_text=True)


@pytest.mark.parametrize("value,banner", [("1", True), ("0", False), ("", False), (" 1 ", True)])
def test_demo_flag_values(small_db, value, banner):
    app = console_settings.app_from_env(console_env(small_db, SHUBHA_DEMO=value))
    assert ("DEMO DATA - not PaySim" in app.test_client().get("/login").get_data(as_text=True)) is banner


@pytest.mark.parametrize("value,secure", [("1", False), ("0", True), ("", True), ("true", True), ("yes", True)])
def test_only_the_value_1_turns_the_secure_cookie_off(small_db, value, secure):
    assert console_settings.load_settings(console_env(small_db, SHUBHA_CONSOLE_INSECURE_COOKIE=value))["secure_cookie"] is secure


def test_the_session_cookie_flags_follow_the_setting(small_db):
    for insecure, expect_secure in (("1", False), ("", True)):
        app = console_settings.app_from_env(console_env(small_db, SHUBHA_CONSOLE_INSECURE_COOKIE=insecure))
        response = app.test_client().post("/login", data={"password": PASSWORD}, base_url="https://localhost")
        cookie = response.headers["Set-Cookie"]
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and ("Secure" in cookie) is expect_secure


def test_remote_api_needs_the_explicit_switch_and_the_message_names_the_variable(small_db):
    env = console_env(small_db, SHUBHA_API_URL="http://api.example.com")
    assert "SHUBHA_CONSOLE_ALLOW_REMOTE_API=1" in refuse(console_settings.app_from_env, env)
    env["SHUBHA_CONSOLE_ALLOW_REMOTE_API"] = "1"
    assert console_settings.load_settings(env)["api_url"] == "http://api.example.com"
    env["SHUBHA_CONSOLE_ALLOW_REMOTE_API"] = "true"
    refuse(console_settings.app_from_env, env)


# ------------------------------------------------------------------ the console warns, it does not stop, when the API is down

class RecordingLog:
    def __init__(self):
        self.lines = []

    def warning(self, fmt, *args):
        self.lines.append(fmt % args)


def test_an_api_that_is_down_gives_one_warning_without_the_key(small_db):
    log = RecordingLog()
    console_settings.warn_if_api_down("http://127.0.0.1:1", log)
    assert len(log.lines) == 1 and "127.0.0.1:1" in log.lines[0]
    assert all(secret not in log.lines[0] for secret in SECRETS)


def test_an_api_that_answers_health_gives_no_warning(small_db):
    from shubha.web.app import create_app

    class Model:
        model_name, model_version, threshold = "m", "v", 0.5

        def score_transaction(self, tx):
            return 0.1, []
    with Served(create_app(small_db, Model(), KEY)) as api:
        log = RecordingLog()
        console_settings.warn_if_api_down(api.url, log)
    assert log.lines == []


def test_the_console_starts_even_when_the_api_is_down(small_db):
    app = console_settings.app_from_env(console_env(small_db, SHUBHA_API_URL="http://127.0.0.1:1"))
    assert app.test_client().get("/login").status_code == 200


# ------------------------------------------------------------------ API settings

def test_the_good_api_settings_build_an_app_with_the_real_model(small_db):
    app = api_settings.app_from_env(api_env(small_db))
    assert app.test_client().get("/health").get_json() == {"status": "ok"}


BAD_API = [
    ("SHUBHA_API_KEY", "SHORTKEY123456"), ("SHUBHA_API_KEY", "has a space in it 1234"), ("SHUBHA_API_KEY", "k" * 15),
    ("SHUBHA_API_KEY", "café-0123456789-abc"), ("SHUBHA_API_KEY", "tab\there-0123456789"),
    ("SHUBHA_API_KEY", "‮" + "a" * 20), ("SHUBHA_ALLOW_NO_AUTH", "0"), ("SHUBHA_ALLOW_NO_AUTH", "true"),
    ("SHUBHA_ALLOW_NO_AUTH", "yes"), ("SHUBHA_ALLOW_NO_AUTH", "2"), ("SHUBHA_ALLOW_NO_AUTH", "11"),
    ("SHUBHA_THRESHOLD", "abc"), ("SHUBHA_THRESHOLD", "nan"), ("SHUBHA_THRESHOLD", "inf"), ("SHUBHA_THRESHOLD", "-inf"),
    ("SHUBHA_THRESHOLD", "-0.1"), ("SHUBHA_THRESHOLD", "1.1"), ("SHUBHA_THRESHOLD", "0,5"), ("SHUBHA_THRESHOLD", "1e999"),
    ("SHUBHA_THRESHOLD", "50%"), ("SHUBHA_TRUE_PRIOR", "0"), ("SHUBHA_TRUE_PRIOR", "1"), ("SHUBHA_TRUE_PRIOR", "-0.1"),
    ("SHUBHA_TRUE_PRIOR", "abc"), ("SHUBHA_TRUE_PRIOR", "nan"), ("SHUBHA_TRUE_PRIOR", "inf"), ("SHUBHA_TRUE_PRIOR", "1.5"),
    ("SHUBHA_DB", "/no/such.db"), ("SHUBHA_MODEL", ""), ("SHUBHA_MODEL", "/no/such/model.json"),
]


@pytest.mark.parametrize("name,value", BAD_API)
def test_a_bad_api_setting_stops_the_start_and_never_prints_the_key(small_db, name, value):
    env = api_env(small_db, **{name: value})
    message = refuse(api_settings.app_from_env, env, ApiConfigError)
    assert message
    if name == "SHUBHA_API_KEY":
        assert value not in message


def test_a_missing_api_key_is_refused_unless_no_auth_is_asked_for(small_db):
    env = api_env(small_db)
    del env["SHUBHA_API_KEY"]
    assert "SHUBHA_API_KEY" in refuse(api_settings.app_from_env, env, ApiConfigError)
    app = api_settings.app_from_env({**env, "SHUBHA_ALLOW_NO_AUTH": "1"})
    assert app.test_client().get("/health").status_code == 200


@pytest.mark.parametrize("value", ["", "   "])
def test_a_blank_api_key_counts_as_missing(small_db, value):
    refuse(api_settings.app_from_env, api_env(small_db, SHUBHA_API_KEY=value), ApiConfigError)


def test_a_key_wins_over_the_no_auth_switch(small_db):
    app = api_settings.app_from_env(api_env(small_db, SHUBHA_ALLOW_NO_AUTH="1"))
    client = app.test_client()
    body = {"step": 1, "type": "TRANSFER", "amount": 1.0, "nameOrig": "a", "oldbalanceOrg": 1.0, "newbalanceOrig": 0.0,
            "nameDest": "b", "oldbalanceDest": 0.0, "newbalanceDest": 1.0}
    assert client.post("/score", json=body).status_code == 401
    assert client.post("/score", json=body, headers={"Authorization": "Bearer " + KEY}).status_code == 200


@pytest.mark.parametrize("value,expected", [("0", 0.0), ("1", 1.0), ("0.5", 0.5), (" 0.25 ", 0.25), ("1e-1", 0.1),
                                            ("0.999999", 0.999999), ("", 0.9)])
def test_threshold_values_that_are_accepted(small_db, value, expected):
    path, model_path, threshold = api_settings.read_settings(api_env(small_db, SHUBHA_THRESHOLD=value))
    assert threshold == pytest.approx(expected)


@pytest.mark.parametrize("value", ["0.0001", "0.5", "0.999"])
def test_true_prior_values_that_are_accepted(small_db, value):
    assert api_settings.read_true_prior(api_env(small_db, SHUBHA_TRUE_PRIOR=value)) == float(value)
    assert api_settings.app_from_env(api_env(small_db, SHUBHA_TRUE_PRIOR=value)).test_client().get("/health").status_code == 200


def test_the_threshold_override_changes_the_verdict_and_nothing_else(small_db, tmp_path):
    body = {"step": 1, "type": "TRANSFER", "amount": 100.0, "nameOrig": "x", "oldbalanceOrg": 100.0,
            "newbalanceOrig": 0.0, "nameDest": "y", "oldbalanceDest": 0.0, "newbalanceDest": 100.0}
    results = {}
    for threshold in ("0", "1"):
        db = tmp_path / f"t{threshold}.db"
        db.write_bytes(small_db.read_bytes())
        app = api_settings.app_from_env(api_env(db, SHUBHA_THRESHOLD=threshold))
        response = app.test_client().post("/score", json=body, headers={"Authorization": "Bearer " + KEY})
        results[threshold] = response.get_json()
    assert results["0"]["verdict"] == "FRAUD"
    assert (results["1"]["verdict"] == "FRAUD") == (results["1"]["probability"] >= 1.0)
    assert results["0"]["probability"] == results["1"]["probability"]


@pytest.mark.parametrize("content", [b"", b"{", b"[]", b"null", b'{"a": 1}', b"\xff\xfe\x00", b"x" * 10000,
                                     b'{"type": "NaiveBayes"}'])
def test_a_broken_model_file_stops_the_start_and_names_no_secret(small_db, tmp_path, content):
    model = tmp_path / "bad.json"
    model.write_bytes(content)
    message = refuse(api_settings.app_from_env, api_env(small_db, SHUBHA_MODEL=str(model)), ApiConfigError)
    assert "Traceback" not in message and str(model) in message or "Traceback" not in message


def test_the_model_file_is_never_changed_by_a_start(small_db):
    before = digest(MODEL_V3)
    api_settings.app_from_env(api_env(small_db))
    assert digest(MODEL_V3) == before


def test_an_api_refusal_never_creates_the_database(tmp_path):
    ghost = tmp_path / "new.db"
    refuse(api_settings.app_from_env, api_env(ghost), ApiConfigError)
    assert not ghost.exists() and list(tmp_path.iterdir()) == []


def test_the_api_database_must_hold_predictions_log(tmp_path):
    other = tmp_path / "other.db"
    with closing(sqlite3.connect(other)) as conn:
        conn.execute("CREATE TABLE t (a)")
    before = digest(other)
    assert "predictions_log" in refuse(api_settings.app_from_env, api_env(other), ApiConfigError)
    assert digest(other) == before


def test_the_wsgi_modules_refuse_to_start_without_their_settings(monkeypatch, tmp_path):
    import importlib
    import sys
    for name in list(os.environ):
        if name.startswith("SHUBHA_"):
            monkeypatch.delenv(name)
    for module, error in (("shubha.console.wsgi", ConsoleConfigError), ("shubha.web.wsgi", ApiConfigError)):
        sys.modules.pop(module, None)
        with pytest.raises(error):
            importlib.import_module(module)
        sys.modules.pop(module, None)


def test_the_console_and_api_agree_on_a_key_the_console_can_use(small_db):
    """The same SHUBHA_API_KEY value passes both settings checks and the console's decision reaches the API."""
    api_app = api_settings.app_from_env(api_env(small_db))
    with Served(api_app) as api:
        app = console_settings.app_from_env(console_env(small_db, SHUBHA_API_URL=api.url))
        client = app.test_client()
        assert client.post("/login", data={"password": PASSWORD}).status_code == 302
        assert client.get("/try").status_code == 200


LONG_NAME = "x" * 300 + ".db"      # one path component over the 255-byte limit of most file systems


@pytest.mark.xfail(strict=True, reason="BUG: a path name over the file-system limit makes Path.is_file() raise "
                   "OSError(ENAMETOOLONG), which is not turned into the fixed ConfigError message (the traceback "
                   "also holds the whole path). src/shubha/console/settings.py:49")
def test_a_too_long_console_database_name_is_a_config_error(small_db):
    refuse(console_settings.app_from_env, console_env(small_db, SHUBHA_DB=LONG_NAME))


@pytest.mark.xfail(strict=True, reason="BUG: same ENAMETOOLONG OSError escapes for SHUBHA_DB in the API settings. "
                   "src/shubha/web/settings.py:_read_db (db_path.is_file())")
def test_a_too_long_api_database_name_is_a_config_error(small_db):
    refuse(api_settings.app_from_env, api_env(small_db, SHUBHA_DB=LONG_NAME), ApiConfigError)


@pytest.mark.xfail(strict=True, reason="BUG: same ENAMETOOLONG OSError escapes for SHUBHA_MODEL in the API settings. "
                   "src/shubha/web/settings.py:_read_model_path (model_path.is_file())")
def test_a_too_long_api_model_name_is_a_config_error(small_db):
    refuse(api_settings.app_from_env, api_env(small_db, SHUBHA_MODEL=LONG_NAME), ApiConfigError)
