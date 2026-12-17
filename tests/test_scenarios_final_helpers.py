"""Shared helpers for the tests/test_scenarios_final_*.py files (no test of its own).

The "analyst day" pipeline built here is the real one: shubha.demo_data -> shubha.db.load -> the real scoring API
with models/nb_v3.json served on 127.0.0.1 -> shubha.replay_score (steps 1-24) -> a real console on the same
database. Nothing reads data/, nothing is written outside tmp_path, no step above 250 exists anywhere.
"""
import contextlib
import io
import os
import re
import shutil
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pytest
from werkzeug.serving import make_server

from shubha import demo_data, replay_score
from shubha.console.app import create_console
from shubha.db.load import load_csv
from shubha.web.settings import app_from_env

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "shubha"
CONSOLE_SRC = SRC / "console"
MODEL_V3 = str(ROOT / "models" / "nb_v3.json")
KEY = "api-key-0123456789abcdef"
SECRET = "console-secret-0123456789abcdef0123456789"
PASSWORD = "analyst-password-1"
VERSION = "nb-v3"
DEMO_ROWS, DEMO_SEED, LAST_REPLAY_STEP = 2000, 7, 24
PAGES = ("/queue", "/dashboard", "/threshold", "/statistics", "/try")


class Served:
    """Any WSGI app served on 127.0.0.1 in a thread (the only network the tests use)."""

    def __init__(self, app):
        self.server = make_server("127.0.0.1", 0, app, threaded=True)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


def sql(db, query, params=()):
    """Read rows with a fresh connection that this test owns (never the console's)."""
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(query, params).fetchall()


def api_env(db, **extra):
    return {"SHUBHA_DB": str(db), "SHUBHA_MODEL": MODEL_V3, "SHUBHA_API_KEY": KEY, **extra}


def real_api(db):
    """The real scoring API (real model) as a WSGI app."""
    return app_from_env(api_env(db))


def make_console(db, api_url="http://127.0.0.1:1", **kw):
    kw.setdefault("secure_cookie", False)
    kw.setdefault("login_delay", 0)
    app = create_console(db, api_url, KEY, SECRET, PASSWORD, **kw)
    app.shubha_db = db          # the tests read the shared counts (overview.overview_view) of the same database
    return app


def login(client):
    response = client.post("/login", data={"password": PASSWORD})
    assert response.status_code == 302, response.status_code
    return response


def text(client, path, status=200):
    response = client.get(path)
    assert response.status_code == status, (path, response.status_code)
    return response.get_data(as_text=True)


def csrf(client, path="/queue"):
    return re.search(r'name="csrf_token" value="([^"]+)"', text(client, path)).group(1)


def alert_ids(html):
    return [int(x) for x in re.findall(r"<span>Alert</span> #(\d+),", html)]


def alert_percents(html):
    return [float(x) for x in re.findall(r'class="prob">([^<]+)%</span>', html)]


def open_count(html):
    return int(re.search(r"(\d+) open alerts?", html).group(1))


def threshold_alerts(html):
    """(alerts, real fraud among them) of the 'At t' block."""
    return (int(re.search(r"<span>Alerts</span> (\d+)", html).group(1)),
            int(re.search(r"<span>Real fraud among them</span> (\d+)", html).group(1)))


def histogram_rows(html):
    return [(a, int(b)) for a, b in re.findall(r"<tr><td>(\d\.\d\d to \d\.\d\d[^<]*)</td><td>(\d+)</td></tr>", html)]


def type_rows(html):
    """{type: (scored, fraud)} from the dashboard's chart 1 table."""
    return {t: (int(n), int(f)) for t, n, f in re.findall(
        r"<tr><td>([A-Z_]+)</td><td>(\d+)</td><td>(\d+)</td><td>[^<]*</td><td>[^<]*</td></tr>", html)}


def decide(client, prediction_id, decision="fraud", version=VERSION, tok=None):
    return client.post(f"/queue/{prediction_id}/decision",
                       data={"decision": decision, "version": version, "csrf_token": tok or csrf(client)})


def build_scored_database(folder, rows=DEMO_ROWS, seed=DEMO_SEED, last=LAST_REPLAY_STEP):
    """demo CSV -> fresh database -> replay_score of steps 1..last through the real API. Returns the db path."""
    csv = folder / "demo.csv"
    db = folder / "template.db"
    demo_data.write_demo(csv, rows, seed)
    load_csv(csv, db)
    old = os.environ.get("SHUBHA_API_KEY")
    os.environ["SHUBHA_API_KEY"] = KEY
    try:
        with Served(real_api(db)) as api, contextlib.redirect_stdout(io.StringIO()):
            code = replay_score.main(["--db", str(db), "--api-url", api.url, "--model-version", VERSION,
                                      "--steps", f"1-{last}"])
    finally:
        if old is None:
            os.environ.pop("SHUBHA_API_KEY", None)
        else:
            os.environ["SHUBHA_API_KEY"] = old
    assert code == 0
    return db


@pytest.fixture(scope="module")
def scored_template(tmp_path_factory):
    """A database of 2,000 invented rows with steps 1-24 scored by the real model (copy it, never use it)."""
    return build_scored_database(tmp_path_factory.mktemp("analyst_day"))


class Day:
    """One analyst's day: a private copy of the scored database, the real API on it and a logged-in console."""

    def __init__(self, db, api_url, client, app):
        self.db, self.api_url, self.client, self.app = db, api_url, client, app

    def predictions(self):
        return sql(self.db, "SELECT prediction_id, transaction_id, model_version, fraud_probability, verdict, reasons, "
                            "analyst_decision FROM predictions_log ORDER BY prediction_id")


@pytest.fixture
def day(scored_template, tmp_path):
    from tests.test_dashboard import GOOD_RUNS
    db = tmp_path / "day.db"
    shutil.copy(scored_template, db)
    log = tmp_path / "runs.jsonl"
    log.write_text(GOOD_RUNS + "\n", encoding="utf-8")
    with Served(real_api(db)) as api:
        app = make_console(db, api.url, runs_log=log)
        client = app.test_client()
        login(client)
        yield Day(db, api.url, client, app)


@pytest.fixture(scope="module")
def viewer(scored_template, tmp_path_factory):
    """A logged-in console on a private copy of the scored database, with NO API behind it (port 1). For tests that
    only read pages: it is shared by the tests of one module, so a test using it must not rely on a changed database."""
    from tests.test_dashboard import GOOD_RUNS
    folder = tmp_path_factory.mktemp("viewer")
    db = folder / "viewer.db"
    shutil.copy(scored_template, db)
    log = folder / "runs.jsonl"
    log.write_text(GOOD_RUNS + "\n", encoding="utf-8")
    app = make_console(db, "http://127.0.0.1:1", runs_log=log)
    client = app.test_client()
    login(client)
    return Day(db, "http://127.0.0.1:1", client, app)


def test_helpers_module_is_importable():
    assert PAGES and VERSION == "nb-v3"
