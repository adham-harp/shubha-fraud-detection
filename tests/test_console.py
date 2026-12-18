"""Tests for the analyst console (alert queue and decisions): pages, login, CSRF, decisions through a real API."""
import ast
import json
import re
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pytest
from werkzeug.serving import make_server

from shubha.console import queries
from shubha.console.app import create_console
from shubha.console.settings import ConfigError, load_settings
from shubha.db.load import SIM_COLUMNS
from shubha.web.app import create_app
from tests.sim_helpers import TAKEOVER

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "src" / "shubha" / "db" / "schema.sql"
KEY = "api-key-0123456789abcdef"
SECRET = "console-secret-0123456789abcdef0123456789"
PASSWORD = "analyst-password-1"
BAD = "<script>alert(1)</script>\"'&"


class FakeModel:
    model_name, model_version, threshold = "fake", "nb-t1", 0.5

    def score_transaction(self, tx):
        return 0.9, ["Rule: fake"]


def build_db(path, rows):
    """rows: list of dicts with transaction fields plus verdict, probability, version, decision, reasons, label and
    optional `features` (changes to the Shubha-Sim features; the default is a takeover-like row)."""
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
        conn.executemany("INSERT INTO transaction_types (type_name) VALUES (?)",
                         [(t,) for t in ("PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT")])
        for n, r in enumerate(rows, 1):
            for name in (r.get("sender", f"C{n}"), r.get("receiver", f"D{n}")):
                conn.execute("INSERT OR IGNORE INTO accounts (account_name) VALUES (?)", (name,))
            if r.get("transaction_id", True) is None:
                tid = None
            else:
                # never from the label: the console never reads labels
                features = {**TAKEOVER, **r.get("features", {})}
                cur = conn.execute(
                    "INSERT INTO transactions (step, type_id, amount, sender_id, receiver_id, old_balance_orig, "
                    "new_balance_orig, old_balance_dest, new_balance_dest, " + ", ".join(SIM_COLUMNS) + ") VALUES (?, "
                    "(SELECT type_id FROM transaction_types WHERE type_name = ?), ?, "
                    "(SELECT account_id FROM accounts WHERE account_name = ?), "
                    "(SELECT account_id FROM accounts WHERE account_name = ?), ?, ?, ?, ?" + ", ?" * len(SIM_COLUMNS)
                    + ")",
                    (r.get("step", 1), r.get("type", "TRANSFER"), r.get("amount", 100.0), r.get("sender", f"C{n}"),
                     r.get("receiver", f"D{n}"), 100.0, 0.0, 0.0, 0.0, *[features[c] for c in SIM_COLUMNS]))
                tid = cur.lastrowid
                conn.execute("INSERT INTO fraud_labels (transaction_id, is_fraud) VALUES (?, ?)",
                             (tid, r.get("label", 1)))
            if r.get("tid_of") is not None:
                tid = r["tid_of"]
            conn.execute(
                "INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, verdict, "
                "reasons, analyst_decision) VALUES (?, 'fake', ?, ?, ?, ?, ?)",
                (tid, r.get("version", "nb-t1"), r.get("p", 0.9), r.get("verdict", "FRAUD"),
                 json.dumps(r.get("reasons", ["Rule: account takeover signs"])), r.get("decision")))
        conn.commit()


class LiveApi:
    def __init__(self, db_path, key=KEY):
        self.server = make_server("127.0.0.1", 0, create_app(db_path, FakeModel(), key), threaded=True)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.thread.join(5)


def make_console(db, api_url="http://127.0.0.1:1", **kw):
    app = create_console(db, api_url, KEY, SECRET, PASSWORD, secure_cookie=False, login_delay=0, **kw)
    app.shubha_db = db          # the tests read the shared counts (overview.overview_view) of the same database
    return app.test_client()


def login(client):
    response = client.post("/login", data={"password": PASSWORD})
    assert response.status_code == 302
    return response


def token(client, path="/queue"):
    html = client.get(path).get_data(as_text=True)
    return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "c.db"
    build_db(path, [
        {"p": 0.70, "sender": "CLOW"}, {"p": 0.99, "sender": "CHIGH"}, {"p": 0.80, "sender": "CMID"},
        {"p": 0.95, "verdict": "NOT_FRAUD"}, {"p": 0.97, "decision": "fraud"},
        {"p": 0.98, "version": "nb-old"}, {"p": 0.96, "transaction_id": None},
    ])
    return path


def rows(db):
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(
            "SELECT prediction_id, analyst_decision, reviewed_at FROM predictions_log ORDER BY 1").fetchall()


# ---------- queue ----------

def test_queue_shows_only_open_fraud_alerts_of_the_latest_version_best_first(db):
    client = make_console(db)
    login(client)
    # the default version is the one of the newest SCORED prediction: that is nb-old (id 6); the typed nb-t1
    # prediction (id 7) no longer sets it. The page of nb-t1 is asked for by name.
    assert "Model version nb-old" in client.get("/queue").get_data(as_text=True)
    html = client.get("/queue?version=nb-t1").get_data(as_text=True)
    order = [m for m in re.findall(r"C(?:HIGH|MID|LOW)", html)]
    assert order == ["CHIGH", "CMID", "CLOW"]
    assert "Model version nb-t1" in html and "3 open alerts" in html


def test_queue_other_version_and_unknown_version(db):
    client = make_console(db)
    login(client)
    assert "Model version nb-old" in client.get("/queue?version=nb-old").get_data(as_text=True)
    unknown = client.get("/queue?version=nb-none")
    assert unknown.status_code == 200 and "The queue is empty" in unknown.get_data(as_text=True)


@pytest.mark.parametrize("bad", ["a b", "x" * 101, "<script>", "nb;v", "nb\nv", ""])
def test_bad_version_is_a_400_page(db, bad):
    client = make_console(db)
    login(client)
    response = client.get("/queue", query_string={"version": bad})
    assert response.status_code == 400 and "Traceback" not in response.get_data(as_text=True)


def test_latest_version_is_the_newest_row_not_the_biggest_string(tmp_path):
    path = tmp_path / "v.db"
    build_db(path, [{"version": "nb-v9"}, {"version": "nb-v10"}, {"version": "nb-v2"}])
    assert queries.latest_version(path) == "nb-v2"      # newest row wins, "nb-v2" > "nb-v10" as a string is irrelevant
    build_db(tmp_path / "w.db", [{"version": "nb-v2"}, {"version": "nb-v10"}])
    assert queries.latest_version(tmp_path / "w.db") == "nb-v10"


def test_typed_predictions_and_duplicates(tmp_path):
    path = tmp_path / "d.db"
    build_db(path, [{"p": 0.9}, {"p": 0.8, "transaction_id": None}])
    with closing(sqlite3.connect(path)) as conn:     # the same transaction scored again, now with a lower probability
        conn.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, "
                     "verdict, reasons) VALUES (1, 'fake', 'nb-t1', 0.6, 'FRAUD', '[]')")
        conn.commit()
    found, total = queries.alerts(path, "nb-t1")
    assert total == 1 and [a["prediction_id"] for a in found] == [3]      # only the latest prediction of transaction 1


def test_empty_database_and_no_predictions(tmp_path):
    path = tmp_path / "e.db"
    build_db(path, [])
    client = make_console(path)
    login(client)
    assert "No predictions have been logged yet" in client.get("/queue").get_data(as_text=True)


def test_hostile_text_is_escaped(tmp_path):
    path = tmp_path / "x.db"
    build_db(path, [{"sender": BAD, "receiver": BAD, "reasons": [BAD], "version": "nb-t1"}])
    client = make_console(path)
    login(client)
    html = client.get("/queue").get_data(as_text=True)
    assert "<script>alert" not in html and "&lt;script&gt;" in html


def test_queue_html_does_not_depend_on_the_fraud_labels(tmp_path):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    spec = [{"p": 0.9, "label": 0}, {"p": 0.8, "label": 0}]
    build_db(a, spec)
    build_db(b, [{**r, "label": 1} for r in spec])
    pages = []
    for path in (a, b):
        client = make_console(path)
        login(client)
        pages.append(re.sub(r'csrf_token" value="[^"]+', "", client.get("/queue").get_data(as_text=True)))
    assert pages[0] == pages[1]


def test_queries_cannot_read_the_label_table(db):
    assert not re.search(r"fraud_labels|is_fraud|is_flagged",
                         (ROOT / "src/shubha/console/queries.py").read_text().split(
                             'FORBIDDEN_TABLES = ("fraud_labels",)')[1])
    with closing(queries.connect(db)) as conn:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("SELECT is_fraud FROM fraud_labels").fetchall()


# ---------- login, session, headers ----------

def test_everything_needs_login(db):
    client = make_console(db)
    for path in ("/", "/queue"):
        assert client.get(path).headers["Location"].endswith("/login")
    assert client.post("/queue/1/decision", data={"decision": "fraud"}).headers["Location"].endswith("/login")
    assert client.get("/login").status_code == 200
    assert client.get("/static/console.css").status_code == 200


def test_wrong_password_is_401_and_same_message(db):
    client = make_console(db)
    for bad in ("nope", "", PASSWORD + "x", PASSWORD.upper()):
        response = client.post("/login", data={"password": bad})
        assert response.status_code == 401 and "Wrong password." in response.get_data(as_text=True)
    assert client.get("/queue").status_code == 302


def test_login_makes_a_new_session_and_cookie_flags(db):
    client = make_console(db)
    with client.session_transaction() as s:
        s["csrf"] = "planted"
    response = login(client)
    with client.session_transaction() as s:
        assert s.get("csrf") != "planted" and s["user"] is True
    cookie = response.headers["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and "Expires=" in cookie
    secure = create_console(db, "http://127.0.0.1:1", KEY, SECRET, PASSWORD, login_delay=0).test_client()
    assert "Secure" in secure.post("/login", data={"password": PASSWORD},
                                   base_url="https://localhost").headers["Set-Cookie"]


def test_logout_needs_the_token_and_clears_the_session(db):
    client = make_console(db)
    login(client)
    client.post("/logout", data={"csrf_token": "wrong"})
    assert client.get("/queue").status_code == 200
    client.post("/logout", data={"csrf_token": token(client)})
    assert client.get("/queue").status_code == 302


def test_security_headers_on_every_kind_of_answer(db):
    client = make_console(db)
    for response in (client.get("/login"), client.get("/nope"), client.get("/queue"),
                     client.post("/login", data={"password": "x"}), client.get("/static/console.css")):
        h = response.headers
        assert "default-src 'none'" in h["Content-Security-Policy"] and h["X-Content-Type-Options"] == "nosniff"
        assert h["X-Frame-Options"] == "DENY" and h["Referrer-Policy"] == "no-referrer"
    assert client.get("/queue").headers["Cache-Control"] == "no-store"


OWN_SCRIPT = re.compile(r'<script src="/static/[a-z]+\.js" defer></script>')   # the console's own local scripts


def strip_own_scripts(html):
    return OWN_SCRIPT.sub("", html)


FORBIDDEN_IN_TEMPLATES = (r"<script|<style|\sstyle=|\son[a-z]+=|javascript:|https?://|\|\s*safe\b|Markup\(|"
                          r"\{%\s*autoescape\s+(?:false|off)")
FORBIDDEN_IN_MODULES = r"\|\s*safe\b|Markup|render_template_string|javascript:|\bstyle\s*=\s*[\"']|<style|<script"


def test_templates_have_no_inline_script_style_or_external_url():
    paths = sorted((ROOT / "src/shubha/console/templates").rglob("*.html"))       # also sub-folders
    assert len(paths) >= 7
    for path in paths:
        text = path.read_text(encoding="utf-8")
        # the only scripts allowed are files served from this site: ui.js, queue.js, charts.js, live.js, review.js and
        # the chat panel's own script (chat.js), each loaded by src
        text = re.sub(r"<script src=\"\{\{ url_for\('static', filename='(?:ui|queue|charts|live|review|chat)\.js'\) "
                      r"\}\}\" defer></script>", "", text)
        assert not re.search(FORBIDDEN_IN_TEMPLATES, text, re.I), path.name


def test_console_modules_never_mark_text_as_safe_html():
    """No Markup(), |safe, template-from-string or inline script/style text in any console module. (Python
    modules may hold a local http address, e.g. the default API URL in settings.py, so http:// is not checked here.)"""
    paths = sorted((ROOT / "src/shubha/console").rglob("*.py"))
    assert len(paths) >= 8
    for path in paths:
        assert not re.search(FORBIDDEN_IN_MODULES, path.read_text(encoding="utf-8"), re.I), path.name


def test_console_static_files_have_no_external_address_or_import():
    for path in sorted((ROOT / "src/shubha/console/static").rglob("*")):
        if path.suffix in (".css", ".js"):
            assert not re.search(r"https?://|@import|javascript:|eval\(|document\.write",
                                 path.read_text(encoding="utf-8")), path.name


def test_errors_are_html_without_internals(db):
    client = make_console(db)
    login(client)
    for response in (client.get("/missing"), client.delete("/queue"), client.post("/login", data="x" * 20000)):
        text = response.get_data(as_text=True)
        assert response.mimetype == "text/html" and "Traceback" not in text and str(db) not in text
    assert client.post("/login", data="x" * 20000).status_code == 413


# ---------- decisions through a real API ----------

def decide(client, prediction_id, decision="fraud", version="nb-t1", tok=None):
    return client.post(f"/queue/{prediction_id}/decision",
                       data={"decision": decision, "version": version, "csrf_token": tok or token(client)})


def test_a_decision_is_saved_by_the_api_and_leaves_the_queue(db):
    with LiveApi(db) as api:
        client = make_console(db, api.url)
        login(client)
        response = decide(client, 2, "fraud")
        assert response.status_code == 302 and "version=nb-t1" in response.headers["Location"]
        page = client.get(response.headers["Location"]).get_data(as_text=True)
        assert "Decision saved." in page and "CHIGH" not in page and "2 open alerts" in page
        row = [r for r in rows(db) if r[0] == 2][0]
        assert row[1] == "fraud" and row[2]


def test_a_second_decision_on_the_same_alert_changes_nothing(db):
    with LiveApi(db) as api:
        client = make_console(db, api.url)
        login(client)
        decide(client, 2, "fraud")
        before = rows(db)
        assert decide(client, 2, "legitimate").status_code == 404      # not in the queue any more: no API call
        assert rows(db) == before


def test_the_stored_model_version_is_not_changed_and_other_rows_stay_open(db):
    with LiveApi(db) as api:
        client = make_console(db, api.url)
        login(client)
        decide(client, 1, "legitimate")
        assert [r[1] for r in rows(db)] == ["legitimate", None, None, None, "fraud", None, None]


@pytest.mark.parametrize("prediction_id", [4, 5, 6, 7, 999, 1])
def test_alerts_that_are_not_in_the_queue_get_404_and_no_api_call(db, prediction_id):
    # 4 = NOT_FRAUD, 5 = already decided, 6 = other version, 7 = typed, 999 = unknown; 1 with the wrong version below
    calls = []

    class Spy:
        def open(self, request, timeout=None):
            calls.append(request.full_url)
            raise OSError("must not be called")

    client = make_console(db, opener=Spy())
    login(client)
    version = "nb-wrong" if prediction_id == 1 else "nb-t1"
    assert decide(client, prediction_id, version=version).status_code == 404
    assert calls == []


@pytest.mark.parametrize("path", ["/queue/0/decision", "/queue/-1/decision", "/queue/99999999999999999999/decision",
                                  "/queue/abc/decision"])
def test_bad_prediction_ids_are_404(db, path):
    client = make_console(db)
    login(client)
    assert client.post(path, data={"decision": "fraud", "version": "nb-t1",
                                   "csrf_token": token(client)}).status_code == 404


def test_csrf_and_input_checks_make_no_api_call(db):
    class Spy:
        def open(self, request, timeout=None):
            raise AssertionError("the API must not be called")

    client = make_console(db, opener=Spy())
    login(client)
    good = token(client)
    other = make_console(db)
    login(other)
    cases = [dict(decision="fraud", version="nb-t1"),                              # no token
             dict(decision="fraud", version="nb-t1", csrf_token="wrong"),
             dict(decision="fraud", version="nb-t1", csrf_token=token(other)),     # another session's token
             dict(decision="maybe", version="nb-t1", csrf_token=good),
             dict(decision="", version="nb-t1", csrf_token=good),
             dict(decision="fraud", version="bad version", csrf_token=good),
             dict(decision="fraud", csrf_token=good)]
    for data in cases:
        assert client.post("/queue/2/decision", data=data).status_code == 400
    assert client.get("/queue/2/decision").status_code == 405
    assert rows(db)[1][1] is None


def test_token_does_not_survive_logout(db):
    client = make_console(db)
    login(client)
    old = token(client)
    client.post("/logout", data={"csrf_token": old})
    login(client)
    assert decide(client, 2, tok=old).status_code == 400


def test_hostile_referer_and_next_are_ignored(db):
    with LiveApi(db) as api:
        client = make_console(db, api.url)
        login(client)
        response = client.post("/queue/2/decision", headers={"Referer": "https://evil.example/x"},
                               data={"decision": "fraud", "version": "nb-t1", "next": "https://evil.example",
                                     "csrf_token": token(client)})
        assert response.headers["Location"] == "/queue?version=nb-t1"


def test_api_problems_give_a_fixed_message_and_leave_the_row(db):
    class Fake:
        def __init__(self, status=None, body=b"{}", error=None):
            self.status, self.body, self.error = status, body, error

        def open(self, request, timeout=None):
            if self.error:
                raise self.error
            import io
            import urllib.error
            raise urllib.error.HTTPError(request.full_url, self.status, "x", {}, io.BytesIO(self.body))

    for fake in (Fake(error=OSError("boom " + KEY)), Fake(401, b'{"error":"Unauthorized"}'),
                 Fake(500, b'{"error":"secret detail"}'), Fake(200, b"not json"), Fake(502, b"x" * 100000)):
        client = make_console(db, opener=fake)
        login(client)
        response = decide(client, 2)
        page = client.get(response.headers["Location"]).get_data(as_text=True)
        assert "The decision could not be saved" in page
        assert KEY not in page and "secret detail" not in page and "boom" not in page
        assert rows(db)[1][1] is None


def test_the_api_key_is_sent_but_never_shown(db):
    seen = {}

    class Fake:
        def open(self, request, timeout=None):
            seen.update(auth=request.get_header("Authorization"), url=request.full_url,
                        body=json.loads(request.data))
            raise OSError("stop")

    client = make_console(db, "http://127.0.0.1:5000", opener=Fake())
    login(client)
    decide(client, 2, "legitimate")
    assert seen == {"auth": "Bearer " + KEY, "url": "http://127.0.0.1:5000/decisions",
                    "body": {"prediction_id": 2, "decision": "legitimate"}}
    assert KEY not in client.get("/queue").get_data(as_text=True)


# ---------- database trouble, read-only, layers ----------

def test_a_locked_database_gives_a_friendly_503(db):
    client = make_console(db)
    login(client)
    writer = sqlite3.connect(db, timeout=0.1)
    writer.execute("BEGIN EXCLUSIVE")
    try:
        queries.TIMEOUT_SECONDS, saved = 0.2, queries.TIMEOUT_SECONDS
        response = client.get("/queue")
    finally:
        queries.TIMEOUT_SECONDS = saved
        writer.rollback()
        writer.close()
    assert response.status_code == 503 and "Traceback" not in response.get_data(as_text=True)


def test_a_file_that_is_not_a_database_is_a_friendly_error(tmp_path):
    path = tmp_path / "junk.db"
    path.write_bytes(b"this is not sqlite" * 100)
    client = make_console(path)
    login(client)
    response = client.get("/queue")
    assert response.status_code == 503 and str(path) not in response.get_data(as_text=True)


def test_pages_never_write_to_the_database(db):
    before = db.read_bytes()
    client = make_console(db)
    login(client)
    for path in ("/queue", "/queue?version=nb-old", "/", "/missing"):
        client.get(path)
    assert db.read_bytes() == before


def test_an_unexpected_error_is_a_generic_500(db, monkeypatch):
    monkeypatch.setattr(queries, "alerts", lambda *a, **k: 1 / 0)
    client = make_console(db)
    login(client)
    response = client.get("/queue")
    assert response.status_code == 500 and "ZeroDivision" not in response.get_data(as_text=True)


def test_console_package_does_not_import_the_model_or_the_api_app():
    forbidden = ("shubha.ai", "shubha.web")
    paths = sorted((ROOT / "src/shubha/console").rglob("*.py"))      # also files in sub-packages
    assert len(paths) >= 8
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):       # also `from shubha import ai`
                names = [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
            else:
                names = []
            assert not any(n == f or n.startswith(f + ".") for n in names for f in forbidden), (path.name, names)


RUNTIME_SCRIPT = """
import os, re, sys
import shubha.console.wsgi as wsgi
client = wsgi.app.test_client()
client.post("/login", data={"password": os.environ["SHUBHA_CONSOLE_PASSWORD"]})
for path in ("/queue", "/dashboard", "/try", "/try?example=normal"):
    assert client.get(path).status_code == 200, path
token = re.search(r'name="csrf_token" value="([^"]+)"', client.get("/try").get_data(as_text=True)).group(1)
client.post("/try", data={"csrf_token": token, "type": "TRANSFER", "amount": "5", "sender_before": "5",
                          "receiver_before": "0"})   # the API is not running: a fixed sentence, still no model
bad = sorted(m for m in sys.modules if m in ("shubha.ai", "shubha.web") or m.startswith(("shubha.ai.", "shubha.web.")))
print("BAD:" + ",".join(bad))
"""


def test_running_console_never_loads_the_model_or_the_api_app(db):
    """A real start (wsgi.py, then every page including a Try submit) in a fresh process loads no shubha.ai/web."""
    import os
    import subprocess
    import sys

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "SHUBHA_DB": str(db), "SHUBHA_API_KEY": KEY,
           "SHUBHA_CONSOLE_SECRET": SECRET, "SHUBHA_CONSOLE_PASSWORD": PASSWORD,
           "SHUBHA_CONSOLE_INSECURE_COOKIE": "1", "SHUBHA_API_URL": "http://127.0.0.1:1"}
    done = subprocess.run([sys.executable, "-c", RUNTIME_SCRIPT], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "BAD:", done.stdout


# ---------- settings ----------

def good_env(db):
    return {"SHUBHA_DB": str(db), "SHUBHA_API_KEY": KEY, "SHUBHA_CONSOLE_SECRET": SECRET,
            "SHUBHA_CONSOLE_PASSWORD": PASSWORD}


def test_good_settings(db):
    s = load_settings(good_env(db))
    assert s["api_url"] == "http://127.0.0.1:5000" and s["secure_cookie"] is True
    assert load_settings({**good_env(db), "SHUBHA_CONSOLE_INSECURE_COOKIE": "1"})["secure_cookie"] is False


@pytest.mark.parametrize("change", [
    {"SHUBHA_DB": ""}, {"SHUBHA_DB": "/no/such/file.db"}, {"SHUBHA_API_KEY": ""}, {"SHUBHA_API_KEY": "short"},
    {"SHUBHA_CONSOLE_SECRET": "short"}, {"SHUBHA_CONSOLE_PASSWORD": "short"},
    {"SHUBHA_CONSOLE_PASSWORD": KEY}, {"SHUBHA_API_KEY": SECRET}, {"SHUBHA_API_URL": "file:///etc/passwd"},
    {"SHUBHA_API_URL": "ftp://x"}, {"SHUBHA_API_URL": "http://user:pw@127.0.0.1:5000"},
    {"SHUBHA_API_URL": "http://example.com:5000"},
])
def test_bad_settings_are_refused_without_leaking_secrets(db, change):
    env = {**good_env(db), **change}
    with pytest.raises(ConfigError) as error:
        load_settings(env)
    assert KEY not in str(error.value) and SECRET not in str(error.value) and PASSWORD not in str(error.value)


def test_database_without_the_tables_or_junk_is_refused(tmp_path):
    empty = tmp_path / "empty.db"
    sqlite3.connect(empty).close()
    junk = tmp_path / "junk.db"
    junk.write_bytes(b"junk" * 1000)
    for path in (empty, junk):
        with pytest.raises(ConfigError):
            load_settings(good_env(path))
    assert list(tmp_path.glob("*")) and not (tmp_path / "x").exists()


def test_remote_api_needs_the_explicit_switch(db):
    env = {**good_env(db), "SHUBHA_API_URL": "https://api.example.com"}
    assert load_settings(env)["api_url"] == "https://api.example.com"
    with pytest.raises(ConfigError) as error:
        load_settings({**good_env(db), "SHUBHA_API_URL": "http://api.example.com"})
    assert "SHUBHA_CONSOLE_ALLOW_REMOTE_API=1" in str(error.value) and "--" not in str(error.value)
    assert load_settings({**good_env(db), "SHUBHA_API_URL": "http://api.example.com",
                          "SHUBHA_CONSOLE_ALLOW_REMOTE_API": "1"})["api_url"] == "http://api.example.com"


def test_create_console_refuses_empty_values(db):
    for args in (("", KEY, SECRET, PASSWORD), ("http://x", "", SECRET, PASSWORD), ("http://x", KEY, "", PASSWORD),
                 ("http://x", KEY, SECRET, "")):
        with pytest.raises(ValueError):
            create_console(db, *args)
