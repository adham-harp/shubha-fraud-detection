"""The smoke-test command against a real API served over HTTP in a background thread."""

import http.server
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest
from werkzeug.serving import make_server

from shubha.db.load import load_csv
from shubha.web import smoke
from shubha.web.settings import app_from_env

KEY = "smoke-key-0123456789"
MODEL = Path(__file__).resolve().parents[1] / "models" / "nb_v3.json"


@pytest.fixture
def loaded_db(tmp_path):
    csv = tmp_path / "sample.csv"
    pd.DataFrame([
        {"step": 1, "type": "PAYMENT", "amount": 9839.64, "nameOrig": "C100", "oldbalanceOrg": 170136.0,
         "newbalanceOrig": 160296.36, "nameDest": "M200", "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
         "isFraud": 0, "isFlaggedFraud": 0},
        {"step": 2, "type": "TRANSFER", "amount": 181.0, "nameOrig": "C300", "oldbalanceOrg": 181.0,
         "newbalanceOrig": 0.0, "nameDest": "C400", "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
         "isFraud": 1, "isFlaggedFraud": 0},
    ]).to_csv(csv, index=False)
    db = tmp_path / "smoke.db"
    load_csv(csv, db)
    return db


@pytest.fixture
def server(loaded_db):
    app = app_from_env({"SHUBHA_DB": str(loaded_db), "SHUBHA_MODEL": str(MODEL), "SHUBHA_API_KEY": KEY})
    httpd = make_server("127.0.0.1", 0, app, threaded=True)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    thread.join(timeout=5)


def test_every_scenario_passes_against_a_correct_api(server, loaded_db):
    results = smoke.run_scenarios(server, KEY, str(loaded_db))
    failed = [(name, detail) for name, passed, detail in results if not passed]
    assert failed == []
    assert len(results) == 17  # every scenario ran, including the decision and link ones


def test_scenarios_fail_when_the_key_is_wrong(server):
    results = smoke.run_scenarios(server, "not-the-right-key-123", None)
    assert any(not passed for _, passed, _ in results)


def test_the_command_never_reads_the_key_from_the_command_line(monkeypatch, capsys):
    monkeypatch.delenv("SHUBHA_API_KEY", raising=False)
    assert smoke.main(["--url", "http://127.0.0.1:9"]) == 2
    assert "SHUBHA_API_KEY" in capsys.readouterr().err


def test_an_unreachable_api_is_reported_not_crashed(monkeypatch, capsys):
    monkeypatch.setenv("SHUBHA_API_KEY", KEY)
    assert smoke.main(["--url", "http://127.0.0.1:9"]) == 2
    assert "Could not reach" in capsys.readouterr().err


def test_main_returns_0_and_prints_a_table_when_all_pass(server, loaded_db, monkeypatch, capsys):
    monkeypatch.setenv("SHUBHA_API_KEY", KEY)
    assert smoke.main(["--url", server, "--db", str(loaded_db)]) == 0
    out = capsys.readouterr().out
    assert "FAIL" not in out and "0 failed" in out


def test_the_db_is_only_read_by_the_link_lookup(loaded_db):
    with closing(sqlite3.connect(loaded_db)) as conn:
        before = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    transaction_id, stored, max_id = smoke.first_stored_transaction(loaded_db)
    assert transaction_id == 1 and max_id == 2 and stored["type"] == "PAYMENT"
    with closing(sqlite3.connect(loaded_db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == before


def _serve(app):
    httpd = make_server("127.0.0.1", 0, app, threaded=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def test_scenarios_fail_against_an_api_without_auth(loaded_db):
    from shubha.ai.naive_bayes import NaiveBayes
    from shubha.web.app import create_app
    from shubha.web.scorer import ScoringModel

    classifier = NaiveBayes.load(MODEL)
    model = ScoringModel(classifier, classifier.threshold)  # 0.9, saved inside nb_v3.json
    httpd = _serve(create_app(loaded_db, model))  # no api_key: the 401 scenarios must FAIL
    try:
        results = dict((name, passed) for name, passed, _ in smoke.run_scenarios(
            f"http://127.0.0.1:{httpd.server_port}", KEY, None))
    finally:
        httpd.shutdown()
    assert results["POST /score without a key is 401"] is False
    assert results["POST /decisions without a key is 401"] is False


def test_scenarios_fail_against_a_model_that_never_flags(loaded_db):
    from shubha.web.app import create_app

    class Never:
        model_name, model_version, threshold = "never", "never-0", 0.5

        def score_transaction(self, tx):
            return 0.0, []

    httpd = _serve(create_app(loaded_db, Never(), api_key=KEY))
    try:
        results = dict((name, passed) for name, passed, _ in smoke.run_scenarios(
            f"http://127.0.0.1:{httpd.server_port}", KEY, None))
    finally:
        httpd.shutdown()
    assert results["  ... and flagged as FRAUD with reasons"] is False


class _Recorder(http.server.BaseHTTPRequestHandler):
    seen = []

    def _answer(self):
        type(self).seen.append((self.command, self.path, self.headers.get("Authorization")))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"status": "ok"}')

    do_GET = do_POST = _answer

    def log_message(self, *args):
        pass


def _start(handler):
    httpd = http.server.HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def test_a_redirect_is_not_followed_and_the_key_is_not_forwarded():
    _Recorder.seen = []
    sink = _start(_Recorder)

    class Redirect(http.server.BaseHTTPRequestHandler):
        def _answer(self):
            # read the request body first: closing a socket with unread data makes Windows reset the connection
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{sink.server_port}/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST = _answer

        def log_message(self, *args):
            pass

    source = _start(Redirect)
    try:
        status, _ = smoke.call(f"http://127.0.0.1:{source.server_port}", "POST", "/score", {"a": 1}, key=KEY)
    finally:
        source.shutdown()
        sink.shutdown()
    assert status == 302
    assert _Recorder.seen == []


def test_a_proxy_in_the_environment_is_ignored(server, loaded_db, monkeypatch):
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")  # nothing listens there
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    results = smoke.run_scenarios(server, KEY, str(loaded_db))
    assert [name for name, passed, _ in results if not passed] == []
    # urllib caches its default opener, so also pin how the smoke opener is built: ProxyHandler({}) registers
    # no proxy handler at all, while the default opener registers one that reads the environment
    assert not any(isinstance(h, smoke.urllib.request.ProxyHandler) for h in smoke._OPENER.handlers)
    assert any(isinstance(h, smoke.urllib.request.ProxyHandler)
               for h in smoke.urllib.request.build_opener().handlers) or not smoke.urllib.request.getproxies()


def test_a_mistyped_db_stops_before_any_request(server, loaded_db, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SHUBHA_API_KEY", KEY)
    assert smoke.main(["--url", server, "--db", str(tmp_path / "typo.db")]) == 2
    assert "--db" in capsys.readouterr().err
    with closing(sqlite3.connect(loaded_db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM predictions_log").fetchone()[0] == 0
    assert not (tmp_path / "typo.db").exists()


def test_a_port_that_does_not_speak_http_is_reported_not_crashed(monkeypatch, capsys):
    import socket

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    def garbage():
        conn, _ = listener.accept()
        conn.recv(65536)
        conn.sendall(b"NOT HTTP AT ALL\r\n\r\n")
        conn.close()

    threading.Thread(target=garbage, daemon=True).start()
    monkeypatch.setenv("SHUBHA_API_KEY", KEY)
    try:
        assert smoke.main(["--url", f"http://127.0.0.1:{listener.getsockname()[1]}"]) == 2
    finally:
        listener.close()
    assert "Could not reach" in capsys.readouterr().err
