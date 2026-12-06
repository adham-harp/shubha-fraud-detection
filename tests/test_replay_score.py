"""shubha.replay_score: scores stored console-range rows through the real API over HTTP."""

import json
import socket
import sqlite3
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pytest
from werkzeug.serving import make_server

from shubha.db.load import load_csv
from shubha.replay_score import main
from shubha.web.app import create_app
from shubha.web.settings import app_from_env

ROOT = Path(__file__).resolve().parents[1]
MODEL = str(ROOT / "models" / "nb_v2.json")
KEY = "test-key-0123456789abcdef"
COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
           "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]
# all five transaction types, a zero-balance row and two rows in step 1
ROWS = [
    [1, "TRANSFER", 181.0, "C1", 181.0, 0.0, "C2", 0.0, 0.0, 1, 0],
    [1, "CASH_OUT", 50.0, "C3", 500.0, 450.0, "C4", 10.0, 60.0, 0, 0],
    [2, "PAYMENT", 9.5, "C5", 100.0, 90.5, "M6", 0.0, 0.0, 0, 0],
    [2, "CASH_IN", 70.0, "C7", 0.0, 70.0, "C8", 5.0, 0.0, 0, 0],
    [2, "DEBIT", 20.0, "C9", 0.0, 0.0, "C10", 0.0, 20.0, 0, 0],
    [2, "TRANSFER", 300.0, "C11", 300.0, 0.0, "C12", 0.0, 0.0, 1, 0],
]


class FakeModel:
    """Same members the API needs from a model (see web/app.py)."""

    model_name = "fake"
    threshold = 0.5

    def __init__(self, version="fake-v1", fail=False, on_call=None):
        self.model_version, self.fail, self.on_call, self.calls = version, fail, on_call, 0

    def score_transaction(self, tx):
        self.calls += 1
        if self.on_call:
            self.on_call(self.calls)
        if self.fail:
            raise RuntimeError("secret internal detail")
        return 0.7, ["Model: fake"]


class Served:
    """A werkzeug server running a Flask app on a free local port in a daemon thread."""

    def __init__(self, app):
        self.server = make_server("127.0.0.1", 0, app, threaded=True)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


def make_db(path, rows=ROWS):
    csv = path.with_suffix(".csv")
    pd.DataFrame(rows, columns=COLUMNS).to_csv(csv, index=False)
    load_csv(csv, path)
    return path


def real_app(db):
    return app_from_env({"SHUBHA_DB": str(db), "SHUBHA_MODEL": MODEL, "SHUBHA_API_KEY": KEY})


@pytest.fixture
def serve():
    started = []

    def start(app):
        served = Served(app)
        started.append(served)
        return served

    yield start
    for served in started:
        try:
            served.stop()
        except Exception:
            pass


@pytest.fixture
def db(tmp_path):
    return make_db(tmp_path / "console.db")


@pytest.fixture
def api(db, serve):
    return serve(real_app(db))


@pytest.fixture(autouse=True)
def key_env(monkeypatch):
    monkeypatch.setenv("SHUBHA_API_KEY", KEY)


def cli(capsys, db, url, steps="1-2", version="nb-v2", extra=()):
    """Run the tool; returns (exit code, stdout, stderr). The key must never be printed."""
    code = main(["--db", str(db), "--api-url", url, f"--model-version={version}", f"--steps={steps}", *extra])
    captured = capsys.readouterr()
    assert KEY not in captured.out + captured.err
    assert "Traceback" not in captured.err
    return code, captured.out, captured.err


def query(db, sql, params=()):
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(sql, params).fetchall()


def number(out, label):
    for line in out.splitlines():
        if line.startswith(label + ":"):
            return int(line.split(":")[1].split()[0])
    raise AssertionError(f"{label} not printed")


class Stub(ThreadingHTTPServer):
    """A tiny non-Flask server: /health answers 200; /score answers what the test says. Records every request."""

    def __init__(self, score_status=200, score_body=b"{}", location=None):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _answer(self):
                self.server.records.append((self.command, self.path, dict(self.headers)))
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                if self.path == "/health":
                    status, body = 200, b'{"status": "ok"}'
                else:
                    status, body = self.server.score_status, self.server.score_body
                self.send_response(status)
                if status in (301, 302) and self.server.location:
                    self.send_header("Location", self.server.location)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = _answer

        super().__init__(("127.0.0.1", 0), Handler)
        self.records, self.score_status, self.score_body, self.location = [], score_status, score_body, location
        self.url = f"http://127.0.0.1:{self.server_port}"
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def stop(self):
        self.shutdown()
        self.server_close()


@pytest.fixture
def stub():
    made = []

    def start(**kwargs):
        made.append(Stub(**kwargs))
        return made[-1]

    yield start
    for s in made:
        s.stop()


def test_scores_two_rows_in_one_step_and_links_them(db, api, capsys):
    code, out, _ = cli(capsys, db, api.url, steps="1")
    assert code == 0
    assert number(out, "scored") == 2 and number(out, "skipped (already scored with this model version)") == 0
    rows = query(db, "SELECT transaction_id, model_version, analyst_decision FROM predictions_log ORDER BY 1")
    assert rows == [(1, "nb-v2", None), (2, "nb-v2", None)]


def test_all_types_and_zero_balance_rows_are_accepted(db, api, capsys):
    code, out, _ = cli(capsys, db, api.url)
    assert code == 0 and number(out, "scored") == len(ROWS)
    assert len(query(db, "SELECT 1 FROM predictions_log WHERE transaction_id IS NOT NULL")) == len(ROWS)


def test_second_run_skips_and_other_version_scores_again(db, api, serve, capsys):
    cli(capsys, db, api.url)
    code, out, _ = cli(capsys, db, api.url)
    assert code == 0 and number(out, "scored") == 0
    assert number(out, "skipped (already scored with this model version)") == len(ROWS)
    assert query(db, "SELECT COUNT(*) FROM predictions_log") == [(len(ROWS),)]
    other = serve(create_app(db, FakeModel("fake-v1"), api_key=KEY))
    code, out, _ = cli(capsys, db, other.url, version="fake-v1")
    assert code == 0 and number(out, "scored") == len(ROWS)
    assert query(db, "SELECT COUNT(*) FROM predictions_log") == [(2 * len(ROWS),)]


def test_version_mismatch_aborts_after_one_row(db, api, capsys):
    code, out, err = cli(capsys, db, api.url, version="nb-v9")
    assert code == 1
    assert "One row was logged" in err
    assert query(db, "SELECT COUNT(*) FROM predictions_log") == [(1,)]
    assert number(out, "scored") == 0


@pytest.mark.parametrize("steps", ["0", "251", "1-251", "24-1", "1-", "-3", "a-b", "1 - 5", "1-2-3", "", "1e2",
                                   "99999999999999999999", "0001-2", "１-2"])
def test_bad_steps_exit_2_and_send_nothing(db, stub, capsys, steps):
    server = stub()
    code, _, _ = cli(capsys, db, server.url, steps=steps)
    assert code == 2 and server.records == []


@pytest.mark.parametrize("steps", ["5", "1-24"])
def test_good_steps_are_accepted(db, api, capsys, steps):
    assert cli(capsys, db, api.url, steps=steps)[0] == 0


def test_bad_model_version_exit_2(db, api, capsys):
    assert cli(capsys, db, api.url, version="x" * 101)[0] == 2
    assert cli(capsys, db, api.url, version=" ")[0] == 2


def test_missing_key_exit_2(db, stub, monkeypatch, capsys):
    monkeypatch.delenv("SHUBHA_API_KEY")
    server = stub()
    assert cli(capsys, db, server.url)[0] == 2 and server.records == []


def test_wrong_key_stops_with_401_and_key_not_printed(db, api, monkeypatch, capsys):
    monkeypatch.setenv("SHUBHA_API_KEY", "wrong-key-0123456789abcdef")
    code, out, err = cli(capsys, db, api.url)
    assert code == 1 and "401" in err
    assert "wrong-key-0123456789abcdef" not in out + err
    assert query(db, "SELECT COUNT(*) FROM predictions_log") == [(0,)]


def test_api_down_at_start_exit_2(db, capsys):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    code, _, err = cli(capsys, db, f"http://127.0.0.1:{port}")
    assert code == 2 and "not reachable" in err


def test_api_stopped_mid_run_then_rerun_resumes(db, serve, capsys):
    holder = {}

    def stop_after_two(calls):
        if calls == 2:
            stopper = threading.Thread(target=holder["server"].server.shutdown)
            stopper.start()
            stopper.join(5)
            holder["server"].server.server_close()

    model = FakeModel("fake-v1", on_call=stop_after_two)
    holder["server"] = serve(create_app(db, model, api_key=KEY))
    code, out, err = cli(capsys, db, holder["server"].url, version="fake-v1")
    assert code == 1 and "Stopped" in err
    assert number(out, "scored") == 2
    assert query(db, "SELECT COUNT(*) FROM predictions_log") == [(2,)]
    resumed = serve(create_app(db, FakeModel("fake-v1"), api_key=KEY))
    code, out, _ = cli(capsys, db, resumed.url, version="fake-v1")
    assert code == 0 and number(out, "scored") == len(ROWS) - 2
    ids = [r[0] for r in query(db, "SELECT transaction_id FROM predictions_log ORDER BY 1")]
    assert ids == list(range(1, len(ROWS) + 1))


def test_api_on_a_different_database_stops_with_hint(tmp_path, db, serve, capsys):
    other_rows = [list(r) for r in ROWS]
    other_rows[0][2] = 999.0  # a different amount for transaction 1
    other = make_db(tmp_path / "other.db", other_rows)
    server = serve(real_app(other))
    code, _, err = cli(capsys, db, server.url)
    assert code == 1 and "SHUBHA_DB" in err and "400" in err
    assert query(other, "SELECT COUNT(*) FROM predictions_log") == [(0,)]


def test_failing_model_gives_500_and_stops_without_leaking(db, serve, capsys):
    server = serve(create_app(db, FakeModel("fake-v1", fail=True), api_key=KEY))
    code, out, err = cli(capsys, db, server.url, version="fake-v1")
    assert code == 1 and "500" in err
    assert "secret internal detail" not in out + err
    assert number(out, "scored") == 0


def test_redirect_is_not_followed_and_key_not_forwarded(db, stub, capsys):
    target = stub()
    first = stub(score_status=302, location=target.url + "/elsewhere")
    code, _, err = cli(capsys, db, first.url)
    assert code == 1 and "302" in err
    assert all(path == "/health" for _, path, _ in target.records) and target.records == []
    assert not any("Authorization" in h for _, _, h in target.records)


def test_proxy_variables_are_ignored(db, api, stub, monkeypatch, capsys):
    proxy = stub()
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, proxy.url)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    code, _, _ = cli(capsys, db, api.url)
    assert code == 0 and proxy.records == []


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://127.0.0.1/", "http://user:pw@127.0.0.1:5000",
                                 "http://example.com:5000", "127.0.0.1:5000", "http://", "http://127.0.0.1:99999"])
def test_unsafe_urls_are_refused(db, capsys, url):
    code, out, err = cli(capsys, db, url)
    assert code == 2 and "pw" not in out + err.replace("--api-url", "")


def test_remote_http_needs_allow_remote(db, capsys):
    assert cli(capsys, db, "http://example.invalid:5000")[0] == 2
    # with the flag the address is accepted; the host does not exist, so the health check fails (still exit 2)
    code, _, err = cli(capsys, db, "http://example.invalid:5000", extra=["--allow-remote"])
    assert code == 2 and "not reachable" in err and "clear text" not in err


def test_non_json_answer_stops(db, stub, capsys):
    server = stub(score_body=b"<html>oops</html>")
    code, _, err = cli(capsys, db, server.url)
    assert code == 1 and "not JSON" in err


def test_oversized_answer_stops(db, stub, capsys):
    server = stub(score_body=b'{"error": "' + b"x" * 70000 + b'"}')
    code, _, err = cli(capsys, db, server.url)
    assert code == 1 and "too large" in err


def test_error_sentence_is_truncated_and_cleaned(db, stub, capsys):
    server = stub(score_status=500, score_body=json.dumps({"error": "bad\x1b[31m" + "y" * 500}).encode())
    code, _, err = cli(capsys, db, server.url)
    assert code == 1 and "\x1b" not in err and len(err) < 600


def test_held_out_rows_are_never_sent(tmp_path, serve, capsys):
    rows = ROWS[:2] + [[251] + ROWS[0][1:], [743] + ROWS[1][1:]]
    db = make_db(tmp_path / "bad.db", rows)
    server = serve(real_app(db))
    code, _, err = cli(capsys, db, server.url, steps="1-250")
    assert code == 1 and "held-out" in err
    assert query(db, "SELECT COUNT(*) FROM predictions_log") == [(0,)]


def test_tables_other_than_predictions_log_are_unchanged(db, api, capsys):
    tables = ("transactions", "fraud_labels", "accounts", "transaction_types")
    before = [query(db, f"SELECT * FROM {t} ORDER BY 1") for t in tables]
    assert cli(capsys, db, api.url)[0] == 0
    assert [query(db, f"SELECT * FROM {t} ORDER BY 1") for t in tables] == before


def test_wrong_db_path_is_not_created(tmp_path, stub, capsys):
    server = stub()
    missing = tmp_path / "nothing.db"
    code, _, err = cli(capsys, missing, server.url)
    assert code == 2 and not missing.exists() and server.records == []


def test_printed_counts_equal_predictions_log(db, api, capsys):
    code, out, _ = cli(capsys, db, api.url)
    assert code == 0
    for verdict in ("FRAUD", "NOT_FRAUD"):
        stored = query(db, "SELECT COUNT(*) FROM predictions_log WHERE verdict = ?", (verdict,))[0][0]
        assert number(out, verdict) == stored
    assert number(out, "FRAUD") + number(out, "NOT_FRAUD") == number(out, "scored")
    assert number(out, "fraud labels among scored rows") == 2
    assert "Warning: fewer than 10 fraud labels" in out
