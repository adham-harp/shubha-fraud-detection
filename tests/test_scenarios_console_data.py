"""Scenario tests for task B2: console_range (steps 1-250 only) and replay_score (scoring through the API).

They go beyond tests/test_console_range.py and tests/test_replay_score.py: a full pipeline, hostile CSV
inputs, hostile API answers, odd paths and cross-cutting invariants. Nothing here reads data/ or a real
database; everything lives in tmp_path.
"""

import json
import logging
import random
import socket
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pytest
from werkzeug.serving import make_server

from shubha import console_range, replay_score
from shubha.console_range import main as range_main
from shubha.db.load import load_csv
from shubha.replay_score import main as score_main
from shubha.web.app import create_app
from shubha.web.settings import app_from_env

ROOT = Path(__file__).resolve().parents[1]
MODEL = str(ROOT / "models" / "nb_v3.json")
KEY = "scenario-key-0123456789abcdef"
COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
           "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]
HEADER = ",".join(COLUMNS)
TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
SKIPPED = "skipped (already scored with this model version)"


# ---------------------------------------------------------------- helpers

def make_rows(steps, per_step=2, fraud_every=7):
    """Rows for the given steps: all five types; fraud (account emptied) only in TRANSFER / CASH_OUT."""
    rows, n = [], 0
    for step in steps:
        for k in range(per_step):
            n += 1
            kind = TYPES[(step + k) % 5]
            fraud = 1 if (kind in ("TRANSFER", "CASH_OUT") and step % fraud_every == 0) else 0
            amount = 1000.0 + n
            if fraud:
                rows.append([step, kind, amount, f"C{n}", amount, 0.0, f"C9{n}", 0.0, 0.0, 1, 0])
            else:
                dest = f"M9{n}" if kind == "PAYMENT" else f"C9{n}"
                rows.append([step, kind, amount, f"C{n}", amount + 500.0, 500.0, dest, 0.0, 0.0, 0, 0])
    return rows


def write_csv(path, rows, columns=COLUMNS):
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    return path


def make_db(path, rows):
    csv = Path(str(path) + ".src.csv")
    write_csv(csv, rows)
    load_csv(csv, path)
    return path


def tiny_db(tmp_path, steps=(1, 2), name="console.db"):
    return make_db(tmp_path / name, make_rows(steps, per_step=2))


def query(db, sql, params=()):
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(sql, params).fetchall()


def snapshot(db):
    return [query(db, f"SELECT * FROM {t} ORDER BY 1")
            for t in ("transaction_types", "accounts", "transactions", "fraud_labels")]


def number(out, label):
    for line in out.splitlines():
        if line.startswith(label + ":"):
            return int(line.split(":")[1].split()[0].replace(",", ""))
    raise AssertionError(f"{label!r} not printed in {out!r}")


def posts(server):
    return [r for r in server.records if r[0] == "POST"]


class FakeModel:
    model_name = "fake"
    threshold = 0.5

    def __init__(self, version="fake-v1", on_call=None):
        self.model_version, self.on_call, self.calls, self.steps = version, on_call, 0, []

    def score_transaction(self, tx):
        self.calls += 1
        self.steps.append(tx["step"])
        if self.on_call:
            self.on_call(self)
        return 0.7, ["Model: fake"]


class Served:
    def __init__(self, app):
        self.server = make_server("127.0.0.1", 0, app, threaded=True)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


class Stub(ThreadingHTTPServer):
    """Non-Flask server. `score(body_bytes, headers) -> (status, bytes)`; `health` is a fixed tuple."""

    def __init__(self, score=None, health=(200, b'{"status": "ok"}'), health_delay=0.0):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _answer(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                outer.records.append((self.command, self.path, dict(self.headers), body))
                if self.path == "/health":
                    time.sleep(outer.health_delay)
                    status, data = outer.health
                else:
                    status, data = outer.score(body, self.headers)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _answer

        super().__init__(("127.0.0.1", 0), Handler)
        self.records, self.health, self.health_delay = [], health, health_delay
        self.score = score or (lambda body, headers: (200, b"{}"))
        self.url = f"http://127.0.0.1:{self.server_port}"
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def handle_error(self, request, client_address):
        pass  # a client that gave up (timeout test) must not print a traceback into a later test

    def stop(self):
        self.shutdown()
        self.server_close()


class RawServer:
    """A bare socket server: /health is answered properly, every other request gets `payload` as is."""

    def __init__(self, payload):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(5)
        self.url = f"http://127.0.0.1:{self.sock.getsockname()[1]}"
        self.payload = payload
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            try:
                data = conn.recv(65536)
                if data.startswith(b"GET /health"):
                    body = b'{"status": "ok"}'
                    conn.sendall(b"HTTP/1.0 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
                else:
                    conn.sendall(self.payload)
            except OSError:
                pass
            finally:
                conn.close()

    def stop(self):
        self.sock.close()


@pytest.fixture
def serve():
    started = []

    def start(app):
        started.append(Served(app))
        return started[-1]

    yield start
    for s in started:
        s.stop()


@pytest.fixture
def stub():
    made = []

    def start(**kwargs):
        made.append(Stub(**kwargs))
        return made[-1]

    yield start
    for s in made:
        s.stop()


@pytest.fixture
def raw():
    made = []

    def start(payload):
        made.append(RawServer(payload))
        return made[-1]

    yield start
    for s in made:
        s.stop()


@pytest.fixture(autouse=True)
def key_env(monkeypatch):
    monkeypatch.setenv("SHUBHA_API_KEY", KEY)


@pytest.fixture(autouse=True)
def quiet_werkzeug():
    """werkzeug's request log would write to a stderr stream that capsys has already closed (noise only)."""
    logger = logging.getLogger("werkzeug")
    old = logger.disabled
    logger.disabled = True
    yield
    logger.disabled = old


def score_cli(capsys, db, url, steps, version="nb-v3", extra=()):
    code = score_main(["--db", str(db), "--api-url", url, "--model-version", version, "--steps", steps, *extra])
    captured = capsys.readouterr()
    assert KEY not in captured.out + captured.err, "the API key was printed"
    assert "Traceback" not in captured.err
    return code, captured.out, captured.err


def range_cli(capsys, src, out):
    code = range_main(["--input", str(src), "--out", str(out)])
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    return code, captured.out, captured.err


def valid_answer(version="nb-v3", verdict="NOT_FRAUD"):
    return json.dumps({"prediction_id": 1, "probability": 0.1, "verdict": verdict, "reasons": [],
                       "model_version": version}).encode()


# ---------------------------------------------------------------- end to end

def test_end_to_end_pipeline_pieces_two_versions_and_decisions(tmp_path, serve, capsys):
    rows = make_rows(range(1, 261), per_step=2)
    random.Random(42).shuffle(rows)
    src = write_csv(tmp_path / "test_natural.csv", rows)
    out_csv = tmp_path / "console_range.csv"

    code, out, _ = range_cli(capsys, src, out_csv)
    assert code == 0
    in_range = [r for r in rows if r[0] <= 250]
    assert number(out, "rows read") == 520 and number(out, "rows kept (steps 1-250)") == 500
    assert number(out, "rows skipped") == 20
    assert number(out, "fraud rows kept") == sum(r[9] for r in in_range)
    kept = pd.read_csv(out_csv)
    assert kept["step"].between(1, 250).all() and len(kept) == 500

    db = tmp_path / "console.db"
    load_csv(out_csv, db)
    assert query(db, "SELECT MAX(step), MIN(step), COUNT(*) FROM transactions") == [(250, 1, 500)]
    before = snapshot(db)

    seen = {"real": [], "fake": []}

    def record(bucket):
        from flask import request

        def hook():
            if request.path == "/score":
                seen[bucket].append(request.get_json(silent=True))
        return hook

    real_app = app_from_env({"SHUBHA_DB": str(db), "SHUBHA_MODEL": MODEL, "SHUBHA_API_KEY": KEY})
    real_app.before_request(record("real"))
    fake_model = FakeModel("fake-v1")
    fake_app = create_app(db, fake_model, api_key=KEY)
    fake_app.before_request(record("fake"))
    real, fake = serve(real_app), serve(fake_app)

    scored = skipped = frauds = 0
    for steps in ("1-3", "4-10", "1-10"):
        code, out, _ = score_cli(capsys, db, real.url, steps)
        assert code == 0
        scored += number(out, "scored")
        skipped += number(out, SKIPPED)
        frauds += number(out, "FRAUD")
        assert number(out, "FRAUD") + number(out, "NOT_FRAUD") == number(out, "scored")
    assert (scored, skipped) == (20, 20)  # 1-3 and 4-10 scored 20 rows; 1-10 skipped all of them
    assert query(db, "SELECT COUNT(*) FROM predictions_log WHERE model_version='nb-v3'") == [(20,)]

    code, out, _ = score_cli(capsys, db, real.url, "1-250")
    assert code == 0 and number(out, "scored") == 480 and number(out, SKIPPED) == 20
    scored += number(out, "scored")
    frauds += number(out, "FRAUD")

    # exactly one prediction per transaction for nb-v3, all linked; printed counts equal the database
    assert query(db, "SELECT COUNT(*), COUNT(DISTINCT transaction_id), SUM(transaction_id IS NULL) "
                     "FROM predictions_log WHERE model_version='nb-v3'") == [(500, 500, 0)]
    assert scored == 500 and frauds > 0
    assert query(db,
                 "SELECT COUNT(*) FROM predictions_log WHERE verdict='FRAUD' AND model_version='nb-v3'") == [(frauds,)]

    # second model version: independent, again exactly once per transaction
    code, out, _ = score_cli(capsys, db, fake.url, "1-250", version="fake-v1")
    assert code == 0 and number(out, "scored") == 500
    code, out, _ = score_cli(capsys, db, fake.url, "1-250", version="fake-v1")
    assert code == 0 and number(out, "scored") == 0 and number(out, SKIPPED) == 500
    assert query(db, "SELECT model_version, COUNT(*), COUNT(DISTINCT transaction_id) FROM predictions_log "
                     "GROUP BY model_version ORDER BY 1") == [("fake-v1", 500, 500), ("nb-v3", 500, 500)]

    # nothing above step 250 reached the API or the database, and no label was sent
    for bucket in seen.values():
        assert bucket and all(isinstance(b, dict) and 1 <= b["step"] <= 250 for b in bucket)
        assert all("isFraud" not in b and "is_fraud" not in b for b in bucket)
    assert max(fake_model.steps) <= 250 and len(fake_model.steps) == 500
    assert query(db, "SELECT COUNT(*) FROM predictions_log p JOIN transactions t USING (transaction_id) "
                     "WHERE t.step > 250 OR t.step < 1") == [(0,)]
    assert snapshot(db) == before

    # the FRAUD rows can now get an analyst decision, once
    fraud_ids = [r[0] for r in query(db, "SELECT prediction_id FROM predictions_log "
                                          "WHERE verdict='FRAUD' AND model_version='nb-v3' ORDER BY 1")]

    def post(body):
        req = urllib.request.Request(real.url + "/decisions", data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status
        except urllib.error.HTTPError as exc:
            return exc.code

    for pid in fraud_ids[:5]:
        assert post({"prediction_id": pid, "decision": "fraud"}) == 200
    assert post({"prediction_id": fraud_ids[0], "decision": "legitimate"}) == 409
    assert query(db, "SELECT COUNT(*) FROM predictions_log WHERE analyst_decision='fraud'") == [(min(5, len(fraud_ids)),
        )]
    assert snapshot(db) == before


# ---------------------------------------------------------------- console_range: hostile inputs

def raw_csv(lines, eol="\n", bom=False, header=HEADER):
    text = eol.join([header] + list(lines)) + eol
    return (b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8")


def line(step, name="C1", fraud=0, kind="TRANSFER"):
    return f"{step},{kind},10.5,{name},20.0,9.5,C9,0.0,10.5,{fraud},0"


def run_raw(tmp_path, data, capsys):
    src = tmp_path / "test_natural.csv"
    src.write_bytes(data)
    out = tmp_path / "console_range.csv"
    code, so, se = range_cli(capsys, src, out)
    assert not out.with_name(out.name + ".part").exists()
    if code != 0:
        assert not out.exists()
    return code, out, so, se


def test_crlf_input(tmp_path, capsys):
    code, out, _, _ = run_raw(tmp_path, raw_csv([line(1), line(251), line(250, "C2")], eol="\r\n"), capsys)
    assert code == 0 and sorted(pd.read_csv(out)["step"]) == [1, 250]
    assert b"\r" not in out.read_bytes()


def test_utf8_bom_input_is_accepted_and_bom_not_leaked(tmp_path, capsys):
    code, out, _, _ = run_raw(tmp_path, raw_csv([line(1), line(300)], bom=True), capsys)
    assert code == 0
    assert not out.read_bytes().startswith(b"\xef\xbb\xbf")
    assert list(pd.read_csv(out).columns) == COLUMNS


def test_quoted_fields_with_commas_quotes_and_newlines_round_trip(tmp_path, capsys):
    tricky = ['"C1,2"', '"C ""x"" 3"', '"C\n4"', '"=SUM(A1)"', "C5é日"]
    lines = [f"{i + 1},TRANSFER,10.5,{n},20.0,9.5,C9,0.0,10.5,0,0" for i, n in enumerate(tricky)]
    code, out, _, _ = run_raw(tmp_path, raw_csv(lines + [line(251, "CX")]), capsys)
    assert code == 0
    kept = pd.read_csv(out, dtype=str, keep_default_na=False, encoding="utf-8")
    assert list(kept["nameOrig"]) == ["C1,2", 'C "x" 3', "C\n4", "=SUM(A1)", "C5é日"]


@pytest.mark.parametrize("text,kept", [
    ("1.0", True), (" 7", True), ("007", True), ("1e2", True), ("+5", True), ("250.0", True), ("250", True),
    ("-3", False), ("0", False), ("251", False), ("0.0", False), ("99999999999999999999", False), ("-1e300", False),
])
def test_odd_but_numeric_steps(tmp_path, capsys, text, kept):
    code, out, _, _ = run_raw(tmp_path, raw_csv([line(text, "CA"), line(5, "CB")]), capsys)
    assert code == 0
    names = list(pd.read_csv(out)["nameOrig"])
    assert ("CA" in names) is kept and "CB" in names
    if kept:  # whatever text was kept must still load into the console database and stay in range
        db = tmp_path / "c.db"
        load_csv(out, db)
        assert query(db, "SELECT COUNT(*) FROM transactions WHERE step BETWEEN 1 AND 250") == [(len(names),)]


@pytest.mark.parametrize("text", ["250.5", "0.5", "nan", "NaN", "inf", "-inf", "1e400", "abc", "", "0x10",
                                  '"1,5"', "12 34", "\u0663", "1_0"])
def test_non_integer_or_non_numeric_steps_fail_cleanly(tmp_path, capsys, text):
    code, out, _, _ = run_raw(tmp_path, raw_csv([line(text, "CA"), line(5, "CB")]), capsys)
    assert code == 1 and not out.exists()


def test_blank_lines_are_ignored(tmp_path, capsys):
    data = HEADER + "\n\n" + line(1) + "\n\n\n" + line(2, "C2") + "\n\n"
    code, out, _, _ = run_raw(tmp_path, data.encode(), capsys)
    assert code == 0 and len(pd.read_csv(out)) == 2


def test_shuffled_columns_keep_their_order_and_load(tmp_path, capsys):
    cols = list(reversed(COLUMNS))
    src = tmp_path / "test_natural.csv"
    pd.DataFrame(make_rows([1, 2, 251], per_step=1), columns=COLUMNS)[cols].to_csv(src, index=False)
    out = tmp_path / "console_range.csv"
    assert range_cli(capsys, src, out)[0] == 0
    assert list(pd.read_csv(out).columns) == cols
    db = tmp_path / "c.db"
    load_csv(out, db)
    assert query(db, "SELECT COUNT(*) FROM transactions") == [(2,)]


def test_duplicate_column_names_never_leak_held_out_rows(tmp_path, capsys):
    header = HEADER + ",step"
    code, out, _, _ = run_raw(tmp_path, raw_csv([line(1) + ",900", line(251, "C2") + ",1"], header=header), capsys)
    if code == 0:
        kept = pd.read_csv(out)
        assert kept["step"].between(1, 250).all() and "C2" not in set(kept["nameOrig"])


@pytest.mark.parametrize("bad", ["1,TRANSFER,10.5", "1,TRANSFER,10.5,C1,20.0,9.5,C9,0.0,10.5,0,0,1,2,3"])
def test_rows_with_wrong_field_counts_never_produce_a_bad_file(tmp_path, capsys, bad):
    code, out, _, _ = run_raw(tmp_path, raw_csv([line(2, "C2"), bad, line(3, "C3")]), capsys)
    if code == 0:  # tolerated: then nothing out of range may be written
        assert pd.read_csv(out)["step"].between(1, 250).all()


def test_invalid_utf8_is_refused_without_output(tmp_path, capsys):
    data = raw_csv([line(1)]) + b"2,TRANSFER,1,\xff\xfe,1,1,C,0,0,0,0\n"
    code, out, _, _ = run_raw(tmp_path, data, capsys)
    assert code in (1, 2) and not out.exists()


def test_only_console_rows_survive_in_a_large_chunked_file(tmp_path, capsys):
    n = 430_000  # more than two chunks of 200,000 rows
    frame = pd.DataFrame({
        "step": [(i * 7) % 743 + 1 for i in range(n)], "type": "TRANSFER", "amount": 1.5,
        "nameOrig": [f"C{i}" for i in range(n)], "oldbalanceOrg": 2.0, "newbalanceOrig": 0.0, "nameDest": "C0",
        "oldbalanceDest": 0.0, "newbalanceDest": 0.0, "isFraud": [1 if i % 997 == 0 else 0 for i in range(n)],
        "isFlaggedFraud": 0})
    src = tmp_path / "test_natural.csv"
    frame.to_csv(src, index=False)
    expected = frame[frame["step"] <= 250]
    out = tmp_path / "console_range.csv"
    code, so, _ = range_cli(capsys, src, out)
    assert code == 0
    assert number(so, "rows read") == n and number(so, "rows kept (steps 1-250)") == len(expected)
    assert number(so, "fraud rows kept") == int(expected["isFraud"].sum())
    got = pd.read_csv(out)
    assert len(got) == len(expected) and got["step"].between(1, 250).all()
    assert list(got["nameOrig"]) == list(expected["nameOrig"])  # order preserved across chunk borders
    assert out.read_bytes().count(b"step,type") == 1  # one header only


def test_small_chunks_do_not_lose_or_duplicate_rows(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(console_range, "CHUNKSIZE", 3)
    rows = make_rows(range(1, 40), per_step=1) + make_rows(range(251, 300), per_step=1)
    src = write_csv(tmp_path / "test_natural.csv", rows)
    out = tmp_path / "console_range.csv"
    assert range_cli(capsys, src, out)[0] == 0
    assert list(pd.read_csv(out)["step"]) == list(range(1, 40))


def test_path_with_spaces_and_unicode_for_console_range(tmp_path, capsys):
    folder = tmp_path / "my data éü 日本 #1"
    folder.mkdir()
    src = write_csv(folder / "test natural.csv", make_rows([1, 2, 300], per_step=1))
    out = folder / "console range é.csv"
    assert range_cli(capsys, src, out)[0] == 0
    assert len(pd.read_csv(out)) == 2


def test_refusals_leave_nothing_behind(tmp_path, capsys):
    src = write_csv(tmp_path / "test_natural.csv", make_rows([1, 2], per_step=1))
    before = sorted(p.name for p in tmp_path.iterdir())
    for bad_out in (tmp_path / "nofolder" / "x.csv", src):
        assert range_cli(capsys, src, bad_out)[0] == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    for name in ("Train_Sample.CSV", "CLEAN.csv"):
        dup = write_csv(tmp_path / name, make_rows([1], per_step=1))
        assert range_cli(capsys, dup, tmp_path / ("o_" + name))[0] == 2
        assert not (tmp_path / ("o_" + name)).exists()


def test_input_never_modified(tmp_path, capsys):
    data = raw_csv([line(1), line(251, "C2")], eol="\r\n", bom=True)
    src = tmp_path / "test_natural.csv"
    src.write_bytes(data)
    assert range_cli(capsys, src, tmp_path / "o.csv")[0] == 0
    assert src.read_bytes() == data


def test_written_text_is_kept_exactly_as_read(tmp_path, capsys):
    row = "1,TRANSFER,0.1,C1,00012.50,0.0,C2,1e-05,1234567890123.45,1,0"
    code, out, _, _ = run_raw(tmp_path, raw_csv([row]), capsys)
    assert code == 0 and out.read_text(encoding="utf-8").splitlines()[1] == row


# ---------------------------------------------------------------- replay_score: hostile API answers

@pytest.mark.parametrize("answer", [
    b"{}", b"[]", b"null", b'"text"', b"123", b"\xff\xfe", b"",
    b'{"model_version": "nb-v3"}',
    b'{"verdict": "FRAUD"}',
    b'{"model_version": "nb-v3", "verdict": "fraud"}',
    b'{"model_version": "nb-v3", "verdict": null}',
    b'{"model_version": "nb-v3", "verdict": ["FRAUD"]}',
    b'{"model_version": "nb-v3", "verdict": {"a": 1}}',
    b'{"model_version": ["nb-v3"], "verdict": "FRAUD"}',
    b'{"model_version": null, "verdict": "FRAUD"}',
    b'{"model_version": "NB-V3", "verdict": "FRAUD"}',
    b'{"model_version": "nb-v3 ", "verdict": "FRAUD"}',
])
def test_200_with_unusable_body_stops_cleanly(tmp_path, stub, capsys, answer):
    db = tiny_db(tmp_path)
    server = stub(score=lambda body, headers: (200, answer))
    code, out, err = score_cli(capsys, db, server.url, "1-2")
    assert code == 1 and "Stopped" in err
    assert number(out, "scored") == 0
    assert len(posts(server)) == 1  # stopped at the first bad answer


def test_wellformed_stub_answers_are_all_counted(tmp_path, stub, capsys):
    db = tiny_db(tmp_path)
    verdicts = iter(["FRAUD", "NOT_FRAUD", "FRAUD", "NOT_FRAUD"])
    server = stub(score=lambda body, headers: (200, valid_answer(verdict=next(verdicts))))
    code, out, _ = score_cli(capsys, db, server.url, "1-2")
    assert code == 0 and number(out, "FRAUD") == 2 and number(out, "NOT_FRAUD") == 2


@pytest.mark.parametrize("status", [201, 204, 301, 302, 400, 401, 403, 404, 409, 429, 500, 502, 503])
def test_every_non_200_status_stops(tmp_path, stub, capsys, status):
    db = tiny_db(tmp_path)
    server = stub(score=lambda body, headers: (status, b'{"error": "nope"}'))
    code, out, err = score_cli(capsys, db, server.url, "1-2")
    assert code == 1 and str(status) in err
    assert number(out, "scored") == 0 and query(db, "SELECT COUNT(*) FROM predictions_log") == [(0,)]


@pytest.mark.parametrize("health", [(500, b"{}"), (302, b"{}"), (200, b"not json"), (200, b"[]"), (404, b"")])
def test_bad_health_answer_exits_2_and_sends_no_score(tmp_path, stub, capsys, health):
    db = tiny_db(tmp_path)
    server = stub(health=health)
    assert score_cli(capsys, db, server.url, "1-2")[0] == 2
    assert posts(server) == []


def test_slow_score_answer_times_out_and_stops(tmp_path, stub, capsys, monkeypatch):
    monkeypatch.setattr(replay_score, "TIMEOUT_SECONDS", 0.3)
    db = tiny_db(tmp_path)

    def slow(body, headers):
        time.sleep(1.2)
        return 200, valid_answer()

    server = stub(score=slow)
    started = time.perf_counter()
    code, out, err = score_cli(capsys, db, server.url, "1-2")
    assert code == 1 and "Connection to the API failed" in err
    assert time.perf_counter() - started < 1.1  # gave up at the timeout, did not wait for the answer
    assert number(out, "scored") == 0


def test_slow_health_exits_2(tmp_path, stub, capsys, monkeypatch):
    monkeypatch.setattr(replay_score, "TIMEOUT_SECONDS", 0.3)
    db = tiny_db(tmp_path)
    server = stub(health_delay=1.0)
    code, _, err = score_cli(capsys, db, server.url, "1-2")
    assert code == 2 and "not reachable" in err


def test_connection_closed_halfway_through_the_answer(tmp_path, raw, capsys):
    server = raw(b'HTTP/1.0 200 OK\r\nContent-Length: 500\r\n\r\n{"model_ver')
    code, _, err = score_cli(capsys, tiny_db(tmp_path), server.url, "1-2")
    assert code == 1 and "Stopped" in err


def test_garbage_instead_of_http_stops(tmp_path, raw, capsys):
    server = raw(b"\x00\x01 this is not http\r\n\r\n")
    code, _, err = score_cli(capsys, tiny_db(tmp_path), server.url, "1-2")
    assert code == 1 and "Stopped" in err


def test_connection_closed_with_no_answer_stops(tmp_path, raw, capsys):
    server = raw(b"")
    code, _, err = score_cli(capsys, tiny_db(tmp_path), server.url, "1-2")
    assert code == 1 and "Stopped" in err


def test_model_version_changing_mid_run_stops_and_rerun_resumes(tmp_path, serve, capsys):
    db = make_db(tmp_path / "console.db", make_rows([1, 2, 3], per_step=2))  # 6 rows

    def flip(model):
        if model.calls == 3:
            model.model_version = "fake-v2"

    api = serve(create_app(db, FakeModel("fake-v1", on_call=flip), api_key=KEY))
    code, out, err = score_cli(capsys, db, api.url, "1-3", version="fake-v1")
    assert code == 1 and "fake-v2" in err and number(out, "scored") == 2
    rows = query(db, "SELECT transaction_id, model_version FROM predictions_log ORDER BY prediction_id")
    assert rows == [(1, "fake-v1"), (2, "fake-v1"), (3, "fake-v2")]
    # the API now runs fake-v2: asking for fake-v1 stops at the first row, scoring nothing
    code, out, err = score_cli(capsys, db, api.url, "1-3", version="fake-v1")
    assert code == 1 and number(out, "scored") == 0
    # asking for the version the API runs finishes the work for that version
    code, out, _ = score_cli(capsys, db, api.url, "1-3", version="fake-v2")
    assert code == 0
    assert dict(query(db, "SELECT model_version, COUNT(DISTINCT transaction_id) FROM predictions_log "
                          "GROUP BY 1"))["fake-v2"] == 6


def test_prediction_by_another_model_version_does_not_count_as_scored(tmp_path, serve, capsys):
    db = tiny_db(tmp_path, steps=(1, 2))  # transactions 1-4
    with closing(sqlite3.connect(db)) as conn:
        conn.executemany(
            "INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, verdict) "
            "VALUES (?, 'old', ?, 0.2, 'NOT_FRAUD')",
            [(1, "old-v0"), (2, "FAKE-V1"), (3, "fake-v1 "), (None, "fake-v1")])
        conn.commit()
    api = serve(create_app(db, FakeModel("fake-v1"), api_key=KEY))
    code, out, _ = score_cli(capsys, db, api.url, "1-2", version="fake-v1")
    assert code == 0 and number(out, "scored") == 4 and number(out, SKIPPED) == 0
    assert query(db, "SELECT COUNT(DISTINCT transaction_id) FROM predictions_log WHERE model_version='fake-v1'") == [(4,
        )]


def test_prior_prediction_of_same_version_is_skipped_and_its_decision_kept(tmp_path, serve, capsys):
    db = tiny_db(tmp_path, steps=(1,))
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, "
                     "verdict, analyst_decision) VALUES (1, 'fake', 'fake-v1', 0.9, 'FRAUD', 'fraud')")
        conn.commit()
    api = serve(create_app(db, FakeModel("fake-v1"), api_key=KEY))
    code, out, _ = score_cli(capsys, db, api.url, "1", version="fake-v1")
    assert code == 0 and number(out, "scored") == 1 and number(out, SKIPPED) == 1
    assert query(db, "SELECT analyst_decision FROM predictions_log WHERE prediction_id=1") == [("fraud",)]


def test_model_version_with_unicode_and_sql_text_is_safe(tmp_path, serve, capsys):
    version = "模型-v1'); DROP TABLE transactions;--"
    db = tiny_db(tmp_path, steps=(1,))
    before = snapshot(db)
    api = serve(create_app(db, FakeModel(version), api_key=KEY))
    code, out, _ = score_cli(capsys, db, api.url, "1", version=version)
    assert code == 0 and number(out, "scored") == 2
    assert snapshot(db) == before
    assert number(score_cli(capsys, db, api.url, "1", version=version)[1], "scored") == 0


# ---------------------------------------------------------------- replay_score: databases and steps

def test_steps_with_no_transactions_score_nothing(tmp_path, serve, capsys):
    db = tiny_db(tmp_path, steps=(1, 2))
    api = serve(create_app(db, FakeModel("fake-v1"), api_key=KEY))
    code, out, _ = score_cli(capsys, db, api.url, "100-120", version="fake-v1")
    assert code == 0 and number(out, "scored") == 0 and number(out, "transactions read") == 0
    assert number(out, "steps done") == 21
    assert query(db, "SELECT COUNT(*) FROM predictions_log") == [(0,)]


def test_database_with_zero_transactions(tmp_path, serve, capsys):
    db = tmp_path / "empty.db"
    load_csv(write_csv(tmp_path / "e.csv", []), db)
    api = serve(create_app(db, FakeModel("fake-v1"), api_key=KEY))
    code, out, _ = score_cli(capsys, db, api.url, "1-250", version="fake-v1")
    assert code == 0 and number(out, "scored") == 0 and number(out, "steps done") == 250


@pytest.mark.parametrize("steps,expected", [("1", 2), ("250", 2), ("1-250", 6), ("250-250", 2), ("2-249", 2), ("1-1",
    2)])
def test_steps_at_the_edges(tmp_path, serve, capsys, steps, expected):
    db = make_db(tmp_path / "edge.db", make_rows([1, 125, 250], per_step=2))
    api = serve(create_app(db, FakeModel("fake-v1"), api_key=KEY))
    code, out, _ = score_cli(capsys, db, api.url, steps, version="fake-v1")
    assert code == 0 and number(out, "scored") == expected


@pytest.mark.parametrize("bad_step", [0, 251, 743, -1])
def test_one_row_outside_the_range_anywhere_blocks_every_run(tmp_path, stub, capsys, bad_step):
    db = make_db(tmp_path / "bad.db", make_rows([1, 2], per_step=1) + make_rows([bad_step], per_step=1))
    server = stub(score=lambda b, h: (200, valid_answer()))
    code, _, err = score_cli(capsys, db, server.url, "1")
    assert code == 1 and "held-out" in err
    assert posts(server) == []
    assert query(db, "SELECT COUNT(*) FROM predictions_log") == [(0,)]


@pytest.mark.parametrize("folder", ["with space", "café 日本", "100% #1 [x] 'q' &y"])
def test_db_path_with_spaces_and_unicode(tmp_path, serve, capsys, folder):
    d = tmp_path / folder
    d.mkdir()
    db = make_db(d / "console data é.db", make_rows([1, 2], per_step=2))
    api = serve(create_app(db, FakeModel("fake-v1"), api_key=KEY))
    code, out, _ = score_cli(capsys, db, api.url, "1-2", version="fake-v1")
    assert code == 0 and number(out, "scored") == 4
    assert query(db, "SELECT COUNT(*) FROM predictions_log") == [(4,)]


def test_relative_db_path_works(tmp_path, serve, capsys, monkeypatch):
    db = tiny_db(tmp_path)
    api = serve(create_app(db, FakeModel("fake-v1"), api_key=KEY))
    monkeypatch.chdir(tmp_path)
    code, out, _ = score_cli(capsys, "console.db", api.url, "1-2", version="fake-v1")
    assert code == 0 and number(out, "scored") == 4


def test_wrong_db_paths_create_nothing(tmp_path, stub, capsys):
    server = stub(score=lambda b, h: (200, valid_answer()))
    garbage = tmp_path / "garbage.db"
    garbage.write_bytes(b"this is not a database" * 50)
    empty = tmp_path / "empty.db"
    empty.write_bytes(b"")
    folder = tmp_path / "adir"
    folder.mkdir()
    before = sorted(p.name for p in tmp_path.iterdir())
    for target in [tmp_path / "missing.db", tmp_path / "no" / "such" / "dir" / "x.db", garbage, empty, folder]:
        assert score_cli(capsys, target, server.url, "1-2")[0] == 2, target
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert garbage.read_bytes() == b"this is not a database" * 50 and empty.read_bytes() == b""
    assert posts(server) == []


def test_database_without_the_shubha_tables_is_refused(tmp_path, stub, capsys):
    db = tmp_path / "other.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE t (a)")
        conn.commit()
    assert score_cli(capsys, db, stub().url, "1")[0] == 2


def test_database_missing_predictions_log_stops_cleanly(tmp_path, stub, capsys):
    db = tiny_db(tmp_path)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("DROP TABLE predictions_log")
        conn.commit()
    server = stub(score=lambda b, h: (200, valid_answer()))
    code, _, _ = score_cli(capsys, db, server.url, "1-2")
    assert code in (1, 2) and posts(server) == []


def test_replay_never_changes_transactions_or_labels_even_when_it_stops(tmp_path, serve, stub, capsys):
    db = make_db(tmp_path / "console.db", make_rows(range(1, 30), per_step=2))
    before = snapshot(db)
    api = serve(create_app(db, FakeModel("fake-v1"), api_key=KEY))
    score_cli(capsys, db, api.url, "1-29", version="fake-v1")
    assert snapshot(db) == before
    bad = stub(score=lambda b, h: (500, b'{"error": "x"}'))
    score_cli(capsys, db, bad.url, "1-29", version="fake-v2")
    assert snapshot(db) == before


def test_requests_carry_exactly_the_api_fields(tmp_path, stub, capsys):
    db = tiny_db(tmp_path, steps=(1,))
    server = stub(score=lambda b, h: (200, valid_answer()))
    assert score_cli(capsys, db, server.url, "1")[0] == 0
    sent_posts = posts(server)
    assert len(sent_posts) == 2
    for _, path, headers, body in sent_posts:
        assert path == "/score" and headers["Authorization"] == "Bearer " + KEY
        assert headers["Content-Type"] == "application/json"
        sent = json.loads(body)
        assert set(sent) == {"step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
                             "oldbalanceDest", "newbalanceDest", "transaction_id"}
        assert isinstance(sent["step"], int) and isinstance(sent["transaction_id"], int)
    assert sorted(json.loads(r[3])["transaction_id"] for r in sent_posts) == [1, 2]


def test_rows_are_sent_in_step_then_transaction_id_order(tmp_path, stub, capsys):
    db = make_db(tmp_path / "c.db", make_rows([3, 1, 2], per_step=3))
    server = stub(score=lambda b, h: (200, valid_answer()))
    assert score_cli(capsys, db, server.url, "1-3")[0] == 0
    sent = [json.loads(r[3]) for r in posts(server)]
    assert [s["step"] for s in sent] == [1] * 3 + [2] * 3 + [3] * 3
    for step in (1, 2, 3):
        ids = [s["transaction_id"] for s in sent if s["step"] == step]
        assert ids == sorted(ids)


# ---------------------------------------------------------------- invariants about the key

def test_key_with_surrounding_whitespace_is_trimmed(tmp_path, serve, capsys, monkeypatch):
    db = tiny_db(tmp_path, steps=(1,))
    api = serve(create_app(db, FakeModel("fake-v1"), api_key=KEY))
    monkeypatch.setenv("SHUBHA_API_KEY", "  " + KEY + "\r\n")
    code, out, _ = score_cli(capsys, db, api.url, "1", version="fake-v1")
    assert code == 0 and number(out, "scored") == 2


@pytest.mark.parametrize("bad_key", ["ключ-0123456789abcdef", "abc\r\nX-Evil: 1", "abc\ndef",
                                     "kéy-0123456789abcdef-日"])
def test_keys_http_cannot_carry_fail_cleanly(tmp_path, stub, capsys, monkeypatch, bad_key):
    db = tiny_db(tmp_path)
    monkeypatch.setenv("SHUBHA_API_KEY", bad_key)
    server = stub(score=lambda b, h: (200, valid_answer()))
    code = score_main(["--db", str(db), "--api-url", server.url, "--model-version", "nb-v3", "--steps", "1-2"])
    captured = capsys.readouterr()
    assert code in (1, 2)
    assert "Traceback" not in captured.err and bad_key not in captured.out + captured.err
    assert not any("X-Evil" in str(r[2]) for r in server.records)


def test_key_echoed_back_by_the_api_is_not_printed(tmp_path, stub, capsys):
    db = tiny_db(tmp_path)
    server = stub(score=lambda b, h: (401, json.dumps({"error": "bad header: " + h["Authorization"]}).encode()))
    code = score_main(["--db", str(db), "--api-url", server.url, "--model-version", "nb-v3", "--steps", "1-2"])
    captured = capsys.readouterr()
    assert code == 1
    assert KEY not in captured.out + captured.err


def test_key_not_printed_on_any_exit_path(tmp_path, serve, capsys):
    db = tiny_db(tmp_path)
    good = serve(create_app(db, FakeModel("fake-v1"), api_key=KEY))
    for url, steps, version in [(good.url, "1-2", "fake-v1"), (good.url, "1-2", "wrong-version"),
                                (good.url, "0", "fake-v1"), ("http://127.0.0.1:9", "1", "x"),
                                ("http://user:" + KEY + "@127.0.0.1:5000", "1", "x")]:
        score_cli(capsys, db, url, steps, version=version)  # the helper asserts the key is never printed


def test_repeated_overlapping_runs_never_duplicate(tmp_path, serve, capsys):
    db = make_db(tmp_path / "c.db", make_rows(range(1, 21), per_step=2))
    api = serve(create_app(db, FakeModel("fake-v1"), api_key=KEY))
    for steps in ("1-20", "5-15", "20", "1", "1-20"):
        assert score_cli(capsys, db, api.url, steps, version="fake-v1")[0] == 0
    assert query(db, "SELECT COUNT(*), COUNT(DISTINCT transaction_id) FROM predictions_log") == [(40, 40)]


def test_input_named_like_the_part_file_is_refused_and_kept(tmp_path, capsys):
    src = write_csv(tmp_path / "x.csv.part", make_rows([1, 300], per_step=1))
    before = src.read_bytes()
    code = range_main(["--input", str(src), "--out", str(tmp_path / "x.csv")])
    assert code == 2 and src.read_bytes() == before and not (tmp_path / "x.csv").exists()


def test_leftover_part_file_is_refused_and_left_untouched(tmp_path, capsys):
    src = write_csv(tmp_path / "test_natural.csv", make_rows([1], per_step=1))
    part = tmp_path / "o.csv.part"
    part.write_bytes(b"keep me")
    assert range_main(["--input", str(src), "--out", str(tmp_path / "o.csv")]) == 2
    assert part.read_bytes() == b"keep me" and not (tmp_path / "o.csv").exists()


def test_deeply_nested_json_answer_stops_cleanly(tmp_path, stub, capsys):
    db = tiny_db(tmp_path)
    server = stub(score=lambda b, h: (200, b"[" * 50000))
    code, _, err = score_cli(capsys, db, server.url, "1-2")
    assert code == 1 and "not JSON" in err


def test_api_url_with_trailing_newline_is_a_clean_error(tmp_path, stub, capsys):
    db = tiny_db(tmp_path)
    server = stub(score=lambda b, h: (200, valid_answer()))
    code, _, _ = score_cli(capsys, db, server.url + "\n", "1-2")
    assert code == 2
