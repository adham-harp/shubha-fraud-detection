"""Scenario and edge-case tests for the analyst console (alert queue and decisions, FR8/FR9).

They go beyond tests/test_console.py: whole analyst sessions against a real scoring API served over HTTP,
two analysts at once, hostile requests, odd data in the database, signed-cookie tampering and settings edges.
Everything lives in tmp_path; nothing reads data/ or a real database. No test sleeps, none needs a network
other than 127.0.0.1 servers started here.
"""
import email.utils
import http.client
import http.cookiejar
import io
import json
import logging
import os
import re
import sqlite3
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import itsdangerous.timed
import pytest
from werkzeug.serving import make_server

from shubha.console import app as console_app
from shubha.console import queries
from shubha.console.app import create_console
from shubha.console.settings import ConfigError, app_from_env, load_settings
from shubha.replay_score import make_opener, request_json
from shubha.web.app import create_app

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "src" / "shubha" / "db" / "schema.sql"
KEY = "api-key-0123456789abcdef"
SECRET = "console-secret-0123456789abcdef0123456789"
PASSWORD = "analyst-password-1"
TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
COOKIE = "shubha_console"


# ---------- helpers (copied from tests/test_console.py where the same, extended where needed) ----------

class FakeModel:
    model_name, model_version, threshold = "fake", "nb-t1", 0.5

    def score_transaction(self, tx):
        return 0.9, ["Rule: fake"]


class AmountModel:
    """Probability grows with the amount: 0 -> 0.0, 500 -> 0.5 (at the threshold), 1000 or more -> 1.0."""
    model_name, model_version, threshold = "amount", "nb-amt", 0.5

    def score_transaction(self, tx):
        return min(tx["amount"] / 1000, 1.0), ["Rule: amount of a " + tx["type"]]


def build(path, rows):
    """rows: dicts with sender, receiver, type, amount, step, bal (4 numbers), p, verdict, version, decision,
    reasons (list) or reasons_raw (any SQL value), transaction_id=None (typed), rescore=<transaction id>."""
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
        conn.executemany("INSERT INTO transaction_types (type_name) VALUES (?)", [(t,) for t in TYPES])
        for n, r in enumerate(rows, 1):
            sender, receiver = r.get("sender", f"C{n}"), r.get("receiver", f"D{n}")
            tid = None
            if "rescore" in r:
                tid = r["rescore"]
            elif r.get("transaction_id", True) is not None:
                for name in (sender, receiver):
                    conn.execute("INSERT OR IGNORE INTO accounts (account_name) VALUES (?)", (name,))
                bal = r.get("bal", (100.0, 0.0, 0.0, 0.0))
                cur = conn.execute(
                    "INSERT INTO transactions (step, type_id, amount, sender_id, receiver_id, old_balance_orig, "
                    "new_balance_orig, old_balance_dest, new_balance_dest) VALUES (?, "
                    "(SELECT type_id FROM transaction_types WHERE type_name = ?), ?, "
                    "(SELECT account_id FROM accounts WHERE account_name = ?), "
                    "(SELECT account_id FROM accounts WHERE account_name = ?), ?, ?, ?, ?)",
                    (r.get("step", 1), r.get("type", "TRANSFER"), r.get("amount", 100.0), sender, receiver, *bal))
                tid = cur.lastrowid
                conn.execute("INSERT INTO fraud_labels (transaction_id, is_fraud) VALUES (?, 1)", (tid,))
            reasons = r["reasons_raw"] if "reasons_raw" in r else json.dumps(r.get("reasons",
                ["Rule: account emptied"]))
            conn.execute(
                "INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, verdict, "
                "reasons, analyst_decision) VALUES (?, 'fake', ?, ?, ?, ?, ?)",
                (tid, r.get("version", "nb-t1"), r.get("p", 0.9), r.get("verdict", "FRAUD"), reasons,
                 r.get("decision")))
        conn.commit()


class Served:
    """Any WSGI app served on 127.0.0.1 in a thread."""

    def __init__(self, app):
        self.server = make_server("127.0.0.1", 0, app, threaded=True)
        self.port = self.server.server_port
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


def live_api(db_path, key=KEY, model=None):
    return Served(create_app(db_path, model or FakeModel(), key))


def console_app_for(db, api_url="http://127.0.0.1:1", secret=SECRET, password=PASSWORD, key=KEY, **kw):
    kw.setdefault("secure_cookie", False)
    kw.setdefault("login_delay", 0)
    return create_console(db, api_url, key, secret, password, **kw)


def make_console(db, api_url="http://127.0.0.1:1", **kw):
    return console_app_for(db, api_url, **kw).test_client()


def login(client, password=PASSWORD):
    response = client.post("/login", data={"password": password})
    assert response.status_code == 302
    return response


def token(client, path="/queue"):
    html = client.get(path).get_data(as_text=True)
    return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)


def decide(client, prediction_id, decision="fraud", version="nb-t1", tok=None):
    return client.post(f"/queue/{prediction_id}/decision",
                       data={"decision": decision, "version": version, "csrf_token": tok or token(client)})


def page(client, path="/queue"):
    response = client.get(path)
    assert response.status_code == 200, (path, response.status_code)
    return response.get_data(as_text=True)


def alert_ids(html):
    return [int(x) for x in re.findall(r"<span>Alert</span> #(\d+),", html)]


def percents(html):
    return re.findall(r'class="prob">([^<]+)%</span>', html)


def open_count(html):
    return int(re.search(r"(\d+) open alerts?", html).group(1))


def rows(db):
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(
            "SELECT prediction_id, analyst_decision, reviewed_at FROM predictions_log ORDER BY 1").fetchall()


def decisions(db):
    return [r[1] for r in rows(db)]


class FakeResponse:
    def __init__(self, status, body):
        self.status, self._body = status, body

    def read(self, n=-1):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Scripted:
    """A fake opener: answers every request with (status, body) and records what was sent."""

    def __init__(self, status=200, body=b"{}"):
        self.status, self.body, self.calls = status, body, []

    def open(self, request, timeout=None):
        self.calls.append((request.full_url, json.loads(request.data) if request.data else None))
        if self.status == 200:
            return FakeResponse(200, self.body)
        raise urllib.error.HTTPError(request.full_url, self.status, "x", {}, io.BytesIO(self.body))


class Forbidden:
    """An opener that fails the test when the console tries to reach the API."""

    def open(self, request, timeout=None):
        raise AssertionError("the API must not be called")


def post_decision_to_api(api_url, prediction_id, decision):
    return request_json(make_opener(), "POST", api_url + "/decisions", KEY,
                        {"prediction_id": prediction_id, "decision": decision})


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "c.db"
    build(path, [{"p": 0.99 - i / 100, "sender": f"S{i}"} for i in range(6)])     # predictions 1..6, best first
    return path


# =====================================================================================
# 1. realistic analyst sessions against a real API over HTTP
# =====================================================================================

def test_a_whole_shift_decide_every_alert_in_queue_order(db):
    with live_api(db) as api:
        client = make_console(db, api.url)
        login(client)
        seen = []
        for step in range(6):
            html = page(client)
            ids = alert_ids(html)
            assert open_count(html) == 6 - step and ids == sorted(ids)      # best first = ids 1..6 here
            seen.append(ids[0])
            response = decide(client, ids[0], "fraud" if step % 2 == 0 else "legitimate")
            assert response.status_code == 302
        final = page(client)
        assert seen == [1, 2, 3, 4, 5, 6] and "The queue is empty" in final and "0 open alerts" in final
    assert decisions(db) == ["fraud", "legitimate", "fraud", "legitimate", "fraud", "legitimate"]
    assert all(r[2] for r in rows(db))


def test_a_wrong_click_cannot_be_undone_from_the_console(db):
    with live_api(db) as api:
        client = make_console(db, api.url)
        login(client)
        assert decide(client, 1, "legitimate").status_code == 302       # the analyst meant "fraud"
        before = rows(db)
        for decision in ("fraud", "legitimate"):
            assert decide(client, 1, decision).status_code == 404
        assert rows(db) == before and before[0][1] == "legitimate"


def test_double_click_sends_the_same_form_twice_and_saves_once(db):
    with live_api(db) as api:
        client = make_console(db, api.url)
        login(client)
        tok = token(client)
        first = decide(client, 3, "fraud", tok=tok)
        stamp = rows(db)[2]
        second = decide(client, 3, "fraud", tok=tok)
        assert first.status_code == 302 and second.status_code == 404
        assert rows(db)[2] == stamp and stamp[1] == "fraud"
        assert page(client).count("Decision saved.") == 1               # one flash, from the first click


def test_two_analysts_open_the_same_alert_the_second_one_is_told_it_is_gone(db):
    with live_api(db) as api:
        a, b = make_console(db, api.url), make_console(db, api.url)
        login(a)
        login(b)
        tok_a, tok_b = token(a), token(b)
        assert 1 in alert_ids(page(b))
        assert decide(a, 1, "fraud", tok=tok_a).status_code == 302
        late = decide(b, 1, "legitimate", tok=tok_b)                    # B still had the old page open
        assert late.status_code == 404
        assert decisions(db)[0] == "fraud"
        assert 1 not in alert_ids(page(b))


def test_two_analysts_work_on_different_alerts_and_see_only_their_own_flash(db):
    with live_api(db) as api:
        a, b = make_console(db, api.url), make_console(db, api.url)
        login(a)
        login(b)
        resp_a = decide(a, 1, "fraud")
        resp_b = decide(b, 2, "legitimate")
        html_a, html_b = page(a, resp_a.headers["Location"]), page(b, resp_b.headers["Location"])
        assert html_a.count("Decision saved.") == 1 and html_b.count("Decision saved.") == 1
        assert alert_ids(html_a) == alert_ids(html_b) == [3, 4, 5, 6]
        assert "Decision saved." not in page(a)                         # the flash is shown once


def test_two_flashes_pile_up_when_the_queue_page_is_not_loaded_in_between(db):
    with live_api(db) as api:
        client = make_console(db, api.url)
        login(client)
        tok = token(client)
        decide(client, 1, "fraud", tok=tok)
        decide(client, 2, "fraud", tok=tok)
        html = page(client)
        assert html.count("Decision saved.") == 2 and open_count(html) == 4


def test_api_answers_409_because_another_analyst_won_the_race_in_between(db):
    with live_api(db) as api:
        real = make_opener()

        class Racing:
            """Before the console's request goes out, someone else decides the same alert through the API."""
            done = False

            def open(self, request, timeout=None):
                if not self.done:
                    self.done = True
                    assert post_decision_to_api(api.url, 1, "legitimate")[0] == 200
                return real.open(request, timeout=timeout)

        client = make_console(db, api.url, opener=Racing())
        login(client)
        response = decide(client, 1, "fraud")
        assert response.status_code == 302
        html = page(client, response.headers["Location"])
        assert "Someone else already decided this alert." in html and 1 not in alert_ids(html)
        assert decisions(db)[0] == "legitimate"                          # the first decision is kept


def test_api_that_writes_another_database_answers_404_and_the_console_says_so(tmp_path, db):
    other = tmp_path / "other.db"
    build(other, [])                                                    # no prediction 1 there
    with live_api(other) as api:
        client = make_console(db, api.url)
        login(client)
        html = page(client, decide(client, 1).headers["Location"])
        assert "This alert is not in the queue any more." in html
        assert decisions(db)[0] is None


def test_api_that_already_has_a_decision_answers_409(tmp_path, db):
    other = tmp_path / "other.db"
    build(other, [{"p": 0.9, "decision": "fraud"}])
    with live_api(other) as api:
        client = make_console(db, api.url)
        login(client)
        html = page(client, decide(client, 1).headers["Location"])
        assert "Someone else already decided this alert." in html


@pytest.mark.parametrize("status,body,text", [
    (200, b"{}", "Decision saved."), (404, b"{}", "not in the queue any more"),
    (409, b"{}", "Someone else already decided"), (400, b'{"error": "bad"}', "could not be saved"),
    (401, b"{}", "could not be saved"), (500, b"{}", "could not be saved"), (503, b"x", "could not be saved"),
    (201, b"{}", "could not be saved"), (302, b"{}", "could not be saved"), (418, b"{}", "could not be saved"),
])
def test_every_api_status_maps_to_one_fixed_sentence(db, status, body, text):
    spy = Scripted(status, body)
    client = make_console(db, opener=spy)
    login(client)
    html = page(client, decide(client, 2).headers["Location"])
    assert text in html and len(spy.calls) == 1
    assert spy.calls[0][1] == {"prediction_id": 2, "decision": "fraud"}


def test_a_201_answer_with_a_json_body_is_not_taken_as_saved(db):
    spy = Scripted(201, b'{"decision": "fraud"}')
    client = make_console(db, opener=spy)
    login(client)
    assert "Decision saved." not in page(client, decide(client, 2).headers["Location"])


def test_the_console_key_is_wrong_so_the_real_api_says_401(db):
    with live_api(db) as api:
        client = make_console(db, api.url, key="a-different-key-0123456789")
        login(client)
        html = page(client, decide(client, 1).headers["Location"])
        assert "The decision could not be saved" in html and "a-different-key" not in html and KEY not in html
        assert decisions(db)[0] is None and 1 in alert_ids(html)


def test_the_api_goes_down_in_the_middle_of_a_session_and_the_queue_still_works(db):
    with live_api(db) as api:
        url = api.url
        client = make_console(db, url)
        login(client)
        assert decide(client, 1).status_code == 302
    # the API is stopped now: the next decision fails with the fixed sentence, the queue stays readable
    response = decide(client, 2)
    html = page(client, response.headers["Location"])
    assert "The decision could not be saved" in html and open_count(html) == 5
    assert decisions(db)[:2] == ["fraud", None]


def test_six_analysts_decide_the_same_alert_at_the_same_moment(db):
    with live_api(db) as api:
        clients = [make_console(db, api.url) for _ in range(6)]
        toks = []
        for c in clients:
            login(c)
            toks.append(token(c))
        barrier, results = threading.Barrier(6, timeout=5), []

        def work(n):
            barrier.wait()
            results.append((n, decide(clients[n], 1, "fraud" if n % 2 else "legitimate", tok=toks[n])))

        threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        assert len(results) == 6
        statuses = sorted(r.status_code for _, r in results)
        assert set(statuses) <= {302, 404} and 302 in statuses          # nobody gets a 500
        saved = 0
        for n, r in results:
            if r.status_code == 302:
                saved += page(clients[n], r.headers["Location"]).count("Decision saved.")
        assert saved == 1                                                # exactly one analyst's save won
    stored = rows(db)[0]
    assert stored[1] in ("fraud", "legitimate") and stored[2]
    assert decisions(db)[1:] == [None] * 5


def test_version_switching_two_models_scored_the_same_transactions(tmp_path):
    path = tmp_path / "v.db"
    build(path, [{"p": 0.9, "version": "nb-t1"}, {"p": 0.8, "version": "nb-t1"}])
    with closing(sqlite3.connect(path)) as conn:                        # the same two transactions scored by nb-t2
        conn.executemany("INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, "
                         "verdict, reasons) VALUES (?, 'fake', 'nb-t2', ?, 'FRAUD', '[]')", [(1, 0.6), (2, 0.7)])
        conn.commit()
    with live_api(path) as api:
        client = make_console(path, api.url)
        login(client)
        assert alert_ids(page(client)) == [4, 3]                         # default = newest version nb-t2, best first
        assert alert_ids(page(client, "/queue?version=nb-t1")) == [1, 2]
        # deciding in nb-t2 leaves nb-t1 untouched
        response = decide(client, 4, "fraud", version="nb-t2")
        assert response.headers["Location"] == "/queue?version=nb-t2"
        assert alert_ids(page(client, response.headers["Location"])) == [3]
        assert alert_ids(page(client, "/queue?version=nb-t1")) == [1, 2]
        # a form for an nb-t1 alert sent with the nb-t2 version is refused: nothing is saved
        assert decide(client, 1, "fraud", version="nb-t2").status_code == 404
        assert decide(client, 3, "fraud", version="nb-t1").status_code == 404
        assert decisions(path) == [None, None, None, "fraud"]
        # an nb-t1 decision goes back to the nb-t1 queue
        assert decide(client, 1, "legitimate", version="nb-t1").headers["Location"] == "/queue?version=nb-t1"


def test_a_newer_model_version_takes_over_the_default_queue_but_the_old_one_stays_reachable(tmp_path):
    path = tmp_path / "n.db"
    build(path, [{"p": 0.9}, {"p": 0.8}])
    client = make_console(path)
    login(client)
    assert alert_ids(page(client)) == [1, 2]
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, "
                     "verdict, reasons) VALUES (1, 'fake', 'nb-t9', 0.1, 'NOT_FRAUD', '[]')")
        conn.commit()
    html = page(client)
    assert "Model version nb-t9" in html and "The queue is empty" in html
    assert alert_ids(page(client, "/queue?version=nb-t1")) == [1, 2]


def test_scored_twice_and_the_newer_prediction_is_not_fraud_removes_the_alert(tmp_path):
    path = tmp_path / "r.db"
    build(path, [{"p": 0.9}, {"p": 0.8}, {"rescore": 1, "p": 0.2, "verdict": "NOT_FRAUD"}])
    client = make_console(path)
    login(client)
    assert alert_ids(page(client)) == [2]


def test_the_older_prediction_of_a_twice_scored_transaction_cannot_be_decided(tmp_path):
    path = tmp_path / "r.db"
    build(path, [{"p": 0.9}, {"rescore": 1, "p": 0.95}])
    with live_api(path) as api:
        client = make_console(path, api.url)
        login(client)
        assert alert_ids(page(client)) == [2]
        assert decide(client, 1).status_code == 404 and decisions(path) == [None, None]
        assert decide(client, 2).status_code == 302 and decisions(path) == [None, "fraud"]
        assert "The queue is empty" in page(client)


def test_a_transaction_scored_again_after_the_decision_shows_up_again_as_a_new_alert(tmp_path):
    # documents the rule "only the latest prediction of a transaction counts": a re-score is a new open alert
    path = tmp_path / "r.db"
    build(path, [{"p": 0.9, "decision": "fraud"}, {"rescore": 1, "p": 0.9}])
    client = make_console(path)
    login(client)
    assert alert_ids(page(client)) == [2]


def test_scoring_through_the_real_api_then_working_the_queue(tmp_path):
    path = tmp_path / "p.db"
    amounts = [100.0, 500.0, 900.0, 1000.0, 0.0, 700.0]
    kinds = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT", "TRANSFER"]
    build(path, [{"p": 0.0, "verdict": "NOT_FRAUD", "version": "seed", "amount": a, "type": k, "sender": f"S{n}",
                  "receiver": f"R{n}"} for n, (a, k) in enumerate(zip(amounts, kinds), 1)])
    # drop the seed predictions, keep the transactions
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("DELETE FROM predictions_log")
        conn.execute("DELETE FROM sqlite_sequence WHERE name = 'predictions_log'")
        conn.commit()
    with live_api(path, model=AmountModel()) as api:
        opener = make_opener()
        for tid, (a, k) in enumerate(zip(amounts, kinds), 1):
            body = {"step": 1, "type": k, "amount": a, "nameOrig": f"S{tid}", "oldbalanceOrg": 100.0,
                    "newbalanceOrig": 0.0, "nameDest": f"R{tid}", "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
                    "transaction_id": tid}
            status, answer = request_json(opener, "POST", api.url + "/score", KEY, body)
            assert status == 200 and answer["prediction_id"] == tid
        client = make_console(path, api.url)
        login(client)
        html = page(client)
        assert "Model version nb-amt" in html
        assert alert_ids(html) == [4, 3, 6, 2]                           # 1000, 900, 700, 500 (0.5 is at the threshold)
        assert percents(html) == ["100.0", "90.0", "70.0", "50.0"]
        for want in ("CASH_IN", "CASH_OUT", "TRANSFER", "TRANSFER"):
            assert f"<h2>{want} " in html
        for pid in (4, 3, 6, 2):
            assert decide(client, pid, "fraud", version="nb-amt").status_code == 302
        assert "The queue is empty" in page(client)
        # below the threshold: never an alert
        assert decide(client, 1, "fraud", version="nb-amt").status_code == 404
    assert decisions(path) == [None, "fraud", "fraud", "fraud", None, "fraud"]


def test_a_full_session_over_real_http_with_a_cookie_jar(db):
    with live_api(db) as api, Served(console_app_for(db, api.url)) as console:
        jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPCookieProcessor(jar))
        assert "Log in" in opener.open(console.url + "/login", timeout=5).read().decode()
        answer = opener.open(console.url + "/login", urllib.parse.urlencode({"password": PASSWORD}).encode(), timeout=5)
        html = answer.read().decode()
        assert answer.geturl().endswith("/overview")
        html = opener.open(console.url + "/queue", timeout=5).read().decode()
        assert "6 open alerts" in html
        assert [c.name for c in jar] == [COOKIE] and next(iter(jar)).has_nonstandard_attr("HttpOnly")
        tok = re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)
        data = urllib.parse.urlencode({"decision": "legitimate", "version": "nb-t1", "csrf_token": tok}).encode()
        done = opener.open(console.url + "/queue/1/decision", data, timeout=5)
        text = done.read().decode()
        assert done.geturl().endswith("/queue?version=nb-t1") and "Decision saved." in text and "5 open alerts" in text
        with pytest.raises(urllib.error.HTTPError) as error:             # the same click again
            opener.open(console.url + "/queue/1/decision", data, timeout=5)
        assert error.value.code == 404
        error.value.close()
    assert decisions(db)[0] == "legitimate"


# =====================================================================================
# 2. queue contents and ordering
# =====================================================================================

def test_equal_probabilities_are_ordered_by_prediction_id(tmp_path):
    path = tmp_path / "t.db"
    build(path, [{"p": 0.9} for _ in range(8)] + [{"p": 0.95}, {"p": 0.9}])
    client = make_console(path)
    login(client)
    assert alert_ids(page(client)) == [9, 1, 2, 3, 4, 5, 6, 7, 8, 10]


def test_probability_exactly_one_and_exactly_zero(tmp_path):
    path = tmp_path / "e.db"
    build(path, [{"p": 0.0}, {"p": 1.0}, {"p": 0.9999999}, {"p": 1e-12}, {"p": 0.5}])
    client = make_console(path)
    login(client)
    html = page(client)
    # 1.0 before 0.9999999 although both print 100.0
    assert alert_ids(html) == [2, 3, 5, 4, 1]
    assert percents(html) == ["100.0", "100.0", "50.0", "0.0", "0.0"]


def test_a_decision_on_a_probability_zero_and_a_probability_one_alert(tmp_path):
    path = tmp_path / "e.db"
    build(path, [{"p": 0.0}, {"p": 1.0}])
    with live_api(path) as api:
        client = make_console(path, api.url)
        login(client)
        assert decide(client, 1, "legitimate").status_code == 302 and decide(client, 2, "fraud").status_code == 302
    assert decisions(path) == ["legitimate", "fraud"]


@pytest.mark.parametrize("kind", TYPES)
def test_each_of_the_five_transaction_types_shows_in_the_queue_and_can_be_decided(tmp_path, kind):
    path = tmp_path / "k.db"
    build(path, [{"type": kind, "amount": 1234.5, "sender": "CKIND", "receiver": "MKIND"}])
    with live_api(path) as api:
        client = make_console(path, api.url)
        login(client)
        html = page(client)
        assert f"<h2>{kind} 1,234.50" in html and "CKIND" in html and "MKIND" in html
        assert decide(client, 1).status_code == 302 and "The queue is empty" in page(client)


def test_all_five_types_together_keep_their_own_probability_order(tmp_path):
    path = tmp_path / "k.db"
    build(path, [{"type": t, "p": 0.5 + i / 10} for i, t in enumerate(TYPES)])
    client = make_console(path)
    login(client)
    html = page(client)
    assert re.findall(r"<h2>([A-Z_]+) ", html) == list(reversed(TYPES))


def test_zero_balances_zero_amount_and_huge_numbers_are_formatted_without_errors(tmp_path):
    path = tmp_path / "z.db"
    build(path, [{"amount": 0.0, "bal": (0.0, 0.0, 0.0, 0.0), "p": 0.9},
                 {"amount": 1e15, "bal": (1e15, 0.0, 0.0, 1e15), "p": 0.8},
                 {"amount": 0.004, "bal": (0.004, 0.0, 12345678.915, 12345678.919), "p": 0.7},
                 {"amount": float("inf"), "bal": (float("inf"), 0.0, 0.0, float("inf")), "p": 0.6}])
    client = make_console(path)
    login(client)
    html = page(client)
    assert "<h2>TRANSFER 0.00" in html and "1,000,000,000,000,000.00" in html and "TRANSFER 0.00 <span" in html
    assert open_count(html) == 4


def test_nan_cannot_be_stored_in_the_database_so_the_queue_never_sees_it(tmp_path):
    path = tmp_path / "n.db"
    build(path, [{"p": 0.9}])
    with closing(sqlite3.connect(path)) as conn:
        # sqlite turns NaN into NULL: NOT NULL refuses it
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE transactions SET amount = ? WHERE transaction_id = 1", (float("nan"),))
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE predictions_log SET fraud_probability = ?", (float("nan"),))
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE predictions_log SET fraud_probability = 1.5")
    client = make_console(path)
    login(client)
    assert alert_ids(page(client)) == [1]


@pytest.mark.xfail(strict=True, reason="BUG: one row whose amount/balance is stored as text (SQLite has no type "
                                      "enforcement on REAL columns) makes the whole queue a 500 page")
def test_one_corrupt_numeric_cell_does_not_take_the_whole_queue_down(tmp_path):
    path = tmp_path / "c.db"
    build(path, [{"p": 0.9}, {"p": 0.8}])
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE transactions SET amount = 'nan' WHERE transaction_id = 1")
        conn.commit()
    client = make_console(path)
    login(client)
    response = client.get("/queue")
    assert response.status_code == 200 and 2 in alert_ids(response.get_data(as_text=True))


@pytest.mark.parametrize("raw,expected", [
    (None, []), ("", []), ("not json", []), ("{\"a\": 1}", []), ('"a text"', []), ("5", []), ("null", []),
    ("[]", []), ('["Rule: a", "Model: b"]', ["Rule: a", "Model: b"]), ('[1, null, ["x"], "ok", {"a": "b"}, true]',
    ["ok"]),
    ("\ufeff[\"bom\"]", []), ('["unicode \u0627\u0644\u0639\u0631\u0628\u064a\u0629 \U0001F600"]',
                              ["unicode \u0627\u0644\u0639\u0631\u0628\u064a\u0629 \U0001F600"]),
    ("[" * 50000, []), ('["' + "x" * 200000 + '"]', ["x" * 200000]), (b"\xff\xfe\x00", []), (5, []), (1.5, []),
    ('["a",]', []), ("['single']", []), ("[NaN]", []),
])
def test_reasons_column_in_every_state_never_breaks_the_page(tmp_path, raw, expected):
    assert queries.parse_reasons(raw) == expected
    path = tmp_path / "r.db"
    build(path, [{"p": 0.9, "reasons_raw": raw, "sender": "CKEEP"}])
    client = make_console(path)
    login(client)
    html = page(client)
    assert alert_ids(html) == [1] and "CKEEP" in html
    for reason in expected:
        if len(reason) < 1000:
            assert reason in html


@pytest.mark.xfail(strict=True, reason="BUG: a reason with a lone surrogate (the API stores any JSON text as \\ud800) "
                                      "cannot be encoded to UTF-8, so the whole queue page is a 500")
def test_one_reason_with_a_lone_surrogate_does_not_take_the_queue_down(tmp_path):
    path = tmp_path / "s.db"
    build(path, [{"p": 0.9, "reasons_raw": '["bad \\ud800 text"]'}, {"p": 0.8}])
    client = make_console(path)
    login(client)
    response = client.get("/queue")
    assert response.status_code == 200 and alert_ids(response.get_data(as_text=True)) == [1, 2]


def test_parse_reasons_unit_cases():
    assert queries.parse_reasons(b"\xc3\xa9") == [] and queries.parse_reasons(5) == []
    assert queries.parse_reasons(b'["ok"]') == ["ok"]            # json.loads accepts utf-8 bytes
    assert queries.parse_reasons("[" * 100000) == []              # RecursionError is swallowed


def test_a_thousand_reasons_all_render_and_stay_escaped(tmp_path):
    path = tmp_path / "m.db"
    build(path, [{"reasons": [f"Rule: <b>{n}</b>" for n in range(1000)]}])
    client = make_console(path)
    login(client)
    html = page(client)
    assert html.count("<li>") == 1000 + 7                                # the navigation has 7 items (one per page)
    assert "<b>" not in html and "&lt;b&gt;999&lt;/b&gt;" in html


def test_unicode_names_and_markup_lookalikes_are_shown_as_text(tmp_path):
    names = ["\u0623\u062d\u0645\u062f", "C\u202eevil", "\U0001F4B0 wallet", "x\u0000y", "<img src=x onerror=1>", "a&b",
             "'; DROP TABLE accounts;--"]
    path = tmp_path / "u.db"
    build(path, [{"sender": n, "receiver": n + "-r", "p": 0.9 - i / 100, "reasons": [n]} for i, n in enumerate(names)])
    client = make_console(path)
    login(client)
    html = page(client)
    assert open_count(html) == len(names) and "<img src=x" not in html and "DROP TABLE accounts;--" in html
    assert "&lt;img src=x onerror=1&gt;" in html and "a&amp;b" in html


def test_three_thousand_alerts_show_at_most_fifty_and_count_all(tmp_path):
    path = tmp_path / "big.db"
    build(path, [{"p": 0.5 + n / 10000, "sender": f"S{n}", "receiver": f"R{n}"} for n in range(3000)])
    with live_api(path) as api:
        client = make_console(path, api.url)
        login(client)
        html = page(client)
        ids = alert_ids(html)
        assert len(ids) == 50 and open_count(html) == 3000 and "showing the first 50" in html
        assert ids[0] == 3000 and ids == sorted(ids, reverse=True)
        for pid in ids[:3]:
            assert decide(client, pid, "fraud").status_code == 302
        html = page(client)
        assert len(alert_ids(html)) == 50 and open_count(html) == 2997
        assert alert_ids(html)[0] == 2997 and 2997 in alert_ids(html)


def test_exactly_fifty_alerts_have_no_showing_the_first_note_and_fifty_one_do(tmp_path):
    path = tmp_path / "f.db"
    build(path, [{"p": 0.5 + n / 1000} for n in range(50)])
    client = make_console(path)
    login(client)
    html = page(client)
    assert len(alert_ids(html)) == 50 and "showing the first" not in html
    build(tmp_path / "g.db", [{"p": 0.5 + n / 1000} for n in range(51)])
    other = make_console(tmp_path / "g.db")
    login(other)
    html = page(other)
    assert len(alert_ids(html)) == 50 and "showing the first 50" in html and open_count(html) == 51


def test_one_open_alert_is_singular_and_none_is_plural(tmp_path):
    path = tmp_path / "s.db"
    build(path, [{"p": 0.9}])
    client = make_console(path)
    login(client)
    assert "1 open alert," in page(client)
    assert "0 open alerts," in page(client, "/queue?version=nb-none")


def test_verdict_and_decision_filters_are_exact(tmp_path):
    path = tmp_path / "v.db"
    build(path, [{"verdict": "fraud"}, {"verdict": "FRAUD "}, {"verdict": "NOT_FRAUD"}, {"decision": "legitimate"},
                 {"p": 0.1}])
    client = make_console(path)
    login(client)
    assert alert_ids(page(client)) == [5]


def test_the_count_matches_the_alerts_that_can_be_shown(tmp_path):
    path = tmp_path / "d.db"
    build(path, [{"p": 0.9}, {"p": 0.8}])
    with closing(sqlite3.connect(path)) as conn:                         # foreign keys are off by default in sqlite3
        conn.execute("DELETE FROM transactions WHERE transaction_id = 1")
        conn.commit()
    client = make_console(path)
    login(client)
    html = page(client)
    assert alert_ids(html) == [2] and open_count(html) == 1
    # an alert whose transaction is gone cannot be decided, and the analyst gets the fixed sentence
    gone = decide(client, 1, "fraud")
    assert gone.status_code == 404 and "This alert is not in the queue any more." in gone.get_data(as_text=True)


@pytest.mark.xfail(strict=True,
                   reason="KNOWN LIMIT: a model_version outside [A-Za-z0-9._-]{1,100} (the API accepts any) is "
                                      "skipped when the default version is chosen and cannot be opened, so its alerts "
                                      "are never shown or decided (fix: train.py refuses such names)")
def test_an_alert_of_the_default_version_can_always_be_decided(tmp_path):
    path = tmp_path / "w.db"
    build(path, [{"p": 0.9, "version": "nb v1 (final)"}])
    with live_api(path) as api:
        client = make_console(path, api.url)
        login(client)
        html = page(client)
        assert alert_ids(html) == [1]
        assert decide(client, 1, "fraud", version="nb v1 (final)").status_code == 302


def test_old_versions_with_odd_but_valid_names(tmp_path):
    names = ["nb-v1", "nb_v2", "v1.2.3", "A" * 100, "1", "...", "-"]
    path = tmp_path / "o.db"
    build(path, [{"version": n, "sender": f"S{i}"} for i, n in enumerate(names)])
    client = make_console(path)
    login(client)
    for i, n in enumerate(names):
        assert f"S{i}" in page(client, "/queue?version=" + n)


def test_the_first_of_two_version_parameters_wins(tmp_path):
    path = tmp_path / "o.db"
    build(path, [{"version": "nb-a", "sender": "SA"}, {"version": "nb-b", "sender": "SB"}])
    client = make_console(path)
    login(client)
    html = page(client, "/queue?version=nb-a&version=nb-b")
    assert "SA" in html and "SB" not in html
    # an unknown parameter name is ignored: default version
    assert "SB" in page(client, "/queue?version[]=nb-a")


@pytest.mark.parametrize("version", ["nb-t1\n", "nb-t1 ", " nb-t1", "nb\u2011t1", "\uff4eb-t1", "nb-t1%00", "nb/t1",
                                     "a" * 101, "nb-t1\x00", "..\\.."])
def test_version_text_that_only_looks_right_is_a_400(db, version):
    client = make_console(db)
    login(client)
    assert client.get("/queue", query_string={"version": version}).status_code == 400
    assert client.post("/queue/1/decision", data={"decision": "fraud", "version": version,
                                                  "csrf_token": token(client)}).status_code == 400


def test_database_file_removed_while_the_console_runs_gives_a_503_not_a_500(tmp_path):
    path = tmp_path / "gone.db"
    build(path, [{"p": 0.9}])
    client = make_console(path)
    login(client)
    assert page(client)
    path.unlink()
    response = client.get("/queue")
    assert response.status_code == 503 and str(path) not in response.get_data(as_text=True)
    assert not path.exists()                                             # reading never recreates it


def test_database_path_with_spaces_unicode_and_url_characters(tmp_path):
    # Windows file names cannot hold a question mark; '#' and '%' are the URL-special ones that matter here
    mark = "" if os.name == "nt" else "?"
    folder = tmp_path / f"we ird #{mark} %41 \u00e9\u0627"
    folder.mkdir()
    path = folder / f"d b#1{mark}.db"
    build(path, [{"p": 0.9, "sender": "CODD"}])
    client = make_console(path)
    login(client)
    assert "CODD" in page(client)
    env = {"SHUBHA_DB": str(path), "SHUBHA_API_KEY": KEY, "SHUBHA_CONSOLE_SECRET": SECRET,
           "SHUBHA_CONSOLE_PASSWORD": PASSWORD}
    assert load_settings(env)["db_path"] == path


# =====================================================================================
# 3. hostile and odd requests
# =====================================================================================

def post_raw(client, path, body, content_type):
    return client.post(path, data=body, content_type=content_type)


@pytest.mark.parametrize("content_type", ["application/json", "text/plain", "application/xml", "", "garbage",
                                          "application/x-www-form-urlencoded; charset=utf-16", "multipart/form-data",
                                          "multipart/form-data; boundary=", "application/octet-stream"])
def test_login_with_an_odd_content_type_is_a_normal_401_or_a_login(db, content_type):
    client = make_console(db)
    body = json.dumps({"password": PASSWORD}) if "json" in content_type else f"password={PASSWORD}"
    response = post_raw(client, "/login", body, content_type or None)
    assert response.status_code in (302, 400, 401) and "Traceback" not in response.get_data(as_text=True)
    if response.status_code == 302:
        assert content_type.startswith("application/x-www-form-urlencoded") or content_type == ""   # a real form body


def test_a_json_body_never_logs_anyone_in(db):
    client = make_console(db)
    assert client.post("/login", json={"password": PASSWORD}).status_code == 401
    assert client.get("/queue").status_code == 302


def test_two_password_parameters_the_first_one_counts(db):
    client = make_console(db)
    assert client.post("/login", data={"password": ["wrong-one-1234", PASSWORD]}).status_code == 401
    assert client.post("/login", data={"password": [PASSWORD, "wrong-one-1234"]}).status_code == 302


@pytest.mark.parametrize("body", [b"password=%ff%fe%fd", b"password=%00", b"password=%E0%A4%A", b"password",
                                  b"=&&&", b"password=" + b"%C3%A9" * 500, "password=\u0627\u0644".encode("utf-8"),
                                  b"password[]=x", b"\xff\xfe\xfa", b"password=" + b"a" * 8000])
def test_garbage_login_bodies_are_a_plain_401(db, body):
    client = make_console(db)
    response = post_raw(client, "/login", body, "application/x-www-form-urlencoded")
    assert response.status_code == 401 and "Wrong password." in response.get_data(as_text=True)


def test_login_body_size_limit_is_exact_at_8192_bytes(db):
    client = make_console(db)
    edge = b"password=" + b"a" * (8192 - len(b"password="))
    assert len(edge) == 8192
    assert post_raw(client, "/login", edge, "application/x-www-form-urlencoded").status_code == 401
    assert post_raw(client, "/login", edge + b"a", "application/x-www-form-urlencoded").status_code == 413


def test_latin1_declared_charset_with_a_non_ascii_password_is_a_clean_401(tmp_path):
    path = tmp_path / "l.db"
    build(path, [])
    password = "\u00e9" * 12
    client = make_console(path, password=password)
    response = post_raw(client, "/login", "password=".encode("utf-8") + password.encode("latin-1"),
                        "application/x-www-form-urlencoded; charset=latin-1")
    assert response.status_code == 401
    assert client.post("/login", data={"password": password}).status_code == 302   # utf-8 text works


@pytest.mark.parametrize("password", ["\u0627\u0644\u0639\u0631\u0628\u064a\u0629-123", "\U0001F600" * 12,
                                      "e\u0301" * 12,
                                      "\u00e9" * 12, "p\u00e4ssword-\u00fcber-1"])
def test_unicode_passwords_work_and_a_lookalike_does_not(tmp_path, password):
    path = tmp_path / "p.db"
    build(path, [])
    client = make_console(path, password=password)
    assert client.post("/login", data={"password": password}).status_code == 302
    other = make_console(path, password=password)
    swapped = unicodedata.normalize("NFC" if unicodedata.normalize("NFC", password) != password else "NFD", password)
    if swapped != password:                                              # same looking text, other code points
        assert other.post("/login", data={"password": swapped}).status_code == 401


def test_login_waits_only_after_a_wrong_password(db, monkeypatch):
    waits = []
    monkeypatch.setattr(console_app, "time", SimpleNamespace(sleep=waits.append))
    client = create_console(db, "http://127.0.0.1:1", KEY, SECRET, PASSWORD, secure_cookie=False).test_client()
    client.post("/login", data={"password": "nope"})
    client.post("/login", data={"password": PASSWORD})
    client.post("/login", data={"password": ""})
    assert waits == [1.0, 1.0]


def test_a_wrong_login_while_logged_in_does_not_log_out_and_a_right_one_rotates_the_token(db):
    client = make_console(db)
    login(client)
    old = token(client)
    assert client.post("/login", data={"password": "nope"}).status_code == 401
    assert client.get("/queue").status_code == 200
    login(client)                                                        # logging in again: new session, new token
    assert decide(client, 1, tok=old).status_code == 400
    assert decide(client, 1, tok=token(client)).status_code in (302,)


def test_decide_with_a_duplicated_decision_uses_the_first_value_and_calls_the_api_once(db):
    spy = Scripted()
    client = make_console(db, opener=spy)
    login(client)
    response = client.post("/queue/2/decision", data={"decision": ["legitimate", "fraud"], "version": ["nb-t1",
        "nb-old"],
                                                      "csrf_token": [token(client), "junk"], "extra": "1"})
    assert response.status_code == 302 and spy.calls == [("http://127.0.0.1:1/decisions",
                                                          {"prediction_id": 2, "decision": "legitimate"})]


def test_decide_with_a_bad_first_value_is_refused_even_if_a_later_one_is_good(db):
    client = make_console(db, opener=Forbidden())
    login(client)
    tok = token(client)
    assert client.post("/queue/2/decision", data={"decision": ["maybe", "fraud"], "version": "nb-t1",
                                                  "csrf_token": tok}).status_code == 400
    assert client.post("/queue/2/decision", data={"decision": "fraud", "version": "nb-t1", "csrf_token": ["bad",
        tok]}).status_code == 400


@pytest.mark.parametrize("decision", ["Fraud", "FRAUD", " fraud", "fraud ", "fraud\n", "fraud\x00", "fr\u0430ud",
                                      "fraud;legitimate",
                                      "legitimate,fraud", "NOT_FRAUD", "0", "true", "\u0641\u064a\u0631"])
def test_decision_values_must_match_exactly(db, decision):
    client = make_console(db, opener=Forbidden())
    login(client)
    assert decide(client, 2, decision).status_code == 400


@pytest.mark.parametrize("content_type", ["application/json", "text/plain", "application/xml",
                                          "application/octet-stream"])
def test_decision_with_a_non_form_body_is_a_400_and_never_reaches_the_api(db, content_type):
    client = make_console(db, opener=Forbidden())
    login(client)
    body = json.dumps({"decision": "fraud", "version": "nb-t1", "csrf_token": token(client)})
    assert post_raw(client, "/queue/2/decision", body, content_type).status_code == 400


def test_decision_sent_as_multipart_works_like_a_form(db):
    spy = Scripted()
    client = make_console(db, opener=spy)
    login(client)
    response = client.post("/queue/2/decision", content_type="multipart/form-data",
                           data={"decision": "fraud", "version": "nb-t1", "csrf_token": token(client)})
    assert response.status_code == 302 and len(spy.calls) == 1


def test_query_string_values_are_not_taken_as_form_values(db):
    client = make_console(db, opener=Forbidden())
    login(client)
    response = client.post("/queue/2/decision?decision=fraud&version=nb-t1&csrf_token=" + token(client))
    assert response.status_code == 400


def test_unicode_and_long_csrf_tokens_are_a_400_not_a_500(db):
    client = make_console(db, opener=Forbidden())
    login(client)
    for tok in ("\u0627" * 50, "\U0001F600", "a" * 7000, "a\x00b", "\ud800".encode("utf-8",
        "surrogatepass").decode("latin-1")):
        assert decide(client, 2, tok=tok).status_code == 400
    response = client.post("/queue/2/decision", data=b"decision=fraud&version=nb-t1&csrf_token=%ff%fe",
                           content_type="application/x-www-form-urlencoded")
    assert response.status_code == 400


def test_decision_body_over_the_limit_is_a_413_and_nothing_is_sent(db):
    client = make_console(db, opener=Forbidden())
    login(client)
    response = client.post("/queue/2/decision", data={"decision": "fraud", "version": "nb-t1",
                                                      "csrf_token": "x" * 9000})
    assert response.status_code == 413 and "Traceback" not in response.get_data(as_text=True)
    assert rows(db)[1][1] is None


def test_a_session_without_a_csrf_value_cannot_decide_with_an_empty_token(db):
    client = make_console(db, opener=Forbidden())
    with client.session_transaction() as s:
        s["user"] = True                                                 # logged in but no token stored yet
    both = {"decision": "fraud", "version": "nb-t1"}
    assert client.post("/queue/2/decision", data={**both, "csrf_token": ""}).status_code == 400
    assert client.post("/queue/2/decision", data=both).status_code == 400


@pytest.mark.parametrize("method", ["HEAD", "OPTIONS", "PUT", "DELETE", "PATCH", "TRACE", "PROPFIND"])
@pytest.mark.parametrize("path", ["/queue/2/decision", "/queue", "/login", "/logout", "/"])
def test_odd_methods_never_write_never_500_and_never_call_the_api(db, method, path):
    before = db.read_bytes()
    client = make_console(db, opener=Forbidden())
    login(client)
    response = client.open(path, method=method)
    assert response.status_code < 500 and "Traceback" not in response.get_data(as_text=True)
    assert db.read_bytes() == before


def test_head_returns_headers_and_no_body_and_options_lists_the_methods(db):
    client = make_console(db)
    login(client)
    head = client.head("/queue")
    assert head.status_code == 200 and head.get_data() == b"" and head.headers["Cache-Control"] == "no-store"
    allowed = client.options("/queue").headers["Allow"]
    assert "GET" in allowed and "POST" not in allowed
    assert "POST" in client.options("/queue/2/decision").headers["Allow"]
    assert client.get("/queue/2/decision").status_code == 405


@pytest.mark.parametrize("path", [
    "/queue/", "/queue//", "//queue", "/queue/2/decision/", "/queue/2//decision", "/queue/2/Decision", "/QUEUE",
    "/Login",
    "/queue/2.0/decision", "/queue/2e0/decision", "/queue/0x2/decision", "/queue/+2/decision", "/queue/ 2/decision",
    "/queue/%202/decision", "/queue/2%00/decision", "/queue/%00/decision", "/queue/2%2Fdecision",
    "/queue/..%2Fqueue/decision",
    "/static/", "/static", "/static/nothing.css", "/static/%2e%2e/app.py", "/static/..%2fapp.py",
    "/static/console.css%00", "/%2e%2e/%2e%2e/etc/passwd", "/favicon.ico", "/robots.txt", "/.git/config",
    "/queue/" + "9" * 5000 + "/decision", "/" + "a" * 5000, "/queue/\u0663/decision/x",
])
def test_odd_paths_are_404_or_a_login_redirect_never_a_500(db, path):
    client = make_console(db, opener=Forbidden())
    login(client)
    before = db.read_bytes()
    for response in (client.get(path), client.post(path, data={"decision": "fraud", "version": "nb-t1",
                                                               "csrf_token": "x"})):
        assert response.status_code in (301, 302, 308, 400, 404, 405), (path, response.status_code)
        assert b"Traceback" not in response.data and b"create_console" not in response.data
    assert db.read_bytes() == before


def test_a_unicode_digit_in_the_alert_number_is_never_a_server_error(db):
    client = make_console(db, opener=Scripted())
    login(client)
    response = client.post("/queue/\u0662/decision", data={"decision": "fraud", "version": "nb-t1",
                                                           "csrf_token": token(client)})
    assert response.status_code in (302, 404)


def test_static_path_traversal_over_real_http(db):
    with Served(console_app_for(db)) as console:
        for path in ("/static/%2e%2e/app.py", "/static/..%2fapp.py", "/static/%2e%2e%2fsettings.py",
                     "/%2e%2e/%2e%2e/%2e%2e/etc/passwd", "/static/console.css%00", "/static//etc/passwd",
                     "/static/%5c..%5capp.py"):
            status, _, body = raw(console, "GET", path)
            assert status in (308, 400, 404) and b"create_console" not in body and b"root:" not in body, path
        status, headers, body = raw(console, "GET", "/static/console.css")
        assert status == 200 and headers["X-Content-Type-Options"] == "nosniff" and b"{" in body


def raw(console, method, path, headers=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", console.port, timeout=5)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        response = conn.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        conn.close()


def test_real_http_head_options_and_a_hostile_host_header(db):
    with Served(console_app_for(db)) as console:
        status, headers, body = raw(console, "HEAD", "/login")
        assert status == 200 and body == b"" and int(headers["Content-Length"]) > 100
        status, headers, _ = raw(console, "OPTIONS", "/login")
        assert status == 200 and "POST" in headers["Allow"]
        status, headers, _ = raw(console, "GET", "/queue", {"Host": "evil.example", "X-Forwarded-Host": "evil.example"})
        assert status == 302 and "evil.example" not in headers["Location"]
        status, headers, body = raw(console, "POST", "/login", {"Content-Type": "application/x-www-form-urlencoded"},
                                    "password=" + "x" * 9000)
        assert status == 413 and b"Traceback" not in body


def test_real_http_very_long_request_line_and_header_do_not_crash_the_server(db):
    with Served(console_app_for(db)) as console:
        try:
            status, _, _ = raw(console, "GET", "/queue?version=" + "a" * 70000)
            assert status in (400, 414)
        except (http.client.HTTPException, ConnectionError, OSError):
            pass                                                         # the server may simply close the connection
        status, _, _ = raw(console, "GET", "/login", {"X-Big": "b" * 10000})
        assert status == 200                                             # still alive


def test_hostile_host_header_does_not_leak_into_redirects_with_the_test_client(db):
    client = make_console(db, opener=Scripted())
    login(client)
    response = client.post("/queue/2/decision", base_url="http://evil.example",
                           headers={"X-Forwarded-Host": "evil.example"},
                           data={"decision": "fraud", "version": "nb-t1", "csrf_token": token(client)})
    assert response.status_code in (302, 400) and "evil.example" not in response.headers.get("Location", "")


def test_security_headers_on_every_kind_of_error_answer(db):
    client = make_console(db, opener=Forbidden())
    login(client)
    answers = [client.get("/queue?version=bad%20v"), client.get("/nope"), client.put("/queue"),
               client.post("/login", data="x" * 9000), client.post("/queue/2/decision", data={}),
               client.post("/queue/999/decision", data={"decision": "fraud", "version": "nb-t1",
                                                        "csrf_token": token(client)})]
    assert sorted({a.status_code for a in answers}) == [400, 404, 405, 413]
    for response in answers:
        h = response.headers
        assert h["Content-Security-Policy"].startswith("default-src 'none'") and h["X-Frame-Options"] == "DENY"
        assert h["Cache-Control"] == "no-store"


def test_error_pages_have_the_fixed_wording_and_no_request_text(db):
    client = make_console(db)
    login(client)
    html = client.get("/queue", query_string={"version": "<script>alert(1)</script>"}).get_data(as_text=True)
    assert "Bad Request" in html and "<script>alert" not in html and "alert(1)" not in html
    html = client.get("/queue/<b>x</b>/decision").get_data(as_text=True)
    assert "<b>x</b>" not in html and "Not Found" in html


# =====================================================================================
# 4. session cookie: tampering, expiry, forgery
# =====================================================================================

def forge(app, data, age=0):
    """A correctly signed session cookie whose signature is `age` seconds old (negative = from the future)."""
    serializer = app.session_interface.get_signing_serializer(app)
    original = itsdangerous.timed.TimestampSigner.get_timestamp
    itsdangerous.timed.TimestampSigner.get_timestamp = lambda self: int(time.time()) - age
    try:
        return serializer.dumps(data)
    finally:
        itsdangerous.timed.TimestampSigner.get_timestamp = original


def client_with_cookie(db, value, **kw):
    app = console_app_for(db, **kw)
    client = app.test_client()
    client.set_cookie(COOKIE, value)
    return client


def current_cookie(client):
    return client.get_cookie(COOKIE).value


def test_the_forge_helper_gives_a_working_session(db):
    app = console_app_for(db)
    client = app.test_client()
    client.set_cookie(COOKIE, forge(app, {"user": True, "csrf": "abc"}))
    assert client.get("/queue").status_code == 200


@pytest.mark.parametrize("age,ok", [(0, True), (60, True), (8 * 3600 - 60, True), (8 * 3600 + 5, False),
                                    (9 * 3600, False), (24 * 3600 * 365, False), (-3600, False)])
def test_session_age_limit_of_eight_hours_and_a_cookie_from_the_future(db, age, ok):
    app = console_app_for(db)
    client = app.test_client()
    client.set_cookie(COOKIE, forge(app, {"user": True, "csrf": "abc"}, age=age))
    response = client.get("/queue")
    assert (response.status_code == 200) is ok
    if not ok:
        assert response.status_code == 302 and response.headers["Location"].endswith("/login")


def test_an_expired_session_cannot_decide_and_nothing_is_sent(db):
    app = console_app_for(db, opener=Forbidden())
    client = app.test_client()
    client.set_cookie(COOKIE, forge(app, {"user": True, "csrf": "abc"}, age=8 * 3600 + 60))
    response = client.post("/queue/2/decision", data={"decision": "fraud", "version": "nb-t1", "csrf_token": "abc"})
    assert response.status_code == 302 and response.headers["Location"].endswith("/login")
    assert rows(db)[1][1] is None


def test_a_fresh_login_works_after_the_old_cookie_expired(db):
    app = console_app_for(db)
    client = app.test_client()
    client.set_cookie(COOKIE, forge(app, {"user": True, "csrf": "abc"}, age=9 * 3600))
    assert client.get("/queue").status_code == 302
    login(client)
    assert client.get("/queue").status_code == 200


def test_negative_session_lifetime_expires_every_cookie_at_once(db):
    app = console_app_for(db)
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(seconds=-5)
    client = app.test_client()
    login(client)
    # the cookie is already too old when it comes back
    assert client.get("/queue").status_code == 302


def test_the_cookie_lifetime_in_the_header_is_about_eight_hours(db):
    client = make_console(db)
    header = login(client).headers["Set-Cookie"]
    expires = email.utils.parsedate_to_datetime(re.search(r"Expires=([^;]+)", header).group(1))
    left = (expires - datetime.now(timezone.utc)).total_seconds()
    assert 8 * 3600 - 120 < left <= 8 * 3600 + 5 and "Path=/" in header


@pytest.mark.parametrize("how", ["flip_signature", "flip_payload", "truncate", "empty", "garbage", "dots", "unicode",
                                 "swap_parts", "double", "huge"])
def test_a_tampered_cookie_is_ignored_and_means_logged_out(db, how):
    app = console_app_for(db)
    good = forge(app, {"user": True, "csrf": "abc"})
    payload, stamp, signature = good.split(".")
    # not the last character: it holds unused padding bits
    def flip(s):
        return s[:-3] + ("A" if s[-3] != "A" else "B") + s[-2:]

    value = {
        "flip_signature": f"{payload}.{stamp}.{flip(signature)}",
        "flip_payload": f"{flip(payload)}.{stamp}.{signature}",
        "truncate": good[:-10], "empty": "", "garbage": "x" * 50, "dots": "...",
        "unicode": "\u0627\u0644.\u0639.\u0631",
        "swap_parts": f"{signature}.{stamp}.{payload}", "double": good + "." + good, "huge": good + "A" * 2500,
    }[how]
    client = app.test_client()
    client.set_cookie(COOKIE, value)
    response = client.get("/queue")
    assert response.status_code == 302 and response.headers["Location"].endswith("/login")
    response = client.post("/queue/2/decision", data={"decision": "fraud", "version": "nb-t1", "csrf_token": "abc"})
    assert response.status_code == 302 and rows(db)[1][1] is None


def test_a_cookie_signed_with_another_secret_or_by_another_console_is_rejected(db):
    other = console_app_for(db, secret="another-console-secret-0123456789abcdef")
    client = client_with_cookie(db, forge(other, {"user": True, "csrf": "abc"}))
    assert client.get("/queue").status_code == 302


@pytest.mark.parametrize("user", [1, "True", "yes", "1", False, None, [], {}, 0, 1.0, {"user": True}])
def test_a_validly_signed_cookie_with_a_wrong_user_value_is_not_a_login(db, user):
    app = console_app_for(db)
    client = app.test_client()
    client.set_cookie(COOKIE, forge(app, {"user": user, "csrf": "abc"}))
    assert client.get("/queue").status_code == 302 and client.get("/").status_code == 302


def test_a_validly_signed_user_without_csrf_gets_a_token_and_can_then_decide(db):
    app = console_app_for(db, opener=Scripted())
    client = app.test_client()
    client.set_cookie(COOKIE, forge(app, {"user": True}))
    assert client.get("/queue").status_code == 200                       # the page builds the token on the way
    assert decide(client, 2).status_code == 302


def test_cookie_with_extra_unknown_keys_is_harmless(db):
    app = console_app_for(db)
    client = app.test_client()
    client.set_cookie(COOKIE, forge(app, {"user": True, "csrf": "c", "admin": True, "x": "\u0000"}))
    assert client.get("/queue").status_code == 200


def test_a_cookie_set_by_a_wrong_login_cannot_be_used_to_get_in(db):
    client = make_console(db)
    response = client.post("/login", data={"password": "nope"})
    assert response.status_code == 401 and client.get("/queue").status_code == 302


def test_a_cookie_from_before_logout_but_with_a_new_login_is_replaced(db):
    client = make_console(db)
    login(client)
    first = current_cookie(client)
    client.post("/logout", data={"csrf_token": token(client)})
    login(client)
    assert current_cookie(client) != first


@pytest.mark.xfail(strict=True,
                   reason="BUG (design limit): the session is a signed client-side cookie, so a copy of the "
                          "cookie taken before logout still logs in for up to 8 hours after the analyst logs out")
def test_a_copied_cookie_stops_working_after_the_analyst_logs_out(db):
    client = make_console(db)
    login(client)
    token(client)                                                        # make sure the csrf value is stored
    copy = current_cookie(client)
    client.post("/logout", data={"csrf_token": token(client)})
    thief = client_with_cookie(db, copy)
    assert thief.get("/queue").status_code == 302


def test_logout_without_login_or_with_a_bad_token_is_a_quiet_redirect(db):
    client = make_console(db)
    assert client.post("/logout").status_code == 302
    login(client)
    for data in ({}, {"csrf_token": ""}, {"csrf_token": "x" * 9000}, {"csrf_token": ["x", token(client)]}):
        response = client.post("/logout", data=data)
        assert response.status_code in (302, 413)
        assert client.get("/queue").status_code == 200
    assert client.get("/logout").status_code == 405


def test_session_cookie_is_not_sent_for_static_files_with_a_session_change(db):
    client = make_console(db)
    login(client)
    response = client.get("/static/console.css")
    assert response.status_code == 200 and "Cache-Control" in response.headers


# =====================================================================================
# 5. settings edges
# =====================================================================================

def env_for(db, **change):
    env = {"SHUBHA_DB": str(db), "SHUBHA_API_KEY": KEY, "SHUBHA_CONSOLE_SECRET": SECRET,
           "SHUBHA_CONSOLE_PASSWORD": PASSWORD}
    env.update({k: v for k, v in change.items() if v is not None})
    for k, v in change.items():
        if v is None:
            env.pop(k, None)
    return env


@pytest.mark.parametrize("value,ok", [
    ("a" * 11, False), ("a" * 12, True), ("a" * 13, True), ("", False), (" " * 20, False), (None, False),
    (" " + "a" * 11 + " ", False), ("  " + "a" * 12 + "\t", True), ("\n" + "a" * 11 + "\n", False),
    ("a" * 5 + " " + "a" * 6, True), ("\u00e9" * 11, False), ("\u00e9" * 12, True), ("\u0627" * 12, True),
    ("\U0001F600" * 11, False), ("\U0001F600" * 12, True), ("\u00a0" + "a" * 11, False),
    ("\u3000" + "a" * 12 + "\u3000", True),
])
def test_password_length_boundary_counts_characters_after_trimming(db, value, ok):
    env = env_for(db, SHUBHA_CONSOLE_PASSWORD=value)
    if ok:
        assert load_settings(env)["password"] == value.strip()
    else:
        with pytest.raises(ConfigError):
            load_settings(env)


@pytest.mark.parametrize("value,ok", [("k" * 15, False), ("k" * 16, True), (" " + "k" * 15 + " ", False),
                                      (" " + "k" * 16 + " ", True),
                                      ("\u00e9" * 15, False), ("\u00e9" * 16, True), ("k" * 8 + " " + "k" * 7, True)])
def test_api_key_length_boundary(db, value, ok):
    env = env_for(db, SHUBHA_API_KEY=value)
    if ok:
        assert load_settings(env)["api_key"] == value.strip()
    else:
        with pytest.raises(ConfigError):
            load_settings(env)


@pytest.mark.parametrize("value,ok", [("s" * 31, False), ("s" * 32, True), ("s" * 33, True), (" " + "s" * 31 + " ",
    False),
                                      ("\t" + "s" * 32 + "\n", True), ("\u00e9" * 31, False), ("\u00e9" * 32, True),
                                      ("s" * 16 + " " + "s" * 15, True), ("s" * 16 + " " + "s" * 14, False)])
def test_console_secret_length_boundary(db, value, ok):
    env = env_for(db, SHUBHA_CONSOLE_SECRET=value)
    if ok:
        assert load_settings(env)["secret_key"] == value.strip()
    else:
        with pytest.raises(ConfigError):
            load_settings(env)


def test_settings_with_whitespace_around_every_value_are_trimmed_and_the_console_works(tmp_path):
    path = tmp_path / "ws.db"
    build(path, [{"p": 0.9}])
    env = {"SHUBHA_DB": f"  {path}\n", "SHUBHA_API_KEY": f" {KEY}\t", "SHUBHA_CONSOLE_SECRET": f"\n{SECRET} ",
           "SHUBHA_CONSOLE_PASSWORD": f"  {PASSWORD}  ", "SHUBHA_API_URL": "  http://127.0.0.1:5000/  "}
    s = load_settings(env)
    assert s["api_key"] == KEY and s["secret_key"] == SECRET and s["password"] == PASSWORD
    assert s["api_url"] == "http://127.0.0.1:5000" and s["db_path"] == path
    client = create_console(**{**s, "secure_cookie": False, "login_delay": 0}).test_client()
    # the typed text is not trimmed
    assert client.post("/login", data={"password": f"  {PASSWORD}  "}).status_code == 401
    assert client.post("/login", data={"password": PASSWORD}).status_code == 302


def test_a_password_made_only_of_the_trimmed_text_logs_in_with_unicode_edges(tmp_path):
    path = tmp_path / "ws.db"
    build(path, [])
    env = env_for(path, SHUBHA_CONSOLE_PASSWORD="\u3000" + "\u0627\u0644\u0645\u0631\u0648\u0631-123456" + "\u3000")
    s = load_settings(env)
    client = create_console(**{**s, "secure_cookie": False, "login_delay": 0}).test_client()
    assert client.post("/login", data={"password": "\u0627\u0644\u0645\u0631\u0648\u0631-123456"}).status_code == 302


@pytest.mark.parametrize("a,b", [("SHUBHA_API_KEY", "SHUBHA_CONSOLE_SECRET"), ("SHUBHA_API_KEY",
    "SHUBHA_CONSOLE_PASSWORD"),
                                 ("SHUBHA_CONSOLE_SECRET", "SHUBHA_CONSOLE_PASSWORD")])
@pytest.mark.parametrize("pad", ["", " ", "\n\t"])
def test_two_settings_with_the_same_text_are_refused_even_with_different_padding(db, a, b, pad):
    shared = "shared-value-" + "x" * 30                                  # long enough for every minimum
    env = env_for(db, **{a: shared, b: pad + shared + pad})
    with pytest.raises(ConfigError) as error:
        load_settings(env)
    assert shared not in str(error.value)


def test_settings_that_differ_only_in_case_or_one_character_are_accepted(db):
    base = "Shared-Value-" + "x" * 30
    env = env_for(db, SHUBHA_API_KEY=base, SHUBHA_CONSOLE_SECRET=base.upper(), SHUBHA_CONSOLE_PASSWORD=base[:-1] + "y")
    assert load_settings(env)["api_key"] == base


def test_all_three_secrets_equal_is_one_error_and_names_no_value(db):
    value = "triple-" + "z" * 40
    env = env_for(db, SHUBHA_API_KEY=value, SHUBHA_CONSOLE_SECRET=value, SHUBHA_CONSOLE_PASSWORD=value)
    with pytest.raises(ConfigError) as error:
        load_settings(env)
    assert value not in str(error.value) and "different" in str(error.value)


@pytest.mark.parametrize("name", ["SHUBHA_DB", "SHUBHA_API_KEY", "SHUBHA_CONSOLE_SECRET", "SHUBHA_CONSOLE_PASSWORD"])
def test_a_missing_or_blank_required_setting_names_the_setting(db, name):
    for value in (None, "", "   \n"):
        with pytest.raises(ConfigError) as error:
            load_settings(env_for(db, **{name: value}))
        assert name in str(error.value)


def test_database_that_is_a_directory_or_has_only_some_tables_is_refused_with_names(tmp_path):
    with pytest.raises(ConfigError, match="existing file"):
        load_settings(env_for(tmp_path))
    partial = tmp_path / "partial.db"
    with closing(sqlite3.connect(partial)) as conn:
        conn.execute("CREATE TABLE predictions_log (prediction_id INTEGER)")
        conn.execute("CREATE TABLE accounts (account_id INTEGER)")
        conn.commit()
    with pytest.raises(ConfigError) as error:
        load_settings(env_for(partial))
    assert ("transactions" in str(error.value) and "transaction_types" in str(error.value)
            and "accounts" not in str(error.value))
    assert partial.read_bytes()[:6] == b"SQLite"


def test_checking_the_database_never_changes_or_creates_files(tmp_path):
    path = tmp_path / "d.db"
    build(path, [{"p": 0.9}])
    before, names = path.read_bytes(), sorted(p.name for p in tmp_path.iterdir())
    load_settings(env_for(path))
    assert path.read_bytes() == before and sorted(p.name for p in tmp_path.iterdir()) == names
    with pytest.raises(ConfigError):
        load_settings(env_for(tmp_path / "missing.db"))
    assert sorted(p.name for p in tmp_path.iterdir()) == names


@pytest.mark.parametrize("url,expected", [
    (None, "http://127.0.0.1:5000"), ("", "http://127.0.0.1:5000"), ("  \t ", "http://127.0.0.1:5000"),
    ("http://localhost:5000", "http://localhost:5000"), ("http://LOCALHOST:5000", "http://LOCALHOST:5000"),
    ("http://[::1]:5000", "http://[::1]:5000"), ("http://127.0.0.1", "http://127.0.0.1"),
    (" http://127.0.0.1:8000/ ", "http://127.0.0.1:8000"), ("http://127.0.0.1:5000//", "http://127.0.0.1:5000"),
    ("https://api.example.com/v1/", "https://api.example.com/v1"),
])
def test_api_url_forms_that_are_accepted(db, url, expected):
    assert load_settings(env_for(db, SHUBHA_API_URL=url))["api_url"] == expected


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:99999", "http://127.0.0.1:abc", "127.0.0.1:5000", "//127.0.0.1:5000", "http://", "http:///x",
    "http://0.0.0.0:5000", "http://localhost.evil.com:5000", "http://127.0.0.1.evil.com", "http://127.0.0.1:5000/?a=b",
    "http://127.0.0.1:5000#frag", "http://127.0.0.1:5000/x;p=1", "http://user@127.0.0.1:5000",
    "http://:pw@127.0.0.1:5000",
    "javascript:alert(1)", "file:///etc/passwd", "gopher://127.0.0.1", "http://[::1", "http://exa mple.com",
    "http://example.com:80",
    "http://10.0.0.5:5000", "http://169.254.169.254/latest",
])
def test_api_url_forms_that_are_refused_and_no_secret_is_in_the_message(db, url):
    with pytest.raises(ConfigError) as error:
        load_settings(env_for(db, SHUBHA_API_URL=url))
    assert (str(error.value).startswith("SHUBHA_API_URL") and KEY not in str(error.value)
            and SECRET not in str(error.value))


def test_a_password_inside_the_api_url_is_not_repeated_in_the_error(db):
    with pytest.raises(ConfigError) as error:
        load_settings(env_for(db, SHUBHA_API_URL="http://admin:hunter2-password@127.0.0.1:5000"))
    assert "hunter2" not in str(error.value) and "admin" not in str(error.value)


@pytest.mark.parametrize("flag", ["true", "yes", "0", "", "2", "on", "TRUE"])
def test_only_the_exact_text_1_opens_the_remote_http_switch_and_the_insecure_cookie(db, flag):
    with pytest.raises(ConfigError):
        load_settings(env_for(db, SHUBHA_API_URL="http://api.example.com", SHUBHA_CONSOLE_ALLOW_REMOTE_API=flag))
    assert load_settings(env_for(db, SHUBHA_CONSOLE_INSECURE_COOKIE=flag))["secure_cookie"] is True


def test_settings_result_has_exactly_the_arguments_create_console_needs(db):
    s = load_settings(env_for(db))
    assert set(s) == {"db_path", "api_url", "api_key", "secret_key", "password", "secure_cookie"}
    assert create_console(**s).test_client().get("/login").status_code == 200


def test_app_from_env_starts_even_when_the_api_is_down_and_warns_without_a_secret(db, caplog):
    logging.getLogger("shubha.console.app").disabled = False          # tests/conftest.py silences it; restored after
    env = env_for(db, SHUBHA_API_URL="http://127.0.0.1:1")
    with caplog.at_level(logging.WARNING):
        app = app_from_env(env)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "not answering" in text and KEY not in text and SECRET not in text and PASSWORD not in text
    assert app.test_client().get("/login").status_code == 200


def test_app_from_env_is_quiet_when_the_api_answers_health(db, caplog):
    logging.getLogger("shubha.console.app").disabled = False          # tests/conftest.py silences it; restored after
    with live_api(db) as api, caplog.at_level(logging.WARNING):
        app_from_env(env_for(db, SHUBHA_API_URL=api.url))
    assert "not answering" not in "\n".join(r.getMessage() for r in caplog.records)


def test_app_from_env_warns_when_the_health_answer_is_not_200(db, caplog):
    logging.getLogger("shubha.console.app").disabled = False          # tests/conftest.py silences it; restored after
    from werkzeug.wrappers import Response
    bad = Served(lambda environ, start: Response("nope", status=503)(environ, start))
    with bad, caplog.at_level(logging.WARNING):
        app_from_env(env_for(db, SHUBHA_API_URL=bad.url))
    assert "not answering" in "\n".join(r.getMessage() for r in caplog.records)


def test_app_from_env_with_a_bad_setting_raises_before_any_request(db):
    with pytest.raises(ConfigError):
        app_from_env(env_for(db, SHUBHA_CONSOLE_PASSWORD="short"))


@pytest.mark.parametrize("name", ["api_url", "api_key", "secret_key", "password"])
@pytest.mark.parametrize("bad", [None, 123, b"bytes", ["x"], {"a": 1}, False, ""])
def test_create_console_refuses_non_text_or_empty_values(db, name, bad):
    values = {"api_url": "http://127.0.0.1:1", "api_key": KEY, "secret_key": SECRET, "password": PASSWORD}
    values[name] = bad
    with pytest.raises(ValueError) as error:
        create_console(db, values["api_url"], values["api_key"], values["secret_key"], values["password"])
    assert name in str(error.value) and SECRET not in str(error.value)


def test_secure_cookie_flag_follows_the_argument_and_false_like_values(db):
    for value, secure in ((True, True), (False, False), (1, True), (0, False), ("", False), ("x", True), (None, False)):
        app = create_console(db, "http://127.0.0.1:1", KEY, SECRET, PASSWORD, secure_cookie=value, login_delay=0)
        header = app.test_client().post("/login", data={"password": PASSWORD},
                                        base_url="https://localhost").headers["Set-Cookie"]
        assert ("Secure" in header) is secure


def test_the_default_console_never_follows_a_redirect_with_the_key(db):
    # the API address answers 307 to another local server: the console must not send the key on to it
    hits = []
    from werkzeug.wrappers import Response

    def target(environ, start):
        hits.append(environ.get("HTTP_AUTHORIZATION"))
        return Response("{}", content_type="application/json")(environ, start)

    with Served(target) as final:
        def redirector(environ, start):
            return Response("", status=307, headers={"Location": final.url + "/decisions"})(environ, start)

        with Served(redirector) as redirect:
            client = make_console(db, redirect.url, opener=None)
            login(client)
            html = page(client, decide(client, 2).headers["Location"])
    assert hits == [] and "The decision could not be saved" in html and rows(db)[1][1] is None
