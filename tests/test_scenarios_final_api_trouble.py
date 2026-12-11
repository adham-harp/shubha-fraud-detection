"""Scenario 5: the scoring API is down, slow, rude or sends garbage while an analyst uses the Try page and the
decision buttons: always one fixed sentence, never a 500, never a leak of the API's text, and no data lost (the
alert stays in the queue, the typed form comes back filled in, the database is untouched by the console)."""
import json
import shutil
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from shubha import replay_score
from shubha.console import app as console_app
from shubha.console import try_ai
from tests.test_scenarios_final_helpers import (  # noqa: F401
    KEY,
    VERSION,
    alert_ids,
    csrf,
    decide,
    login,
    make_console,
    open_count,
    scored_template,
    sql,
    text,
)

LEAK = "LEAK-FROM-THE-API-77c1"
GOOD = {"prediction_id": 5, "probability": 0.8, "verdict": "FRAUD", "model_version": VERSION,
        "reasons": ["Rule: the sender emptied the account", "Model: the type is TRANSFER"]}
FORM = {"type": "TRANSFER", "amount": "1234.50", "sender_before": "1234.50", "receiver_before": "0"}


class Rude:
    """A stub API: `behaviour(handler)` decides what every request gets; every request is recorded."""

    def __init__(self):
        self.calls = []
        self.behaviour = self.ok
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def handle_any(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length)
                stub.calls.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
                try:
                    stub.behaviour(self)
                except (BrokenPipeError, ConnectionError):
                    pass

            do_GET = do_POST = handle_any

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()

    @staticmethod
    def send(handler, status, payload, content_type="application/json", extra=()):
        handler.send_response(status)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(len(payload)))
        for name, value in extra:
            handler.send_header(name, value)
        handler.end_headers()
        handler.wfile.write(payload)

    def ok(self, handler):
        self.send(handler, 200, json.dumps(GOOD).encode())


@pytest.fixture
def rude():
    stub = Rude()
    yield stub
    stub.stop()


@pytest.fixture
def setup(rude, scored_template, tmp_path, monkeypatch):
    monkeypatch.setattr(replay_score, "TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(try_ai, "TIMEOUT_SECONDS", 0.5)
    db = tmp_path / "t.db"
    shutil.copy(scored_template, db)
    client = make_console(db, rude.url).test_client()
    login(client)
    return client, db, rude


# ---------------------------------------------------------------- behaviours

def status(code, body=b"{}"):
    return lambda stub, handler: Rude.send(handler, code, body)


def abrupt_close(stub, handler):
    handler.connection.shutdown(socket.SHUT_RDWR)
    handler.connection.close()


def half_answer(stub, handler):
    handler.send_response(200)
    handler.send_header("Content-Length", "500")
    handler.end_headers()
    handler.wfile.write(b'{"probability": 0.')
    handler.wfile.flush()
    handler.connection.close()


def slow(stub, handler):
    time.sleep(1.5)
    Rude.send(handler, 200, json.dumps(GOOD).encode())


def redirect(stub, handler):
    Rude.send(handler, 302, b"", extra=(("Location", "http://evil.example/steal"),))


def garbage(payload, content_type="application/json"):
    return lambda stub, handler: Rude.send(handler, 200, payload, content_type)


def leaking(code):
    body = json.dumps({"error": LEAK, "trace": "Traceback (most recent call last): " + LEAK}).encode()
    return lambda stub, handler: Rude.send(handler, code, body)


BEHAVIOURS = {
    "abrupt close": abrupt_close, "half answer": half_answer, "slow": slow, "redirect": redirect,
    "empty body": garbage(b""), "text": garbage(b"LEAK-FROM-THE-API-77c1 plain text", "text/plain"),
    "html": garbage(b"<html><body>LEAK-FROM-THE-API-77c1</body></html>", "text/html"),
    "list": garbage(b"[1, 2, 3]"), "null": garbage(b"null"), "number": garbage(b"42"), "truncated": garbage(b'{"verdict": "FR'),
    "bad utf8": garbage(b'{"verdict": "\xff\xfe"}'), "huge": garbage(b'{"a": "' + b"x" * 70_000 + b'"}'),
    "deep nesting": garbage(b"[" * 100_000 + b"]" * 100_000), "nan": garbage(b'{"probability": NaN}'),
    "500": leaking(500), "502": leaking(502), "503": leaking(503), "504": leaking(504), "429": leaking(429),
    "401": leaking(401), "403": leaking(403), "404 leaking": leaking(404), "418": leaking(418),
}
TRY_FIXED = {"unauthorized": try_ai.API_MESSAGES["unauthorized"], "failed": try_ai.API_MESSAGES["failed"],
             "unreachable": try_ai.API_MESSAGES["unreachable"], "unusable": try_ai.API_MESSAGES["unusable"],
             "rejected": try_ai.API_MESSAGES["rejected"]}


def try_submit(client, **fields):
    data = {"csrf_token": csrf(client, "/try"), **FORM, **fields}
    return client.post("/try", data=data, follow_redirects=True)


def one_fixed_sentence(page):
    present = [k for k, v in TRY_FIXED.items() if v in page]
    assert len(present) == 1, present
    return present[0]


def clean(page):
    assert LEAK not in page and "Traceback" not in page and "evil.example" not in page
    assert KEY not in page


# ---------------------------------------------------------------- Try the AI

@pytest.mark.parametrize("name", sorted(BEHAVIOURS))
def test_try_page_survives_every_kind_of_api_trouble(setup, name):
    client, db, rude = setup
    rude.behaviour = lambda handler: BEHAVIOURS[name](rude, handler)
    response = try_submit(client)
    page = response.get_data(as_text=True)
    assert response.status_code == 200, name
    clean(page)
    one_fixed_sentence(page)
    assert 'id="result-title"' not in page                              # no invented result
    for field in ("1234.50",):
        assert f'value="{field}"' in page                               # the typed form comes back filled in


def test_a_down_api_gives_the_unreachable_sentence(setup):
    client, db, rude = setup
    rude.stop()
    page = try_submit(client).get_data(as_text=True)
    assert one_fixed_sentence(page) == "unreachable"


@pytest.mark.parametrize("code,key", [(401, "unauthorized"), (400, "rejected"), (500, "failed"), (503, "failed"),
                                      (404, "failed"), (429, "failed")])
def test_each_status_maps_to_its_own_fixed_sentence(setup, code, key):
    client, db, rude = setup
    rude.behaviour = lambda handler: leaking(code)(rude, handler)
    assert one_fixed_sentence(try_submit(client).get_data(as_text=True)) == key


def test_a_slow_api_is_cut_off_and_the_page_comes_back(setup):
    client, db, rude = setup
    rude.behaviour = lambda handler: slow(rude, handler)
    started = time.monotonic()
    page = try_submit(client).get_data(as_text=True)
    assert time.monotonic() - started < 1.4
    assert one_fixed_sentence(page) == "unreachable"


def test_the_redirect_is_never_followed_and_the_key_is_never_sent_elsewhere(setup):
    client, db, rude = setup
    seen = []
    rude.behaviour = lambda handler: redirect(rude, handler)
    try_submit(client)
    assert len(rude.calls) == 1 and rude.calls[0]["auth"] == "Bearer " + KEY


@pytest.mark.parametrize("bad", [
    {"verdict": "MAYBE"}, {"verdict": None}, {"probability": 1.5}, {"probability": -0.1}, {"probability": "0.5"},
    {"probability": True}, {"probability": None}, {"reasons": "text"}, {"reasons": [1, 2]}, {"reasons": ["r"] * 6},
    {"model_version": "bad version!"}, {"model_version": 3}, {"model_version": None}, {"model_version": "x" * 101}])
def test_a_200_answer_of_the_wrong_shape_is_unusable(setup, bad):
    client, db, rude = setup
    answer = json.dumps({**GOOD, **bad}).encode()
    rude.behaviour = lambda handler: Rude.send(handler, 200, answer)
    page = try_submit(client).get_data(as_text=True)
    assert one_fixed_sentence(page) == "unusable" and 'id="result-title"' not in page


def test_hostile_reasons_from_the_api_are_escaped_and_limited(setup):
    client, db, rude = setup
    evil = {**GOOD, "reasons": ["Rule: <script>alert(1)</script>", "Model: \"><img src=x onerror=alert(1)>",
                                "Model: " + "A" * 5000, "Model: ‮\u0000\x1b[31mred", "plain <b>bold</b>"]}
    rude.behaviour = lambda handler: Rude.send(handler, 200, json.dumps(evil).encode())
    page = try_submit(client).get_data(as_text=True)
    assert "<script>alert" not in page and "<img src=x" not in page and "<b>bold" not in page
    assert "A" * 201 not in page and "\x1b" not in page and "‮" not in page
    assert 'id="result-title"' in page


def test_trouble_never_leaves_a_result_for_the_next_page_view(setup):
    client, db, rude = setup
    rude.behaviour = lambda handler: status(500)(rude, handler)
    try_submit(client)
    second = text(client, "/try")
    assert not any(v in second for v in TRY_FIXED.values())


def test_after_trouble_a_good_answer_works_again(setup):
    client, db, rude = setup
    rude.behaviour = lambda handler: status(503)(rude, handler)
    assert one_fixed_sentence(try_submit(client).get_data(as_text=True)) == "failed"
    rude.behaviour = rude.ok
    page = try_submit(client).get_data(as_text=True)
    assert 'id="result-title"' in page and not any(v in page for v in TRY_FIXED.values())


def test_the_try_page_never_writes_to_the_database_itself(setup):
    client, db, rude = setup
    before = db.read_bytes()
    for behaviour in (rude.ok, lambda handler: status(500)(rude, handler), lambda handler: abrupt_close(rude, handler)):
        rude.behaviour = behaviour
        try_submit(client)
    assert db.read_bytes() == before


# ---------------------------------------------------------------- the decision buttons

def first_alert(client):
    return alert_ids(text(client, "/queue"))[0]


def decision_state(db):
    return sql(db, "SELECT prediction_id, analyst_decision, reviewed_at FROM predictions_log ORDER BY 1")


@pytest.mark.parametrize("name", sorted(BEHAVIOURS))
def test_a_decision_with_a_troubled_api_gives_a_fixed_sentence_and_keeps_the_alert(setup, name):
    client, db, rude = setup
    rude.behaviour = lambda handler: BEHAVIOURS[name](rude, handler)
    before = decision_state(db)
    alert, total = first_alert(client), open_count(text(client, "/queue"))
    response = decide(client, alert, "fraud")
    assert response.status_code == 302, name
    page = text(client, "/queue")
    clean(page)
    assert any(t in page for t in (console_app.SAVE_FAILED[1], console_app.MESSAGES[200][1],
                                   console_app.MESSAGES[404][1], console_app.MESSAGES[409][1]))
    assert decision_state(db) == before                                   # the stub saved nothing
    assert open_count(page) == total and alert in alert_ids(page)         # the alert is still waiting


def test_a_down_api_for_decisions_gives_the_try_again_sentence(setup):
    client, db, rude = setup
    alert = first_alert(client)
    rude.stop()
    assert decide(client, alert).status_code == 302
    assert console_app.SAVE_FAILED[1] in text(client, "/queue")


@pytest.mark.parametrize("code,sentence", [(200, console_app.MESSAGES[200][1]), (404, console_app.MESSAGES[404][1]),
                                           (409, console_app.MESSAGES[409][1]), (400, console_app.SAVE_FAILED[1]),
                                           (401, console_app.SAVE_FAILED[1]), (500, console_app.SAVE_FAILED[1]),
                                           (503, console_app.SAVE_FAILED[1])])
def test_decision_statuses_map_to_fixed_sentences(setup, code, sentence):
    client, db, rude = setup
    rude.behaviour = lambda handler: leaking(code)(rude, handler)
    decide(client, first_alert(client))
    page = text(client, "/queue")
    assert sentence in page
    clean(page)
    assert sum(m in page for m in (console_app.MESSAGES[200][1], console_app.MESSAGES[404][1],
                                   console_app.MESSAGES[409][1], console_app.SAVE_FAILED[1])) == 1


def test_a_decision_request_carries_exactly_the_id_the_decision_and_the_key(setup):
    client, db, rude = setup
    alert = first_alert(client)
    decide(client, alert, "legitimate")
    assert len(rude.calls) == 1
    call = rude.calls[0]
    assert call["path"] == "/decisions" and call["auth"] == "Bearer " + KEY
    assert json.loads(call["body"]) == {"prediction_id": alert, "decision": "legitimate"}


def test_trouble_then_recovery_saves_the_decision_once(setup, scored_template):
    """First attempt fails, the analyst clicks again: the second attempt goes through the real API once."""
    from tests.test_scenarios_final_helpers import Served, real_api
    client, db, rude = setup
    alert = first_alert(client)
    rude.behaviour = lambda handler: status(500)(rude, handler)
    decide(client, alert, "fraud")
    assert decision_state(db)[alert - 1][1] is None
    with Served(real_api(db)) as real:
        healed = make_console(db, real.url).test_client()
        login(healed)
        assert decide(healed, alert, "fraud").status_code == 302
        assert decide(healed, alert, "fraud").status_code == 404
    assert decision_state(db)[alert - 1][1] == "fraud"


def test_no_call_is_made_for_alerts_that_are_not_open_or_bad_tokens(setup):
    client, db, rude = setup
    alert = first_alert(client)
    assert client.post(f"/queue/{alert}/decision", data={"decision": "fraud", "version": VERSION}).status_code == 400
    assert decide(client, 99999999).status_code == 404
    assert decide(client, alert, "maybe").status_code == 400
    assert rude.calls == []


def test_the_key_a_console_cannot_send_gives_the_fixed_sentence_not_a_500(scored_template, tmp_path, rude):
    """A console key with a character that cannot go into a header (the API itself would refuse such a key)."""
    from shubha.console.app import create_console
    db = tmp_path / "u.db"
    shutil.copy(scored_template, db)
    app = create_console(db, rude.url, "key-\u2713-0123456789abcdef", "s" * 40, "analyst-password-1", secure_cookie=False,
                         login_delay=0)
    client = app.test_client()
    client.post("/login", data={"password": "analyst-password-1"})
    alert = first_alert(client)
    assert decide(client, alert).status_code == 302
    assert console_app.SAVE_FAILED[1] in text(client, "/queue")
    page = try_submit(client).get_data(as_text=True)
    assert one_fixed_sentence(page) == "unreachable"
    assert rude.calls == []
