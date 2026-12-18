"""Tests for the console's "Try the AI" page (FR7): login, CSRF, strict number parsing, the request the page
sends, every kind of API trouble, Post/Redirect/Get, the examples, and a run through the REAL model and API."""
import json
import re
import socket
import sqlite3
import threading
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from werkzeug.serving import make_server

from shubha.console import try_ai
from shubha.web.app import ALLOWED_TYPES, validate
from shubha.web.settings import app_from_env
from tests.test_console import KEY, build_db, login, make_console, token

ROOT = Path(__file__).resolve().parents[1]
MODEL_V3 = str(ROOT / "models" / "nb_v4.json")
HOSTILE = "<script>alert(1)</script>\"'&"
LEAK = "LEAK-FROM-THE-API-9f3"
FIXED = try_ai.API_MESSAGES
GOOD_ANSWER = {"prediction_id": 7, "probability": 0.875, "verdict": "FRAUD", "model_version": "nb-stub",
               "reasons": ["Rule: The sender used a new device from another city or country, "
                       "after failed sign-in attempts.",
                           "Model: The sender used a new device."]}
VALID = {"type": "TRANSFER", "hour": "10", "amount": "100", "amount_vs_avg": "2.5", "new_device": "1",
         "location_change": "other_city", "tx_count_1h": "1", "new_recipient": "1", "recipient_reports": "0",
         "failed_logins_24h": "1", "sender_account_age_days": "200", "recipient_account_age_days": "40",
         "channel": "ussd", "kyc_level": "basic"}


# ---------------------------------------------------------------- a stub of the scoring API

class StubApi:
    """A tiny HTTP server that records every POST and answers with whatever `reply` says."""

    def __init__(self):
        self.requests = []
        self.reply = lambda: (200, json.dumps(GOOD_ANSWER).encode())
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                stub.requests.append({"path": self.path, "auth": self.headers.get("Authorization"),
                                      "body": json.loads(body)})
                try:
                    status, payload = stub.reply()
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionError):
                    pass

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def stub():
    api = StubApi()
    yield api
    api.stop()


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "c.db"
    build_db(path, [{"p": 0.9, "version": "nb-stub"}, {"p": 0.8, "version": "nb-stub"}])
    return path


@pytest.fixture
def client(db, stub):
    c = make_console(db, stub.url)
    login(c)
    return c


def submit(client, follow=False, **fields):
    """POST /try with a valid CSRF token; a field set to None is left out."""
    data = {"csrf_token": token(client, "/try"), **VALID, **fields}
    data = {k: v for k, v in data.items() if v is not None}
    return client.post("/try", data=data, follow_redirects=follow)


def text_of(response):
    return response.get_data(as_text=True)


def fixed_sentence_only(page, key):
    """The page shows the one fixed sentence for `key` and none of the others."""
    assert FIXED[key] in page
    for other, sentence in FIXED.items():
        if other != key:
            assert sentence not in page
    assert LEAK not in page and "Traceback" not in page and 'id="result-title"' not in page


# ---------------------------------------------------------------- login, CSRF, size

def test_try_needs_login(db, stub):
    c = make_console(db, stub.url)
    for response in (c.get("/try"), c.get("/try?example=normal"), c.post("/try", data=VALID)):
        assert response.status_code == 302 and response.headers["Location"].endswith("/login")
    assert stub.requests == []


def test_a_login_redirect_does_not_reveal_the_form(db, stub):
    page = text_of(make_console(db, stub.url).get("/try", follow_redirects=True))
    assert "Password" in page or "password" in page
    assert "Check this payment" not in page


def test_get_shows_an_empty_form_with_plain_words(client):
    page = text_of(client.get("/try"))
    assert 'name="csrf_token"' in page and "Check this payment" in page
    for label in ("What kind of payment is it?", "How much money is moved?", "At what hour of the day?",
                  "How many times bigger is it than this customer usually pays?", "Is it a new device?",
                  "Where is the customer?", "How many transactions did the sender make in the last hour?",
                  "Is the recipient new to the sender?", "How many fraud reports exist against the recipient?",
                  "How many failed sign-ins in the last 24 hours?", "How old is the sender account, in days?",
                  "How old is the recipient account, in days?", "How was it sent?", "How was the sender identified?"):
        assert label in page
    assert "balance" not in page.lower()
    assert 'id="result-title"' not in page


def test_get_does_not_call_the_api_or_log_anything(client, stub):
    client.get("/try")
    client.get("/try?example=normal")
    assert stub.requests == []


@pytest.mark.parametrize("make_data", [
    lambda t: {**VALID},                                  # no token
    lambda t: {**VALID, "csrf_token": ""},
    lambda t: {**VALID, "csrf_token": t + "x"},
    lambda t: {**VALID, "csrf_token": t[:-1]},
    lambda t: {**VALID, "csrf_token": "wrong"},
    lambda t: {**VALID, "csrf_token": t.upper()},
])
def test_missing_or_wrong_csrf_is_a_400_and_nothing_is_sent(client, stub, make_data):
    response = client.post("/try", data=make_data(token(client, "/try")))
    assert response.status_code == 400
    assert stub.requests == []


def test_a_csrf_token_in_the_query_string_does_not_count(client, stub):
    t = token(client, "/try")
    assert client.post(f"/try?csrf_token={t}", data=VALID).status_code == 400
    assert stub.requests == []


def test_a_duplicated_csrf_token_is_refused(client, stub):
    t = token(client, "/try")
    assert client.post("/try", data={**VALID, "csrf_token": [t, "other"]}).status_code == 400
    assert stub.requests == []


def test_an_oversized_body_is_refused_before_anything_is_sent(client, stub):
    t = token(client, "/try")
    response = client.post("/try", data={**VALID, "csrf_token": t, "amount": "1" * 20000})
    assert response.status_code == 413 and stub.requests == []
    assert "Traceback" not in text_of(response)


def test_an_invalid_amount_is_marked_for_screen_readers(client, stub):
    t = token(client, "/try")
    response = client.post("/try", data={**VALID, "csrf_token": t, "amount": "abc"})
    html = response.get_data(as_text=True)
    assert 'aria-invalid="true"' in html
    assert 'role="alert"' in html
    assert stub.requests == []


def test_a_json_post_is_not_a_form_post(client, stub):
    assert client.post("/try", json=VALID).status_code == 400
    assert stub.requests == []


@pytest.mark.parametrize("method", ["put", "delete", "patch"])
def test_other_methods_are_refused(client, method):
    assert getattr(client, method)("/try").status_code == 405


def test_the_page_has_the_security_headers(client):
    for response in (client.get("/try"), submit(client)):
        h = response.headers
        assert "default-src 'none'" in h["Content-Security-Policy"] and h["Cache-Control"] == "no-store"
        assert h["X-Frame-Options"] == "DENY"


# ---------------------------------------------------------------- parsing numbers

GOOD_NUMBERS = ["0", "1", "250", "250.5", "250.50", "0.01", "00012", "007.10", "99999999999"[:10], "10000000000",
                "10000000000.00", " 5 ", "123456789.99"]
BAD_NUMBERS = [
    "", " ", "   ", "\t", "\n", "nan", "NaN", "inf", "-inf", "Infinity", "infinity", "1e5", "1E5", "1e999", "1e-3",
    "1_000", "1,000", "1 000", "1.000,5", "-5", "-0", "+5", "--5", "0x10", "0b1", "1.", ".5", ".", "1.2.3", "1..2",
    "250.555", "250.001", "10000000000.01", "10000000001", "99999999999", "1" * 15, "1" * 11,
        "\u0663\u0665\u0660", "１２３",
    "①", "²", "5\n", "\n5", "5\t5", "5\x00", "5%", "$5", "5 USD", "five", "None", "true", "∞", "²5", "५०",
    "5" * 30, "0" * 15, "1/2", "(5)", "5e", "e5", HOSTILE,
]


@pytest.mark.parametrize("text", GOOD_NUMBERS)
def test_parse_number_accepts_plain_decimals(text):
    value = try_ai.parse_number(text)
    assert value is not None and 0 <= value <= try_ai.MAX_NUMBER


@pytest.mark.parametrize("text", BAD_NUMBERS)
def test_parse_number_refuses_everything_else(text):
    assert try_ai.parse_number(text) is None


@pytest.mark.parametrize("value", [None, 5, 5.5, [], b"5", object()])
def test_parse_number_refuses_non_text(value):
    assert try_ai.parse_number(value) is None


@pytest.mark.parametrize("text", [t for t in GOOD_NUMBERS if t.strip(" ") not in ("0",)])
def test_good_numbers_reach_the_api(client, stub, text):
    response = submit(client, amount=text)
    assert response.status_code == 302 and len(stub.requests) == 1


@pytest.mark.parametrize("field", ["amount", "amount_vs_avg"])
@pytest.mark.parametrize("text", BAD_NUMBERS)
def test_bad_numbers_get_one_fixed_sentence_and_nothing_is_sent(client, stub, field, text):
    response = submit(client, **{field: text})
    page = text_of(response)
    assert response.status_code == 400 and stub.requests == []
    assert try_ai.FIELD_ERRORS[field].replace("'", "&#39;") in page or try_ai.FIELD_ERRORS[field] in page
    assert HOSTILE not in page and "<script>alert" not in page
    if text.strip() and "<" not in text and text.isascii():
        assert f'value="{text}"' not in page          # the bad text is not put back into the form


@pytest.mark.parametrize("text", ["0", "0.0", "0.00", "000"])
def test_an_amount_of_zero_is_refused_but_a_usual_ratio_of_zero_is_fine(client, stub, text):
    assert submit(client, amount=text).status_code == 400
    assert stub.requests == []
    assert submit(client, amount_vs_avg=text).status_code == 302
    assert len(stub.requests) == 1


def test_the_bounds_are_exact(client, stub):
    assert submit(client, amount="10000000000.00").status_code == 302
    assert submit(client, amount="10000000000.01").status_code == 400
    assert submit(client, amount_vs_avg="1000").status_code == 302
    assert submit(client, amount_vs_avg="1000.01").status_code == 400
    assert len(stub.requests) == 2


@pytest.mark.parametrize("field, limit", [("hour", 23), ("tx_count_1h", 10_000), ("recipient_reports", 10_000),
                                          ("failed_logins_24h", 10_000), ("sender_account_age_days", 100_000),
                                          ("recipient_account_age_days", 100_000)])
def test_whole_number_fields_have_exact_bounds(client, stub, field, limit):
    assert submit(client, **{field: str(limit)}).status_code == 302
    for bad in (str(limit + 1), "-1", "1.5", "1e2", "", " ", "abc", "\u0663", "1,0", HOSTILE, "9" * 30):
        response = submit(client, **{field: bad})
        assert response.status_code == 400 and HOSTILE not in text_of(response)
    assert len(stub.requests) == 1


@pytest.mark.parametrize("field", ["new_device", "new_recipient", "location_change", "channel", "kyc_level"])
@pytest.mark.parametrize("bad", ["", "2", "yes", "app ", "FOREIGN", "x" * 3000, HOSTILE])
def test_a_choice_outside_the_list_is_refused(client, stub, field, bad):
    response = submit(client, **{field: bad})
    assert response.status_code == 400 and stub.requests == [] and try_ai.CHOICE_ERROR in text_of(response)
    assert HOSTILE not in text_of(response)


@pytest.mark.parametrize("kind", ["", "payment", "Transfer", "TRANSFER ", " TRANSFER", "TRANSFER\n", "ATM", "WIRE",
                                  "CASH-OUT", "CASH_OUT;", "1", "0", HOSTILE, "TRANSFER,PAYMENT", "x" * 5000])
def test_a_bad_type_is_refused_with_a_fixed_sentence(client, stub, kind):
    response = submit(client, type=kind)
    page = text_of(response)
    assert response.status_code == 400 and stub.requests == []
    assert try_ai.FIELD_ERRORS["type"] in page and HOSTILE not in page and "x" * 100 not in page


@pytest.mark.parametrize("field", try_ai.FIELDS)
def test_a_missing_field_is_refused(client, stub, field):
    response = submit(client, **{field: None})
    assert response.status_code == 400 and stub.requests == []
    assert text_of(response).count('class="field-error"') == 1


def test_several_bad_fields_each_get_their_own_sentence(client, stub):
    page = text_of(submit(client, type="x", amount="-1", amount_vs_avg="nan", hour="99"))
    assert page.count('class="field-error"') == 4 and stub.requests == []


def test_valid_fields_come_back_normalised_when_another_field_is_bad(client):
    page = text_of(submit(client, amount="7.5", hour="bad"))
    assert 'value="7.50"' in page and 'value="bad"' not in page


@pytest.mark.parametrize("field", try_ai.FIELDS)
def test_a_repeated_field_is_refused(client, stub, field):
    data = {"csrf_token": token(client, "/try"), **VALID, field: [VALID[field], VALID[field]]}
    assert client.post("/try", data=data).status_code == 400
    assert stub.requests == []


def test_extra_fields_are_ignored_and_never_forwarded(client, stub):
    response = submit(client, transaction_id="5", step="999", nameOrig=HOSTILE, nameDest="x", isFraud="1",
                      newbalanceOrig="123", oldbalanceOrg="1", extra="1")
    assert response.status_code == 302
    sent = stub.requests[0]["body"]
    assert "transaction_id" not in sent and sent["step"] == 11 and "oldbalanceOrg" not in sent
    assert "nameOrig" not in sent and "isFraud" not in sent and "extra" not in sent


# ---------------------------------------------------------------- the request the page sends

def test_the_request_is_exactly_what_the_page_promises(client, stub):
    submit(client, type="CASH_OUT", hour="0", amount="120.5")
    request = stub.requests[0]
    assert request["path"] == "/score" and request["auth"] == "Bearer " + KEY
    assert request["body"] == {"step": 1, "type": "CASH_OUT", "amount": 120.5, "amount_vs_avg": 2.5, "new_device": 1,
                               "location_change": "other_city", "tx_count_1h": 1, "new_recipient": 1,
                               "recipient_reports": 0, "failed_logins_24h": 1, "sender_account_age_days": 200,
                               "recipient_account_age_days": 40, "channel": "ussd", "kyc_level": "basic"}
    assert validate(request["body"])[1] is None


def test_the_key_never_reaches_the_browser(client):
    page = text_of(submit(client, follow=True))
    assert KEY not in page


def test_the_console_type_list_equals_the_apis():
    assert tuple(try_ai.TYPES) == tuple(ALLOWED_TYPES)
    assert set(try_ai.TYPE_LABELS) == set(ALLOWED_TYPES)


def test_the_page_offers_exactly_the_five_types(client):
    page = text_of(client.get("/try"))
    assert sorted(re.findall(r'<option value="([A-Z_]+)"', page)) == sorted(ALLOWED_TYPES)


@pytest.mark.parametrize("kind", ALLOWED_TYPES)
def test_every_type_and_both_examples_pass_the_real_api_validation(kind):
    for values in [{**VALID, "type": kind}, *[{**e, "type": kind} for e in try_ai.EXAMPLES.values()]]:
        parsed, errors = try_ai.read_form(values)
        assert errors == {}
        clean, error = validate(try_ai.api_body(parsed))
        assert error is None and "transaction_id" not in clean


# ---------------------------------------------------------------- results and Post/Redirect/Get

def test_post_redirects_and_the_result_shows_once(client, stub):
    response = submit(client)
    assert response.status_code == 302 and response.headers["Location"].endswith("/try")
    assert len(stub.requests) == 1                       # the POST asked the API once
    first = text_of(client.get("/try"))
    assert 'id="result-title"' in first
    again = text_of(client.get("/try"))                  # a refresh shows no result and sends nothing
    assert 'id="result-title"' not in again and len(stub.requests) == 1


def test_a_refresh_after_the_redirect_never_submits_again(client, stub):
    submit(client, follow=True)
    for _ in range(3):
        client.get("/try")
    assert len(stub.requests) == 1


def test_the_form_is_filled_again_after_a_result(client):
    page = text_of(submit(client, type="BILL_PAY", amount="12.3", hour="7", new_device="0", follow=True))
    assert 'value="12.30"' in page and 'name="hour"' in page and 'value="7"' in page
    assert re.search(r'<option value="BILL_PAY" selected>', page) and re.search(r'<option value="0" selected>', page)


def test_the_result_card_has_everything_the_analyst_needs(client):
    page = text_of(submit(client, follow=True))
    assert "FRAUD" in page and "Flagged as possible fraud" in page
    assert "87.5%" in page
    assert "ranking aid" in page and "synthetic" in page
    assert "A screening rule fired: The sender used a new device from another city or country" in page
    assert "The model noticed: The sender used a new device." in page
    assert "Rule:" not in page and "Model:" not in page
    assert "Model version" in page and "nb-stub" in page
    assert "never blocks a payment" in page
    assert "saved by" in page and "scoring service" in page


def test_a_not_fraud_answer_has_its_own_badge_and_the_no_reasons_sentence(client, stub):
    stub.reply = lambda: (200, json.dumps({**GOOD_ANSWER, "verdict": "NOT_FRAUD", "probability": 0.01,
                                           "reasons": []}).encode())
    page = text_of(submit(client, follow=True))
    assert "Not flagged (NOT_FRAUD)" in page and 'badge clear' in page and "badge fraud" not in page
    assert "1.0%" in page and "Nothing about this payment looked unusual" in page


@pytest.mark.parametrize("p, shown", [(0, "0.0%"), (1, "100.0%"), (0.5, "50.0%"), (0.12345, "12.3%"), (1.0, "100.0%")])
def test_the_probability_is_a_percentage(client, stub, p, shown):
    stub.reply = lambda: (200, json.dumps({**GOOD_ANSWER, "probability": p}).encode())
    assert shown in text_of(submit(client, follow=True))


def test_reasons_from_the_api_are_escaped_and_cut(client, stub):
    stub.reply = lambda: (200, json.dumps({**GOOD_ANSWER, "reasons": [
        "Rule: " + HOSTILE, "plain text without a prefix", "Model: " + "z" * 1000, "Rule: \x00\x1b[31mred\x07",
        "Model: caf\u00e9"]}).encode())
    page = text_of(submit(client, follow=True))
    assert "<script>alert" not in page and "&lt;script&gt;" in page
    assert "caf" in page and "\u00e9" not in page
    assert "plain text without a prefix" in page and "z" * 201 not in page and "\x1b" not in page


def test_the_hostile_version_is_not_shown(client, stub):
    stub.reply = lambda: (200, json.dumps({**GOOD_ANSWER, "model_version": HOSTILE}).encode())
    page = text_of(submit(client, follow=True))
    assert HOSTILE not in page and "<script>alert" not in page and FIXED["unusable"] in page


def test_the_result_stays_small_enough_for_a_cookie(client, stub):
    reasons = ["Model: " + "".join(chr(33 + (i * 7 + n) % 90) for n in range(1000)) for i in range(try_ai.MAX_REASONS)]
    stub.reply = lambda: (200, json.dumps({**GOOD_ANSWER, "reasons": reasons}).encode())
    response = submit(client)
    cookie = [h for h in response.headers.getlist("Set-Cookie") if h.startswith("shubha_console")][0]
    assert len(cookie) < 4000
    assert 'id="result-title"' in text_of(client.get("/try"))


def test_the_result_does_not_follow_a_logout_or_another_session(db, stub):
    a, b = make_console(db, stub.url), make_console(db, stub.url)
    login(a)
    login(b)
    submit(a)
    assert 'id="result-title"' not in text_of(b.get("/try"))


def test_logout_removes_a_waiting_result(client):
    submit(client)
    client.post("/logout", data={"csrf_token": token(client, "/queue")})
    assert 'id="result-title"' not in text_of(client.get("/try", follow_redirects=True))


def test_every_submit_calls_the_api_once(client, stub):
    for _ in range(3):
        submit(client)
    assert len(stub.requests) == 3


# ---------------------------------------------------------------- the examples

def test_the_examples_only_prefill_the_form(client, stub):
    for name, values in try_ai.EXAMPLES.items():
        page = text_of(client.get(f"/try?example={name}"))
        assert f'value="{values["amount"]}"' in page and f'value="{values["amount_vs_avg"]}"' in page
        assert re.search(rf'<option value="{values["type"]}" selected>', page)
        assert re.search(rf'<option value="{values["location_change"]}" selected>', page)
        assert 'id="result-title"' not in page
    assert stub.requests == []


def test_the_examples_are_links_on_the_page(client):
    page = text_of(client.get("/try"))
    assert "/try?example=normal" in page and "/try?example=takeover" in page


def test_the_examples_are_valid_input(client, stub):
    for name, values in try_ai.EXAMPLES.items():
        assert values["type"] in ALLOWED_TYPES
        assert submit(client, **values).status_code == 302
    assert len(stub.requests) == 2


@pytest.mark.parametrize("value", ["", "NORMAL", "Normal", "normal ", "other", "../x", HOSTILE, "normal,takeover",
                                   "1", "x" * 3000, "takeover\n"])
def test_an_unknown_example_is_a_400_and_never_echoed(client, stub, value):
    response = client.get("/try", query_string={"example": value})
    page = text_of(response)
    assert response.status_code == 400 and HOSTILE not in page and "x" * 100 not in page and "NORMAL" not in page
    assert stub.requests == []


def test_two_example_values_are_a_400(client):
    assert client.get("/try?example=normal&example=takeover").status_code == 400


def test_an_example_on_a_post_is_ignored(client, stub):
    t = token(client, "/try")
    client.post("/try?example=takeover", data={**VALID, "csrf_token": t})
    assert stub.requests[0]["body"]["type"] == "TRANSFER" and stub.requests[0]["body"]["amount"] == 100.0


def test_an_example_replaces_a_waiting_result(client):
    submit(client)
    page = text_of(client.get("/try?example=normal"))
    assert 'id="result-title"' not in page and 'value="250.00"' in page
    assert 'id="result-title"' not in text_of(client.get("/try"))


def test_no_expected_verdict_is_written_in_the_page(client):
    page = text_of(client.get("/try"))
    assert "FRAUD" not in page and "will be flagged" not in page and "will not be flagged" not in page


# ---------------------------------------------------------------- trouble with the API

def serve(stub, status=200, payload=b"{}"):
    stub.reply = lambda: (status, payload)


@pytest.mark.parametrize("status, key", [(401, "unauthorized"), (400, "rejected"), (500, "failed"), (503, "failed"),
                                         (404, "failed"), (403, "failed"), (429, "failed"), (302, "failed"),
                                         (418, "failed")])
def test_an_error_status_gives_its_fixed_sentence_only(client, stub, status, key):
    serve(stub, status, json.dumps({"error": LEAK, "probability": 0.9}).encode())
    assert submit(client).status_code == 302
    fixed_sentence_only(text_of(client.get("/try")), key)


@pytest.mark.parametrize("payload", [b"not json at all " + LEAK.encode(), b"", b"[1, 2]", b'"text"', b"null", b"12",
                                     b"\xff\xfe" + LEAK.encode(), b"{" * 100000, b'{"probability": '])
def test_an_answer_that_is_not_a_json_object_is_unusable(client, stub, payload):
    serve(stub, 200, payload)
    submit(client)
    fixed_sentence_only(text_of(client.get("/try")), "unusable")


@pytest.mark.parametrize("change", [
    {"verdict": "MAYBE"}, {"verdict": None}, {"verdict": "fraud"}, {"probability": 1.5}, {"probability": -0.1},
    {"probability": "0.5"}, {"probability": None}, {"probability": True}, {"probability": float("nan")},
    {"probability": float("inf")}, {"reasons": "text"}, {"reasons": [1, 2]}, {"reasons": None},
    {"reasons": ["x"] * 11}, {"model_version": None}, {"model_version": 3}, {"model_version": "a b"},
    {"model_version": ""}, {"model_version": "x" * 101},
])
def test_an_answer_with_the_wrong_shape_is_unusable(client, stub, change):
    stub.reply = lambda: (200, json.dumps({**GOOD_ANSWER, **change}).encode())
    submit(client)
    fixed_sentence_only(text_of(client.get("/try")), "unusable")


@pytest.mark.parametrize("missing", ["probability", "verdict", "reasons", "model_version"])
def test_an_answer_with_a_missing_field_is_unusable(client, stub, missing):
    answer = {k: v for k, v in GOOD_ANSWER.items() if k != missing}
    stub.reply = lambda: (200, json.dumps(answer).encode())
    submit(client)
    fixed_sentence_only(text_of(client.get("/try")), "unusable")


def test_a_ten_megabyte_answer_is_unusable(client, stub):
    stub.reply = lambda: (200, b'{"reasons": ["' + b"a" * (10 * 1024 * 1024) + b'"]}')
    started = time.time()
    submit(client)
    assert time.time() - started < 10
    fixed_sentence_only(text_of(client.get("/try")), "unusable")


def test_a_slow_api_gives_the_unreachable_sentence(client, stub, monkeypatch):
    monkeypatch.setattr(try_ai, "TIMEOUT_SECONDS", 0.3)
    stub.reply = lambda: (time.sleep(2), (200, b"{}"))[1]
    started = time.time()
    submit(client)
    assert time.time() - started < 1.9
    fixed_sentence_only(text_of(client.get("/try")), "unreachable")


def test_a_refused_connection_gives_the_unreachable_sentence(db):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    c = make_console(db, f"http://127.0.0.1:{port}")
    login(c)
    submit(c)
    fixed_sentence_only(text_of(c.get("/try")), "unreachable")


def test_a_failure_keeps_the_filled_in_form_and_shows_no_result(client, stub):
    serve(stub, 500)
    submit(client, amount="42.5")
    page = text_of(client.get("/try"))
    assert 'value="42.50"' in page and 'id="result-title"' not in page


def test_a_failure_message_shows_once(client, stub):
    serve(stub, 500)
    submit(client)
    assert FIXED["failed"] in text_of(client.get("/try"))
    assert FIXED["failed"] not in text_of(client.get("/try"))


def test_a_redirecting_api_is_not_followed_and_the_key_stays_home(client, stub):
    serve(stub, 307, b"{}")
    submit(client)
    assert len(stub.requests) == 1
    assert FIXED["failed"] in text_of(client.get("/try"))


# ---------------------------------------------------------------- with the REAL model and the REAL API

@pytest.fixture
def real(tmp_path):
    """A database with two stored alerts of nb-v4, the real API with models/nb_v4.json, and a console on it."""
    path = tmp_path / "real.db"
    build_db(path, [{"p": 0.99, "version": "nb-v4", "sender": "CREAL1"}, {"p": 0.95, "version": "nb-v4"},
                    {"p": 0.2, "version": "nb-v4", "verdict": "NOT_FRAUD", "label": 0}])
    api = app_from_env({"SHUBHA_DB": str(path), "SHUBHA_MODEL": MODEL_V3, "SHUBHA_API_KEY": KEY})
    server = make_server("127.0.0.1", 0, api, threaded=True)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    c = make_console(path, f"http://127.0.0.1:{server.server_port}")
    login(c)
    yield c, path
    server.shutdown()


def logged(path):
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("SELECT prediction_id, transaction_id, model_version, verdict, reasons "
                            "FROM predictions_log ORDER BY prediction_id").fetchall()


def test_real_api_everyday_payment_is_not_fraud(real):
    c, path = real
    page = text_of(submit(c, follow=True, **try_ai.EXAMPLES["normal"]))
    assert "Not flagged (NOT_FRAUD)" in page and "nb-v4" in page and "Result" in page
    last = logged(path)[-1]
    assert last[3] == "NOT_FRAUD" and last[1] is None and last[2] == "nb-v4"


def test_real_api_takeover_example_is_fraud_with_a_rule_and_a_model_reason(real):
    c, path = real
    page = text_of(submit(c, follow=True, **try_ai.EXAMPLES["takeover"]))
    assert "Flagged as possible fraud (FRAUD)" in page
    assert "A screening rule fired:" in page and "The model noticed:" in page
    row = logged(path)[-1]
    reasons = json.loads(row[4])
    assert row[3] == "FRAUD" and row[1] is None and row[2] == "nb-v4"
    assert any(r.startswith("Rule: ") for r in reasons) and any(r.startswith("Model: ") for r in reasons)


def test_real_api_the_examples_can_be_submitted_exactly_as_prefilled(real):
    c, path = real
    for name in try_ai.EXAMPLES:
        html = text_of(c.get(f"/try?example={name}"))
        values = dict(re.findall(r'name="([a-z_0-9]+)"[^>]*value="([^"]*)"', html))
        values.pop("csrf_token")
        for name, block in re.findall(r'<select id="([a-z_0-9]+)".*?>(.*?)</select>', html, re.S):
            values[name] = re.search(r'<option value="([^"]+)" selected>', block).group(1)
        assert submit(c, **values).status_code == 302
    assert [r[3] for r in logged(path)[-2:]] == ["NOT_FRAUD", "FRAUD"]


@pytest.mark.parametrize("kind", ALLOWED_TYPES)
def test_real_api_accepts_every_type(real, kind):
    c, path = real
    before = len(logged(path))
    page = text_of(submit(c, type=kind, follow=True))
    assert 'id="result-title"' in page and len(logged(path)) == before + 1


def test_real_api_a_try_check_is_logged_without_a_transaction_link(real):
    c, path = real
    submit(c, type="TRANSFER", amount="999")
    row = logged(path)[-1]
    assert row[1] is None and row[2] == "nb-v4"


def queue_page(c):
    return text_of(c.get("/queue"))


def threshold_page(c):
    return text_of(c.get("/dashboard"))


def test_a_try_check_changes_neither_the_queue_nor_the_dashboard(real):
    c, path = real
    queue_before = re.sub(r'value="[^"]+"', "", queue_page(c))
    threshold_before = re.sub(r'value="[^"]+"', "", threshold_page(c))
    count_before = re.search(r"\d+ open alerts?", queue_before).group(0)
    for values in (try_ai.EXAMPLES["takeover"], try_ai.EXAMPLES["normal"]):
        submit(c, **values)
    queue_after = re.sub(r'value="[^"]+"', "", queue_page(c))
    assert re.search(r"\d+ open alerts?", queue_after).group(0) == count_before
    assert queue_after == queue_before
    assert re.sub(r'value="[^"]+"', "", threshold_page(c)) == threshold_before


def test_a_try_check_never_touches_stored_rows_or_decisions(real):
    c, path = real
    with closing(sqlite3.connect(path)) as conn:
        before = [conn.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall()
                  for t in ("transactions", "fraud_labels", "accounts")]
        decisions = conn.execute("SELECT prediction_id, analyst_decision FROM predictions_log").fetchall()
    submit(c, **try_ai.EXAMPLES["takeover"])
    with closing(sqlite3.connect(path)) as conn:
        after = [conn.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall()
                 for t in ("transactions", "fraud_labels", "accounts")]
        assert conn.execute("SELECT prediction_id, analyst_decision FROM predictions_log").fetchall()[:len(decisions)] \
            == decisions
    assert before == after


def test_the_console_database_is_never_written_by_the_console_itself(real):
    """Only the API writes predictions_log: with the API stopped the console cannot add a row."""
    c, path = real
    with closing(sqlite3.connect(path)) as conn:
        rows = conn.execute("SELECT COUNT(*) FROM predictions_log").fetchone()[0]
    c2 = make_console(path, "http://127.0.0.1:1")
    login(c2)
    submit(c2)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM predictions_log").fetchone()[0] == rows
