"""Scenario 3: hostile input on every GET and POST route of the console: never a 5xx, never a traceback or internal
text, never an echo of the input, never a changed database. Seeded and fast; everything in tmp_path."""
import io
import random
import re

import pytest

from tests.test_scenarios_final_helpers import (  # noqa: F401
    KEY, PASSWORD, SECRET, VERSION, alert_ids, csrf, day, make_console, scored_template, sql, text, viewer)
from shubha.console.queries import VERSION_PATTERN

PAYLOADS = [
    "<script>alert(1)</script>", "\"><img src=x onerror=alert(1)>", "' OR 1=1 --", "'; DROP TABLE predictions_log;--",
    "{{ 'EVALMARK' ~ 'EVALMARK2' }}", "${7*7}", "{% for x in y %}{% endfor %}", "../../etc/passwd", "..\\..\\windows",
    "\x00", "a\x00b", "A" * 5000, "ünïcödé✓", "\U0001d573\U0001d58a\U0001d591\U0001d591\U0001d594",
    "‮evil", "\r\nSet-Cookie: x=y", "\n\n", " ", "", "nan", "inf", "-1", "1e999", "0x10", "٣", "9" * 40,
    "javascript:alert(1)", "http://evil.example/x", "file:///etc/passwd", "%s%s%s%n", "﻿", "0.1.2", "-0", "+1",
    "\t", "null", "true", "[]", "{}", "\\", "'", '"', "`id`", "$(id)", ";id", "|id", "&#x3c;script&#x3e;",
]
ROUTES_GET = ("/", "/login", "/queue", "/dashboard", "/threshold", "/statistics", "/try", "/about")
PARAMS = ("version", "t", "example", "")
LEAKS = ("Traceback", 'File "', "sqlite3", "OperationalError", "DatabaseError", "werkzeug", "jinja2", "UndefinedError",
         "Internal Server Error", "site-packages")


def has_markup(payload):
    return any(c in payload for c in "<>\"'&")


def check_body(response, day, payload=None):
    assert response.status_code < 500, (response.status_code, payload)
    body = response.get_data(as_text=True)
    for leak in LEAKS:
        assert leak not in body, (leak, payload)
    for secret in (KEY, SECRET, PASSWORD, str(day.db), day.api_url, "/tmp/"):
        assert secret not in body, secret
    if payload and len(payload) >= 4 and not VERSION_PATTERN.fullmatch(payload):
        assert payload not in body, payload
        assert "EVALMARKEVALMARK2" not in body
    return body


def logged_in_day_snapshot(day):
    return day.predictions()


# ------------------------------------------------------------------ query strings

@pytest.mark.parametrize("route", ROUTES_GET)
def test_every_get_route_survives_every_hostile_value_in_every_parameter(viewer, route):
    day = viewer
    before = logged_in_day_snapshot(day)
    for param in PARAMS if route in ("/queue", "/dashboard", "/threshold", "/try") else ("version", ""):
        for payload in PAYLOADS:
            response = day.client.get(route, query_string={param: payload})
            check_body(response, day, payload)
    assert logged_in_day_snapshot(day) == before


RAW_QUERIES = ["%", "%zz", "%ff%fe", "%c0%af", "version=%", "version=%00", "t=%ff", "t=1&t=%ff",
               "version=&t=", "&&&&", "=", "=&=", "version[]=a", "version=a;version=b", "t=0.5#frag",
               "version=" + "%41" * 5000, "a=" + "b&a=" * 300, "t=0." + "0" * 5000,
               "example=normal%00", "example=%6eormal", "version=nb-v3%0d%0aX-Evil: 1"]


@pytest.mark.parametrize("route", ["/queue", "/dashboard", "/threshold", "/try", "/statistics", "/about"])
def test_raw_malformed_query_strings_never_break_a_page(viewer, route):
    day = viewer
    for raw in RAW_QUERIES:
        response = day.client.open(route, method="GET", query_string=raw)
        body = check_body(response, day)
        assert response.status_code in (200, 400, 404, 414), raw
        assert "X-Evil" not in response.headers and "\r" not in "".join(response.headers.values())
        assert "Traceback" not in body


def test_many_duplicate_parameters_are_a_400_or_ignored(viewer):
    day = viewer
    for route in ("/queue", "/dashboard", "/threshold"):
        response = day.client.get(route + "?version=nb-v3&version=nb-v3&t=0.5&t=0.5")
        assert response.status_code in (200, 400)
    assert day.client.get("/threshold?t=0.5&t=0.5").status_code == 400
    assert day.client.get("/try?example=normal&example=normal").status_code == 400


def test_a_valid_looking_version_that_does_not_exist_is_an_empty_page_not_an_error(viewer):
    day = viewer
    for version in ("nb-zzz", "x", "A.b_c-9", "0" * 100):
        for route in ("/queue", "/dashboard", "/threshold"):
            response = day.client.get(route, query_string={"version": version})
            assert response.status_code == 200, (route, version)


@pytest.mark.parametrize("t", ["-0.5", "1.01", "2", "00.5", "0.500", ".5", "5e-1", "0,5", "0.5 ", " 0.5", "٠.٥",
                               "0.5\n", "1.000", "0.", "٠.٥", "nan", "inf", "--1"])
def test_threshold_values_outside_the_grid_are_a_400_and_never_a_500(viewer, t):
    day = viewer
    response = day.client.get("/threshold", query_string={"t": t})
    assert response.status_code == 400
    check_body(response, day, t)


@pytest.mark.parametrize("t", ["0", "1", "0.5", "0.05", "0.99", "1.0", "1.00", "0.0"])
def test_threshold_grid_values_are_accepted(viewer, t):
    day = viewer
    assert day.client.get("/threshold", query_string={"t": t}).status_code == 200


# ------------------------------------------------------------------ paths

@pytest.mark.parametrize("path", ["/queue/0/decision", "/queue/-1/decision", "/queue/1.5/decision", "/queue/%00/decision",
                                  "/queue/" + "9" * 40 + "/decision", "/queue/9223372036854775808/decision",
                                  "/queue/9223372036854775807/decision", "/queue/٣/decision",
                                  "/queue/1/decision/extra", "//queue", "/queue//1", "/static/../app.py",
                                  "/static/%2e%2e/app.py", "/static/..%2fsettings.py", "/static/", "/%00", "/" + "a" * 5000,
                                  "/queue;x=1", "/queue/%2e%2e/%2e%2e/etc/passwd"])
def test_hostile_paths_never_leak_or_break(viewer, path):
    day = viewer
    for method in ("get", "post"):
        response = getattr(day.client, method)(path)
        body = check_body(response, day)
        assert response.status_code in (200, 302, 308, 400, 404, 405, 413)
        assert "def create_console" not in body and "SECRET_KEY" not in body


def test_static_path_traversal_returns_no_source_code(viewer):
    day = viewer
    for path in ("/static/../app.py", "/static/..%2fapp.py", "/static/%2e%2e%2fapp.py", "/static/templates/base.html",
                 "/static/../../../../etc/passwd"):
        response = day.client.get(path)
        assert response.status_code in (404, 400)
        assert "create_console" not in response.get_data(as_text=True)


# ------------------------------------------------------------------ POST /login

LOGIN_BODIES = [
    {"password": p} for p in PAYLOADS if "\x00" not in p
] + [{}, {"password": ["a", "b"]}, {"pass": "x"}, {"password": PASSWORD + " "}, {"password": " " + PASSWORD},
     {"password": PASSWORD.upper()}, {"password": PASSWORD[:-1]}]


def test_login_with_hostile_passwords_is_401_with_one_fixed_message_and_no_session(day):
    anonymous = make_console(day.db).test_client()
    bodies = []
    for data in LOGIN_BODIES:
        response = anonymous.post("/login", data=data)
        assert response.status_code == 401, data
        body = check_body(response, day, data.get("password") if isinstance(data.get("password"), str) else None)
        bodies.append(re.sub(r'value="[^"]*"', "", body))
        assert "Wrong password." in body
    assert len(set(bodies)) == 1
    assert anonymous.get("/queue").status_code == 302


@pytest.mark.parametrize("content_type", ["application/json", "text/plain", "multipart/form-data", "application/xml",
                                          "multipart/form-data; boundary=", "application/x-www-form-urlencoded; charset=nope",
                                          "", "garbage", "text/html"])
@pytest.mark.parametrize("path", ["/login", "/logout", "/try", "/queue/1/decision"])
def test_wrong_content_types_give_a_clean_answer(viewer, path, content_type):
    day = viewer
    bodies = [b"", b"{}", b'{"password": "x"}', b"password=x&csrf_token=y", b"\x00\xff\xfe", b"--b\r\nbroken",
              b"a=%ff&b=%"]
    for raw in bodies:
        response = day.client.post(path, data=raw, content_type=content_type or None)
        check_body(response, day)
        assert response.status_code in (302, 400, 401, 404, 405, 413, 415)


def test_login_cannot_be_bypassed_by_json_or_headers(day):
    anonymous = make_console(day.db).test_client()
    headers = {"Authorization": "Bearer " + KEY, "X-Forwarded-For": "127.0.0.1", "X-Real-IP": "127.0.0.1",
               "X-User": "admin", "Cookie": "shubha_console=admin; user=true"}
    for path in ("/queue", "/dashboard", "/try", "/statistics"):
        response = anonymous.get(path, headers=headers)
        assert response.status_code == 302 and response.headers["Location"].endswith("/login")
    assert anonymous.post("/login", json={"password": PASSWORD}).status_code == 401


# ------------------------------------------------------------------ POST /try

TRY_FIELDS = ("type", "amount", "sender_before", "receiver_before")
GOOD_TRY = {"type": "TRANSFER", "amount": "100", "sender_before": "500", "receiver_before": "0"}


def try_post(day, **fields):
    data = {"csrf_token": csrf(day.client, "/try"), **GOOD_TRY, **fields}
    return day.client.post("/try", data={k: v for k, v in data.items() if v is not None})


@pytest.mark.parametrize("field", TRY_FIELDS)
def test_try_form_with_hostile_values_is_a_400_page_and_logs_nothing(day, field):
    before = len(day.predictions())
    for payload in PAYLOADS:
        if "\x00" in payload:
            continue
        response = try_post(day, **{field: payload})
        body = check_body(response, day, payload)
        if field == "type" or payload.strip() not in ("0", "1", "-0") and not re.fullmatch(r"[0-9]{1,11}", payload):
            assert response.status_code in (400, 302), (field, payload)
        assert "Traceback" not in body
    after = day.predictions()
    # at most the few valid-looking payloads produced a row; hostile text never did
    assert len(after) - before <= 3


@pytest.mark.parametrize("field", TRY_FIELDS)
def test_try_form_field_missing_or_duplicated_is_refused_and_logs_nothing(day, field):
    before = len(day.predictions())
    assert try_post(day, **{field: None}).status_code == 400
    data = {"csrf_token": csrf(day.client, "/try"), **GOOD_TRY, field: [GOOD_TRY[field], GOOD_TRY[field]]}
    assert day.client.post("/try", data=data).status_code == 400
    assert len(day.predictions()) == before


def test_try_form_with_extra_unknown_fields_ignores_them(day):
    response = try_post(day, extra="<script>", sender_after="0", transaction_id="1", nameOrig="X")
    assert response.status_code == 302
    last = day.predictions()[-1]
    assert last[1] is None            # a transaction_id typed into the form is never forwarded


def test_try_a_transaction_id_in_the_form_never_links_the_check_to_a_stored_row(day):
    existing = day.predictions()[0][1]
    try_post(day, transaction_id=str(existing), **{"amount": "100"})
    assert day.predictions()[-1][1] is None


@pytest.mark.parametrize("value", ["0", "0.00", "00", "-5", "+5", "1,000", "1 000", "1e3", "5.", ".5", "5.555", "١٢٣",
                                   "１２３", "10000000001", "99999999999999", "123456789012345", "0x1F", "NaN", "Infinity"])
def test_try_amount_must_be_a_strict_positive_ascii_number(day, value):
    before = len(day.predictions())
    response = try_post(day, amount=value)
    assert response.status_code == 400
    assert len(day.predictions()) == before
    check_body(response, day, value)


@pytest.mark.parametrize("value", ["1", "250.5", "0.01", "10000000000", "99999999999", "007", "12345678901.99"])
def test_try_amounts_in_range_are_accepted_or_refused_with_a_fixed_sentence(day, value):
    response = try_post(day, amount=value)
    assert response.status_code in (302, 400)
    check_body(response, day)


@pytest.mark.parametrize("kind", ["transfer", "TRANSFER ", "CASH-OUT", "", "PAYMENT\n", "ALL", "<b>", "TRANSFER,PAYMENT"])
def test_try_type_must_be_one_of_the_five(day, kind):
    before = len(day.predictions())
    assert try_post(day, type=kind).status_code == 400
    assert len(day.predictions()) == before


def test_try_without_or_with_a_wrong_csrf_token_is_refused(day):
    before = len(day.predictions())
    for token in (None, "", "x", "A" * 5000, csrf(day.client, "/try")[:-1], "\x00"):
        data = {**GOOD_TRY} if token is None else {**GOOD_TRY, "csrf_token": token}
        response = day.client.post("/try", data=data)
        assert response.status_code == 400
        check_body(response, day)
    assert len(day.predictions()) == before


# ------------------------------------------------------------------ POST /queue/<id>/decision

def decision_post(day, prediction_id, **fields):
    data = {"decision": "fraud", "version": VERSION, "csrf_token": csrf(day.client), **fields}
    return day.client.post(f"/queue/{prediction_id}/decision", data={k: v for k, v in data.items() if v is not None})


def test_decision_with_hostile_values_never_changes_the_database(day):
    first = alert_ids(text(day.client, "/queue"))[0]
    before = day.predictions()
    for payload in PAYLOADS:
        if "\x00" in payload:
            continue
        for field in ("decision", "version", "csrf_token"):
            response = decision_post(day, first, **{field: payload})
            check_body(response, day, payload)
            assert response.status_code in (400, 404)
    assert day.predictions() == before


@pytest.mark.parametrize("decision", ["Fraud", "FRAUD", "fraud ", "legit", "legitimate\n", "both", "", "null", "0", "1"])
def test_decision_must_be_exactly_fraud_or_legitimate(day, decision):
    first = alert_ids(text(day.client, "/queue"))[0]
    before = day.predictions()
    assert decision_post(day, first, decision=decision).status_code == 400
    assert day.predictions() == before


@pytest.mark.parametrize("field", ["decision", "version", "csrf_token"])
def test_decision_with_a_missing_field_is_a_400(day, field):
    first = alert_ids(text(day.client, "/queue"))[0]
    before = day.predictions()
    assert decision_post(day, first, **{field: None}).status_code == 400
    assert day.predictions() == before


@pytest.mark.parametrize("field", ["decision", "version", "csrf_token"])
def test_decision_with_a_duplicated_field_never_saves_the_second_value(day, field):
    """Flask reads the first value of a repeated form field: the outcome is a refusal or the FIRST value, never
    the second and never a 5xx."""
    first = alert_ids(text(day.client, "/queue"))[0]
    data = {"decision": "fraud", "version": VERSION, "csrf_token": csrf(day.client)}
    data[field] = [data[field], "legitimate" if field == "decision" else "other"]
    response = day.client.post(f"/queue/{first}/decision", data=data)
    assert response.status_code in (302, 400, 404)
    saved = [r[6] for r in day.predictions() if r[6] is not None]
    assert saved in ([], ["fraud"])


def test_decision_ids_that_do_not_name_an_open_alert_are_404_and_change_nothing(day):
    before = day.predictions()
    not_alerts = [r[0] for r in before if r[4] == "NOT_FRAUD"][:3]
    for prediction_id in (*not_alerts, 0, 10**9, 2**63 - 1, 2**63, 10**30):
        response = decision_post(day, prediction_id)
        assert response.status_code == 404, prediction_id
        check_body(response, day)
    assert day.predictions() == before


def test_decision_for_a_wrong_version_is_404(day):
    first = alert_ids(text(day.client, "/queue"))[0]
    before = day.predictions()
    for version in ("nb-v2", "nb-v3.", "NB-V3", "x" * 100):
        assert decision_post(day, first, version=version).status_code == 404
    assert day.predictions() == before


def test_a_token_from_another_session_is_refused(day):
    other = make_console(day.db, day.api_url).test_client()
    other.post("/login", data={"password": PASSWORD})
    stolen = csrf(other)
    first = alert_ids(text(day.client, "/queue"))[0]
    before = day.predictions()
    assert decision_post(day, first, csrf_token=stolen).status_code == 400
    assert day.predictions() == before


# ------------------------------------------------------------------ cookies, headers, sizes

@pytest.mark.parametrize("value", ["", "x", "a.b.c", "A" * 4000, "eyJ1c2VyIjp0cnVlfQ.AAAAAA.AAAA", "\x00", "user=true",
                                   "e30.Zm9v.YmFy", ".", "....", "null", "é", "%00", "{\"user\": true}"])
def test_tampered_session_cookies_are_just_a_logged_out_visitor(viewer, value):
    day = viewer
    anonymous = make_console(day.db).test_client()
    anonymous.set_cookie("shubha_console", value)
    for path in ("/queue", "/try", "/dashboard"):
        response = anonymous.get(path)
        assert response.status_code == 302 and response.headers["Location"].endswith("/login")
    assert anonymous.post("/try", data={**GOOD_TRY, "csrf_token": "x"}).status_code == 302


def test_an_enormous_cookie_header_is_not_a_500(viewer):
    day = viewer
    response = day.client.get("/queue", headers={"Cookie": "shubha_console=" + "a" * 100_000})
    assert response.status_code < 500


@pytest.mark.parametrize("host", ["evil.example", "127.0.0.1:99999", "a" * 60, "[::1]", "localhost:5001", "ex ample"])
def test_odd_host_headers_are_not_echoed(viewer, host):
    day = viewer
    response = day.client.get("/queue", headers={"Host": host})
    body = check_body(response, day)
    assert host not in body or host == "localhost:5001"


def test_referer_origin_and_user_agent_values_are_never_echoed(viewer):
    day = viewer
    marker = "MARKER-<b>-9d1"
    response = day.client.get("/queue", headers={"Referer": marker, "Origin": marker, "User-Agent": marker,
                                                 "Accept-Language": marker, "X-Forwarded-Host": marker})
    assert marker not in response.get_data(as_text=True)


@pytest.mark.parametrize("size", [8 * 1024 + 1, 20_000, 1_000_000])
def test_bodies_over_8_kib_are_413_everywhere(viewer, size):
    day = viewer
    for path in ("/login", "/logout", "/try", "/queue/1/decision"):
        response = day.client.post(path, data=b"a=" + b"x" * size, content_type="application/x-www-form-urlencoded")
        assert response.status_code == 413, path
        check_body(response, day)


def test_a_chunked_or_lying_content_length_is_not_a_500(viewer):
    day = viewer
    for length in ("-1", "abc", "99999999999999999999", "1e3"):
        response = day.client.post("/login", data=b"password=x", headers={"Content-Length": length},
                                   content_type="application/x-www-form-urlencoded")
        assert response.status_code < 500, length
    response = day.client.post("/login", input_stream=io.BytesIO(b"password=x" * 5000),
                               content_type="application/x-www-form-urlencoded")
    assert response.status_code in (400, 401, 413)


def test_random_requests_never_give_a_5xx(day):
    """A seeded random walk over routes, methods, parameters and payloads."""
    rng = random.Random(20261211)
    methods = ("get", "post", "put", "delete", "patch", "head", "options")
    paths = ["/", "/queue", "/dashboard", "/threshold", "/statistics", "/try", "/about", "/logout", "/login",
             "/queue/1/decision", "/queue/2/decision", "/static/console.css", "/nope"]
    token = csrf(day.client)
    for _ in range(200):
        method, path = rng.choice(methods), rng.choice(paths)
        params = {rng.choice(PARAMS): rng.choice(PAYLOADS).replace("\x00", "") for _ in range(rng.randint(0, 3))}
        data = {rng.choice(("decision", "version", "type", "amount", "sender_before", "receiver_before", "password")):
                rng.choice(PAYLOADS).replace("\x00", "") for _ in range(rng.randint(0, 4))}
        if rng.random() < 0.5:
            data["csrf_token"] = token
        response = getattr(day.client, method)(path, query_string=params, data=data if method != "get" else None)
        assert response.status_code < 500, (method, path, params, data)
        if method != "head":
            check_body(response, day)


def test_after_all_that_the_database_has_only_the_rows_it_started_with(day):
    before = day.predictions()
    day.client.get("/queue", query_string={"version": "'; DROP TABLE predictions_log;--"})
    day.client.get("/threshold", query_string={"t": "0.5' OR '1'='1"})
    assert day.predictions() == before
    assert sql(day.db, "SELECT name FROM sqlite_master WHERE name = 'predictions_log'") == [("predictions_log",)]


def raw_get(port, host, path="/login"):
    """One HTTP request over a socket with an exact Host header; returns (status line, headers text, body)."""
    import socket
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(f"GET {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n".encode("utf-8"))
        data = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    return lines[0], "\n".join(lines[1:]), body.decode("utf-8", "replace")


@pytest.mark.xfail(strict=True, reason="BUG: a Host header with a label over 63 characters (idna limit) makes "
                   "Flask build no URL adapter, so the 400 error page (error.html calls url_for) crashes: a bare 500 "
                   "without the CSP header. src/shubha/console/app.py:62-64 (http_error renders error.html)")
@pytest.mark.parametrize("host", ["a" * 64, "a" * 300, "x." + "b" * 70])
def test_a_very_long_host_label_gets_a_400_page_with_the_security_headers(day, host):
    from tests.test_scenarios_final_helpers import Served
    with Served(day.app) as server:
        status, headers, body = raw_get(server.server.server_port, host)
    assert "500" not in status
    assert "Content-Security-Policy" in headers


@pytest.mark.parametrize("host", ["", "ok", "localhost", "127.0.0.1:5001", "ex ample", "\u00fc"])
def test_ordinary_odd_host_headers_over_a_real_socket_keep_the_security_headers(day, host):
    from tests.test_scenarios_final_helpers import Served
    with Served(day.app) as server:
        status, headers, body = raw_get(server.server.server_port, host)
    assert " 500 " not in status and "Content-Security-Policy" in headers
