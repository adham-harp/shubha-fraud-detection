"""Scenario 2: hostile input on every new route and parameter.

The rules for every answer: never a 500, one of a small set of fixed statuses, the security headers, nothing from
the request echoed back (HTML or JSON), no internal detail, and nothing written to the database.
"""
import json
import random
import re
from urllib.parse import quote

import pytest

from tests.test_scenarios_product_helpers import (
    SECURITY_HEADERS,
    DbBuilder,
    console_client,
    csrf,
    fresh_cache,
    sql,
)


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    """The 3 second cache has its own tests elsewhere; here every test must see its own writes at once."""
    yield from fresh_cache(monkeypatch)


MARK = "ZZMARK"
HOSTILE = [
    "", " ", "  nb-v3", "nb-v3 ", "nb-v3\n", "nb-v3\r\nSet-Cookie: x=1", "nb-v3%00", "\x00", "nb\x00v3",
    "nb-v3;", "nb-v3'", "nb-v3\"", "x' OR '1'='1", "x'; DROP TABLE predictions_log;--", "' UNION SELECT * FROM fraud_labels--",  # noqa: E501
    "<script>alert(1)</script>" + MARK, "\"><img src=x onerror=alert(1)>" + MARK, "{{7*7}}" + MARK, "${7*7}" + MARK,
    "%s%s%n" + MARK, "../../etc/passwd", "..%2f..%2fetc%2fpasswd", "%252e%252e%252f", "..\\..\\windows",
    "file:///etc/passwd", "http://evil.example/" + MARK, "//evil.example/" + MARK, "javascript:alert(1)",
    "‮" + MARK + "‬", "النسخة" + MARK, "\U0001f600" + MARK, "é" + MARK,
    "퟿" + MARK, "￿" + MARK, "١٢٣", "１２", "nb-v٣", "NB-V3K",
    "a" * 101, "a" * 5000, "a" * 100_000, "-" * 100, "9" * 13, "9" * 400, "-1", "1.5", "1e9", "0x10", "+1", "NaN",
    "__proto__", "constructor", "null", "undefined", "true", "[]", "{}", "[\"a\"]", "{\"a\":1}",
]
random_values = random.Random(2026)
ALPHABET = "abcXYZ019._-%&=;'\"<>/\\ \t\néا\U0001f600\x00\x7f"
HOSTILE += ["".join(random_values.choice(ALPHABET) for _ in range(random_values.randint(1, 40))) for _ in range(20)]


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("fuzz") / "fuzz.db"
    b = DbBuilder(path)
    for n in range(12):
        b.scored(step=1 + n, p=0.97 if n % 3 == 0 else 0.1, receiver="SHARED" if n < 6 else None)
    b.scored(step=20, p=0.99, decision="fraud")
    return b.done()


@pytest.fixture(scope="module")
def client(db):
    """One logged-in console for the whole module (nothing here depends on a fresh session)."""
    return console_client(db, tmp=db.parent)


def table_state(db):
    return (sql(db, "SELECT * FROM predictions_log ORDER BY prediction_id"),
            sql(db, "SELECT COUNT(*) FROM transactions"), sql(db, "SELECT COUNT(*) FROM accounts"))


def echoed(value, text, baseline=""):
    """True when the hostile value (or its marker, or its quoted form) appears in the answer but not in the page that
    the same address gives without the hostile parameter (a hostile value may overlap with the page's own text)."""
    if MARK in text:
        return True
    probes = {value, quote(value), value.strip()}
    return any(len(p) >= 6 and p in text and p not in baseline for p in probes if p)


def check_answer(response, value, statuses, json_answer=False, baseline=""):
    text = response.get_data(as_text=True)
    assert response.status_code in statuses, (response.status_code, repr(value)[:60])
    for header in SECURITY_HEADERS:
        assert header in response.headers, (header, response.status_code)
    assert "default-src 'none'" in response.headers["Content-Security-Policy"]
    assert response.headers["Cache-Control"] == "no-store"
    assert not echoed(value, text, baseline), (repr(value)[:60], text[:200])
    for secret in ("Traceback", "sqlite3", "File \"", ".py", "OperationalError", "fraud_labels", "api-key"):
        assert secret not in text, (secret, repr(value)[:60])
    assert "\r" not in "".join(response.headers.values()) and "\n" not in "".join(response.headers.values())
    if json_answer:
        assert response.headers["Content-Type"].startswith("application/json")
        json.loads(text)


# ------------------------------------------------------------------ ?version=

VALID_VERSION = re.compile(r"[A-Za-z0-9._-]{1,100}", re.ASCII)


@pytest.mark.parametrize("path", ["/overview", "/queue", "/dashboard", "/threshold", "/alerts/1"])
@pytest.mark.parametrize("value", HOSTILE, ids=[f"v{n}" for n in range(len(HOSTILE))])
def test_a_hostile_version_is_a_fixed_400_on_every_page(db, client, path, value):
    before = table_state(db)
    response = client.get(path, query_string={"version": value})
    if VALID_VERSION.fullmatch(value):                  # a name the pages accept: an empty answer, never an error
        assert response.status_code == (404 if path.startswith("/alerts") else 200), (path, value)
    else:
        check_answer(response, value, {400})
    assert response.status_code != 500
    assert table_state(db) == before


@pytest.mark.parametrize("value", HOSTILE, ids=[f"v{n}" for n in range(len(HOSTILE))])
def test_a_hostile_version_is_a_fixed_json_400_on_live_json(client, value):
    response = client.get("/live.json", query_string={"version": value})
    if VALID_VERSION.fullmatch(value):
        assert response.status_code == 200
        assert json.loads(response.get_data(as_text=True))["scored"] == 0
        return
    check_answer(response, value, {400}, json_answer=True)
    assert json.loads(response.get_data(as_text=True)) == {"error": "The model version is not valid."}


@pytest.mark.parametrize("path", ["/overview", "/queue", "/dashboard", "/threshold", "/live.json", "/alerts/1"])
def test_the_raw_percent_encoded_version_is_refused_the_same_way(client, path):
    for raw in ("nb-v3%00", "nb%2Dv3%0A", "%E0%A4%A", "%FF%FE", "nb-v3%20", "%C0%AE%C0%AE", "%ED%A0%80"):
        assert client.get(f"{path}?version={raw}").status_code == 400, (path, raw)


@pytest.mark.parametrize("path", ["/overview", "/queue", "/live.json", "/threshold", "/alerts/1"])
def test_a_second_version_value_never_breaks_the_page(client, path):
    for query in ("version=nb-v3&version=x%00", "version=x%00&version=nb-v3", "version=nb-v3&version=nb-v3",
                  "version=&version=nb-v3", "version[]=nb-v3", "version=nb-v3&version"):
        response = client.get(f"{path}?{query}")
        assert response.status_code in (200, 400, 404), (path, query, response.status_code)
        assert b"Traceback" not in response.data


def test_the_dashboard_refuses_two_version_values_with_a_400(client):
    assert client.get("/dashboard?version=nb-v3&version=nb-v3").status_code == 400


# ------------------------------------------------------------------ ?sort=

@pytest.mark.parametrize("value", HOSTILE, ids=[f"s{n}" for n in range(len(HOSTILE))])
def test_a_hostile_sort_gives_the_default_queue_and_is_never_echoed(db, client, value):
    before = table_state(db)
    response = client.get("/queue", query_string={"sort": value, "version": "nb-v3"})
    check_answer(response, value, {200}, baseline=client.get("/queue?version=nb-v3").get_data(as_text=True))
    html = response.get_data(as_text=True)
    assert "highest risk first" in html and "newest first" not in html
    assert table_state(db) == before


def test_only_the_exact_value_new_sorts_by_newest(client):
    for query, newest in (("sort=new", True), ("sort=new&sort=new", False), ("sort=new&sort=x", False),
                          ("sort=x&sort=new", False), ("sort=NEW", False), ("sort=new%00", False),
                          ("sort=%6eew", True), ("sort=new+", False), ("sort=", False), ("sort", False)):
        html = client.get(f"/queue?version=nb-v3&{query}").get_data(as_text=True)
        assert ("newest first" in html) == newest, query


@pytest.mark.parametrize("path", ["/overview", "/dashboard", "/live.json", "/alerts/1"])
def test_sort_is_ignored_on_pages_that_do_not_use_it(client, path):
    plain = client.get(path).get_data()
    assert client.get(path + "?sort=new").get_data() == plain


# ------------------------------------------------------------------ ?after=

AFTER_GOOD = {"0", "1", "12", "000000000001", "123456789012"}


@pytest.mark.parametrize("value", HOSTILE + ["1" * 13, "0" * 13, "٣", "1 ", " 1", "1\n", "+1", "-0", "1_0", "１２"],
                         ids=lambda v: None)
def test_a_hostile_after_is_a_fixed_json_400_unless_it_is_one_to_twelve_digits(client, value):
    response = client.get("/live.json", query_string={"after": value})
    good = re.fullmatch(r"[0-9]{1,12}", value) is not None
    check_answer(response, value, {200} if good else {400}, json_answer=True)
    if not good:
        assert json.loads(response.get_data(as_text=True)) == {"error": "The after value must be 1 to 12 digits."}


def test_after_in_every_good_form_answers_the_fixed_schema(client):
    for value in sorted(AFTER_GOOD):
        data = json.loads(client.get(f"/live.json?after={value}").get_data(as_text=True))
        assert set(data) == {"latest_id", "scored", "alerts", "decided", "recent"}


def test_a_duplicated_after_uses_the_first_value_and_never_fails(client):
    for query in ("after=1&after=x", "after=x&after=1", "after=1&after=2", "after=1&after"):
        status = client.get(f"/live.json?{query}").status_code
        assert status == (200 if query.startswith("after=1") else 400), query


def test_after_beyond_every_id_gives_an_empty_list_but_the_counts(client):
    data = json.loads(client.get("/live.json?after=999999999999").get_data(as_text=True))
    assert data["recent"] == [] and data["scored"] == 13


# ------------------------------------------------------------------ ids in the path

PATH_IDS = ["0", "-1", "+1", "1.0", "1e3", "abc", "%00", "1%00", "%20", "1%20", "9" * 19, "9" * 40, "9" * 5000,
            "%E0%A4%A", "..", "%2e%2e", "1/..", "1%2f", "٣", "０", "１", "1;x=1", "1,2", "0x1", "null", "%7B%7D"]


@pytest.mark.parametrize("value", PATH_IDS, ids=lambda v: v[:12])
def test_a_hostile_id_in_the_case_file_path_is_a_404_or_never_a_500(db, client, value):
    before = table_state(db)
    response = client.get(f"/alerts/{value}")
    assert response.status_code in (200, 404, 308, 301), (value, response.status_code)
    assert b"Traceback" not in response.data and MARK.encode() not in response.data
    assert table_state(db) == before


@pytest.mark.parametrize("value", [v for v in PATH_IDS if v not in ("\u0663", "\uff10", "\uff11")], ids=lambda v: v[:12])  # noqa: E501
def test_a_hostile_id_never_opens_a_case_file(client, value):
    assert client.get(f"/alerts/{value}").status_code == 404


def test_the_plain_id_does_open_the_case_file(client):
    assert client.get("/alerts/1").status_code == 200 and client.get("/alerts/001").status_code == 200


@pytest.mark.parametrize("value", ["١", "１", "٠٠١"])
def test_non_ascii_digits_do_not_open_a_case_file(client, value):
    assert client.get(f"/alerts/{value}").status_code == 404


@pytest.mark.parametrize("value", PATH_IDS, ids=lambda v: v[:12])
def test_a_hostile_id_in_the_decision_path_never_writes_and_never_500s(db, client, value):
    token = csrf(client)
    before = table_state(db)
    response = client.post(f"/queue/{value}/decision", data={"decision": "fraud", "version": "nb-v3",
                                                             "csrf_token": token})
    assert response.status_code in (302, 308, 400, 404, 405), (value, response.status_code)
    assert table_state(db) == before, "no API is running: nothing can be written"


# ------------------------------------------------------------------ the decision form

@pytest.mark.parametrize("field", ["decision", "version", "sort", "csrf_token"])
@pytest.mark.parametrize("value", HOSTILE[:40], ids=lambda v: None)
def test_a_hostile_decision_form_field_writes_nothing_and_is_a_fixed_refusal(db, client, field, value):
    token = csrf(client)
    form = {"decision": "fraud", "version": "nb-v3", "csrf_token": token, "sort": "new"}
    form[field] = value
    before = table_state(db)
    response = client.post("/queue/1/decision", data=form)
    assert response.status_code in (302, 400, 404), (field, value, response.status_code)
    text = response.get_data(as_text=True)
    assert MARK not in text and "Traceback" not in text
    location = response.headers.get("Location", "")
    assert "\n" not in location and "\r" not in location and MARK not in location
    if response.status_code == 302:
        assert location.endswith(("/queue?version=nb-v3", "/queue?version=nb-v3&sort=new")), location
    assert table_state(db) == before, "no API is running: nothing can be written"


def test_a_decision_without_the_token_or_with_a_token_of_another_session_is_a_400_and_writes_nothing(db, client):
    before = table_state(db)
    assert client.post("/queue/1/decision", data={"decision": "fraud", "version": "nb-v3"}).status_code == 400
    other = console_client(db, tmp=db.parent)
    assert client.post("/queue/1/decision", data={"decision": "fraud", "version": "nb-v3",
                                                   "csrf_token": csrf(other)}).status_code == 400
    assert table_state(db) == before


def test_a_json_body_a_huge_body_and_a_wrong_content_type_are_refused(db, client):
    before = table_state(db)
    token = csrf(client)
    assert client.post("/queue/1/decision", json={"decision": "fraud", "version": "nb-v3",
                                                   "csrf_token": token}).status_code == 400
    big = {"decision": "fraud", "version": "nb-v3", "csrf_token": token, "pad": "x" * 20_000}
    assert client.post("/queue/1/decision", data=big).status_code in (400, 413)
    assert client.post("/queue/1/decision", data=b"\x00\xff" * 100,
                       content_type="application/x-www-form-urlencoded").status_code == 400
    assert table_state(db) == before


# ------------------------------------------------------------------ methods, headers, cookies

ROUTES = ["/overview", "/live.json", "/alerts/1", "/queue", "/dashboard"]


@pytest.mark.parametrize("method", ["post", "put", "delete", "patch"])
@pytest.mark.parametrize("path", ROUTES)
def test_a_wrong_method_is_a_405_with_the_headers_and_changes_nothing(db, client, path, method):
    before = table_state(db)
    response = getattr(client, method)(path, data={"decision": "fraud"})
    check_answer(response, "", {405} if not (method == "post" and path == "/queue") else {405})
    assert table_state(db) == before


@pytest.mark.parametrize("path", ROUTES)
def test_head_and_options_are_answered_without_a_500(client, path):
    assert client.head(path).status_code == 200
    assert client.options(path).status_code == 200


@pytest.mark.parametrize("cookie", ["", "x", "shubha_console=", "shubha_console=" + "A" * 5000, "shubha_console=a.b.c",
                                    "shubha_console=\x00", "shubha_console=eyJ1c2VyIjp0cnVlfQ.AAAAAA.BBBB",
                                    "shubha_console=" + "e" * 100_000])
@pytest.mark.parametrize("path", ROUTES + ["/queue?sort=new"])
def test_a_damaged_or_forged_session_cookie_is_a_redirect_to_the_login_not_an_error(db, path, cookie):
    from tests.test_scenarios_product_helpers import make_console
    app = make_console(db, runs_log=db.parent / "no.jsonl")
    client = app.test_client()
    response = client.get(path, headers={"Cookie": cookie})
    assert response.status_code == 302 and response.headers["Location"].endswith("/login")
    assert b"nb-v3" not in response.data


@pytest.mark.parametrize("host", ["evil.example", "localhost:99999", "a" * 300, "[::1", "x y", "а.example",
                                  "localhost, evil.example", "<script>"])
@pytest.mark.parametrize("path", ["/overview", "/alerts/1", "/live.json", "/queue"])
def test_a_hostile_host_header_never_breaks_a_page_or_changes_a_link(client, path, host):
    cookie = client.get_cookie("shubha_console").value          # the test client's jar is keyed by host: copy the login
    try:
        client.set_cookie("shubha_console", cookie, domain=host.split(":")[0].split(",")[0])
    except UnicodeError:
        pass                                                      # not a host a cookie can be stored for: still sent
    response = client.get(path, headers={"Host": host})
    assert response.status_code in (200, 302, 400, 404), (path, host, response.status_code)
    assert "evil.example" not in response.headers.get("Location", "")
    text = response.get_data(as_text=True)
    assert "Traceback" not in text and "<script>" not in text
    assert "evil.example" not in text, "no page may build an absolute link from the Host header"


@pytest.mark.parametrize("header,value", [("Accept", "text/html" * 1000), ("Accept-Language", "ا" * 10),
                                          ("User-Agent", "<script>" * 500), ("Referer", "http://evil.example/" + MARK),
                                          ("X-Forwarded-For", "1.1.1.1, " * 200), ("X-Forwarded-Proto", "javascript"),
                                          ("Range", "bytes=0-1"), ("If-None-Match", "*"), ("Origin", "null")])
def test_odd_request_headers_never_change_the_answer_or_leak(client, header, value):
    for path in ("/overview", "/live.json", "/alerts/1"):
        response = client.get(path, headers={header: value})
        assert response.status_code in (200, 206, 304), (path, header, response.status_code)
        assert MARK not in response.get_data(as_text=True)
        assert "Access-Control-Allow-Origin" not in response.headers


def test_every_answer_of_every_route_is_never_cacheable_except_the_static_files(client):
    for path in ["/overview", "/live.json", "/alerts/1", "/alerts/999", "/queue", "/login", "/nope"]:
        assert client.get(path).headers["Cache-Control"] == "no-store", path
    assert client.get("/static/live.js").headers["Cache-Control"] != "no-store"


@pytest.mark.parametrize("path", ["/static/../app.py", "/static/%2e%2e/app.py", "/static/..%2fapp.py",
                                  "/static/fonts/../../app.py", "/static/", "/static/nope.js",
                                  "/static/\x00live.js", "/static//etc/passwd", "/static/live.js%00.css"])
def test_the_static_folder_does_not_serve_anything_outside_itself(client, path):
    response = client.get(path)
    assert response.status_code in (301, 308, 404, 400), (path, response.status_code)
    assert b"create_console" not in response.data and b"SECRET_KEY" not in response.data


def test_the_script_is_served_with_the_page_policy_and_a_javascript_type(client):
    response = client.get("/static/live.js")
    assert response.status_code == 200
    assert "javascript" in response.headers["Content-Type"]
    assert "script-src 'self'" in response.headers["Content-Security-Policy"]
    assert response.headers["X-Content-Type-Options"] == "nosniff"


@pytest.mark.parametrize("path", ["/about", "/try", "/statistics"])
@pytest.mark.parametrize("value", HOSTILE, ids=[f"v{n}" for n in range(len(HOSTILE))])
def test_a_version_parameter_on_a_page_that_ignores_it_changes_nothing_and_is_never_echoed(client, path, value):
    plain = client.get(path)
    response = client.get(path, query_string={"version": value})
    assert response.status_code == 200 == plain.status_code
    check_answer(response, value, {200}, baseline=plain.get_data(as_text=True))
    assert re.sub(r'name="csrf_token" value="[^"]+"', "", response.get_data(as_text=True)) == \
        re.sub(r'name="csrf_token" value="[^"]+"', "", plain.get_data(as_text=True)) or VALID_VERSION.fullmatch(value)
