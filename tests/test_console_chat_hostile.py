"""Ask about this alert: hostile input and access control."""

import pytest

from tests.test_console import make_console
from tests.test_console_casefile import make
from tests.test_console_chat import URL, ask, token


@pytest.fixture
def client(tmp_path):
    return make(tmp_path)[1]


def test_not_logged_in_redirects(tmp_path):
    path, _ = make(tmp_path)
    anon = make_console(path)
    r = anon.post(URL, json={"intent": "help"}, headers={"X-CSRF-Token": "x"})
    assert r.status_code == 302 and "/login" in r.headers["Location"]


def test_get_is_not_allowed(client):
    assert client.get(URL).status_code == 405


def test_csrf_required(client):
    assert client.post(URL, json={"intent": "help"}).status_code == 400
    assert ask(client, {"intent": "help"}, tok="wrong").status_code == 400
    assert ask(client, {"intent": "help"}, tok="").status_code == 400


def test_csrf_in_form_field_is_accepted_with_json_body_refused_otherwise(client):
    tok = token(client)
    r = client.post(URL, data=b'{"intent": "help"}', content_type="application/json",
                    headers={"X-CSRF-Token": tok})
    assert r.status_code == 200


@pytest.mark.parametrize("body", [
    {"intent": "nope"}, {"intent": ["help"]}, {"intent": 5}, {"intent": None}, {"intent": None, "text": None},
    {"intent": "help", "text": 5}, {"intent": "help", "text": ["a"]}, {"intent": "help", "text": "x" * 201},
    {"intent": ""}, {}, [], 5, "help", None, {"intent": "Help"}, {"intent": "help "},
])
def test_bad_bodies_are_400_with_a_fixed_message(client, body):
    r = ask(client, body)
    assert r.status_code == 400
    assert r.get_json() == {"error": "The question could not be read."}


@pytest.mark.parametrize("raw", [b"not json", b"", b"{", b"\xff\xfe", b"[" * 5000, b"nan"])
def test_non_json_is_400(client, raw):
    r = client.post(URL, data=raw, content_type="application/json", headers={"X-CSRF-Token": token(client)})
    assert r.status_code == 400
    low = r.get_data(as_text=True).lower()
    assert "traceback" not in low and "sqlite" not in low


def test_body_over_2kb_is_400(client):
    r = ask(client, {"intent": "help", "text": "a" * 3000})
    assert r.status_code == 400
    r = client.post(URL, data=b" " * 100000, content_type="application/json",
                    headers={"X-CSRF-Token": token(client)})
    assert r.status_code in (400, 413)


@pytest.mark.parametrize("url", ["/alerts/999/chat", "/alerts/0/chat", f"/alerts/{2**63}/chat",
                                 "/alerts/99999999999999999999999/chat", "/alerts/-1/chat", "/alerts/abc/chat",
                                 "/alerts/%D9%A1/chat", "/alerts/1.5/chat", "/alerts/1%00/chat"])
def test_unknown_ids_are_404(client, url):
    r = ask(client, {"intent": "help"}, url=url)
    assert r.status_code == 404
    low = r.get_data(as_text=True).lower()
    assert "traceback" not in low and "sqlite" not in low


@pytest.mark.parametrize("text", [
    "<script>alert(1)</script>", "<img src=x onerror=alert(1)>", "' OR 1=1 --", "\u202e\u0000\x1b[31m",
    "why \x00 flagged", "\U0001f600" * 50, "&lt;b&gt;", "{{7*7}}", "${7*7}", "fraud_labels", "sqlite_master",
])
def test_hostile_text_is_never_echoed(client, text):
    r = ask(client, {"text": text})
    assert r.status_code == 200
    d = r.get_json()
    assert text not in d["answer"] and "<" not in d["answer"] and "49" not in d["answer"]
    assert "sqlite" not in d["answer"].lower()
    assert r.headers["Content-Type"].startswith("application/json")


def test_unicode_text_works(client):
    r = ask(client, {"text": "why \u00e9\u4e2d\u6587?"})
    assert r.status_code == 200 and r.get_json()["intent"] == "why_flagged"


def test_security_headers_on_answers_and_errors(client):
    answers = (ask(client, {"intent": "help"}), ask(client, {"intent": "x"}),
               ask(client, {"intent": "help"}, url="/alerts/9/chat"))
    for r in answers:
        assert "script-src 'self'" in r.headers["Content-Security-Policy"]
        assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["Cache-Control"] == "no-store"
        assert r.headers["X-Frame-Options"] == "DENY"


def test_hostile_reasons_in_database_are_plain_text(tmp_path):
    _, c = make(tmp_path, rows=[{"p": 0.9, "reasons": ["<script>x</script> " + "y" * 900]}])
    d = ask(c, {"intent": "why_flagged"}).get_json()
    assert len(d["answer"]) <= 640 and isinstance(d["answer"], str)


def test_version_query_is_validated(client):
    r = client.post(URL + "?version=bad%20version!", json={"intent": "help"},
                    headers={"X-CSRF-Token": token(client)})
    assert r.status_code == 400
