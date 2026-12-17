"""Tests for the console's About page (FR12): login, the plain-words content, the limits it must state, no numbers."""
import re

import pytest

from tests.test_console import build_db, login, make_console

LIMITS = {
    "synthetic data": r"data is synthetic.*PaySim, a simulated data set",
    "nothing about real customers": r"nothing here says anything\s+about real customers",
    "inflated probabilities": r"probabilities are inflated",
    "why inflated (training sample had much more fraud)": r"training sample contained far more fraud",
    "fraud empties the sender": r"fraud almost always empties the sender's account",
    "only flags": r"only flags payments for review",
    "never blocks": r"never blocks a payment",
}
TOPICS = ["What Shubha does", "How the model works", "What you should not trust", "Naive Bayes", "three things",
          "type of the payment", "size\nband of the amount", "state of the sender's account",
          "three simple screening rules",
          "threshold", "reasons"]


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "a.db"
    build_db(path, [{"p": 0.9}])
    return path


@pytest.fixture
def client(db):
    c = make_console(db)
    login(c)
    return c


def main_text(response):
    """The text of <main>, tags removed, spaces collapsed."""
    html = response.get_data(as_text=True)
    inner = re.search(r"<main\b[^>]*>(.*)</main>", html, re.S).group(1)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", inner)).strip()


def test_about_needs_login(db):
    c = make_console(db)
    response = c.get("/about")
    assert response.status_code == 302 and response.headers["Location"].endswith("/login")
    assert "Naive Bayes" not in c.get("/about", follow_redirects=True).get_data(as_text=True)


def test_about_opens_after_login(client):
    response = client.get("/about")
    html = response.get_data(as_text=True)
    assert response.status_code == 200 and "<title>How it works - Shubha console</title>" in html


@pytest.mark.parametrize("topic", TOPICS)
def test_about_explains_each_topic(client, topic):
    html = client.get("/about").get_data(as_text=True)
    assert re.sub(r"\s+", " ", topic) in re.sub(r"\s+", " ", html)


@pytest.mark.parametrize("name", list(LIMITS))
def test_about_states_each_limit(client, name):
    text = main_text(client.get("/about"))
    assert re.search(LIMITS[name], text, re.I | re.S), name


def test_about_names_the_three_rules_and_the_three_features(client):
    text = main_text(client.get("/about")).lower()
    for word in ("amount", "sender's account", "type of the payment", "almost the whole balance", "was empty", "night"):
        assert word in text


def test_about_shows_no_digit_at_all(client):
    text = main_text(client.get("/about"))
    assert not re.search(r"[0-9]", text), re.findall(r".{20}[0-9].{20}", text)
    assert not re.search(r"[0-9٠-٩０-９%]", text)


def test_about_shows_no_threshold_or_metric_words_with_values(client):
    text = main_text(client.get("/about"))
    assert not re.search(r"(precision|recall|f1|threshold)\s*(of|is|=|:)?\s*[0-9]", text, re.I)


def test_about_has_no_script_style_or_external_address(client):
    html = client.get("/about").get_data(as_text=True)
    assert not re.search(r"<script|<style|\sstyle=|\son[a-z]+=|javascript:|https?://", html, re.I)


def test_about_has_the_security_headers(client):
    h = client.get("/about").headers
    assert "default-src 'none'" in h["Content-Security-Policy"] and h["Cache-Control"] == "no-store"


def test_about_is_read_only(client):
    for method in ("post", "put", "delete", "patch"):
        assert getattr(client, method)("/about").status_code == 405


def test_about_does_not_touch_the_database(db, client):
    before = db.read_bytes()
    client.get("/about")
    assert db.read_bytes() == before


def test_about_works_with_an_unreachable_api_and_an_empty_database(tmp_path):
    path = tmp_path / "empty.db"
    build_db(path, [])
    c = make_console(path, "http://127.0.0.1:1")
    login(c)
    assert c.get("/about").status_code == 200


def test_about_ignores_query_text(client):
    page = client.get("/about", query_string={"x": "<script>alert(1)</script>", "version": "bad version"})
    assert page.status_code == 200 and "<script>alert" not in page.get_data(as_text=True)


def test_navigation_lists_every_page_and_ends_with_the_try_and_about_links(client):
    html = client.get("/queue").get_data(as_text=True)
    nav = re.search(r"<nav[^>]*>(.*?)</nav>", html, re.S).group(1)
    labels = re.findall(r"<span>([^<]+)</span></a>", nav)
    assert labels == ["Review", "Alerts", "Overview", "Performance", "What-if", "Real data", "Evidence", "Try it",
                      "How it works"]
    assert 'href="/try"' in nav and 'href="/about"' in nav


@pytest.mark.parametrize("path, label", [("/queue", "Alerts"), ("/threshold", "What-if"), ("/try", "Try it"),
                                         ("/about", "How it works"), ("/review", "Review"),
                                         ("/overview", "Overview")])
def test_the_current_page_is_marked_in_the_navigation(client, path, label):
    html = client.get(path).get_data(as_text=True)
    marked = re.findall(r'<a [^>]*aria-current="page"[^>]*>(?:<svg\b.*?</svg>)?<span>([^<]+)</span></a>', html, re.S)
    assert marked == [label]


def test_the_navigation_is_not_shown_before_login(db):
    html = make_console(db).get("/login").get_data(as_text=True)
    assert "<nav" not in html and 'href="/about"' not in html and 'href="/try"' not in html


def test_the_queue_is_still_the_home_page_after_login(db):
    c = make_console(db)
    assert c.post("/login", data={"password": "analyst-password-1"}).headers["Location"].endswith("/overview")
    assert c.get("/").headers["Location"].endswith("/overview")
