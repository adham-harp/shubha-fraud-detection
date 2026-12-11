"""The redesigned alert cards on /queue: kept markers, reason tags, the case-file link, ?sort=new and the version."""
import re
import sqlite3
from contextlib import closing

import pytest

from shubha.console import queries
from tests.test_console import BAD, LiveApi, build_db, login, make_console, token


def make(tmp_path, rows):
    path = tmp_path / "cards.db"
    build_db(path, rows)
    client = make_console(path)
    login(client)
    return path, client


def page(client, url):
    response = client.get(url)
    assert response.status_code == 200, url
    return response.get_data(as_text=True)


def ids(html):
    return [int(x) for x in re.findall(r"<span>Alert</span> #(\d+),", html)]


def rows_of_five():
    # prediction ids 1..5; probabilities chosen so that "highest first" and "newest first" differ completely
    return [{"p": 0.91, "sender": "CA"}, {"p": 0.99, "sender": "CB"}, {"p": 0.95, "sender": "CC"},
            {"p": 0.93, "sender": "CD"}, {"p": 0.97, "sender": "CE"}]


# ---------------------------------------------------------------- the markers that other tests pin

def test_every_pinned_marker_is_still_there(tmp_path):
    _, client = make(tmp_path, [{"p": 0.995, "type": "CASH_OUT", "amount": 1234.5}, {"p": 0.9}])
    html = page(client, "/queue")
    assert ids(html) == [1, 2]
    assert re.findall(r'class="prob">([^<]+)%</span>', html) == ["99.5", "90.0"]
    assert html.count('class="alert top"') == 1 and html.count('class="alert"') == 1
    assert "<h2>CASH_OUT 1,234.50 <span" in html and "<h1>Alert queue</h1>" in html
    assert html.count('class="drain-bar"') == 2
    assert html.count("Confirm fraud") == 2 and html.count("Mark legitimate") == 2


def test_each_card_shows_a_probability_bar_with_the_same_number_as_the_pill(tmp_path):
    _, client = make(tmp_path, [{"p": 0.995}, {"p": 0.9}, {"p": 1.0}])
    html = page(client, "/queue")
    bars = re.findall(r'class="pbar".*?<rect width="100" height="4" class="ptrack"/><rect width="([^"]+)"', html)
    assert bars == ["100.0", "99.5", "90.0"]
    assert html.count("Fraud probability: ") == 3
    pills = re.findall(r'class="prob">([^<]+)%</span>', html)
    assert pills == ["100.0", "99.5", "90.0"]


def test_each_card_links_to_its_own_case_file_and_keeps_the_version(tmp_path):
    _, client = make(tmp_path, [{"p": 0.9, "version": "nb-old"}, {"p": 0.95}, {"p": 0.96}])
    html = page(client, "/queue")
    assert re.findall(r'href="(/alerts/\d+\?version=[^"]+)"[^>]*>Open case file', html) == [
        "/alerts/3?version=nb-t1", "/alerts/2?version=nb-t1"]
    old = page(client, "/queue?version=nb-old")
    assert re.findall(r'href="(/alerts/\d+\?version=[^"]+)"[^>]*>Open case file', old) == ["/alerts/1?version=nb-old"]


def test_the_card_has_no_extra_list_item_and_no_inline_style_or_script(tmp_path):
    _, client = make(tmp_path, [{"p": 0.9, "reasons": ["Rule: a", "Model: b", "Model: c"]}, {"p": 0.95}])
    html = page(client, "/queue")
    reasons = 3 + 1
    assert html.count("<li>") == reasons + 7                  # the seven navigation items are the only others
    assert not re.search(r"<style|\sstyle\s*=|\son[a-z]+\s*=|https?://", html, re.I)
    assert re.findall(r"<script[^>]*>", html) == ['<script src="/static/live.js" defer>']
    assert html.count("<h1") == 1 and html.count('aria-current="page"') == 1


# ---------------------------------------------------------------- the reasons

def test_reasons_keep_their_text_and_order_and_get_one_list_per_kind_run(tmp_path):
    reasons = ["Rule: account emptied", "Rule: large transfer", "Model: type TRANSFER raises the probability",
               "Rule: again", "Something else"]
    _, client = make(tmp_path, [{"p": 0.95, "reasons": reasons}])
    html = page(client, "/queue")
    lists = re.findall(r'<ul class="reasons (rule|model|other)">(.*?)</ul>', html, re.S)
    assert [kind for kind, _ in lists] == ["rule", "model", "rule", "other"]
    assert re.findall(r"<li>([^<]*)</li>", html) == reasons
    assert all(re.fullmatch(r"(<li>[^<]*</li>)+", inner) for _, inner in lists)


def test_a_card_without_reasons_has_no_list(tmp_path):
    _, client = make(tmp_path, [{"p": 0.95, "reasons": []}])
    html = page(client, "/queue")
    assert "<ul" not in html.split("<main")[1].split("</main>")[0] and ids(html) == [1]


@pytest.mark.parametrize("text, kind", [("Rule: x", "rule"), ("Model: x", "model"), ("rule: x", "other"),
                                        ("Rules: x", "other"), (" Rule: x", "other"), ("", "other")])
def test_reason_kind(text, kind):
    assert queries.reason_kind(text) == kind


def test_group_reasons_unit_cases():
    assert queries.group_reasons([]) == []
    assert queries.group_reasons(["Rule: a", "Rule: b"]) == [("rule", ["Rule: a", "Rule: b"])]
    assert queries.group_reasons(["Model: a", "Rule: b", "Model: c"]) == [
        ("model", ["Model: a"]), ("rule", ["Rule: b"]), ("model", ["Model: c"])]


def test_hostile_names_reasons_and_amounts_are_escaped_on_the_card(tmp_path):
    _, client = make(tmp_path, [{"sender": BAD, "receiver": BAD, "reasons": ["Rule: " + BAD, "Model: " + BAD]}])
    html = page(client, "/queue")
    assert "<script>alert" not in html and html.count("&lt;script&gt;") >= 4


# ---------------------------------------------------------------- ?sort=new

def test_default_order_is_highest_probability_first(tmp_path):
    _, client = make(tmp_path, rows_of_five())
    html = page(client, "/queue")
    assert ids(html) == [2, 5, 3, 4, 1] and "highest risk first" in html


def test_sort_new_shows_the_newest_prediction_first(tmp_path):
    _, client = make(tmp_path, rows_of_five())
    html = page(client, "/queue?sort=new")
    assert ids(html) == [5, 4, 3, 2, 1] and "newest first" in html and "highest risk first" not in html


@pytest.mark.parametrize("query", ["sort=", "sort=NEW", "sort=New", "sort=newest", "sort=new%20", "sort=x",
                                   "sort=%3Cscript%3E", "sort=new&sort=new", "sort=new&sort=x", "sort=x&sort=new",
                                   "sort=0", "sort=new%00", "sort=" + "a" * 5000, "SORT=new", "sort[]=new"])
def test_every_other_sort_value_gives_the_default_order_and_a_normal_page(tmp_path, query):
    _, client = make(tmp_path, rows_of_five())
    response = client.get("/queue?" + query)
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert ids(html) == [2, 5, 3, 4, 1] and "<script>" not in html
    assert "highest risk first" in html


def test_sort_links_keep_the_version_and_mark_the_current_order_without_aria_current(tmp_path):
    _, client = make(tmp_path, rows_of_five() + [{"p": 0.9, "version": "nb-old"}])
    html = page(client, "/queue?version=nb-old")
    assert '<a href="/queue?version=nb-old&amp;sort=new">Newest first</a>' in html
    assert '<span class="on">Highest risk first</span>' in html
    newest = page(client, "/queue?version=nb-old&sort=new")
    assert '<a href="/queue?version=nb-old">Highest risk first</a><span class="on">Newest first</span>' in newest
    assert newest.count('aria-current="page"') == 1                    # only the navigation has one


def test_the_decision_form_of_a_sorted_page_keeps_the_version(tmp_path):
    _, client = make(tmp_path, [{"p": 0.9, "version": "nb-old"}] + rows_of_five())
    html = page(client, "/queue?version=nb-old&sort=new")
    assert re.findall(r'name="version" value="([^"]+)"', html) == ["nb-old"]
    html = page(client, "/queue?sort=new")
    assert set(re.findall(r'name="version" value="([^"]+)"', html)) == {"nb-t1"}


@pytest.mark.parametrize("bad", ["a b", "x" * 101, "<script>", "nb;v", ""])
def test_a_hostile_version_with_sort_is_a_400_page_that_does_not_echo_it(tmp_path, bad):
    _, client = make(tmp_path, rows_of_five())
    response = client.get("/queue", query_string={"version": bad, "sort": "new"})
    text = response.get_data(as_text=True)
    assert response.status_code == 400 and "<script>" not in text and "Traceback" not in text


def test_sort_new_is_the_same_set_of_alerts_as_the_default(tmp_path):
    path, client = make(tmp_path, rows_of_five())
    assert sorted(ids(page(client, "/queue"))) == sorted(ids(page(client, "/queue?sort=new")))
    found, total = queries.alerts(path, "nb-t1", newest=True)
    assert [a["prediction_id"] for a in found] == [5, 4, 3, 2, 1] and total == 5
    default, _ = queries.alerts(path, "nb-t1")
    assert [a["prediction_id"] for a in default] == [2, 5, 3, 4, 1]


def test_sort_new_respects_the_limit_and_the_open_alert_rules(tmp_path):
    rows = [{"p": 0.95} for _ in range(60)] + [{"p": 0.95, "decision": "fraud"}, {"p": 0.2, "verdict": "NOT_FRAUD"}]
    path, client = make(tmp_path, rows)
    html = page(client, "/queue?sort=new")
    assert len(ids(html)) == 50 and ids(html)[0] == 60 and "showing the first 50" in html
    assert 61 not in ids(html) and 62 not in ids(html)


def test_a_sorted_queue_does_not_depend_on_the_fraud_labels(tmp_path):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    spec = [{"p": 0.9, "label": 0}, {"p": 0.8, "label": 0}]
    build_db(a, spec)
    build_db(b, [{**r, "label": 1} for r in spec])
    pages = []
    for path in (a, b):
        client = make_console(path)
        login(client)
        pages.append(re.sub(r'csrf_token" value="[^"]+', "", page(client, "/queue?sort=new")))
    assert pages[0] == pages[1]


# ---------------------------------------------------------------- decisions still work from the new cards

def test_the_decision_from_a_card_goes_back_to_the_queue_of_the_same_version(tmp_path):
    path = tmp_path / "live.db"
    build_db(path, rows_of_five())
    with LiveApi(path) as api:
        client = make_console(path, api.url)
        login(client)
        response = client.post("/queue/2/decision", data={"decision": "fraud", "version": "nb-t1",
                                                          "csrf_token": token(client)})
        assert response.status_code == 302 and response.headers["Location"] == "/queue?version=nb-t1"
        assert 2 not in ids(page(client, "/queue"))
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT analyst_decision FROM predictions_log WHERE prediction_id = 2").fetchone() == (
            "fraud",)
