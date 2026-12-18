"""Scenario 5: layout and accessibility rules over every page, a matrix of data sizes and both demo modes.

One parser (PageRules in the helpers file) reads each page; the same rules are applied to an empty database, one row,
1,000 rows and 100,000 rows, with the demo banner on and off, plus the case file and the fixed error pages.
"""
import re

import pytest

from shubha.console import overview, queries
from tests.test_scenarios_product_helpers import (
    ALL_PAGES,
    DbBuilder,
    bulk_database,
    console_client,
    fresh_cache,
    rules,
    sql,
)


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    """The 3 second cache has its own tests elsewhere; here every test must see its own writes at once."""
    yield from fresh_cache(monkeypatch)


UI = "/static/ui.js"          # every page loads the shell script first
SCRIPTS = {"/queue": [UI, "/static/queue.js", "/static/chat.js", "/static/live.js"],
           "/dashboard": [UI, "/static/charts.js"],
           "/statistics": [UI, "/static/charts.js"], "/review": [UI, "/static/review.js"]}
HIDDEN_TEXT = re.compile(r"\b(None|NaN|nan|Infinity)\b")
SIZES = ("empty", "no_predictions", "one", "thousand", "hundred_thousand")


def visible(html):
    """The text of a page without tags, scripts and SVG titles (what a person reads)."""
    html = re.sub(r"<(script|style)\b.*?</\1>", " ", html, flags=re.S)
    return re.sub(r"<[^>]+>", " ", html)


def build(size, folder):
    path = folder / f"{size}.db"
    if size == "hundred_thousand":
        return bulk_database(path, 100_000)
    if size == "thousand":
        return bulk_database(path, 1_000, alert_every=7)
    b = DbBuilder(path)
    if size == "no_predictions":
        for n in range(5):
            b.tx(step=1 + n)
    elif size == "one":
        b.scored(step=1, p=0.99)
    return b.done()


@pytest.fixture(scope="module")
def databases(tmp_path_factory):
    folder = tmp_path_factory.mktemp("layout")
    return {size: build(size, folder) for size in SIZES}


def pages_of(db):
    """The paths to check for this database: every page, the first alert's case file and the fixed error pages."""
    first = sql(db, "SELECT prediction_id FROM predictions_log WHERE verdict = 'FRAUD' ORDER BY prediction_id LIMIT 1")
    paths = list(ALL_PAGES)
    if first:
        paths.append(f"/alerts/{first[0][0]}")
    return paths


def check_page(path, html, demo):
    page = rules(html)
    assert re.search(r'<html lang="en">', html), path
    assert re.search(r"<title>[^<]{3,}</title>", html), path
    assert page.h1 == 1, (path, page.headings)
    levels = [level for level, _ in page.headings]
    assert levels[0] == 1 and all(b - a <= 1 for a, b in zip(levels, levels[1:])), (path, levels)
    assert all(text for _, text in page.headings), (path, "an empty heading")
    assert page.landmarks == {"main": 1, "nav": 1, "header": 1}, (path, page.landmarks)
    current = [c for c in page.aria_current if c[1] == "page"]
    assert len(current) == 1 and current[0][0] == "a", (path, page.aria_current)
    others = [c for c in page.aria_current if c[1] != "page"]
    assert all(c[1] == "true" for c in others) and (not others or path.startswith("/queue")), (path, others)
    allowed = SCRIPTS.get(path.split("?")[0], [UI])
    if re.fullmatch(r"/alerts/\d+", path):
        allowed = [UI, "/static/chat.js"]      # the "Ask about this alert" panel, one local file
    assert page.scripts == allowed, (path, page.scripts)
    assert page.styles == 0 and page.handlers == [], (path, page.styles, page.handlers)
    assert page.svg_bad == [], (path, page.svg_bad[:3])
    assert all(page.tables) and len(page.ids) == len(set(page.ids)), (path, page.ids)
    assert page.demo == (1 if demo else 0), path
    if demo:
        assert page.first_in_body == ("div", ["demo-banner"]), (path, page.first_in_body)
    assert not [h for h in page.links if re.match(r"(https?:|//|javascript:)", h, re.I)], path
    assert not HIDDEN_TEXT.search(visible(html)), (path, HIDDEN_TEXT.search(visible(html)).group(0))
    for svg in re.findall(r"<svg\b[^>]*>", html):
        assert 'aria-hidden="true"' in svg or 'role="img"' in svg, (path, svg[:80])
    links = 2 if path.startswith("/alerts/") or 'id="wb"' in html else 1  # chat.css: alert pages, the workbench
    assert "xmlns" not in html and "<link" in html and html.count("<link") == links, path


@pytest.mark.parametrize("size,demo", [(size, demo) for size in SIZES for demo in (False, True)
                                       if not (size == "hundred_thousand" and demo)])   # big one: plain only
def test_every_page_keeps_the_layout_rules(databases, tmp_path, size, demo):
    db = databases[size]
    client = console_client(db, tmp=tmp_path, demo=demo)
    for path in pages_of(db):
        response = client.get(path)
        assert response.status_code == 200, (size, path, response.status_code)
        check_page(path, response.get_data(as_text=True), demo)


@pytest.mark.parametrize("size", ["empty", "one", "thousand"])
def test_the_pages_of_the_same_database_have_one_distinct_title_each(databases, tmp_path, size):
    db = databases[size]
    client = console_client(db, tmp=tmp_path)
    titles = [re.search(r"<title>([^<]*)</title>", client.get(p).get_data(as_text=True)).group(1)
              for p in pages_of(db)]
    assert len(titles) == len(set(titles)), titles


@pytest.mark.parametrize("size", SIZES)
def test_the_sidebar_has_a_sparkline_exactly_when_something_was_scored(databases, tmp_path, size):
    db = databases[size]
    client = console_client(db, tmp=tmp_path)
    scored = sql(db, "SELECT COUNT(*) FROM predictions_log")[0][0]
    for path in ALL_PAGES:
        html = client.get(path).get_data(as_text=True)
        assert html.count('<figure class="spark">') == (1 if scored else 0), (size, path)


@pytest.mark.parametrize("size", SIZES)
def test_the_sparkline_never_draws_more_than_sixty_bars_and_the_strip_never_more_than_150(databases, tmp_path, size):
    db = databases[size]
    client = console_client(db, tmp=tmp_path)
    html = client.get("/queue").get_data(as_text=True)
    scored = sql(db, "SELECT COUNT(*) FROM predictions_log")[0][0]
    side = re.search(r'<figure class="spark">.*?</figure>', html, re.S)
    assert len(re.findall(r'<rect class="bar ', side.group(0))) == min(scored, 60) if side else scored == 0
    version = queries.newest_version(db)
    strip = overview.overview_view(db, version)["bars"] if version else []
    assert len(strip) == min(scored, 150)


# ------------------------------------------------------------------ the error pages and the login page

@pytest.mark.parametrize("demo", [False, True], ids=["plain", "demo"])
@pytest.mark.parametrize("path,status", [
    ("/queue?version=bad%20version", 400), ("/queue?version=%00", 400),
    ("/alerts/999999999", 404), ("/alerts/0", 404), ("/nope", 404), ("/alerts/5/extra", 404),
    ("/alerts/99999999999999999999999", 404), ("/alerts/1?version=x%20y", 400),
])
def test_the_error_pages_keep_the_shell_and_say_a_fixed_sentence(databases, tmp_path, path, status, demo):
    client = console_client(databases["one"], tmp=tmp_path, demo=demo)
    response = client.get(path)
    assert response.status_code == status
    html = response.get_data(as_text=True)
    page = rules(html)
    assert page.h1 == 1 and page.landmarks["main"] == 1 and page.scripts == [UI] and page.styles == 0
    assert page.demo == (1 if demo else 0)
    assert not re.search(r"[<>]|%00|bad version|x y", visible(html).replace("<", ""))
    assert "Traceback" not in html and "sqlite" not in html.lower()


@pytest.mark.parametrize("demo", [False, True], ids=["plain", "demo"])
def test_the_login_page_has_one_h1_one_main_no_nav_and_no_script(databases, tmp_path, demo):
    from tests.test_scenarios_product_helpers import make_console
    client = make_console(databases["one"], demo=demo, runs_log=tmp_path / "x.jsonl").test_client()
    html = client.get("/login").get_data(as_text=True)
    page = rules(html)
    assert page.h1 == 1 and page.landmarks["main"] == 1 and page.landmarks["nav"] == 0
    assert page.scripts == [UI] and page.styles == 0 and page.aria_current == []
    assert page.demo == (1 if demo else 0)
    assert "Log out" not in html and "sparkline" not in html and "Last 60 scored" not in html


def test_a_logged_out_visit_to_every_page_is_a_redirect_without_a_body_that_leaks_data(databases, tmp_path):
    from tests.test_scenarios_product_helpers import make_console
    client = make_console(databases["thousand"], runs_log=tmp_path / "x.jsonl").test_client()
    for path in ALL_PAGES + ("/live.json", "/alerts/1", "/alerts/1?version=nb-v3", "/queue?sort=new"):
        response = client.get(path)
        assert response.status_code == 302 and response.headers["Location"].endswith("/login"), path
        assert b"alert" not in response.data.lower().replace(b"redirect", b"") or b"login" in response.data.lower()
        assert b"C1" not in response.data and b"nb-v3" not in response.data


@pytest.mark.parametrize("size", ["one", "thousand"])
def test_every_internal_link_of_every_page_leads_to_a_page_that_answers(databases, tmp_path, size):
    db = databases[size]
    client = console_client(db, tmp=tmp_path)
    seen = set()
    for path in pages_of(db):
        for href in rules(client.get(path).get_data(as_text=True)).links:
            if href.startswith("#") or href.startswith("/static/") or href in seen:
                continue
            seen.add(href)
            response = client.get(href)
            assert response.status_code in (200, 302), (path, href, response.status_code)
