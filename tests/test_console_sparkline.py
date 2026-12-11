"""The sidebar sparkline: the last 60 predictions of the newest model version, on every logged-in page."""
import math
import re

import pytest

from shubha.console import overview
from tests.test_console import build_db, login, make_console
from tests.test_console_overview import bars

PAGES = ["/overview", "/queue", "/dashboard", "/threshold", "/statistics", "/try", "/about"]


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    monkeypatch.setattr(overview, "CACHE_SECONDS", 0.0)
    overview.clear_cache()
    yield
    overview.clear_cache()


def make(tmp_path, rows):
    path = tmp_path / "s.db"
    build_db(path, rows)
    client = make_console(path)
    login(client)
    return client


def spark(html):
    return bars(html, scope="spark")


@pytest.mark.parametrize("path", PAGES)
def test_every_logged_in_page_has_the_sparkline_when_predictions_exist(tmp_path, path):
    client = make(tmp_path, [{"p": 0.97}, {"p": 0.1, "verdict": "NOT_FRAUD"}])
    html = client.get(path).get_data(as_text=True)
    assert re.search(r'<figure class="spark">\s*<svg viewBox="0 0 120 32" preserveAspectRatio="none" '
                     r'aria-hidden="true" focusable="false">', html)
    assert html.count('aria-label="The last') == 0                  # the figcaption says it once, in text
    assert sorted(b[0] for b in spark(html)) == ["hit", "r0"]
    assert "Last 2 scored, 1 alert</figcaption>" in html


def test_nothing_is_drawn_without_a_database_with_predictions(tmp_path):
    client = make(tmp_path, [])
    assert "spark" not in client.get("/about").get_data(as_text=True).replace("sparkline", "")


def test_nothing_is_drawn_when_only_typed_or_held_out_predictions_exist(tmp_path):
    client = make(tmp_path, [{"p": 0.9, "transaction_id": None}, {"p": 0.99, "step": 251}, {"p": 0.99, "step": 600}])
    assert 'class="spark"' not in client.get("/queue").get_data(as_text=True)


def test_nothing_is_drawn_on_the_login_page_or_an_unreadable_database(tmp_path):
    path = tmp_path / "s.db"
    build_db(path, [{"p": 0.9}])
    anonymous = make_console(path)
    assert 'class="spark"' not in anonymous.get("/login").get_data(as_text=True)
    missing = make_console(tmp_path / "missing.db")
    login(missing)
    response = missing.get("/about")
    assert response.status_code == 200 and 'class="spark"' not in response.get_data(as_text=True)


def test_only_the_last_60_predictions_are_drawn_newest_on_the_right(tmp_path):
    rows = [{"p": 0.1, "verdict": "NOT_FRAUD", "step": 1 + n % 250} for n in range(80)]
    rows[-1] = {"p": 0.99, "step": 5}
    client = make(tmp_path, rows)
    html = client.get("/about").get_data(as_text=True)
    found = spark(html)
    assert len(found) == 60 and found[-1][0] == "hit" and "Last 60 scored, 1 alert" in html
    assert float(found[-1][1]) > float(found[0][1])


@pytest.mark.parametrize("path", PAGES)
def test_a_held_out_prediction_never_reaches_the_sidebar(tmp_path, path):
    rows = [{"p": 0.97, "step": 10}, {"p": 0.1, "verdict": "NOT_FRAUD", "step": 11},
            {"p": 0.999, "step": 251}, {"p": 0.999, "step": 743}, {"p": 0.999, "step": 5000}]
    html = make(tmp_path, rows).get(path).get_data(as_text=True)
    assert len(spark(html)) == 2 and "Last 2 scored, 1 alert" in html


def test_the_sidebar_follows_the_newest_model_version(tmp_path):
    rows = [{"p": 0.97, "version": "nb-old"}, {"p": 0.97, "version": "nb-old"},
            {"p": 0.1, "verdict": "NOT_FRAUD", "version": "nb-new"}]
    html = make(tmp_path, rows).get("/about").get_data(as_text=True)
    assert "Last 1 scored, 0 alerts" in html and "nb-new" not in html


def test_every_number_is_finite_and_inside_the_view_box(tmp_path):
    client = make(tmp_path, [{"p": 0.0, "verdict": "NOT_FRAUD"}, {"p": 1.0}, {"p": 0.5, "verdict": "NOT_FRAUD"}])
    for _, x, y, width, height in spark(client.get("/about").get_data(as_text=True)):
        assert all(math.isfinite(float(v)) for v in (x, y, width, height))
        assert 0 <= float(x) and float(x) + float(width) <= 120 and 0 <= float(y) and float(y) + float(height) <= 32


def test_the_sparkline_is_cached_for_a_few_seconds(tmp_path, monkeypatch):
    client = make(tmp_path, [{"p": 0.97}])
    monkeypatch.setattr(overview, "CACHE_SECONDS", 60.0)
    overview.clear_cache()
    assert "Last 1 scored, 1 alert<" in client.get("/about").get_data(as_text=True)
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(tmp_path / "s.db")) as conn:
        conn.execute("UPDATE predictions_log SET verdict = 'NOT_FRAUD'")
        conn.commit()
    assert "Last 1 scored, 1 alert<" in client.get("/about").get_data(as_text=True)      # still the cached answer
    overview.clear_cache()
    assert "Last 1 scored, 0 alerts<" in client.get("/about").get_data(as_text=True)


def test_the_sparkline_markup_is_bounded_whatever_the_size_of_the_slice(tmp_path):
    sizes = []
    for n in (5, 60, 400):
        folder = tmp_path / str(n)
        folder.mkdir()
        rows = [{"p": (k % 7) / 7, "verdict": "NOT_FRAUD" if k % 5 else "FRAUD", "step": 1 + k % 250} for k in range(n)]
        html = make(folder, rows).get("/about").get_data(as_text=True)
        sizes.append(len(re.search(r'<figure class="spark">.*?</figure>', html, re.S).group(0)))
    assert sizes[0] < sizes[1] and sizes[2] < 8000 and abs(sizes[2] - sizes[1]) < 600
