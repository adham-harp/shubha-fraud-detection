"""Review fixes for the Overview and the sidebar: re-scored transactions, cheap version lookup, the cache (single
flight, generation, bounded size, injected clock), the sparkline's version, page titles, heading order and CSS rules."""
import re
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest

from shubha.console import overview, queries
from tests.test_console import build_db, login, make_console
from tests.test_console_overview import bars, figures

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "src" / "shubha" / "console"
CSS = (CONSOLE / "static" / "console.css").read_text(encoding="utf-8")
PAGES = ["/review", "/overview", "/queue", "/dashboard", "/threshold", "/real-data", "/statistics", "/try", "/about"]
NAV_LABELS = {"/review": "Review", "/overview": "Overview", "/queue": "Alerts", "/dashboard": "Performance",
              "/threshold": "What-if",
              "/real-data": "Real data", "/statistics": "Evidence", "/try": "Try it", "/about": "How it works"}


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    monkeypatch.setattr(overview, "CACHE_SECONDS", 0.0)
    overview.clear_cache()
    yield
    overview.clear_cache()


def make(tmp_path, rows, name="r.db"):
    path = tmp_path / name
    build_db(path, rows)
    client = make_console(path)
    login(client)
    return path, client


def get(client, path):
    response = client.get(path)
    assert response.status_code == 200, path
    return response.get_data(as_text=True)


def spark_bars(html):
    return bars(html, scope="spark")


# ---------------------------------------------------------------- one prediction per transaction

def rescored_rows():
    # transaction 1 was an alert, then scored again without an alert; transaction 2 stays an alert
    return [{"p": 0.97, "step": 3}, {"p": 0.97, "step": 4},
            {"p": 0.1, "verdict": "NOT_FRAUD", "tid_of": 1, "transaction_id": None}]


def test_the_strip_and_the_sparkline_use_the_latest_prediction_of_a_transaction_like_the_figures(tmp_path):
    _, client = make(tmp_path, rescored_rows())
    html = get(client, "/overview")
    found = figures(html)
    assert found["Transactions scored"] == "2" and found["Alerts raised"] == "1"
    assert len(bars(html)) == 2 and sorted(b[0] for b in bars(html)) == ["hit", "r0"]       # not 3 bars, not 2 alerts
    assert len(spark_bars(html)) == 2 and "Last 2 scored, 1 alert<" in html
    assert "2 transactions" not in html and "latest 2 scored" in html


def test_a_transaction_scored_again_as_an_alert_shows_the_alert(tmp_path):
    rows = [{"p": 0.1, "verdict": "NOT_FRAUD"}, {"p": 0.99, "tid_of": 1, "transaction_id": None}]
    _, client = make(tmp_path, rows)
    html = get(client, "/overview")
    assert [b[0] for b in bars(html)] == ["hit"] and figures(html)["Alerts raised"] == "1"


def test_only_the_newest_rows_are_read_for_the_strip(tmp_path, monkeypatch):
    monkeypatch.setattr(overview, "FETCH_ROWS", 6)
    rows = [{"p": 0.1, "verdict": "NOT_FRAUD", "step": 1 + n} for n in range(20)]
    _, client = make(tmp_path, rows)
    html = get(client, "/overview")
    assert len(bars(html)) == 6 and figures(html)["Transactions scored"] == "20"


def test_the_strip_query_has_no_group_by_and_a_limit():
    sql = overview.RECENT_SQL
    assert "GROUP BY" not in sql and "ORDER BY p.prediction_id DESC LIMIT ?" in sql and "t.step BETWEEN ? AND ?" in sql


# ---------------------------------------------------------------- the cheap default version

def test_newest_version_agrees_with_latest_version(tmp_path):
    path = tmp_path / "v.db"
    build_db(path, [{"version": "nb-v9"}, {"version": "nb-v10"}, {"version": "nb-v2"}])
    assert queries.newest_version(path) == queries.latest_version(path) == "nb-v2"
    build_db(tmp_path / "w.db", [{"version": "nb-v2"}, {"version": "nb-v10"}])
    assert queries.newest_version(tmp_path / "w.db") == "nb-v10"


def test_newest_version_skips_unusual_names_and_answers_none_for_an_empty_log(tmp_path):
    path = tmp_path / "u.db"
    build_db(path, [{"version": "nb-good"}, {"version": "bad name!"}, {"version": "x" * 300}])
    assert queries.newest_version(path) == "nb-good"
    build_db(tmp_path / "e.db", [])
    assert queries.newest_version(tmp_path / "e.db") is None
    build_db(tmp_path / "o.db", [{"version": "bad name!"}])
    assert queries.newest_version(tmp_path / "o.db") is None


def test_newest_version_falls_back_to_the_full_answer_when_the_window_is_all_unusable(tmp_path, monkeypatch):
    path = tmp_path / "f.db"
    build_db(path, [{"version": "nb-hidden"}, {"version": "bad 1"}, {"version": "bad 2"}, {"version": "bad 3"}])
    monkeypatch.setattr(queries, "NEWEST_WINDOW", 3)
    assert queries.newest_version(path) == "nb-hidden" == queries.latest_version(path)


def test_the_pages_do_not_scan_the_table_for_the_default_version(tmp_path, monkeypatch):
    path, client = make(tmp_path, rescored_rows())
    statements = []
    real = queries.connect

    def traced(db_path):
        conn = real(db_path)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(queries, "connect", traced)
    get(client, "/overview")
    get(client, "/about")
    assert statements and not any("GROUP BY model_version" in s for s in statements)


# ---------------------------------------------------------------- the cache

def test_concurrent_cold_requests_build_once(monkeypatch):
    monkeypatch.setattr(overview, "CACHE_SECONDS", 60.0)
    cache = overview._Cache()
    calls, gate = [], threading.Event()

    def build():
        calls.append(1)
        gate.wait(5)
        return "answer"

    results = []
    threads = [threading.Thread(target=lambda: results.append(cache.get("k", build))) for _ in range(8)]
    for t in threads:
        t.start()
    time.sleep(0.2)
    gate.set()
    for t in threads:
        t.join(5)
    assert results == ["answer"] * 8 and len(calls) == 1


def test_different_keys_build_in_parallel():
    cache = overview._Cache()
    started = threading.Barrier(2, timeout=5)

    def build():
        started.wait()                      # both builds must be inside build() at the same time
        return 1

    out = []
    threads = [threading.Thread(target=lambda key=key: out.append(cache.get(key, build))) for key in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert out == [1, 1]


def test_a_build_that_started_before_clear_cache_never_stores_its_answer(monkeypatch):
    monkeypatch.setattr(overview, "CACHE_SECONDS", 60.0)
    cache = overview._Cache()
    inside, release = threading.Event(), threading.Event()
    out = []

    def slow_build():
        inside.set()
        release.wait(5)
        return "stale"

    worker = threading.Thread(target=lambda: out.append(cache.get("k", slow_build)))
    worker.start()
    assert inside.wait(5)
    cache.clear()                           # a decision was saved while the build was running
    release.set()
    worker.join(5)
    assert out == ["stale"]                 # the caller that started it still gets its answer ...
    assert cache.get("k", lambda: "fresh") == "fresh"      # ... but nobody else does


def test_the_stamp_is_taken_after_the_build(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(overview.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(overview, "CACHE_SECONDS", 3.0)
    cache = overview._Cache()
    calls = []

    def slow_build():
        calls.append(1)
        clock[0] += 10.0                    # the build takes longer than the cache lifetime
        return "v"

    assert cache.get("k", slow_build) == "v"
    assert cache.get("k", slow_build) == "v" and len(calls) == 1       # still fresh: it is as old as its END
    clock[0] += 3.5
    cache.get("k", slow_build)
    assert len(calls) == 2


def test_the_cache_is_bounded_and_evicts_the_oldest_not_everything(monkeypatch):
    monkeypatch.setattr(overview, "CACHE_SECONDS", 60.0)
    monkeypatch.setattr(overview, "MAX_CACHE_ENTRIES", 3)
    cache = overview._Cache()
    for key in "abcde":
        cache.get(key, lambda key=key: key)
    assert list(cache.entries) == ["c", "d", "e"]
    calls = []
    assert cache.get("e", lambda: calls.append(1)) == "e" and not calls           # the newest ones are still cached


def test_a_failing_build_is_not_cached_and_does_not_block_the_next_request():
    cache = overview._Cache()

    def boom():
        raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        cache.get("k", boom)
    assert cache.get("k", lambda: "ok") == "ok" and not cache.flights


def test_made_up_versions_are_not_stored_and_cannot_push_the_real_entry_out(tmp_path, monkeypatch):
    _, client = make(tmp_path, [{"p": 0.97}])
    monkeypatch.setattr(overview, "CACHE_SECONDS", 60.0)
    monkeypatch.setattr(overview, "MAX_CACHE_ENTRIES", 5)
    overview.clear_cache()
    calls = []
    real = overview._build_overview
    monkeypatch.setattr(overview, "_build_overview", lambda *a: calls.append(a[1]) or real(*a))
    assert "Transactions scored" in get(client, "/overview?version=nb-t1")       # the real version is stored
    stored = set(overview._cache.entries)
    assert stored
    for _ in range(3):
        assert "has no scored transactions" in get(client, "/overview?version=nb-unknown")
    assert calls.count("nb-unknown") == 3                   # an answer without any scored row is not kept (new)
    for n in range(40):
        get(client, f"/overview?version=nb-made-up-{n}")
    assert set(overview._cache.entries) == stored           # the real entry is still there
    assert len(calls) == 1 + 3 + 40
    get(client, "/overview?version=nb-t1")
    assert len(calls) == 1 + 3 + 40                         # and it is still served from the cache


def test_the_cache_bound_still_holds_for_real_versions(tmp_path, monkeypatch):
    rows = [{"p": 0.97, "version": f"nb-v{n}"} for n in range(9)]
    _, client = make(tmp_path, rows)
    monkeypatch.setattr(overview, "CACHE_SECONDS", 60.0)
    monkeypatch.setattr(overview, "MAX_CACHE_ENTRIES", 5)
    overview.clear_cache()
    for n in range(9):
        get(client, f"/overview?version=nb-v{n}")
    assert len(overview._cache.entries) <= 5


def test_a_decision_still_clears_the_cache_for_every_version(tmp_path, monkeypatch):
    path, client = make(tmp_path, [{"p": 0.97}])
    monkeypatch.setattr(overview, "CACHE_SECONDS", 60.0)
    get(client, "/overview")
    assert overview._cache.entries
    overview.clear_cache()
    assert not overview._cache.entries


# ---------------------------------------------------------------- the sparkline follows the page's version

def two_versions(tmp_path):
    rows = [{"p": 0.97, "version": "nb-old"}, {"p": 0.1, "verdict": "NOT_FRAUD", "version": "nb-old"},
            {"p": 0.97, "version": "nb-new"}]
    return make(tmp_path, rows)[1]


@pytest.mark.parametrize("path", ["/queue", "/overview", "/dashboard", "/threshold"])
def test_the_sparkline_uses_the_version_of_the_page(tmp_path, path):
    client = two_versions(tmp_path)
    assert "Last 1 scored, 1 alert<" in get(client, path)
    assert "Last 2 scored, 1 alert<" in get(client, f"{path}?version=nb-old")


def test_a_version_without_console_range_predictions_draws_nothing(tmp_path):
    rows = [{"p": 0.97, "version": "nb-held", "step": 400}, {"p": 0.97, "version": "nb-new"}]
    _, client = make(tmp_path, rows)
    assert 'class="spark"' not in get(client, "/queue?version=nb-held")
    assert 'class="spark"' not in get(client, "/queue?version=nb-nothing")
    assert "Last 1 scored" in get(client, "/queue")


def test_the_default_version_with_only_held_out_predictions_draws_nothing(tmp_path):
    rows = [{"p": 0.97, "version": "nb-old"}, {"p": 0.99, "version": "nb-new", "step": 300}]
    _, client = make(tmp_path, rows)
    assert 'class="spark"' not in get(client, "/about")
    assert "Last 1 scored" in get(client, "/about?version=nb-old")


def test_a_bad_version_parameter_gives_the_400_page_with_the_default_sparkline(tmp_path):
    client = two_versions(tmp_path)
    response = client.get("/queue?version=bad%20name")
    html = response.get_data(as_text=True)
    assert response.status_code == 400 and "Last 1 scored" in html and "bad name" not in html


# ---------------------------------------------------------------- thousands separators

def test_the_formula_line_has_thousands_separators(tmp_path):
    rows = [{"p": 0.99 if n % 100 == 0 else 0.1, "verdict": "FRAUD" if n % 100 == 0 else "NOT_FRAUD",
             "step": 1 + n % 250} for n in range(1100)]
    _, client = make(tmp_path, rows)
    html = get(client, "/overview")
    assert "11 alerts &divide; 1,100 scored" in html and figures(html)["Transactions scored"] == "1,100"


# ---------------------------------------------------------------- titles and heading order

def heading_levels(html):
    main = html[html.index("<main"):]
    return [int(level) for level in re.findall(r"<h([1-6])\b", main)]


@pytest.mark.parametrize("path", PAGES)
def test_the_title_starts_with_the_name_of_the_current_menu_item(tmp_path, path):
    _, client = make(tmp_path, [{"p": 0.9}])
    html = get(client, path)
    title = re.search(r"<title>(.*?)</title>", html).group(1)
    label = re.search(r'aria-current="page"[^>]*>(?:<svg\b.*?</svg>)?<span>([^<]+)</span>', html, re.S).group(1)
    assert label == NAV_LABELS[path] and title == f"{label} - Shubha console"


@pytest.mark.parametrize("path", PAGES)
def test_headings_never_skip_a_level(tmp_path, path):
    _, client = make(tmp_path, [{"p": 0.9}])
    levels = heading_levels(get(client, path))
    assert levels and levels[0] == 1 and levels.count(1) == 1
    assert all(b - a <= 1 for a, b in zip(levels, levels[1:])), levels


def test_the_dashboard_chart_titles_are_h2(tmp_path):
    _, client = make(tmp_path, [{"p": 0.9}])
    html = get(client, "/dashboard")
    assert re.findall(r"<h2>([^<]+)</h2>", html) == [
        "How many transactions need a person?", "How does the model compare with the simple rules?", "Real data check",
        "When do the alerts happen?", "Which transaction types are fraud?",
        "What probabilities does the model give?"] and "<h3" not in html


# ---------------------------------------------------------------- CSS and template rules of the review

def test_the_geometry_is_passed_from_python_and_the_css_labels_match_it():
    text = (CONSOLE / "templates" / "overview.html").read_text(encoding="utf-8")
    assert "0 0 900 180" not in text and 'x2="900"' not in text and 'y1="170"' not in text
    base = (CONSOLE / "templates" / "base.html").read_text(encoding="utf-8")
    assert "0 0 120 32" not in base and 'x2="120"' not in base
    height = overview.PULSE_HEIGHT
    top, middle, bottom = (overview.PULSE_BASE - overview.PULSE_PLOT, overview.PULSE_BASE - overview.PULSE_PLOT // 2,
                           overview.PULSE_BASE)
    for name, value in (("s100", top), ("s50", middle), ("s0", bottom)):
        percent = float(re.search(r"\.scale \." + name + r" \{ top: ([\d.]+)%", CSS).group(1))
        assert abs(percent - value / height * 100) < 0.1, name


def test_strokes_of_the_stretched_strips_do_not_scale():
    for selector in (".pulse-svg .base", ".pulse-svg .guide", ".spark .base"):
        assert "vector-effect: non-scaling-stroke" in re.search(re.escape(selector) + r" \{([^}]*)\}", CSS).group(1)


def test_the_menu_has_a_rule_for_browsers_without_details_content():
    assert re.search(r"@supports not selector\(::details-content\) \{\s*\.menu:not\(\[open\]\) > \.menu-panel "
                     r"\{ display: block; \}", CSS)
    assert "@media (min-width: 56.01rem)" in CSS


def test_unused_selectors_are_gone():
    templates = " ".join(p.read_text(encoding="utf-8") for p in (CONSOLE / "templates").glob("*.html"))
    assert ".on-dark" not in CSS and ".page-title" not in CSS
    assert "on-dark" not in templates and "page-title" not in templates


def test_the_sparkline_has_one_accessible_name_the_caption(tmp_path):
    _, client = make(tmp_path, [{"p": 0.9}])
    html = get(client, "/about")
    figure = re.search(r'<figure class="spark">.*?</figure>', html, re.S).group(0)
    assert 'aria-hidden="true"' in figure and "aria-label" not in figure and "<figcaption>Last 1 scored" in figure


def test_the_cache_holds_no_label_or_secret_data(tmp_path):
    path, client = make(tmp_path, [{"p": 0.9}])
    get(client, "/overview")
    text = repr(list(overview._cache.entries.values()))
    assert "is_fraud" not in text and str(path) not in text and "password" not in text.lower()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM predictions_log").fetchone()[0] == 1       # reading wrote nothing
