"""The Overview page (/overview) and the sidebar sparkline: counts, pulse strip, empty states, held-out safety."""
import math
import re
import sqlite3
from contextlib import closing

import pytest

from shubha.console import metrics, overview
from tests.test_console import LiveApi, build_db, login, make_console


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    """The cache is tested on its own below; every other test must see its own writes at once."""
    monkeypatch.setattr(overview, "CACHE_SECONDS", 0.0)
    overview.clear_cache()
    yield
    overview.clear_cache()


def make(tmp_path, rows):
    path = tmp_path / "o.db"
    build_db(path, rows)
    client = make_console(path)
    login(client)
    return path, client


def page(client, path="/overview"):
    response = client.get(path)
    assert response.status_code == 200, path
    return response.get_data(as_text=True)


def figures(html):
    found = re.findall(r"<div[^>]*><dt>([^<]+)</dt><dd>([^<]+)", html)
    return {label: value for label, value in found}


def mixed_rows():
    # 6 scored: 3 alerts (one decided fraud, one decided legitimate, one open), 3 without an alert
    return [
        {"p": 0.02, "verdict": "NOT_FRAUD", "step": 1}, {"p": 0.10, "verdict": "NOT_FRAUD", "step": 2},
        {"p": 0.97, "decision": "fraud", "step": 3}, {"p": 0.40, "verdict": "NOT_FRAUD", "step": 4},
        {"p": 0.99, "decision": "legitimate", "step": 5}, {"p": 0.95, "step": 6},
    ]


# ---------------------------------------------------------------- routes and redirects

def test_overview_needs_login(tmp_path):
    path = tmp_path / "o.db"
    build_db(path, mixed_rows())
    client = make_console(path)
    response = client.get("/overview")
    assert response.status_code == 302 and response.headers["Location"].endswith("/login")


def test_the_home_page_and_the_login_go_to_the_overview(tmp_path):
    path = tmp_path / "o.db"
    build_db(path, mixed_rows())
    client = make_console(path)
    assert client.post("/login", data={"password": "analyst-password-1"}).headers["Location"].endswith("/overview")
    assert client.get("/").headers["Location"].endswith("/overview")
    assert client.get("/login").headers["Location"].endswith("/overview")


def test_overview_has_one_h1_one_current_link_and_the_title(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    html = page(client)
    assert html.count("<h1>Overview</h1>") == 1 and "<title>Overview - Shubha console</title>" in html
    assert html.count('aria-current="page"') == 1 and re.search(r'<a href="/overview" aria-current="page">', html)


@pytest.mark.parametrize("bad", ["a b", "x" * 101, "<script>", "nb;v", ""])
def test_a_bad_version_is_a_400_and_never_echoed(tmp_path, bad):
    _, client = make(tmp_path, mixed_rows())
    response = client.get("/overview", query_string={"version": bad})
    assert response.status_code == 400 and (bad not in response.get_data(as_text=True) or bad == "")


def test_post_is_not_allowed(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    assert client.post("/overview").status_code == 405


# ---------------------------------------------------------------- the four figures

def test_the_figures_are_counted_from_the_database(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    html = page(client)
    found = figures(html)
    assert found["Transactions scored"] == "6" and found["Alerts raised"] == "3" and found["Alerts decided"] == "2"
    assert "50.0%" in found["Needed a person"] and "3 alerts &divide; 6 scored" in html


def test_the_decisions_block_counts_both_answers_and_names_the_training_signal(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    html = page(client)
    assert re.search(r"<dt>Confirmed as fraud</dt><dd>1</dd>", html)
    assert re.search(r"<dt>Marked legitimate</dt><dd>1</dd>", html)
    assert "training signal for the next model version" in html


def test_a_transaction_scored_twice_counts_once_and_a_typed_prediction_not_at_all(tmp_path):
    rows = [{"p": 0.97}, {"p": 0.2, "verdict": "NOT_FRAUD", "tid_of": 1, "transaction_id": None},
            {"p": 0.9, "transaction_id": None}]
    _, client = make(tmp_path, rows)
    # row 2 scores transaction 1 again (newest wins: not an alert); row 3 is typed (no transaction)
    found = figures(page(client))
    assert found["Transactions scored"] == "1" and found["Alerts raised"] == "0"


def test_the_share_is_n_a_without_a_division_by_zero(tmp_path):
    rows = [{"p": 0.1, "verdict": "NOT_FRAUD"}, {"p": 0.2, "verdict": "NOT_FRAUD"}]
    _, client = make(tmp_path, rows)
    html = page(client)
    assert figures(html)["Needed a person"].startswith("0.0%") and "0 alerts &divide; 2 scored" in html


def test_figures_follow_the_newest_model_version_and_the_version_parameter(tmp_path):
    rows = [{"p": 0.9, "version": "nb-old"}, {"p": 0.9, "version": "nb-old"}, {"p": 0.9, "version": "nb-new"}]
    _, client = make(tmp_path, rows)
    assert figures(page(client))["Transactions scored"] == "1"
    assert figures(page(client, "/overview?version=nb-old"))["Transactions scored"] == "2"


def test_a_version_without_rows_gets_the_fixed_empty_sentence(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    html = page(client, "/overview?version=nb-unknown")
    assert "Model version nb-unknown has no scored transactions in steps 1 to 250" in html
    assert 'class="pulse-svg"' not in html


# ---------------------------------------------------------------- empty state

def test_empty_state_explains_the_command(tmp_path):
    path = tmp_path / "e.db"
    build_db(path, [])
    client = make_console(path)
    login(client)
    html = page(client)
    assert "No predictions have been logged yet" in html and "python -m shubha.replay_score" in html
    assert 'class="pulse-svg"' not in html and "<dl class=\"figures\"" not in html


def test_only_typed_predictions_is_the_same_empty_state(tmp_path):
    _, client = make(tmp_path, [{"p": 0.9, "transaction_id": None}])
    html = page(client)
    assert "has no scored transactions in steps 1 to 250" in html and "python -m shubha.replay_score" in html


# ---------------------------------------------------------------- the pulse strip

def bars(html, scope="pulse-svg"):
    """The bars of one strip: the Overview's pulse strip by default, or the sidebar sparkline (scope 'spark')."""
    pattern = r'<svg class="pulse-svg".*?</svg>' if scope == "pulse-svg" else r'<figure class="spark">.*?</figure>'
    block = re.search(pattern, html, re.S)
    if block is None:
        return []
    html = block.group(0)
    pattern = r'<rect class="bar (r0|r1|r2|hit)" x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)"/>'
    return re.findall(pattern, html)


def test_one_bar_per_prediction_oldest_left_newest_right_and_alerts_have_a_cap(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    html = page(client)
    found = bars(html)
    assert [b[0] for b in found] == ["r0", "r0", "hit", "r1", "hit", "hit"]
    xs = [float(b[1]) for b in found]
    assert xs == sorted(xs) and xs[-1] > 880                               # newest at the right edge
    assert html.count('class="cap"') == 3
    heights = [float(b[4]) for b in found]
    assert heights[2] > heights[3] > heights[0] > 0                         # taller for a higher probability


def test_the_strip_has_a_text_alternative_and_a_table(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    html = page(client)
    assert re.search(r'<svg class="pulse-svg"[^>]*role="img" aria-label="Pulse strip of the latest 6 scored', html)
    assert "3 alerts and 3 without an alert" in html
    table = re.search(r'<div class="scroll" tabindex="0" role="region" aria-label="[^"]+">\s*<table>(.*?)</table>',
                      html, re.S).group(1)
    rows = re.findall(r"<tr><td>(\d+)</td><td>(\d+)</td><td>([\d.]+)%</td><td>(Alert|No alert)</td></tr>", table)
    assert len(rows) == 6 and rows[0][1] == "6" and rows[0][3] == "Alert"      # newest first
    assert [r[0] for r in rows] == ["6", "5", "4", "3", "2", "1"]             # position of the bar from the left
    assert [r[1] for r in rows] == ["6", "5", "4", "3", "2", "1"] and "Position in the strip" in table


def test_the_axis_shows_the_first_and_the_last_step_of_the_strip(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    assert re.search(r'<p class="pulse-axis"><span>Step 1</span><span>Step 6</span></p>', page(client))


def test_at_most_150_bars_the_newest_ones(tmp_path):
    rows = [{"p": 0.1, "verdict": "NOT_FRAUD", "step": 1 + n % 250} for n in range(190)]
    rows[-1] = {"p": 0.99, "step": 7}
    _, client = make(tmp_path, rows)
    html = page(client)
    found = bars(html)
    assert len(found) == 150 and found[-1][0] == "hit" and "latest 150 scored" in html
    assert figures(html)["Transactions scored"] == "190"


@pytest.mark.parametrize("value", ["abc", -0.5, 1.5, 1e300])
def test_a_damaged_probability_cell_never_becomes_a_bar_or_a_number(tmp_path, value):
    path, client = make(tmp_path, mixed_rows())
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA ignore_check_constraints = ON")               # the schema refuses these values: damage it
        conn.execute("UPDATE predictions_log SET fraud_probability = ? WHERE prediction_id = 4", (value,))
        conn.commit()
    html = page(client)
    assert len(bars(html)) == 5
    for attribute in re.findall(r'<rect class="(?:bar \w+|cap)"[^>]*>', html):
        for number in re.findall(r'(?:x|y|width|height)="([^"]+)"', attribute):
            assert math.isfinite(float(number))


def test_probability_zero_still_draws_a_thin_bar(tmp_path):
    _, client = make(tmp_path, [{"p": 0.0, "verdict": "NOT_FRAUD"}, {"p": 1.0}])
    heights = [float(b[4]) for b in bars(page(client))]
    assert heights[0] >= 3 and heights[1] <= 150


def test_colour_bands_follow_the_probability_for_predictions_without_an_alert(tmp_path):
    rows = [{"p": p, "verdict": "NOT_FRAUD"} for p in (0.0, 0.24, 0.25, 0.59, 0.6, 0.89)]
    _, client = make(tmp_path, rows)
    assert [b[0] for b in bars(page(client))] == ["r0", "r0", "r1", "r1", "r2", "r2"]


# ---------------------------------------------------------------- held-out steps never show

HELD_OUT = {"p": 0.999, "step": 251}


@pytest.mark.parametrize("step", [251, 252, 400, 743, 10_000])
def test_a_prediction_beyond_step_250_never_appears_on_the_overview_or_in_the_sidebar(tmp_path, step):
    rows = [*mixed_rows(), {"p": 0.999, "step": step}, {"p": 0.998, "step": step, "decision": "fraud"}]
    _, client = make(tmp_path, rows)
    html = page(client)
    assert figures(html)["Transactions scored"] == "6" and figures(html)["Alerts decided"] == "2"
    assert len(bars(html)) == 6 and "#7," not in html and "#8," not in html
    assert f"<td>{step}</td>" not in html


def test_the_last_step_of_the_console_range_is_included_and_the_next_is_not(tmp_path):
    first, last = metrics.CONSOLE_STEPS
    rows = [{"p": 0.97, "step": first}, {"p": 0.97, "step": last}, {"p": 0.97, "step": last + 1},
            {"p": 0.97, "step": first - 1}]
    _, client = make(tmp_path, rows)
    assert figures(page(client))["Transactions scored"] == "2"


def test_a_database_with_only_held_out_rows_gives_the_empty_state(tmp_path):
    _, client = make(tmp_path, [{"p": 0.99, "step": 300}, {"p": 0.99, "step": 700}])
    html = page(client)
    assert "has no scored transactions in steps 1 to 250" in html and "pulse-svg" not in html


def test_the_queries_use_the_console_steps_and_not_literal_numbers():
    source = overview.RECENT_SQL + overview.TOTALS_SQL
    assert "t.step BETWEEN ? AND ?" in source and not re.search(r"\b25[01]\b", source)
    assert re.search(r"\b25[01]\b", open(overview.__file__, encoding="utf-8").read()) is None


# ---------------------------------------------------------------- labels and layers

def test_the_page_does_not_depend_on_the_fraud_labels(tmp_path):
    path, client = make(tmp_path, mixed_rows())
    before = page(client)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE fraud_labels SET is_fraud = 1 - is_fraud")
        conn.commit()
    assert page(client) == before
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("DROP TABLE fraud_labels")
        conn.commit()
    after = page(client)
    assert re.sub(r'csrf_token" value="[^"]+', "", after) == re.sub(r'csrf_token" value="[^"]+', "", before)


def test_the_connection_used_by_the_overview_cannot_read_labels(tmp_path):
    path, _ = make(tmp_path, mixed_rows())
    from shubha.console import queries

    with closing(queries.connect(path)) as conn, pytest.raises(sqlite3.DatabaseError):
        conn.execute("SELECT COUNT(*) FROM fraud_labels").fetchall()


def test_the_module_never_names_the_label_table_or_a_model_package():
    text = open(overview.__file__, encoding="utf-8").read()
    assert not re.search(r"fraud_labels|is_fraud|shubha\.ai|shubha\.web|pandas|scipy", text)


# ---------------------------------------------------------------- the cache

def test_counts_are_cached_for_a_few_seconds_and_a_decision_clears_the_cache(tmp_path, monkeypatch):
    path, client = make(tmp_path, [{"p": 0.97}])
    monkeypatch.setattr(overview, "CACHE_SECONDS", 3.0)
    overview.clear_cache()
    assert figures(page(client))["Alerts decided"] == "0"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE predictions_log SET analyst_decision = 'fraud'")
        conn.commit()
    assert figures(page(client))["Alerts decided"] == "0"          # still the cached answer
    overview.clear_cache()
    assert figures(page(client))["Alerts decided"] == "1"


def test_the_cache_expires(tmp_path, monkeypatch):
    path, client = make(tmp_path, [{"p": 0.97}])
    clock = [1000.0]
    monkeypatch.setattr(overview.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(overview, "CACHE_SECONDS", 3.0)
    overview.clear_cache()
    page(client)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE predictions_log SET analyst_decision = 'fraud'")
        conn.commit()
    clock[0] += 2.9
    assert figures(page(client))["Alerts decided"] == "0"
    clock[0] += 0.2
    assert figures(page(client))["Alerts decided"] == "1"


def test_the_cache_is_separate_per_database_and_version(tmp_path):
    first_dir, second_dir = tmp_path / "x", tmp_path / "y"
    first_dir.mkdir()
    second_dir.mkdir()
    _, one = make(first_dir, [{"p": 0.97}])
    _, two = make(second_dir, [{"p": 0.97}, {"p": 0.5, "verdict": "NOT_FRAUD"}])
    assert figures(page(one))["Transactions scored"] == "1" and figures(page(two))["Transactions scored"] == "2"


def test_a_decision_through_the_api_shows_on_the_overview_at_once(tmp_path, monkeypatch):
    path = tmp_path / "live.db"
    build_db(path, [{"p": 0.97}])
    monkeypatch.setattr(overview, "CACHE_SECONDS", 60.0)
    overview.clear_cache()
    with LiveApi(path) as api:
        client = make_console(path, api.url)
        login(client)
        assert figures(page(client))["Alerts decided"] == "0"
        token = re.search(r'name="csrf_token" value="([^"]+)"', page(client, "/queue")).group(1)
        response = client.post("/queue/1/decision", data={"csrf_token": token, "decision": "fraud", "version": "nb-t1"})
        assert response.status_code == 302
        found = figures(page(client))
    assert found["Alerts decided"] == "1"


# ---------------------------------------------------------------- the page keeps the project's limits visible

def test_the_limits_stay_visible_and_the_page_has_no_estimate_of_saved_time_or_money(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    html = page(client)
    assert "synthetic" in html and "6.2%" in html and "empties the sender's account" in html
    assert not re.search(r"hours? saved|saves? \d|\$|money|cost", html, re.I)
    assert "steps 1 to 250" in html


def test_the_three_steps_are_a_numbered_sequence_with_the_three_names(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    html = page(client)
    assert re.findall(r"<li><h3>(Score|Triage|Learn)</h3>", html) == ["Score", "Triage", "Learn"]
    assert '<ol class="steps">' in html


def test_the_link_row_points_to_alerts_try_it_and_how_it_works(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    html = page(client)
    links = re.search(r'<p class="links">(.*?)</p>', html, re.S).group(1)
    assert re.findall(r'href="([^"]+)"', links) == ["/queue?version=nb-t1", "/try", "/about"]
