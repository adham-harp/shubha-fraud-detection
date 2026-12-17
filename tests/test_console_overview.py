"""The shared counts and the pulse strip (overview.py helpers) and the sidebar sparkline.

The Overview page itself was removed (the console now opens on /review); its helpers still feed Review,
Performance, /live.json and the sidebar, so they are tested here directly through overview.overview_view().
"""
import math
import re
import sqlite3
from contextlib import closing

import pytest

from shubha.console import overview, queries
from tests.test_console import LiveApi, build_db, login, make_console

VERSION = "nb-t1"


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


def view(path, version=VERSION):
    return overview.overview_view(path, version)


def mixed_rows():
    # 6 scored: 3 alerts (one decided fraud, one decided legitimate, one open), 3 without an alert
    return [
        {"p": 0.02, "verdict": "NOT_FRAUD", "step": 1}, {"p": 0.10, "verdict": "NOT_FRAUD", "step": 2},
        {"p": 0.97, "decision": "fraud", "step": 3}, {"p": 0.40, "verdict": "NOT_FRAUD", "step": 4},
        {"p": 0.99, "decision": "legitimate", "step": 5}, {"p": 0.95, "step": 6},
    ]


def bars(html, scope="spark"):
    """The bars of the sidebar sparkline (scope 'spark') drawn into a page."""
    pattern = r'<svg class="pulse-svg".*?</svg>' if scope == "pulse-svg" else r'<figure class="spark">.*?</figure>'
    block = re.search(pattern, html, re.S)
    if block is None:
        return []
    pattern = r'<rect class="bar (r0|r1|r2|hit)" x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)"/>'
    return re.findall(pattern, block.group(0))


def classes(v):
    return [b["cls"] for b in v["bars"] if b is not None]


# ---------------------------------------------------------------- the removed page

def test_the_overview_page_is_gone(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    assert client.get("/overview").status_code == 404


# ---------------------------------------------------------------- the counts

def test_the_figures_are_counted_from_the_database(tmp_path):
    path, _ = make(tmp_path, mixed_rows())
    v = view(path)
    assert (v["scored"], v["alerts"], v["decided"]) == (6, 3, 2)
    assert v["share"].startswith("50.0%") and (v["fraud"], v["legitimate"]) == (1, 1)


def test_a_transaction_scored_twice_counts_once_and_a_typed_prediction_not_at_all(tmp_path):
    rows = [{"p": 0.97}, {"p": 0.2, "verdict": "NOT_FRAUD", "tid_of": 1, "transaction_id": None},
            {"p": 0.9, "transaction_id": None}]
    path, _ = make(tmp_path, rows)
    # row 2 scores transaction 1 again (newest wins: not an alert); row 3 is typed (no transaction)
    v = view(path)
    assert v["scored"] == 1 and v["alerts"] == 0


def test_the_share_is_n_a_without_a_division_by_zero(tmp_path):
    rows = [{"p": 0.1, "verdict": "NOT_FRAUD"}, {"p": 0.2, "verdict": "NOT_FRAUD"}]
    path, _ = make(tmp_path, rows)
    assert view(path)["share"].startswith("0.0%") and view(path)["alerts"] == 0


def test_figures_follow_the_version_asked_for(tmp_path):
    rows = [{"p": 0.9, "version": "nb-old"}, {"p": 0.9, "version": "nb-old"}, {"p": 0.9, "version": "nb-new"}]
    path, _ = make(tmp_path, rows)
    assert view(path, "nb-new")["scored"] == 1 and view(path, "nb-old")["scored"] == 2


def test_a_version_without_rows_has_nothing_to_show(tmp_path):
    path, _ = make(tmp_path, mixed_rows())
    v = view(path, "nb-unknown")
    assert v["scored"] == 0 and v["items"] == [] and v["share"] == "n/a"


def test_only_typed_predictions_leave_nothing_to_show(tmp_path):
    path, _ = make(tmp_path, [{"p": 0.9, "transaction_id": None}])
    v = view(path)
    assert v["scored"] == 0 and v["items"] == []


# ---------------------------------------------------------------- the pulse strip

def test_one_bar_per_prediction_oldest_left_newest_right_and_alerts_have_a_cap(tmp_path):
    path, _ = make(tmp_path, mixed_rows())
    v = view(path)
    assert classes(v) == ["r0", "r0", "hit", "r1", "hit", "hit"] and len(v["bars"]) == 6
    xs = [float(b["x"]) for b in v["bars"]]
    assert xs == sorted(xs) and xs[-1] > 880                               # newest at the right edge
    assert sum(1 for b in v["bars"] if b["cap"]) == 3
    heights = [float(b["height"]) for b in v["bars"]]
    assert heights[2] > heights[3] > heights[0] > 0                         # taller for a higher probability


def test_the_table_lists_the_newest_first_and_the_steps_run_from_first_to_last(tmp_path):
    path, _ = make(tmp_path, mixed_rows())
    v = view(path)
    assert [row["position"] for row in v["table"]] == [6, 5, 4, 3, 2, 1] and v["table"][0]["alert"] is True
    assert (v["first_step"], v["last_step"]) == (1, 6)


def test_at_most_150_bars_the_newest_ones(tmp_path):
    rows = [{"p": 0.1, "verdict": "NOT_FRAUD", "step": 1 + n % 250} for n in range(190)]
    rows[-1] = {"p": 0.99, "step": 7}
    path, _ = make(tmp_path, rows)
    v = view(path)
    assert len(v["bars"]) == 150 and v["bars"][-1]["cls"] == "hit" and v["shown"] == 150 and v["scored"] == 190


@pytest.mark.parametrize("value", ["abc", -0.5, 1.5, 1e300])
def test_a_damaged_probability_cell_never_becomes_a_bar_or_a_number(tmp_path, value):
    path, _ = make(tmp_path, mixed_rows())
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA ignore_check_constraints = ON")               # the schema refuses these values: damage it
        conn.execute("UPDATE predictions_log SET fraud_probability = ? WHERE prediction_id = 4", (value,))
        conn.commit()
    v = view(path)
    assert len(v["bars"]) == 5
    for bar in v["bars"]:
        for key in ("x", "y", "width", "height"):
            assert math.isfinite(float(bar[key]))


def test_probability_zero_still_draws_a_thin_bar(tmp_path):
    path, _ = make(tmp_path, [{"p": 0.0, "verdict": "NOT_FRAUD"}, {"p": 1.0}])
    heights = [float(b["height"]) for b in view(path)["bars"]]
    assert heights[0] >= 3 and heights[1] <= 150


def test_colour_bands_follow_the_probability_for_predictions_without_an_alert(tmp_path):
    rows = [{"p": p, "verdict": "NOT_FRAUD"} for p in (0.0, 0.24, 0.25, 0.59, 0.6, 0.89)]
    path, _ = make(tmp_path, rows)
    assert classes(view(path)) == ["r0", "r0", "r1", "r1", "r2", "r2"]


# ---------------------------------------------------------------- held-out steps never show

HELD_OUT = {"p": 0.999, "step": 251}


@pytest.mark.parametrize("step", [251, 252, 400, 743, 10_000])
def test_a_prediction_beyond_step_250_never_appears_in_the_counts_the_strip_or_the_sidebar(tmp_path, step):
    rows = [*mixed_rows(), {"p": 0.999, "step": step}, {"p": 0.998, "step": step, "decision": "fraud"}]
    path, client = make(tmp_path, rows)
    v = view(path)
    assert v["scored"] == 6 and v["decided"] == 2 and len(v["bars"]) == 6
    assert step not in [row["step"] for row in v["table"]]
    spark = overview.sparkline(path, VERSION)
    assert spark["count"] == 6
    assert "Last 6 scored" in client.get("/queue").get_data(as_text=True)


def test_the_last_step_of_the_console_range_is_included_and_the_next_is_not(tmp_path):
    first, last = queries.CONSOLE_STEPS
    rows = [{"p": 0.97, "step": first}, {"p": 0.97, "step": last}, {"p": 0.97, "step": last + 1},
            {"p": 0.97, "step": first - 1}]
    path, _ = make(tmp_path, rows)
    assert view(path)["scored"] == 2


def test_a_database_with_only_held_out_rows_has_nothing_to_show(tmp_path):
    path, client = make(tmp_path, [{"p": 0.99, "step": 300}, {"p": 0.99, "step": 700}])
    v = view(path)
    assert v["scored"] == 0 and v["items"] == []
    assert overview.sparkline(path, VERSION) is None
    assert "Last " not in client.get("/queue").get_data(as_text=True)


def test_the_queries_use_the_console_steps_and_not_literal_numbers():
    source = overview.RECENT_SQL + overview.TOTALS_SQL
    assert "t.step BETWEEN ? AND ?" in source and not re.search(r"\b25[01]\b", source)
    assert re.search(r"\b25[01]\b", open(overview.__file__, encoding="utf-8").read()) is None


# ---------------------------------------------------------------- labels and layers

def test_the_counts_do_not_depend_on_the_fraud_labels(tmp_path):
    path, _ = make(tmp_path, mixed_rows())
    before = view(path)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE fraud_labels SET is_fraud = 1 - is_fraud")
        conn.commit()
    assert view(path) == before
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("DROP TABLE fraud_labels")
        conn.commit()
    assert view(path) == before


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
    path, _ = make(tmp_path, [{"p": 0.97}])
    monkeypatch.setattr(overview, "CACHE_SECONDS", 3.0)
    overview.clear_cache()
    assert view(path)["decided"] == 0
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE predictions_log SET analyst_decision = 'fraud'")
        conn.commit()
    assert view(path)["decided"] == 0          # still the cached answer
    overview.clear_cache()
    assert view(path)["decided"] == 1


def test_the_cache_expires(tmp_path, monkeypatch):
    path, _ = make(tmp_path, [{"p": 0.97}])
    clock = [1000.0]
    monkeypatch.setattr(overview.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(overview, "CACHE_SECONDS", 3.0)
    overview.clear_cache()
    view(path)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE predictions_log SET analyst_decision = 'fraud'")
        conn.commit()
    clock[0] += 2.9
    assert view(path)["decided"] == 0
    clock[0] += 0.2
    assert view(path)["decided"] == 1


def test_the_cache_is_separate_per_database_and_version(tmp_path):
    first_dir, second_dir = tmp_path / "x", tmp_path / "y"
    first_dir.mkdir()
    second_dir.mkdir()
    one, _ = make(first_dir, [{"p": 0.97}])
    two, _ = make(second_dir, [{"p": 0.97}, {"p": 0.5, "verdict": "NOT_FRAUD"}])
    assert view(one)["scored"] == 1 and view(two)["scored"] == 2


def test_a_decision_through_the_api_shows_in_the_counts_at_once(tmp_path, monkeypatch):
    path = tmp_path / "live.db"
    build_db(path, [{"p": 0.97}])
    monkeypatch.setattr(overview, "CACHE_SECONDS", 60.0)
    overview.clear_cache()
    with LiveApi(path) as api:
        client = make_console(path, api.url)
        login(client)
        assert view(path)["decided"] == 0
        token = re.search(r'name="csrf_token" value="([^"]+)"',
                          client.get("/queue").get_data(as_text=True)).group(1)
        response = client.post("/queue/1/decision", data={"csrf_token": token, "decision": "fraud", "version": "nb-t1"})
        assert response.status_code == 302
        found = view(path)
    assert found["decided"] == 1
