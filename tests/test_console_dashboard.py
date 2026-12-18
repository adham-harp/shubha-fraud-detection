"""The Dashboard page (Shubha-Sim): empty states, a full render, the models table from the held-out runs, the what-if
form over the validation table, hostile files, XSS and the markup rules."""
import copy
import json
import re

import pytest

from shubha.console import dashboard, statistics_page
from tests.dashboard_helpers import GOOD_RUNS, run_line, table_rows, validation_line
from tests.test_console import build_db, login, make_console, strip_own_scripts

XSS = "<script>alert(1)</script>"


@pytest.fixture(scope="module")
def stats():
    return json.loads(statistics_page.DEFAULT_PATH.read_text(encoding="utf-8"))


def client_for(tmp_path, stats_doc=None, runs=None, raw_stats=None):
    db = tmp_path / "d.db"
    build_db(db, [])
    client = make_console(db)
    path = tmp_path / "statistics.json"
    if raw_stats is not None:
        path.write_text(raw_stats, encoding="utf-8")
    elif stats_doc is not None:
        path.write_text(json.dumps(stats_doc), encoding="utf-8")
    log = tmp_path / "runs.jsonl"
    if runs is not None:
        log.write_text(runs + "\n", encoding="utf-8")
    client.application.config["STATISTICS_PATH"] = path
    client.application.config["RUNS_LOG_PATH"] = log
    login(client)
    return client


def page(client, query=""):
    response = client.get("/dashboard" + query)
    assert response.status_code == 200
    return response.get_data(as_text=True)


def text_of(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


# ---------- access and empty states ----------

def test_login_is_required(tmp_path):
    client = client_for(tmp_path)
    client.get("/logout")
    anonymous = make_console(tmp_path / "d.db").get("/dashboard")
    assert anonymous.status_code == 302 and anonymous.headers["Location"].endswith("/login")


def test_post_is_not_allowed(tmp_path, stats):
    assert client_for(tmp_path, stats).post("/dashboard").status_code == 405


@pytest.mark.parametrize("raw", [None, "", "not json", "[1]", '{"schema_version": 1}', '{"schema_version": 2}'])
def test_a_missing_or_unusable_statistics_file_shows_the_command(tmp_path, raw):
    client = client_for(tmp_path, raw_stats=raw)
    html = page(client)
    assert "Not generated yet" in html and dashboard.COMMAND in html and "Traceback" not in html


def test_a_statistics_file_without_rates_shows_the_empty_state(tmp_path, stats):
    doc = copy.deepcopy(stats)
    doc["rates"] = []
    assert "Not generated yet" in page(client_for(tmp_path, doc))


# ---------- a full render ----------

def test_full_render_without_any_run_uses_the_fixed_sentences(tmp_path, stats):
    html = page(client_for(tmp_path, stats))
    text = text_of(html)
    assert dashboard.NO_FINAL in text and dashboard.NO_TABLE in text
    assert "not run yet" in text and "Models compared" in text and "What-if threshold" in text


def test_full_render_with_runs_shows_the_models_and_the_what_if_card(tmp_path, stats):
    html = page(client_for(tmp_path, stats, GOOD_RUNS))
    text = text_of(html)
    assert dashboard.NO_FINAL not in text and dashboard.NO_TABLE not in text
    for name in ("Never fraud", "Rules only", "Naive Bayes nb-v4"):
        assert name in text
    assert "about 39%" in text and "synthetic" in text.lower()
    assert 'name="i"' in html and ">Show<" in html and "<script" not in strip_own_scripts(html)


def test_the_models_table_uses_the_held_out_run_only(tmp_path, stats):
    runs = "\n".join([run_line("all steps (1-720)", 900, 100, 100, 900, version="nb-v4"),
                      run_line("held-out (241-720)", 1046, 0, 31, 621544)])
    text = text_of(page(client_for(tmp_path, stats, runs)))
    assert f"{1046 / (1046 + 31) * 100:.1f}%" in text           # recall of the held-out run
    assert "90.0%" not in text                                   # the all-steps run is not shown


def test_without_a_held_out_run_the_models_table_is_not_shown(tmp_path, stats):
    runs = run_line("all steps (1-720)", 900, 100, 100, 900)
    assert dashboard.NO_FINAL in text_of(page(client_for(tmp_path, stats, runs)))


def test_the_headline_and_the_group_charts_come_from_the_rates(tmp_path, stats):
    html = page(client_for(tmp_path, stats, GOOD_RUNS))
    assert f"{stats['groups']['rows']:,}" in text_of(html)
    sections = re.split(r"(?=<section)", html)
    charts = [s for s in sections if 'class="chart"' in s]
    assert len(charts) == 4 and all("<table" in s for s in charts)
    for title in ("transaction type", "location", "device", "hour of the day"):
        assert f"Fraud rate by {title}" in html


def test_changed_rates_change_the_page(tmp_path, stats):
    doc = copy.deepcopy(stats)
    for r in doc["rates"]:
        if r["variable"] == "new_device" and r["value"] == "new device":
            r["rate"], r["n"], r["fraud"] = 0.4242, 123456, 52368
    html = page(client_for(tmp_path, doc, GOOD_RUNS))
    assert "42%" in text_of(html) and "123,456" in text_of(html)


def test_the_page_has_no_paysim_or_ieee_leftovers(tmp_path, stats):
    text = text_of(page(client_for(tmp_path, stats, GOOD_RUNS))).lower()
    for word in ("ieee", "paysim", "gbm", "gradient boosting", "power bi", "emptied"):
        assert word not in text


def test_nav_has_exactly_the_six_pages(tmp_path, stats):
    html = page(client_for(tmp_path, stats))
    nav = re.search(r'<nav class="nav".*?</nav>', html, re.S).group(0)
    assert re.findall(r"<span>([^<]+)</span>", nav) == ["Review", "Alerts", "Dashboard", "Evidence", "Try it", "About"]
    assert 'aria-current="page"' in nav


@pytest.mark.parametrize("path", ["/performance", "/threshold", "/real-data"])
def test_removed_pages_are_gone(tmp_path, stats, path):
    assert client_for(tmp_path, stats).get(path).status_code == 404


# ---------- the what-if form ----------

def selected_text(html):
    return text_of(re.search(r'<dl class="figures-row">.*?</dl>', html, re.S).group(0))


def test_the_default_row_is_the_saved_threshold(tmp_path, stats):
    html = page(client_for(tmp_path, stats, GOOD_RUNS))
    assert re.search(r'<option value="8" selected>0.9</option>', html)


@pytest.mark.parametrize("index", [0, 3, 8])
def test_the_chosen_row_shows_its_numbers(tmp_path, stats, index):
    row = table_rows()[index]
    html = page(client_for(tmp_path, stats, GOOD_RUNS), f"?i={index}")
    shown = selected_text(html)
    assert f"{row['tp']:,}" in shown and f"{row['fp']:,}" in shown and f"{row['fn']:,}" in shown
    assert f'<option value="{index}" selected>' in html


@pytest.mark.parametrize("query", ["?i=99", "?i=-1", "?i=abc", "?i=", "?i=1&i=2",
    "?i=%D9%A1", "?i=1.5", "?i=" + "9" * 400])
def test_bad_query_values_fall_back_to_the_default(tmp_path, stats, query):
    html = page(client_for(tmp_path, stats, GOOD_RUNS), query)
    assert '<option value="8" selected>' in html


def test_a_hostile_table_is_refused_with_the_fixed_sentence(tmp_path, stats):
    bad = table_rows()
    bad[2]["tp"] = "many"
    runs = "\n".join([validation_line(table=bad), run_line("held-out (241-720)", 10, 0, 1, 100)])
    assert dashboard.NO_TABLE in text_of(page(client_for(tmp_path, stats, runs)))


@pytest.mark.parametrize("field,value", [("threshold", 2.0), ("threshold", None), ("tp", -1), ("fp", 1e30),
                                         ("precision", float("nan"))])
def test_out_of_range_numbers_in_the_table_are_refused_or_shown_as_n_a(tmp_path, stats, field, value):
    bad = table_rows()
    bad[4][field] = value
    runs = validation_line(table=bad).replace("NaN", "null")
    html = page(client_for(tmp_path, stats, runs))
    assert "Traceback" not in html and "nan" not in text_of(html).lower().split("what-if")[1][:600]


# ---------- hostile runs and statistics ----------

@pytest.mark.parametrize("raw", ["", "not json", "[1]", "{}", '{"name": 5, "metrics": {}}', "[" * 5000, "\x00"])
def test_a_strange_runs_log_never_breaks_the_page(tmp_path, stats, raw):
    html = page(client_for(tmp_path, stats, raw))
    assert dashboard.NO_FINAL in text_of(html)


def test_a_huge_runs_log_is_not_read(tmp_path, stats, monkeypatch):
    monkeypatch.setattr(dashboard, "MAX_RUNS_BYTES", 10)
    assert dashboard.NO_FINAL in text_of(page(client_for(tmp_path, stats, GOOD_RUNS)))


def test_a_folder_is_not_a_runs_file(tmp_path, stats):
    client = client_for(tmp_path, stats)
    client.application.config["RUNS_LOG_PATH"] = tmp_path
    assert dashboard.NO_FINAL in text_of(page(client))


def test_labels_and_versions_from_the_files_are_escaped(tmp_path, stats):
    doc = copy.deepcopy(stats)
    doc["rates"][0]["value"] = XSS
    runs = GOOD_RUNS.replace("nb-v4", XSS)
    html = page(client_for(tmp_path, doc, runs))
    assert "<script" not in strip_own_scripts(html) and "alert(1)" not in html.replace("&lt;script&gt;alert(1)", "")


def test_missing_optional_numbers_do_not_break_the_page(tmp_path, stats):
    doc = copy.deepcopy(stats)
    doc["rates"][0]["rate"] = None
    html = page(client_for(tmp_path, doc, GOOD_RUNS))
    assert "Traceback" not in html and "None" not in text_of(html)


def test_the_markup_rules_hold(tmp_path, stats):
    html = page(client_for(tmp_path, stats, GOOD_RUNS))
    own = strip_own_scripts(html)
    assert not re.search(r"<script|<style|\sstyle\s*=|\son[a-z]+\s*=|https?://|javascript:", own, re.I)
    assert html.count("<h1") == 1 and "Dashboard" in html


def test_the_module_reads_no_database_and_imports_no_model():
    import ast
    from pathlib import Path
    source = Path(dashboard.__file__).read_text(encoding="utf-8")
    assert not re.search(r"sqlite3|shubha\.ai|fraud_labels|numpy|pandas|scipy|statsmodels", source)
    ast.parse(source)
