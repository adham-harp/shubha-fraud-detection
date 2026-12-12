"""Tests for the Evidence page's reading layer: the four finding cards and the forest plot of the odds ratios.

Everything is built from the saved statistics file (the shipped one, or a copy with values changed here), so the
tests change single values and look at what the page says. No number on the page may come from anywhere else.
"""
import copy
import json
import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from shubha.console import evidence
from shubha.console import statistics_page as sp
from shubha.console.app import create_console
from shubha.stats_schema import format_ratio, normalise

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "src" / "shubha" / "console"
PASSWORD = "analyst-password-1"


@pytest.fixture(scope="module")
def shipped():
    return json.loads(sp.DEFAULT_PATH.read_text(encoding="utf-8"))


def view_of(doc):
    return normalise(doc)


def status_text(code):
    return sp.FIT_STATUS_TEXT.get(code, "The fit status is not recognised.")


def cards_of(doc):
    view = view_of(doc)
    return {c["key"]: c for c in evidence.findings(view, sp.derive(view), status_text)}


def open_page(tmp_path, doc):
    path = tmp_path / "statistics.json"
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    db = tmp_path / "c.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript((ROOT / "src/shubha/db/schema.sql").read_text(encoding="utf-8"))
    app = create_console(str(db), "http://127.0.0.1:1", "api-key-0123456789abcdef",
                         "console-secret-0123456789abcdef0123456789", PASSWORD, secure_cookie=False, login_delay=0)
    app.config["STATISTICS_PATH"] = path
    client = app.test_client()
    with client.session_transaction() as session:
        session["user"] = True
    response = client.get("/statistics")
    assert response.status_code == 200
    return response.get_data(as_text=True)


def text_of(page):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", page))


# ---------- the building blocks ----------

@pytest.mark.parametrize("ratio, low, high, ok", [
    (2.0, 1.5, 3.0, True), (1.0, 0.9, 1.1, True), (1.0, 1.0, 1.0, True), (1e11, 1e10, 1e12, True),
    (1e-11, 1e-12, 1e-10, True), (1e-12, 1e-12, 1e-12, True), (1e12, 1e12, 1e12, True),
    (1e30, 1e29, 1e31, False), (1e-30, 1e-31, 1e-29, False), (5e-324, 5e-324, 5e-324, False),
    (1e13, 1e12, 1e13, False), (1e-13, 1e-13, 1e-12, False), (2.0, 1.5, 1e13, False), (2.0, 1e-13, 3.0, False),
    (1.7e308, 1.0, 1.7e308, False), (2.0, 1.5, 1.7e308, False), (2.0, 5e-324, 3.0, False),
    (0.0, 0.0, 1.0, False), (-1.0, -2.0, -0.5, False), (2.0, -1.0, 3.0, False), (2.0, 1.5, 0.0, False),
    (None, 1.0, 2.0, False), (2.0, None, 3.0, False), (2.0, 1.0, None, False), (float("nan"), 1.0, 2.0, False),
    (2.0, float("inf"), 3.0, False), (2.0, 1.0, float("inf"), False), (True, 0.5, 2.0, False),
    ("2", 1.0, 3.0, False), (2.0, 2.5, 3.0, False), (2.0, 1.0, 1.5, False), (3.0, 4.0, 2.0, False),
    (10**400, 1.0, 2.0, False)])
def test_usable_ratio_matrix(ratio, low, high, ok):
    assert evidence.usable_ratio(ratio, low, high) is ok


@pytest.mark.parametrize("value, ok", [(1, True), (0.5, True), (1e12, True), (1e-12, True),
                                       (1e13, False), (1e-13, False),
                                       (1.7e308, False), (5e-324, False), (0, False), (-1, False), (None, False),
                                       (float("nan"), False), (float("inf"), False), (True, False), ("1", False)])
def test_positive(value, ok):
    assert evidence.positive(value) is ok


def row(ratio, low, high):
    drawn = evidence.usable_ratio(ratio, low, high)
    return {"drawn": drawn, "ratio": ratio, "low": low, "high": high}


@pytest.mark.parametrize("rows, expected", [
    ([row(4.5, 4.3, 4.7)], (-1, 1)),                          # all above one: the line at one still sits inside
    ([row(0.2, 0.1, 0.4)], (-1, 1)),                          # all below one
    ([row(1.0, 1.0, 1.0)], (-1, 1)),                          # exactly one, no width
    ([row(48.0, 42.0, 56.0)], (-1, 2)),
    ([row(0.5, 0.05, 2.0)], (-2, 1)),                         # an interval that crosses one
    ([row(1e10, 1e9, 1e11)], (-1, 11)),                       # a huge odds ratio
    ([row(1e-11, 1e-12, 1e-10)], (-12, 1)),
    ([row(1e30, 1e29, 1e31)], (-1, 1)),                       # out of range: not drawn, does not stretch the axis
    ([row(0.0, 0.0, 5.0), row(-1.0, -2.0, -0.5)], (-1, 1)),   # nothing drawable: only the value one
    ([], (-1, 1)),
])
def test_the_log_axis_always_holds_one_and_every_drawn_interval(rows, expected):
    low, high = evidence.log_axis(rows)
    assert (low, high) == expected and low < 0 < high
    for r in rows:
        if r["drawn"]:
            assert 10.0 ** low <= r["low"] and r["high"] <= 10.0 ** high


def test_an_undrawn_row_does_not_stretch_the_axis():
    assert evidence.log_axis([row(2.0, 1.5, 3.0), row(0.0, 0.0, 1e200)]) == evidence.log_axis([row(2.0, 1.5, 3.0)])


@pytest.mark.parametrize("exponent, text", [(-3, "0.001"), (-1, "0.1"), (0, "1"), (1, "10"), (4, "10000"), (5, "1e5"),
                                            (-4, "1e-4"), (30, "1e30"), (-300, "1e-300")])
def test_tick_text(exponent, text):
    assert evidence.tick_text(exponent) == text


# ---------- the forest chart ----------

def forest_for(doc):
    return evidence.forest_chart(view_of(doc))


def test_the_shipped_file_draws_the_non_intercept_terms_of_the_converged_fits(shipped):
    chart = forest_for(shipped)
    assert not chart["empty"]
    names = [(r["label"], r["fit"]) for r in chart["rows"]]
    assert names == [("Amount, tenfold increase", "maximum likelihood"), ("Account emptied", "maximum likelihood"),
                     ("Amount, tenfold increase", "emptied accounts only")]
    assert all(r["drawn"] for r in chart["rows"]) and chart["drawn"] == 3


def test_every_mark_is_inside_the_plot_and_the_interval_surrounds_the_dot(shipped):
    chart = forest_for(shipped)
    left, right = chart["left"], float(chart["right"])
    for r in chart["rows"]:
        lo, cx, hi = float(r["lo"]), float(r["cx"]), float(r["hi"])
        assert left <= lo <= cx <= hi <= right


def test_the_axis_is_logarithmic_the_value_one_is_marked_and_equal_ratios_are_equally_far(shipped):
    doc = copy.deepcopy(shipped)
    terms = doc["regression"]["ml"]["terms"]
    terms[1].update(odds_ratio=10.0, or_lower=5.0, or_upper=20.0)
    terms[2].update(odds_ratio=100.0, or_lower=50.0, or_upper=200.0)
    chart = forest_for(doc)
    a, b = chart["rows"][0], chart["rows"][1]
    one = float(chart["one_x"])
    ticks = {t["text"]: float(t["x"]) for t in chart["ticks"]}
    assert ticks["1"] == one
    step = ticks["10"] - ticks["1"]
    assert float(a["cx"]) - one == pytest.approx(step, abs=0.2)           # ten times is one decade from one
    assert float(b["cx"]) - float(a["cx"]) == pytest.approx(step, abs=0.2)    # and a hundred is one decade further
    assert float(a["hi"]) - float(a["cx"]) == pytest.approx(step * math.log10(2), abs=0.2)


def test_a_value_of_exactly_one_sits_on_the_reference_line_and_is_grey(shipped):
    doc = copy.deepcopy(shipped)
    doc["regression"]["ml"]["terms"][1].update(odds_ratio=1.0, or_lower=1.0, or_upper=1.0)
    chart = forest_for(doc)
    first = chart["rows"][0]
    assert first["drawn"] and first["cx"] == chart["one_x"] == first["lo"] == first["hi"]
    assert first["crosses_one"] and first["cls"] == "s3"


def test_an_interval_that_crosses_one_is_grey_and_one_that_does_not_is_teal(tmp_path, shipped):
    doc = copy.deepcopy(shipped)
    doc["regression"]["ml"]["terms"][1].update(odds_ratio=1.2, or_lower=0.8, or_upper=1.9)
    classes = [r["cls"] for r in forest_for(doc)["rows"]]
    assert classes == ["s3", "s1", "s1"]
    page = open_page(tmp_path, doc)
    assert page.count('class="dot s3"') == 1 and page.count('class="dot s1"') == 2


def test_a_ratio_below_one_is_drawn_left_of_the_line(shipped):
    doc = copy.deepcopy(shipped)
    doc["regression"]["ml"]["terms"][1].update(odds_ratio=0.25, or_lower=0.2, or_upper=0.3)
    chart = forest_for(doc)
    assert float(chart["rows"][0]["cx"]) < float(chart["one_x"]) < float(chart["rows"][1]["cx"])


def test_a_huge_odds_ratio_stays_finite_and_inside_the_plot(shipped):
    doc = copy.deepcopy(shipped)
    doc["regression"]["ml"]["terms"][2].update(odds_ratio=1e11, or_lower=1e10, or_upper=1e12)
    chart = forest_for(doc)
    big = chart["rows"][1]
    assert big["drawn"] and float(big["hi"]) <= float(chart["right"])
    assert len(chart["ticks"]) <= evidence.MAX_TICKS + 1 and all(math.isfinite(float(t["x"])) for t in chart["ticks"])
    assert big["value"].startswith("1e+11")


@pytest.mark.parametrize("bad", [None, 0.0, -2.0])
def test_a_missing_zero_or_negative_value_shows_na_and_no_mark(shipped, bad):
    doc = copy.deepcopy(shipped)
    doc["regression"]["ml"]["terms"][2].update(odds_ratio=bad)
    chart = forest_for(doc)
    broken = chart["rows"][1]
    assert not broken["drawn"] and broken["value"] == "n/a" and "cx" not in broken
    assert chart["drawn"] == 2


def test_an_undrawn_row_has_no_circle_or_whisker_in_the_page_but_stays_in_the_table(tmp_path, shipped):
    doc = copy.deepcopy(shipped)
    doc["regression"]["ml"]["terms"][2].update(odds_ratio=None, or_lower=None, or_upper=None)
    page = open_page(tmp_path, doc)
    forest = re.search(r'aria-labelledby="f-title f-desc">.*?</svg>', page, re.S).group(0)
    assert forest.count("<circle") == 2 and ">n/a</text>" in forest
    assert forest.count('class="whisker"') == 6
    rows = re.findall(r"<tr><td>Account emptied</td><td>maximum likelihood</td>(.*?)</tr>", page)
    assert rows and rows[0].count("n/a") >= 4                # ratio, lower, upper and the interval column


def test_the_intercept_is_never_drawn(shipped):
    labels = [r["label"] for r in forest_for(shipped)["rows"]]
    assert not any("ntercept" in label for label in labels)


def test_a_fit_that_did_not_converge_is_left_out(shipped):
    doc = copy.deepcopy(shipped)
    doc["regression"]["ml"]["status"] = "quasi_separation"
    chart = forest_for(doc)
    assert [r["fit"] for r in chart["rows"]] == ["emptied accounts only"]
    for key in ("ml", "within_emptied"):
        doc["regression"][key]["status"] = "not_converged"
    assert forest_for(doc) == {"empty": True, "rows": []}


def test_the_penalised_fit_is_drawn_when_it_is_ok(shipped):
    doc = copy.deepcopy(shipped)
    doc["regression"]["ml"]["status"] = "quasi_separation"
    doc["regression"]["penalised"] = copy.deepcopy(doc["regression"]["ml"])
    doc["regression"]["penalised"]["status"] = "ok"
    assert "penalised (Firth)" in [r["fit"] for r in forest_for(doc)["rows"]]


def test_nothing_to_draw_gives_a_fixed_sentence_and_no_figure(tmp_path, shipped):
    doc = copy.deepcopy(shipped)
    for key in ("ml", "penalised", "within_emptied"):
        doc["regression"][key] = {"status": "single_class"}
    page = open_page(tmp_path, doc)
    assert "No odds ratio is available in the statistics file, so there is nothing to draw." in text_of(page)
    assert 'aria-labelledby="f-title f-desc"' not in page


def test_all_forest_numbers_in_the_page_are_finite(tmp_path, shipped):
    page = open_page(tmp_path, shipped)
    svg = re.search(r'<svg class="chart" viewBox="[^"]*" role="img" aria-labelledby="f-title f-desc">.*?</svg>', page,
                    re.S).group(0)
    for name, value in re.findall(r'\s(x|y|x1|x2|y1|y2|cx|cy|r|width|height)="([^"]*)"', svg):
        assert math.isfinite(float(value)) and float(value) >= 0, (name, value)
    assert 'role="img"' in svg and "<title" in svg and "<desc" in svg
    assert not re.search(r"\b(nan|NaN|inf|Infinity|None)\b", svg)


def test_the_forest_table_prints_the_numbers_of_the_file(tmp_path, shipped):
    page = open_page(tmp_path, shipped)
    table = re.search(r"<caption>Odds ratios in the forest plot.*?</table>", page, re.S).group(0)
    term = shipped["regression"]["ml"]["terms"][2]
    for value in (term["odds_ratio"], term["or_lower"], term["or_upper"]):
        assert f"<td>{format_ratio(value)}</td>" in table
    assert table.count("<td>no</td>") == 3


def test_the_forest_table_is_in_a_scroll_region_and_the_chart_in_a_labelled_one(tmp_path, shipped):
    page = open_page(tmp_path, shipped)
    region = r'<div class="scroll" tabindex="0" role="region" aria-label="[^"]+">\s*<table\b'
    assert len(re.findall(r"<table\b", page)) == len(re.findall(region, page))
    assert '<div class="chart-scroll" tabindex="0" role="region" aria-label="Odds ratios forest plot">' in page


# ---------- the finding cards ----------

def test_four_cards_in_order_from_the_shipped_file(shipped):
    view = view_of(shipped)
    cards = evidence.findings(view, sp.derive(view), status_text)
    assert [c["key"] for c in cards] == ["amount", "emptied", "correlation", "line"]
    amount = cards[0]
    welch = shipped["difference"]["welch"]
    assert amount["figure"] == f"{welch['ratio']:.1f} times" and amount["title"] == "Fraud amounts are larger"
    assert f"{welch['ratio_lower']:.2f} to {welch['ratio_upper']:.2f}" in amount["text"]
    assert "95%" in amount["text"] and "large effect" in amount["text"]


def test_card_numbers_are_the_file_numbers_with_fixed_formats(shipped):
    cards = cards_of(shipped)
    term = shipped["regression"]["ml"]["terms"][2]
    assert cards["emptied"]["figure"] == f"{term['odds_ratio']:.1f} times the odds"
    assert f"{term['or_lower']:.1f} to {term['or_upper']:.1f}" in cards["emptied"]["text"]
    pop = shipped["regression"]["population"]
    table = shipped["regression"]["emptied_table"]
    assert f"{pop['fraud']:,}" in cards["emptied"]["text"] and f"{table['emptied_fraud']:,}" in cards["emptied"]["text"]
    point = shipped["correlation"]["point_biserial"]
    assert cards["correlation"]["figure"] == f"r = {point['r']:.3f}"
    assert f"{point['lower']:.4f} to {point['upper']:.4f}" in cards["correlation"]["text"]
    assert f"{point['r'] ** 2 * 100:.2f}%" in cards["correlation"]["text"]
    assert "negligible" in cards["correlation"]["title"]


def test_the_emptied_card_says_this_is_the_simulator(shipped):
    assert "simulator" in cards_of(shipped)["emptied"]["caveat"]


def test_the_straight_line_card_uses_the_existing_wording(shipped):
    doc = copy.deepcopy(shipped)
    doc["regression"]["linearity"]["r_squared"] = 0.99
    holds = cards_of(doc)["line"]
    assert holds["title"] == "The straight-line assumption holds" and holds["figure"] == "R-squared 0.99"
    assert "consistent with a straight line, by the rule of thumb of R-squared at least 0.95" in holds["text"]
    assert sp.FIT_STATUS_TEXT["ok"] in holds["text"]
    doc["regression"]["linearity"]["r_squared"] = 0.5
    fails = cards_of(doc)["line"]
    assert fails["title"] == "The straight-line assumption looks doubtful"
    assert "the log-odds look curved, so a straight-line term is a rough summary" in fails["text"]


def test_the_straight_line_card_when_the_check_was_not_run(shipped):
    doc = copy.deepcopy(shipped)
    doc["regression"]["linearity"]["r_squared"] = None
    card = cards_of(doc)["line"]
    assert card["figure"] == "n/a" and card["text"] == evidence.LINE_UNKNOWN
    assert card["title"] == "The straight-line assumption was not checked"


def test_the_straight_line_card_shows_the_status_text_of_a_failed_fit(shipped):
    doc = copy.deepcopy(shipped)
    doc["regression"]["ml"]["status"] = "quasi_separation"
    assert sp.FIT_STATUS_TEXT["quasi_separation"] in cards_of(doc)["line"]["text"]


@pytest.mark.parametrize("key", ["ratio", "ratio_lower", "ratio_upper", "diff"])
def test_a_missing_amount_number_never_prints_none_or_nan(shipped, key):
    doc = copy.deepcopy(shipped)
    doc["difference"]["welch"][key] = None
    card = cards_of(doc)["amount"]
    blob = json.dumps(card)
    assert "None" not in blob and "nan" not in blob.lower()
    if key == "ratio":
        assert card["figure"] == "n/a" and "not in the statistics file" in card["text"]


def test_a_nan_in_the_file_does_not_reach_a_card(shipped):
    doc = copy.deepcopy(shipped)
    doc["difference"]["welch"]["ratio"] = float("nan")
    assert cards_of(doc)["amount"]["figure"] == "n/a"
    doc = copy.deepcopy(shipped)
    doc["correlation"]["point_biserial"]["r"] = float("inf")
    assert cards_of(doc)["correlation"]["figure"] == "n/a"


def test_the_emptied_card_falls_back_to_the_fit_status_when_no_fit_converged(shipped):
    doc = copy.deepcopy(shipped)
    doc["regression"]["ml"]["status"] = "perfect_separation"
    card = cards_of(doc)["emptied"]
    assert card["figure"] == "n/a" and card["text"] == sp.FIT_STATUS_TEXT["perfect_separation"]


def test_the_emptied_card_uses_the_penalised_fit_when_the_ml_fit_failed(shipped):
    doc = copy.deepcopy(shipped)
    penalised = copy.deepcopy(doc["regression"]["ml"])
    doc["regression"]["ml"]["status"] = "quasi_separation"
    doc["regression"]["penalised"] = penalised
    assert "penalised (Firth) fit" in cards_of(doc)["emptied"]["text"]


@pytest.mark.parametrize("ratio, word", [(3.0, "higher"), (0.4, "lower"), (1.0, "the same")])
def test_the_emptied_card_title_follows_the_direction(shipped, ratio, word):
    doc = copy.deepcopy(shipped)
    doc["regression"]["ml"]["terms"][2].update(odds_ratio=ratio, or_lower=ratio / 2, or_upper=ratio * 2)
    if ratio == 1.0:
        doc["regression"]["ml"]["terms"][2].update(or_lower=0.9, or_upper=1.1)
    assert cards_of(doc)["emptied"]["title"] == f"An emptied sender account goes with {word} odds"


def test_a_smaller_amount_ratio_says_smaller(shipped):
    doc = copy.deepcopy(shipped)
    doc["difference"]["welch"]["diff"] = -0.5
    assert cards_of(doc)["amount"]["title"] == "Fraud amounts are smaller"


def test_card_text_from_a_hostile_file_is_escaped(tmp_path, shipped):
    doc = copy.deepcopy(shipped)
    doc["intervals"]["wilson"][0]["type"] = "<script>alert(1)</script>"
    doc["regression"]["ml"]["terms"][1]["name"] = "<img src=x onerror=alert(1)>"
    page = open_page(tmp_path, doc)
    assert "<script" not in page and "<img" not in page and "&lt;img src=x" in page


# ---------- the page ----------

def test_the_section_comes_first_and_the_headings_never_skip(tmp_path, shipped):
    page = open_page(tmp_path, shipped)
    levels = [int(n) for n in re.findall(r"<h([1-6])[ >]", page)]
    assert levels[0] == 1 and levels.count(1) == 1 and all(b - a <= 1 for a, b in zip(levels, levels[1:]))
    h2 = re.findall(r"<h2>([^<]+)</h2>", page)
    assert h2[0] == "What the data says" and "Where these numbers come from" in h2
    inside = re.search(r'<section class="says">.*?</section>', page, re.S).group(0)
    assert len(re.findall(r"<h3>", inside)) == 5 and inside.count("<article") == 4


def test_all_existing_sections_and_tables_are_still_there(tmp_path, shipped):
    page = open_page(tmp_path, shipped)
    for heading in ("Are fraud amounts larger?", "Is the transaction type linked to fraud?",
                    "How well does a bell curve fit the amounts?", "Correlation of the amount with fraud",
                    "Regression: what predicts fraud?", "Limits"):
        assert f"<h2>{heading}</h2>" in page
    assert page.count("<table>") == 9               # the eight tables of the shipped file and the forest plot table


def test_no_literal_digit_in_the_template_text(tmp_path):
    source = (CONSOLE / "templates" / "statistics.html").read_text(encoding="utf-8")
    for pattern in (r"\{#.*?#\}", r"\{%.*?%\}", r"\{\{.*?\}\}", r"<[^>]*>"):
        source = re.sub(pattern, "", source, flags=re.S)
    assert re.findall(r"[0-9]", source) == []


def test_the_page_markup_rules_hold_with_the_new_section(tmp_path, shipped):
    page = open_page(tmp_path, shipped)
    assert not re.search(r"<script|<style|\sstyle\s*=|\son[a-z]+\s*=|https?://|javascript:|xmlns", page, re.I)
    assert page.count('role="img"') == 1 and page.count("<h1") == 1


def test_the_empty_state_has_no_cards_and_no_forest(tmp_path):
    page = open_page(tmp_path, "not json")
    assert "What the data says" not in page and "f-title" not in page
    assert "Not generated yet" in text_of(page)


def test_the_page_does_not_read_a_database_or_compute_a_statistic():
    text = (CONSOLE / "evidence.py").read_text(encoding="utf-8")
    assert not re.search(r"sqlite3|import (numpy|scipy|pandas|statsmodels)|fraud_labels|shubha\.stats\b", text)
    assert "log10" in text and "math" in text                # only the axis arithmetic of the drawing


# ---------- hostile but schema-valid numbers (the page must stay up and say n/a) ----------

HOSTILE = [("1.7e308", 1.7e308), ("5e-324", 5e-324), ("1e-13", 1e-13), ("1e13", 1e13)]


@pytest.mark.parametrize("field", ["odds_ratio", "or_lower", "or_upper"])
@pytest.mark.parametrize("label, value", HOSTILE)
def test_an_extreme_odds_ratio_keeps_the_page_up_and_shows_na(tmp_path, shipped, field, label, value):
    doc = copy.deepcopy(shipped)
    term = doc["regression"]["ml"]["terms"][2]
    term.update(odds_ratio=4.0, or_lower=2.0, or_upper=8.0)
    term[field] = value
    page = open_page(tmp_path, doc)                                   # open_page asserts status 200
    assert "Traceback" not in page and "OverflowError" not in page and "math domain" not in page
    forest = re.search(r'aria-labelledby="f-title f-desc">.*?</svg>', page, re.S).group(0)
    assert forest.count("<circle") == 2 and ">n/a</text>" in forest
    assert not re.search(r"\b(nan|NaN|inf|Infinity|None)\b", forest)
    for name, number in re.findall(r'\s(x|y|x1|x2|y1|y2|cx|cy|r|width|height)="([^"]*)"', forest):
        assert math.isfinite(float(number)) and 0 <= float(number) <= 640, (name, number)


@pytest.mark.parametrize("label, value", HOSTILE)
def test_an_extreme_odds_ratio_is_not_drawn_and_has_no_mark(shipped, label, value):
    doc = copy.deepcopy(shipped)
    doc["regression"]["ml"]["terms"][2].update(odds_ratio=value, or_lower=value, or_upper=value)
    chart = forest_for(doc)
    row = chart["rows"][1]
    assert not row["drawn"] and row["value"] == "n/a" and "cx" not in row
    assert chart["drawn"] == 2


@pytest.mark.parametrize("label, value", HOSTILE)
def test_the_ticks_never_overflow_whatever_the_interval(shipped, label, value):
    doc = copy.deepcopy(shipped)
    doc["regression"]["ml"]["terms"][2].update(or_upper=value)
    chart = forest_for(doc)
    assert all(math.isfinite(float(t["x"])) and chart["left"] <= float(t["x"]) <= float(chart["right"])
               for t in chart["ticks"])


def test_the_ticks_sit_exactly_at_their_exponent_on_the_axis(shipped):
    doc = copy.deepcopy(shipped)
    doc["regression"]["ml"]["terms"][2].update(odds_ratio=1e11, or_lower=1e10, or_upper=1e12)
    chart = forest_for(doc)
    low_exp, high_exp = evidence.log_axis(chart["rows"])
    assert (low_exp, high_exp) == (-1, 12)
    span = high_exp - low_exp
    step = max(1, math.ceil(span / evidence.MAX_TICKS))
    for tick, k in zip(chart["ticks"], range(low_exp, high_exp + 1, step)):
        expected = evidence.FOREST_LEFT + (k - low_exp) / span * evidence.FOREST_WIDTH
        assert float(tick["x"]) == pytest.approx(expected, abs=0.06)


def test_a_dot_sits_at_the_log_position_of_its_ratio(shipped):
    """cx = FOREST_LEFT + (log10(ratio) - low_exp) / span * FOREST_WIDTH, and the interval ends the same way."""
    doc = copy.deepcopy(shipped)
    doc["regression"]["ml"]["terms"][2].update(odds_ratio=30.0, or_lower=12.0, or_upper=75.0)
    chart = forest_for(doc)
    low_exp, high_exp = evidence.log_axis(chart["rows"])
    span = high_exp - low_exp
    row = chart["rows"][1]
    for key, value in (("cx", 30.0), ("lo", 12.0), ("hi", 75.0)):
        expected = evidence.FOREST_LEFT + (math.log10(value) - low_exp) / span * evidence.FOREST_WIDTH
        assert float(row[key]) == pytest.approx(expected, abs=0.06), key
    expected_one = evidence.FOREST_LEFT + (0 - low_exp) / span * evidence.FOREST_WIDTH
    assert float(chart["one_x"]) == pytest.approx(expected_one, abs=0.06)


def test_a_figure_of_a_million_or_more_is_written_with_three_digits(shipped):
    doc = copy.deepcopy(shipped)
    doc["difference"]["welch"].update(ratio=1.7e308, ratio_lower=1.5e308, ratio_upper=1.7e308)
    doc["regression"]["ml"]["terms"][2].update(odds_ratio=4e11, or_lower=2e11, or_upper=8e11)
    cards = cards_of(doc)
    assert cards["amount"]["figure"] == "1.7e+308 times"
    assert cards["emptied"]["figure"] == "4e+11 times the odds"
    for card in cards.values():
        assert all(len(token) < 40 for token in card["text"].split()) and len(card["figure"]) < 40


def test_a_huge_count_is_not_written_with_hundreds_of_digits(shipped):
    doc = copy.deepcopy(shipped)
    doc["regression"]["population"]["fraud"] = 1e300
    text = cards_of(doc)["emptied"]["text"]
    assert "1e+300" in text and not re.search(r"\d{20}", text)


def test_a_300_character_term_name_is_cut_in_the_chart_but_kept_in_the_table(tmp_path, shipped):
    doc = copy.deepcopy(shipped)
    name = "x" * 300
    doc["regression"]["ml"]["terms"][1]["name"] = name
    page = open_page(tmp_path, doc)
    forest = re.search(r'aria-labelledby="f-title f-desc">.*?</svg>', page, re.S).group(0)
    assert name not in forest and "x" * 21 + "..." in forest and "x" * 22 not in forest
    assert f"<td>{name}</td>" in page
    chart = forest_for(doc)
    assert chart["rows"][0]["label_short"].endswith("...") and len(chart["rows"][0]["label_short"]) == 24
    assert "x" * 25 not in chart["summary"]
