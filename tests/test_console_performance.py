"""Tests for the analysis side of the Performance page: the workload funnel, the alerts-over-time chart, the lead
sentence, the tab strip shared with the what-if page, and the rules that keep them honest (console range only, no
label reads, finite numbers, fixed text).

The reference numbers are worked out here from the list of rows that built the database, in plain Python.
"""
import ast
import math
import random
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from shubha.console import metrics, overview, performance, queries
from tests.test_console import build_db, login, make_console
from tests.test_dashboard import GOOD_RUNS, all_tables, text_of

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "src" / "shubha" / "console"
VERSION = "nb-t1"
NEW_MODULES = ("performance.py", "charts.py", "evidence.py", "about.py")
NEW_TEMPLATES = ("dashboard.html", "_tabs.html", "about.html", "statistics.html")


# ---------- helpers ----------

def reference(specs, version=VERSION):
    """(per_step {step: (scored, alerts)}, totals dict) of the console-range slice, written independently."""
    info, latest, tid = {}, {}, 0
    for spec in specs:
        if spec.get("transaction_id", True) is None:
            this = spec.get("tid_of")
        else:
            tid += 1
            this = tid
            info[this] = spec
        if this is None or spec.get("version", VERSION) != version:
            continue
        latest[this] = spec
    per_step = {}
    totals = {"scored": 0, "alerts": 0, "decided": 0, "fraud": 0}
    for t, spec in latest.items():
        step = info[t].get("step", 1)
        if not 1 <= step <= 250:
            continue
        alert = spec.get("verdict", "FRAUD") == "FRAUD"
        scored, alerts = per_step.get(step, (0, 0))
        per_step[step] = (scored + 1, alerts + alert)
        totals["scored"] += 1
        totals["alerts"] += alert
        if alert and spec.get("decision") is not None:
            totals["decided"] += 1
            totals["fraud"] += spec["decision"] == "fraud"
    return per_step, totals


def random_specs(seed, n=250):
    rnd = random.Random(seed)
    specs = []
    for i in range(n):
        alert = rnd.random() < 0.3
        specs.append({"step": rnd.choice([1, 1, 2, 3, 10, 100, 249, 250, 251, 300, 743]),
                      "verdict": "FRAUD" if alert else "NOT_FRAUD", "p": rnd.random(),
                      "decision": rnd.choice([None, None, "fraud", "legitimate"]) if alert else None,
                      "version": rnd.choice([VERSION, VERSION, VERSION, "nb-other"]), "label": rnd.choice([0, 1])})
        if i and rnd.random() < 0.15:           # a second prediction of an earlier transaction (the latest counts)
            specs.append({"transaction_id": None, "tid_of": rnd.randint(1, sum(
                1 for s in specs if s.get("transaction_id", True) is not None)),
                "verdict": rnd.choice(["FRAUD", "NOT_FRAUD"]), "version": rnd.choice([VERSION, "nb-other"])})
        if rnd.random() < 0.05:                 # a typed prediction (no transaction at all)
            specs.append({"transaction_id": None, "verdict": "FRAUD"})
    return specs


@pytest.fixture
def runs(tmp_path):
    path = tmp_path / "runs.jsonl"
    path.write_text(GOOD_RUNS + "\n", encoding="utf-8")
    return path


def page_of(tmp_path, specs, runs, path=f"/dashboard?version={VERSION}"):
    (tmp_path / "p.db").unlink(missing_ok=True)
    build_db(tmp_path / "p.db", specs)
    client = make_console(tmp_path / "p.db", runs_log=runs)
    login(client)
    overview.clear_cache()
    response = client.get(path)
    assert response.status_code == 200, path
    return response.get_data(as_text=True)


def table_named(page, start):
    return next(rows for caption, rows in all_tables(page) if caption.startswith(start))


def svg_numbers(page):
    values = []
    for svg in re.findall(r"<svg.*?</svg>", page, re.S):
        for name, value in re.findall(r'\s(x|y|x1|x2|y1|y2|cx|cy|r|width|height)="([^"]*)"', svg):
            values.append((name, value))
    return values


@pytest.fixture(autouse=True)
def fresh_cache():
    overview.clear_cache()
    yield
    overview.clear_cache()


# ---------- the funnel: arithmetic ----------

@pytest.mark.parametrize("seed", range(6))
def test_funnel_ratios_are_the_counts_divided_and_shown_with_digits(seed):
    rnd = random.Random(seed)
    scored = rnd.randint(1, 100000)
    alerts = rnd.randint(0, scored)
    decided = rnd.randint(0, alerts)
    fraud = rnd.randint(0, decided)
    chart = performance.funnel_chart({"scored": scored, "alerts": alerts, "decided": decided, "fraud": fraud})
    rows = {r["key"]: r for r in chart["rows"]}
    assert rows["alerts"]["of_previous"] == f"{alerts / scored * 100:.1f}%"
    assert rows["decided"]["of_previous"] == (f"{decided / alerts * 100:.1f}%" if alerts else "n/a")
    assert rows["fraud"]["of_previous"] == (f"{fraud / decided * 100:.1f}%" if decided else "n/a")
    for key, count in (("scored", scored), ("alerts", alerts), ("decided", decided), ("fraud", fraud)):
        assert rows[key]["of_scored"] == f"{count / scored * 100:.1f}%"
        assert rows[key]["count_text"] == f"{count:,}"
    assert rows["scored"]["of_previous"] == "n/a" and rows["scored"]["of_scored"] == "100.0%"


def test_funnel_ratio_texts_name_the_step_before():
    chart = performance.funnel_chart({"scored": 200, "alerts": 50, "decided": 10, "fraud": 5})
    assert [r["ratio"] for r in chart["rows"]] == ["the whole slice", "25.0% of scored", "20.0% of alerts",
                                                   "50.0% of decided"]


def test_funnel_with_no_alerts_has_undefined_ratios_not_zero_or_a_crash():
    chart = performance.funnel_chart({"scored": 40, "alerts": 0, "decided": 0, "fraud": 0})
    texts = [r["ratio"] for r in chart["rows"]]
    assert texts[1] == "0.0% of scored" and texts[2] == "n/a (no alerts)" and texts[3] == "n/a (no decided)"
    assert all(r["width"] == "0.0" for r in chart["rows"][1:])


def test_funnel_with_nothing_scored_is_all_na_and_finite():
    chart = performance.funnel_chart({"scored": 0, "alerts": 0, "decided": 0, "fraud": 0})
    assert [r["of_scored"] for r in chart["rows"]] == ["n/a"] * 4
    assert all(math.isfinite(float(r["width"])) for r in chart["rows"])


@pytest.mark.parametrize("bad", [None, -1, 1.5, "7", True, float("nan"), float("inf"), [], {}])
def test_funnel_garbage_counts_count_as_zero(bad):
    chart = performance.funnel_chart({"scored": 10, "alerts": bad, "decided": bad, "fraud": bad})
    assert [r["count"] for r in chart["rows"]] == [10, 0, 0, 0]
    for row in chart["rows"]:
        assert math.isfinite(float(row["width"])) and math.isfinite(float(row["y"]))


def test_funnel_missing_keys_do_not_crash():
    chart = performance.funnel_chart({})
    assert [r["count"] for r in chart["rows"]] == [0, 0, 0, 0]


def test_funnel_bars_share_one_linear_scale_and_a_thin_bar_stays_visible():
    chart = performance.funnel_chart({"scored": 100000, "alerts": 3, "decided": 1, "fraud": 1})
    widths = [float(r["width"]) for r in chart["rows"]]
    assert widths[0] == performance.FUN_WIDTH and widths[1:] == [2.0, 2.0, 2.0]       # never thinner than two units
    chart = performance.funnel_chart({"scored": 100, "alerts": 50, "decided": 25, "fraud": 10})
    assert [float(r["width"]) for r in chart["rows"]] == [320.0, 160.0, 80.0, 32.0]


def test_funnel_inconsistent_counts_never_draw_outside_the_plot():
    chart = performance.funnel_chart({"scored": 5, "alerts": 50, "decided": 500, "fraud": 5000})
    assert all(float(r["width"]) <= performance.FUN_WIDTH for r in chart["rows"])


def test_funnel_rows_stay_inside_the_viewbox():
    chart = performance.funnel_chart({"scored": 10, "alerts": 5, "decided": 2, "fraud": 1})
    for row in chart["rows"]:
        assert 0 <= float(row["y"]) and float(row["y"]) + row["height"] <= chart["height"]
        assert float(row["ratio_y"]) <= chart["height"]


# ---------- the funnel: through the page ----------

@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_funnel_table_equals_the_reference_counts(tmp_path, runs, seed):
    specs = random_specs(seed)
    page = page_of(tmp_path, specs, runs)
    _, totals = reference(specs)
    rows = table_named(page, "Workload funnel")[1:]
    assert [int(r[1].replace(",", "")) for r in rows] == [totals[k] for k in ("scored", "alerts", "decided", "fraud")]
    assert [r[0] for r in rows] == ["Transactions scored", "Alerts raised", "Alerts decided by an analyst",
                                    "Decisions that confirmed fraud"]


def test_funnel_counts_decisions_not_labels(tmp_path, runs):
    specs = [{"verdict": "FRAUD", "label": 1, "decision": "legitimate"}, {"verdict": "FRAUD", "label": 0,
             "decision": "fraud"}, {"verdict": "FRAUD", "label": 1}, {"verdict": "NOT_FRAUD", "label": 1}]
    rows = table_named(page_of(tmp_path, specs, runs), "Workload funnel")[1:]
    assert [r[1] for r in rows] == ["4", "3", "2", "1"]


def test_a_decision_on_a_not_fraud_row_is_not_in_the_funnel(tmp_path, runs):
    specs = [{"verdict": "NOT_FRAUD", "decision": "fraud"}, {"verdict": "FRAUD"}]
    rows = table_named(page_of(tmp_path, specs, runs), "Workload funnel")[1:]
    assert [r[1] for r in rows] == ["2", "1", "0", "0"]


def test_the_funnel_lines_up_with_the_overview_figures(tmp_path, runs):
    specs = random_specs(9)
    page = page_of(tmp_path, specs, runs)
    totals = overview.totals(tmp_path / "p.db", VERSION)
    rows = table_named(page, "Workload funnel")[1:]
    assert [int(r[1].replace(",", "")) for r in rows] == [totals["scored"], totals["alerts"], totals["decided"],
                                                          totals["fraud"]]


# ---------- alerts over time: the data ----------

@pytest.mark.parametrize("seed", [11, 12, 13, 14])
def test_step_counts_equal_the_reference(tmp_path, seed):
    specs = random_specs(seed)
    build_db(tmp_path / "s.db", specs)
    for version in (VERSION, "nb-other"):
        want, _ = reference(specs, version)
        got = performance.step_counts(tmp_path / "s.db", version)
        assert {s: (n, a) for s, n, a in got} == want
        assert [s for s, _, _ in got] == sorted(s for s, _, _ in got)


def test_held_out_steps_are_never_returned_drawn_or_tabled(tmp_path, runs):
    specs = [{"step": 250, "verdict": "FRAUD"}, {"step": 251, "verdict": "FRAUD"}, {"step": 743, "verdict": "FRAUD"},
             {"step": 300, "verdict": "NOT_FRAUD"}, {"step": 1, "verdict": "NOT_FRAUD"}]
    build_db(tmp_path / "h.db", specs)
    assert [s for s, _, _ in performance.step_counts(tmp_path / "h.db", VERSION)] == [1, 250]
    page = page_of(tmp_path, specs, runs)
    rows = table_named(page, "Scored transactions and alerts per step")[1:]
    assert [r[0] for r in rows] == ["1", "250"]
    funnel = table_named(page, "Workload funnel")[1:]
    assert [r[1] for r in funnel] == ["2", "1", "0", "0"]
    for number in ("251", "300", "743"):
        assert f">{number}<" not in page


@pytest.mark.parametrize("steps", [[251], [743, 300], [251, 252, 253]])
def test_a_slice_with_only_held_out_steps_is_an_empty_state(tmp_path, runs, steps):
    specs = [{"step": s} for s in steps]
    page = page_of(tmp_path, specs, runs)
    text = text_of(page)
    assert f"Model version {VERSION} has no scored transactions in steps 1 to 250" in text
    assert "<svg class=\"chart\"" in page and page.count('role="img"') == 1         # only the logged final results
    assert "Workload funnel" not in page


def test_the_chart_itself_refuses_a_held_out_step_even_if_it_is_passed_in():
    chart = performance.timeline_chart([(250, 4, 1), (251, 9, 9), (743, 9, 9), (0, 5, 5), (-3, 2, 1)])
    assert chart["steps"] == 1 and chart["last"] == 250 and chart["scored"] == 4
    assert performance.timeline_chart([(251, 1, 1)]) == {"empty": True}


def test_step_counts_use_the_latest_prediction_of_a_transaction(tmp_path):
    specs = [{"step": 5, "verdict": "NOT_FRAUD"}, {"transaction_id": None, "tid_of": 1, "verdict": "FRAUD"}]
    build_db(tmp_path / "l.db", specs)
    assert performance.step_counts(tmp_path / "l.db", VERSION) == [(5, 1, 1)]


def test_typed_predictions_are_not_in_any_step(tmp_path):
    build_db(tmp_path / "t.db", [{"transaction_id": None, "verdict": "FRAUD"}, {"step": 2, "verdict": "NOT_FRAUD"}])
    assert performance.step_counts(tmp_path / "t.db", VERSION) == [(2, 1, 0)]


def test_step_counts_empty_unknown_version_and_one_row(tmp_path):
    build_db(tmp_path / "e.db", [])
    assert performance.step_counts(tmp_path / "e.db", VERSION) == []
    build_db(tmp_path / "o.db", [{"step": 7, "verdict": "FRAUD"}])
    assert performance.step_counts(tmp_path / "o.db", "nb-missing") == []
    assert performance.step_counts(tmp_path / "o.db", VERSION) == [(7, 1, 1)]


@pytest.fixture
def loose_schema(tmp_path, monkeypatch):
    import tests.test_console as tc
    text = tc.SCHEMA.read_text(encoding="utf-8")
    path = tmp_path / "loose.sql"
    path.write_text(text.replace("CHECK (fraud_probability BETWEEN 0 AND 1)", "")
                    .replace("step             INTEGER NOT NULL,", "step INTEGER,"), encoding="utf-8")
    monkeypatch.setattr(tc, "SCHEMA", path)


def test_damaged_steps_are_not_in_the_console_range(loose_schema, tmp_path):
    path = tmp_path / "d.db"
    build_db(path, [{"step": 3}] * 6)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE transactions SET step = NULL WHERE transaction_id = 1")
        conn.execute("UPDATE transactions SET step = 'abc' WHERE transaction_id = 2")
        conn.execute("UPDATE transactions SET step = 0 WHERE transaction_id = 3")
        conn.execute("UPDATE transactions SET step = 251 WHERE transaction_id = 4")
        conn.execute("UPDATE transactions SET step = 3.5 WHERE transaction_id = 5")
        conn.commit()
    got = performance.step_counts(path, VERSION)
    assert sum(n for _, n, _ in got) == 2 and {s for s, _, _ in got} == {3}


# ---------- alerts over time: the chart ----------

def test_no_rows_is_the_empty_chart():
    assert performance.timeline_chart([]) == {"empty": True}


def test_one_step_one_row_has_a_bar_of_a_sensible_width():
    chart = performance.timeline_chart([(40, 7, 2)])
    assert not chart["empty"] and chart["steps"] == 1 and chart["first"] == chart["last"] == 40
    for panel in chart["panels"]:
        assert len(panel["bars"]) == 1 and float(panel["bars"][0]["width"]) <= performance.TL_MAX_PITCH
    assert [t["text"] for t in chart["ticks"]] == ["40"]


@pytest.mark.parametrize("bad", [[(None, 1, 0)], [("5", 1, 0)], [(5, None, 0)], [(5, 1.5, 0)], [(5, 1, True)],
                                 [(5, 0, 0)], [(5, 3, 4)], [(5, 3, -1)], [(float("nan"), 1, 0)], [("x",)], [None],
                                 [(1, 2)], ["abc"], [(True, 1, 0)]])
def test_damaged_rows_are_dropped(bad):
    assert performance.timeline_chart(bad) == {"empty": True}
    good = performance.timeline_chart(bad + [(9, 2, 1)])
    assert good["steps"] == 1 and good["scored"] == 2


def test_duplicate_step_rows_are_merged():
    chart = performance.timeline_chart([(3, 2, 1), (3, 5, 0)])
    assert chart["table"] == [{"step": 3, "scored": 7, "alerts": 1}]


@pytest.mark.parametrize("seed", range(5))
def test_every_bar_sits_inside_its_panel_and_the_plot(seed):
    rnd = random.Random(seed)
    rows = [(s, n, rnd.randint(0, n)) for s in sorted(rnd.sample(range(1, 251), rnd.randint(1, 120)))
            for n in [rnd.randint(1, 500)]]
    chart = performance.timeline_chart(rows)
    for panel in chart["panels"]:
        top, bottom = float(panel["top"]), float(panel["bottom"])
        for bar in panel["bars"]:
            x, y, w, h = (float(bar[k]) for k in ("x", "y", "width", "height"))
            assert chart["left"] - 0.1 <= x and x + w <= float(chart["right"]) + 0.1
            assert top - 0.1 <= y and abs(y + h - bottom) < 0.2 and h >= 2.0
        assert panel["axis_max"] >= panel["peak"]


def test_panels_are_aligned_and_have_their_own_scale_starting_at_zero():
    chart = performance.timeline_chart([(1, 30, 3), (2, 40, 0), (3, 25, 1)])
    scored, alerts = chart["panels"]
    assert scored["key"] == "scored" and alerts["key"] == "alerts"
    assert scored["axis_max"] == 50 and alerts["axis_max"] == 5          # nice maxima, each its own
    assert [b["x"] for b in alerts["bars"]] == [scored["bars"][0]["x"], scored["bars"][2]["x"]]    # same x per step
    assert float(scored["top"]) < float(alerts["top"]) and scored["max_text"] == "50"


def test_a_step_with_no_alert_has_no_bar_in_the_alert_panel_and_gaps_stay_gaps():
    chart = performance.timeline_chart([(1, 5, 0), (200, 5, 2)])
    scored, alerts = chart["panels"]
    assert len(scored["bars"]) == 2 and len(alerts["bars"]) == 1
    xs = [float(b["x"]) for b in scored["bars"]]
    assert xs[1] - xs[0] > 100                                # the empty steps in between keep their place


def test_the_busiest_step_is_the_first_of_a_tie():
    chart = performance.timeline_chart([(5, 9, 3), (7, 9, 3), (2, 9, 1)])
    assert chart["panels"][1]["peak_step"] == 5 and chart["panels"][0]["peak_step"] == 2
    assert chart["panels"][1]["note"] == "most: 3 (step 5)"


def test_a_slice_without_alerts_says_none_and_draws_no_alert_bar():
    chart = performance.timeline_chart([(1, 5, 0), (2, 6, 0)])
    assert chart["panels"][1]["bars"] == [] and chart["panels"][1]["note"] == "none"
    assert "No alert was raised" in performance.timeline_finding(chart)


def test_the_finding_names_the_busiest_step_from_the_numbers():
    chart = performance.timeline_chart([(1, 5, 1), (2, 6, 4), (3, 9, 0)])
    text = performance.timeline_finding(chart)
    assert text == ("Alerts came in 2 of 3 steps with scored transactions; the busiest step (2) had 4 of the "
                    "5 alerts.")
    assert performance.timeline_finding({"empty": True}) is None


def test_ticks_are_inside_the_plot_unique_and_at_most_five():
    for last in (1, 2, 3, 7, 24, 250):
        chart = performance.timeline_chart([(1, 1, 0), (last, 1, 0)])
        xs = [float(t["x"]) for t in chart["ticks"]]
        assert 1 <= len(xs) <= performance.TL_TICKS and xs == sorted(set(xs))
        assert all(chart["left"] <= x <= float(chart["right"]) for x in xs)


def test_all_250_steps_fit_the_plot_and_the_bars_do_not_overlap():
    chart = performance.timeline_chart([(s, 10, s % 3) for s in range(1, 251)])
    bars = chart["panels"][0]["bars"]
    assert len(bars) == 250
    for a, b in zip(bars, bars[1:]):
        assert float(a["x"]) + float(a["width"]) <= float(b["x"]) + 0.1
    assert float(bars[-1]["x"]) + float(bars[-1]["width"]) <= float(chart["right"])


def test_the_timeline_table_has_every_step_with_data_and_only_those(tmp_path, runs):
    specs = [{"step": 4, "verdict": "FRAUD"}, {"step": 4, "verdict": "NOT_FRAUD"}, {"step": 9, "verdict": "NOT_FRAUD"}]
    rows = table_named(page_of(tmp_path, specs, runs), "Scored transactions and alerts per step")
    assert rows[1:] == [["4", "2", "1"], ["9", "1", "0"]]


def test_the_timeline_table_sums_to_the_funnel(tmp_path, runs):
    page = page_of(tmp_path, random_specs(21), runs)
    steps = table_named(page, "Scored transactions and alerts per step")[1:]
    funnel = table_named(page, "Workload funnel")[1:]
    assert sum(int(r[1]) for r in steps) == int(funnel[0][1].replace(",", ""))
    assert sum(int(r[2]) for r in steps) == int(funnel[1][1].replace(",", ""))


# ---------- the page: states ----------

def test_one_row_database(tmp_path, runs):
    page = page_of(tmp_path, [{"step": 3, "verdict": "FRAUD"}], runs)
    assert page.count('role="img"') == 5
    assert [r[1] for r in table_named(page, "Workload funnel")[1:]] == ["1", "1", "0", "0"]
    assert "No analyst has decided an alert yet" in text_of(page)


def test_empty_database_has_fixed_empty_states_and_no_new_chart(tmp_path, runs):
    page = page_of(tmp_path, [], runs, "/dashboard")
    text = text_of(page)
    assert "Nothing has been scored yet, so there is nothing to analyse" in text
    assert text.count("No predictions have been logged yet") == 4 and page.count('role="img"') == 1
    assert "c4-title" not in page and "c5-title" not in page


def test_unknown_version_gives_fixed_text(tmp_path, runs):
    page = page_of(tmp_path, [{"step": 1}], runs, "/dashboard?version=nb-nothing")
    text = text_of(page)
    assert "Model version nb-nothing has no scored transactions in the console range yet" in text
    assert page.count('role="img"') == 1


@pytest.mark.parametrize("bad", ["<script>alert(1)</script>", "a b", "x" * 101, "nb/v1", "", "%00", "../../etc",
                                 "nb-t1'--", "‮"])
def test_a_hostile_version_is_a_400_and_never_echoed(tmp_path, runs, bad):
    build_db(tmp_path / "v.db", [{"step": 1}])
    client = make_console(tmp_path / "v.db", runs_log=runs)
    login(client)
    response = client.get("/dashboard", query_string={"version": bad})
    assert response.status_code == 400
    assert bad not in response.get_data(as_text=True) or bad == ""


def test_two_version_parameters_are_a_400(tmp_path, runs):
    build_db(tmp_path / "v.db", [{"step": 1}])
    client = make_console(tmp_path / "v.db", runs_log=runs)
    login(client)
    assert client.get("/dashboard?version=nb-t1&version=nb-t1").status_code == 400


def test_the_lead_sentence_states_the_finding_from_the_counts():
    totals = {"scored": 4000, "alerts": 155, "decided": 93, "fraud": 65}
    final = {"systems": [{}, {}, {"precision": 1.0, "recall": 0.9709}]}
    text = performance.lead_sentence("nb-v3", totals, final)
    assert text == ("Model version nb-v3 scored 4,000 transactions in steps 1 to 250 and raised 155 alerts (3.9% of "
                    "them) for a person to read. Analysts have decided 93 alerts and confirmed 65 of them as fraud. "
                    "On the held-out test range Naive Bayes nb-v3 reached 100.0% precision and 97.1% recall, on "
                    "synthetic data.")
    assert "No analyst has decided an alert yet" in performance.lead_sentence("v", {**totals, "decided": 0}, None)
    assert "held-out" not in performance.lead_sentence("v", totals, None)
    assert "held-out" not in performance.lead_sentence("nb-v3", totals, None)          # nothing logged: nothing said
    assert performance.lead_sentence(None, None, None).startswith("Nothing has been scored yet")
    assert "no scored transactions" in performance.lead_sentence("v", {"scored": 0}, None)


def test_the_lead_sentence_is_on_the_page_and_the_old_note_is_kept(tmp_path, runs):
    text = text_of(page_of(tmp_path, random_specs(3), runs))
    assert "Model version nb-t1 scored" in text and "synthetic" in text
    assert "This page shows label counts: decisions you make after reading it are not independent" in text
    assert "scored three times" in text and "Logged on 2026-12-06, not recomputed by this page" in text


def test_the_honest_binary_sentence_depends_on_the_data(tmp_path, runs):
    binary = text_of(page_of(tmp_path, [{"p": 0.01}] * 8 + [{"p": 0.99}] * 2, runs))
    assert "the model is almost binary" in binary
    spread = text_of(page_of(tmp_path, [{"p": 0.4}, {"p": 0.5}, {"p": 0.6}, {"p": 0.7}], runs))
    assert "almost binary" not in spread and "graded" in spread


# ---------- the page: structure ----------

def test_panels_come_in_the_planned_order_under_one_h1(tmp_path, runs):
    page = page_of(tmp_path, random_specs(5), runs)
    assert page.count("<h1") == 1
    levels = [int(n) for n in re.findall(r"<h([1-6])[ >]", page)]
    assert levels[0] == 1 and levels.count(1) == 1 and all(b - a <= 1 for a, b in zip(levels, levels[1:]))
    assert re.findall(r"<h2>([^<]+)</h2>", page) == [
        "How many transactions need a person?", "How does the model compare with the simple rules?", "Real data check",
        "When do the alerts happen?", "Which transaction types are fraud?", "What probabilities does the model give?"]


def test_charts_have_roles_labels_and_a_table_each(tmp_path, runs):
    page = re.sub(r'<figure class="spark">.*?</figure>', "", page_of(tmp_path, random_specs(6), runs), flags=re.S)
    assert page.count('role="img"') == 5
    for n in (1, 2, 3, 4, 5):
        assert f'aria-labelledby="c{n}-title c{n}-desc"' in page
    assert page.count("<table>") == page.count("<caption>") == 6


def test_every_table_sits_in_a_focusable_scroll_region(tmp_path, runs):
    for specs in (random_specs(7), [], [{"step": 4}]):
        page = page_of(tmp_path, specs, runs, "/dashboard")
        region = r'<div class="scroll" tabindex="0" role="region" aria-label="[^"]+">\s*<table\b'
        assert len(re.findall(r"<table\b", page)) == len(re.findall(region, page))


def test_the_per_step_table_is_folded_away_by_default(tmp_path, runs):
    page = page_of(tmp_path, [{"step": 4}], runs)
    assert re.search(r'<details class="table-toggle">\s*<summary>Show the numbers for each step \(1 steps\)</summary>',
                     page)


def test_chart_wrappers_are_labelled_scroll_regions(tmp_path, runs):
    page = page_of(tmp_path, random_specs(8), runs)
    wrappers = re.findall(r'<div class="chart-scroll"([^>]*)>', page)
    assert len(wrappers) == 5
    for attributes in wrappers:
        assert 'tabindex="0"' in attributes and 'role="region"' in attributes and "aria-label=" in attributes


@pytest.mark.parametrize("specs", [[], [{"step": 1}], random_specs(10)])
def test_every_svg_number_is_finite_and_not_negative(tmp_path, runs, specs):
    page = page_of(tmp_path, specs, runs, "/dashboard")
    for name, value in svg_numbers(page):
        assert math.isfinite(float(value)) and float(value) >= 0, (name, value)
    assert not re.search(r"\b(nan|NaN|inf|Infinity|None)\b", re.sub(r"<[^>]*>", " ", page))


def test_bars_stay_inside_their_viewbox_on_every_new_chart(tmp_path, runs):
    page = page_of(tmp_path, random_specs(12), runs)
    for svg in re.findall(r"<svg class=\"chart\".*?</svg>", page, re.S):
        width, height = (float(v) for v in re.search(r'viewBox="0 0 (\S+) (\S+)"', svg).groups())
        for tag in re.findall(r"<rect[^>]*>", svg):
            x, y, w, h = (float(re.search(rf'\s{k}="([^"]*)"', tag).group(1)) for k in ("x", "y", "width", "height"))
            assert x >= 0 and y >= 0 and x + w <= width + 0.2 and y + h <= height + 0.2


def test_the_new_markup_has_no_script_style_external_address_or_event_attribute(tmp_path, runs):
    page = page_of(tmp_path, random_specs(13), runs)
    assert not re.search(r"<script|<style|\sstyle\s*=|\son[a-z]+\s*=|https?://|javascript:|xmlns", page, re.I)
    for name in NEW_TEMPLATES:
        source = (CONSOLE / "templates" / name).read_text(encoding="utf-8")
        assert not re.search(r"\|\s*safe|Markup|autoescape", source), name


def test_the_numbers_are_in_the_text_too_not_only_in_colour(tmp_path, runs):
    page = page_of(tmp_path, random_specs(14), runs)
    funnel = re.search(r'<svg class="chart" viewBox="[^"]*" role="img" aria-labelledby="c4-title c4-desc">.*?</svg>',
                       page, re.S).group(0)
    for label in ("Scored", "Alerts", "Decided", "Confirmed fraud"):
        assert f">{label}</text>" in funnel
    assert re.search(r"<desc id=\"c4-desc\">.*Transactions scored \d", funnel, re.S)


# ---------- the tab strip ----------

def strip_of(page):
    return re.search(r'<div class="tabs"[^>]*>.*?</div>', page, re.S).group(0)


@pytest.mark.parametrize("path, current, other_href", [
    ("/dashboard?version=nb-t1", "Performance", "/threshold?version=nb-t1"),
    ("/threshold?version=nb-t1", "What-if threshold", "/dashboard?version=nb-t1"),
])
def test_the_tab_strip_is_a_group_not_a_nav_and_has_no_aria_current(tmp_path, runs, path, current, other_href):
    page = page_of(tmp_path, random_specs(15), runs, path)
    strip = strip_of(page)
    assert 'role="group"' in strip and "aria-label=" in strip
    assert "<nav" not in strip and "aria-current" not in strip
    assert f'<span class="tab on">{current}<span class="sr-only"> (this view)</span></span>' in strip
    assert strip.count("tab on") == 1 and f'<a class="tab" href="{other_href}">' in strip
    assert page.count('aria-current="page"') == 1                          # still only the main navigation's marker
    assert strip_of(page) not in re.search(r"<nav\b.*?</nav>", page, re.S).group(0)


def test_the_strip_sits_directly_after_the_h1_on_both_pages(tmp_path, runs):
    for path in ("/dashboard", "/threshold"):
        page = page_of(tmp_path, random_specs(16), runs, path)
        assert re.search(r"</h1>\s*<div class=\"tabs\"", page), path


@pytest.mark.parametrize("path", ["/dashboard", "/threshold"])
def test_the_strip_is_there_without_data_too(tmp_path, runs, path):
    page = page_of(tmp_path, [], runs, path)
    assert "tab on" in strip_of(page) and re.search(r'href="/(threshold|dashboard)"', strip_of(page))


def test_the_first_nav_is_still_the_main_navigation(tmp_path, runs):
    page = page_of(tmp_path, random_specs(17), runs)
    first = re.search(r"<nav\b[^>]*>(.*?)</nav>", page, re.S).group(1)
    assert 'href="/dashboard" aria-current="page"' in first and "tab on" not in first and "class=\"tabs\"" not in first


def test_the_threshold_page_keeps_its_h1_and_headings(tmp_path, runs):
    page = page_of(tmp_path, random_specs(18), runs, "/threshold")
    assert page.count("<h1>Threshold explorer</h1>") == 1 and "<h2>At 0.50</h2>" in page


# ---------- the cache ----------

def test_the_performance_view_is_cached_for_a_few_seconds_and_cleared_by_clear_cache(tmp_path, monkeypatch):
    build_db(tmp_path / "c.db", [{"step": 2}])
    calls = []
    real = performance.step_counts
    monkeypatch.setattr(performance, "step_counts", lambda *a: calls.append(a) or real(*a))
    first = performance.performance_view(tmp_path / "c.db", VERSION)
    performance.performance_view(tmp_path / "c.db", VERSION)
    assert len(calls) == 1
    overview.clear_cache()
    performance.performance_view(tmp_path / "c.db", VERSION)
    assert len(calls) == 2 and first["totals"]["scored"] == 1


def test_an_answer_with_nothing_scored_is_not_stored(tmp_path, monkeypatch):
    build_db(tmp_path / "c.db", [{"step": 300}])
    calls = []
    real = performance.step_counts
    monkeypatch.setattr(performance, "step_counts", lambda *a: calls.append(a) or real(*a))
    for _ in range(3):
        performance.performance_view(tmp_path / "c.db", "made-up-version")
    assert len(calls) == 3                                     # made-up versions never fill the cache


def test_the_cache_is_per_version_and_per_database(tmp_path):
    build_db(tmp_path / "a.db", [{"step": 1}, {"step": 2, "version": "nb-other"}])
    build_db(tmp_path / "b.db", [{"step": 1}] * 3)
    assert performance.performance_view(tmp_path / "a.db", VERSION)["totals"]["scored"] == 1
    assert performance.performance_view(tmp_path / "a.db", "nb-other")["steps"] == [(2, 1, 1)]
    assert performance.performance_view(tmp_path / "b.db", VERSION)["totals"]["scored"] == 3


def test_a_stale_answer_is_served_inside_the_window(tmp_path):
    path = tmp_path / "s.db"
    build_db(path, [{"step": 1}])
    assert performance.performance_view(path, VERSION)["totals"]["scored"] == 1
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, "
                     "verdict) VALUES (1, 'f', 'nb-t1', 0.1, 'NOT_FRAUD')")
        conn.commit()
    assert performance.performance_view(path, VERSION)["totals"]["alerts"] == 1        # cached
    overview.clear_cache()
    assert performance.performance_view(path, VERSION)["totals"]["alerts"] == 0


# ---------- label discipline ----------

def test_the_new_modules_and_templates_never_name_the_label_table_or_its_columns():
    for name in NEW_MODULES:
        text = (CONSOLE / name).read_text(encoding="utf-8")
        assert not re.search(r"fraud_labels|is_fraud|is_flagged", text), name
    for name in NEW_TEMPLATES:
        text = (CONSOLE / "templates" / name).read_text(encoding="utf-8")
        assert not re.search(r"fraud_labels|is_fraud|is_flagged", text), name
    assert "fraud_labels" not in performance.STEP_SQL


def test_performance_py_only_takes_the_console_range_from_metrics():
    tree = ast.parse((CONSOLE / "performance.py").read_text(encoding="utf-8"))
    used = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name) and node.value.id == "metrics"}
    assert used == {"CONSOLE_STEPS"}                     # the funnel and the timeline never call a label function
    assert "type_counts" not in (CONSOLE / "performance.py").read_text(encoding="utf-8")


def test_the_step_query_runs_on_the_connection_that_cannot_read_labels(tmp_path, monkeypatch):
    build_db(tmp_path / "r.db", [{"step": 1}, {"step": 2}])
    reads, real = [], queries.connect

    def watching(path):
        conn = real(path)
        guard = queries._deny_label_reads

        def spy(action, arg1, arg2, db_name, source):
            if action == sqlite3.SQLITE_READ:
                reads.append(arg1)
            return guard(action, arg1, arg2, db_name, source)
        conn.set_authorizer(spy)
        return conn

    monkeypatch.setattr(queries, "connect", watching)
    performance.performance_view(tmp_path / "r.db", VERSION)
    assert reads and "fraud_labels" not in reads
    with closing(queries.connect(tmp_path / "r.db")) as conn, pytest.raises(sqlite3.DatabaseError):
        conn.execute("SELECT is_fraud FROM fraud_labels").fetchall()


def test_the_funnel_and_the_timeline_do_not_change_when_every_label_changes(tmp_path):
    path = tmp_path / "l.db"
    build_db(path, random_specs(19))
    before = performance.performance_view(path, VERSION)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE fraud_labels SET is_fraud = 1 - is_fraud")
        conn.commit()
    overview.clear_cache()
    after = performance.performance_view(path, VERSION)
    assert after == before
    assert performance.funnel_chart(after["totals"]) == performance.funnel_chart(before["totals"])
    assert performance.timeline_chart(after["steps"]) == performance.timeline_chart(before["steps"])


def test_the_page_never_writes_to_the_database(tmp_path, runs):
    specs = random_specs(20)
    page_of(tmp_path, specs, runs)
    with closing(sqlite3.connect(tmp_path / "p.db")) as conn:
        before = [conn.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall()
                  for t in ("predictions_log", "fraud_labels", "transactions")]
    client = make_console(tmp_path / "p.db", runs_log=runs)
    login(client)
    client.get("/dashboard")
    with closing(sqlite3.connect(tmp_path / "p.db")) as conn:
        after = [conn.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall()
                 for t in ("predictions_log", "fraud_labels", "transactions")]
    assert before == after


def test_the_console_still_does_not_import_the_model_or_the_api_layer():
    for name in NEW_MODULES:
        tree = ast.parse((CONSOLE / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for imported in names:
                assert not imported.startswith(("shubha.ai", "shubha.web", "scipy", "pandas", "statsmodels")), name


# ---------- the demo banner and the login ----------

def test_the_page_needs_login_and_keeps_the_demo_banner(tmp_path, runs):
    build_db(tmp_path / "d.db", [{"step": 1}])
    client = make_console(tmp_path / "d.db", runs_log=runs, demo=True)
    assert client.get("/dashboard").status_code == 302
    login(client)
    page = client.get("/dashboard").get_data(as_text=True)
    assert page.count("DEMO DATA - not PaySim") == 1
    assert metrics.CONSOLE_STEPS == (1, 250)


# ---------- review fixes: the lead sentence names its model and is honest about demo data ----------

FINAL = {"systems": [{}, {}, {"precision": 0.9, "recall": 0.8}]}
COUNTS = {"scored": 100, "alerts": 10, "decided": 0, "fraud": 0}


@pytest.mark.parametrize("version", ["nb-v1", "nb-v2", "nb-t1", "nb-v30", "NB-V3", "nb-v3-b", "x"])
def test_the_held_out_result_is_only_said_for_the_version_it_belongs_to(version):
    assert "held-out" not in performance.lead_sentence(version, COUNTS, FINAL)


def test_the_held_out_result_is_said_for_nb_v3_and_names_the_model():
    from shubha.console import results
    text = performance.lead_sentence("nb-v3", COUNTS, FINAL)
    assert f"On the held-out test range {results.MODEL_LABEL} reached 90.0% precision and 80.0% recall" in text
    assert results.FINAL_VERSION == "nb-v3"


def test_the_held_out_result_is_not_mixed_with_invented_demo_counts():
    assert "held-out" not in performance.lead_sentence("nb-v3", COUNTS, FINAL, demo=True)
    assert performance.lead_sentence("nb-v3", COUNTS, FINAL, demo=False) != \
        performance.lead_sentence("nb-v3", COUNTS, FINAL, demo=True)


def nbv3_page(tmp_path, runs, demo):
    (tmp_path / "p.db").unlink(missing_ok=True)
    build_db(tmp_path / "p.db", [{"step": 1, "version": "nb-v3"}, {"step": 2, "version": "nb-v3", "p": 0.1,
                                                                   "verdict": "NOT_FRAUD"}])
    client = make_console(tmp_path / "p.db", runs_log=runs, demo=demo)
    login(client)
    overview.clear_cache()
    return text_of(client.get("/dashboard?version=nb-v3").get_data(as_text=True))


def test_the_page_says_the_held_out_result_for_nb_v3_but_not_in_demo_mode(tmp_path, runs):
    real, demo = nbv3_page(tmp_path, runs, False), nbv3_page(tmp_path, runs, True)
    lead = "On the held-out test range Naive Bayes nb-v3 reached"
    assert lead in real and lead not in demo
    assert "Model version nb-v3 scored 2 transactions" in demo           # the invented counts are still said


def test_the_page_for_another_version_does_not_say_the_held_out_result(tmp_path, runs):
    page = text_of(page_of(tmp_path, random_specs(3), runs))
    assert "On the held-out test range Naive Bayes" not in page


# ---------- review fixes: the alerts note never sits under the panel title ----------

@pytest.mark.parametrize("rows", [
    [(1, 5, 1), (2, 5, 1), (3, 5, 1)], [(7, 3, 0)], [(1, 1000000, 999999)], [(1, 2, 2), (250, 2, 1)],
    [(s, 40, s % 5) for s in range(1, 251)]])
def test_the_panel_note_and_title_do_not_overlap_whatever_the_number_of_steps(rows):
    chart = performance.timeline_chart(rows)
    for panel in chart["panels"]:
        title_end = chart["left"] + len(panel["title"]) * 8.0            # bold 12px text: a generous 8 px a letter
        note_start = float(chart["note_x"]) - len(panel["note"]) * 7.5
        assert note_start > title_end + 8, (panel["title"], panel["note"])
        assert float(chart["note_x"]) <= chart["width"]


def test_with_many_steps_the_note_still_ends_at_the_right_edge_of_the_plot():
    chart = performance.timeline_chart([(s, 5, 1) for s in range(1, 251)])
    assert float(chart["note_x"]) == float(chart["right"]) == performance.TL_LEFT + performance.TL_PLOT


def test_three_steps_on_the_page_anchor_the_note_at_the_minimum_x(tmp_path, runs):
    page = page_of(tmp_path, [{"step": 1}, {"step": 2}, {"step": 3}], runs)
    anchors = re.findall(r'<text class="tick" x="([\d.]+)" y="[\d.]+" text-anchor="end">(most: [^<]*)</text>', page)
    assert len(anchors) == 2 and all(float(x) == performance.TL_NOTE_MIN_X for x, _ in anchors)


# ---------- review fixes: the tab strip keeps its focus ring; the swipe hint; the decorative contrast ----------

CSS_TEXT = (CONSOLE / "static" / "console.css").read_text(encoding="utf-8")


def css_rule(selector):
    found = re.search(r"(?m)^" + re.escape(selector) + r" \{([^}]*)\}", CSS_TEXT)
    assert found, selector
    return found.group(1)


def test_the_tab_strip_does_not_clip_the_focus_ring():
    assert "overflow" not in css_rule(".tabs")                         # overflow: hidden cut the outline off
    for end in (".tabs .tab:first-child", ".tabs .tab:last-child"):
        assert "border-radius" in css_rule(end)
    assert "outline-offset: 2px" in css_rule(":focus-visible")          # the ring sits outside the tab, not clipped
    for selector in (".tabs", ".tabs .tab", ".tabs .tab.on"):
        assert not re.search(r"overflow\s*:\s*(hidden|clip)", css_rule(selector))


def test_the_swipe_hint_also_shows_beside_the_sidebar_while_the_charts_still_scroll():
    found = re.search(r"@media ([^{]+)\{ \.swipe \{ display: block; \} \}", CSS_TEXT)
    assert found, "the swipe hint media rule is missing"
    query = found.group(1)
    assert "(max-width: 42rem)" in query and "(min-width: 56.01rem) and (max-width: 60rem)" in query
    # the chart needs 40rem; the sidebar takes 15rem, the page padding 4vw on each side: it scrolls below ~957 px
    assert "--side-width: 15rem" in CSS_TEXT and "min-width: 40rem" in CSS_TEXT


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_the_human_node_outline_is_a_meaningful_graphic_with_enough_contrast(theme):
    from tests.test_console_contrast import ratio, themes
    assert "stroke: var(--watch-text)" in css_rule("svg.chart .node.human")
    colors = themes()[theme]
    assert ratio(colors["watch-text"], colors["watch-wash"]) >= 3.0
    assert ratio(colors["watch-text"], colors["surface"]) >= 3.0


# ---------- review fixes: an unknown version costs one cheap query, not a scan ----------

HEAVY = ("JOIN", "GROUP BY", "MAX(prediction_id)")


@pytest.fixture
def traced(monkeypatch):
    """Every SQL statement the console runs through its two connection helpers."""
    from shubha.console import metrics as metrics_module
    statements = []

    def wrap(real):
        def connect(path):
            conn = real(path)
            conn.set_trace_callback(statements.append)
            return conn
        return connect
    monkeypatch.setattr(queries, "connect", wrap(queries.connect))
    monkeypatch.setattr(metrics_module, "_connect", wrap(metrics_module._connect))
    return statements


def heavy(statements):
    return [sql for sql in statements if any(word in sql for word in HEAVY)]


def client_for(tmp_path, runs, specs):
    (tmp_path / "u.db").unlink(missing_ok=True)
    build_db(tmp_path / "u.db", specs)
    client = make_console(tmp_path / "u.db", runs_log=runs)
    login(client)
    overview.clear_cache()
    return client


@pytest.mark.parametrize("path", ["/dashboard?version=nb-nope", "/overview?version=nb-nope",
                                  "/live.json?version=nb-nope"])
def test_an_unknown_version_runs_no_heavy_query(tmp_path, runs, traced, path):
    client = client_for(tmp_path, runs, random_specs(2, 120))
    del traced[:]
    response = client.get(path)
    assert response.status_code == 200
    assert heavy(traced) == [], heavy(traced)
    assert any("EXISTS" in sql and "model_version" in sql for sql in traced)


def test_a_known_version_does_run_the_heavy_queries_so_the_check_above_is_not_vacuous(tmp_path, runs, traced):
    client = client_for(tmp_path, runs, random_specs(2, 120))
    del traced[:]
    assert client.get(f"/dashboard?version={VERSION}").status_code == 200
    assert len(heavy(traced)) >= 3


def test_an_unknown_version_shows_the_same_fixed_text_as_before(tmp_path, runs):
    client = client_for(tmp_path, runs, random_specs(2, 120))
    page = text_of(client.get("/dashboard?version=nb-nope").get_data(as_text=True))
    assert ("Model version nb-nope has no scored transactions in the console range yet, "
            "so there is nothing to analyse.") in page
    assert "No scored transactions" in page or "no scored transactions" in page
    assert "Traceback" not in page
    overview_page = text_of(client.get("/overview?version=nb-nope").get_data(as_text=True))
    assert "nb-nope" in overview_page and "Traceback" not in overview_page


def test_the_version_check_uses_a_placeholder_and_no_text_of_the_version(traced, tmp_path, runs):
    client = client_for(tmp_path, runs, [{"step": 1}])
    del traced[:]
    client.get("/dashboard?version=nb-nope")
    assert "?" in queries.VERSION_EXISTS_SQL and "nb-nope" not in queries.VERSION_EXISTS_SQL
    assert queries.VERSION_EXISTS_SQL.count("?") == 1


def test_version_known_is_true_only_for_a_version_with_a_prediction(tmp_path):
    build_db(tmp_path / "k.db", [{"step": 1, "version": "nb-a"}, {"transaction_id": None, "version": "nb-typed"}])
    with closing(queries.connect(tmp_path / "k.db")) as conn:
        assert queries.version_known(conn, "nb-a") and queries.version_known(conn, "nb-typed")
        assert not queries.version_known(conn, "nb-b") and not queries.version_known(conn, "")


# ---------- review fixes: the funnel and the step table come from one snapshot ----------

def test_performance_view_reads_everything_on_one_connection(tmp_path, monkeypatch):
    build_db(tmp_path / "s.db", random_specs(4, 80))
    opened = []
    real = queries.connect

    def counting(path):
        conn = real(path)
        opened.append(conn)
        return conn
    monkeypatch.setattr(queries, "connect", counting)
    view = performance.performance_view(tmp_path / "s.db", VERSION)
    assert len(opened) == 1
    assert view["totals"]["scored"] == sum(n for _, n, _ in view["steps"])
    assert view["totals"]["alerts"] == sum(a for _, _, a in view["steps"])


def test_a_snapshot_keeps_the_funnel_and_the_steps_equal_even_if_a_writer_adds_a_row_between(tmp_path, monkeypatch):
    """A row saved by the API between the two reads must not show in one and not the other."""
    path = tmp_path / "w.db"
    build_db(path, [{"step": 1, "verdict": "NOT_FRAUD"}, {"step": 2, "verdict": "NOT_FRAUD"}])
    writer = sqlite3.connect(path, timeout=0.05)
    real_steps = performance.step_counts
    outcome = {}

    def steps_after_a_write(db, version, conn=None):
        try:
            writer.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, "
                           "fraud_probability, verdict, reasons) VALUES (1, 'fake', ?, 0.9, 'FRAUD', '[]')",
                           (version,))
            writer.commit()
            outcome["wrote"] = True
        except sqlite3.OperationalError:
            outcome["wrote"] = False                              # the lock held by the snapshot kept it out
        return real_steps(db, version, conn)
    monkeypatch.setattr(performance, "step_counts", steps_after_a_write)
    view = performance.performance_view(path, VERSION)
    assert view["totals"]["scored"] == sum(n for _, n, _ in view["steps"]) == 2
    assert view["totals"]["alerts"] == sum(a for _, _, a in view["steps"]) == 0      # the new alert shows in neither
    writer.close()


# ---------- review fixes: exact positions, so a wrong scale factor cannot pass ----------

def view_of_systems(values):
    names = (("never", "Never fraud"), ("rules", "Rules only"), ("nb", "Naive Bayes nb-v3"))
    systems = [{"key": key, "name": name, "precision": p, "recall": r, "f1": f}
               for (key, name), (p, r, f) in zip(names, values)]
    return {"systems": systems, "range": "steps 251 to 743", "positives": 40}


def test_the_systems_bars_are_as_wide_as_the_value_times_the_plot_width():
    from shubha.console import dashboard
    chart = dashboard.systems_chart(view_of_systems([(0.0, 0.0, 0.0), (0.25, 1.0, 0.4), (0.5, 0.75, 0.6)]))
    left, plot = 150, 380                                    # the plot starts at x=150 and is 380 units wide
    assert (dashboard.SYS_LEFT, dashboard.SYS_WIDTH) == (left, plot)
    by_metric = {group["label"]: group["bars"] for group in chart["groups"]}
    expected = {"Precision": (0.0, 0.25, 0.5), "Recall": (0.0, 1.0, 0.75), "F1": (0.0, 0.4, 0.6)}
    for label, values in expected.items():
        for bar, value in zip(by_metric[label], values):
            assert float(bar["width"]) == pytest.approx(value * plot, abs=0.06), (label, value)
            assert float(bar["text_x"]) == pytest.approx(left + value * plot + 6, abs=0.06)
            assert bar["draw"] is (value > 0)
    assert [float(t["x"]) for t in chart["ticks"]] == [left, left + 95, left + 190, left + 285, left + 380]
    assert float(chart["plot_right"]) == left + plot


@pytest.mark.parametrize("rows, fraud", [(1000, 50), (200, 4), (5000, 10), (40, 40)])
def test_a_dot_sits_at_the_rate_not_at_an_end_of_the_interval(rows, fraud):
    from shubha.console import dashboard
    chart = dashboard.rate_chart({"types": [{"type": "TRANSFER", "rows": rows, "fraud": fraud}], "more": False})
    bar = chart["bars"][0]
    low, high = dashboard.wilson_interval(fraud, rows)
    axis_max = next(v for v in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0) if v >= high)
    left, width = 140, 320
    scale = lambda value: left + value / axis_max * width                       # noqa: E731
    assert float(bar["cx"]) == pytest.approx(scale(fraud / rows), abs=0.06)
    assert float(bar["lo"]) == pytest.approx(scale(low), abs=0.06)
    assert float(bar["hi"]) == pytest.approx(scale(high), abs=0.06)
    assert float(bar["lo"]) <= float(bar["cx"]) <= float(bar["hi"])
    if 0 < fraud < rows:
        assert float(bar["lo"]) < float(bar["cx"]) < float(bar["hi"])


def test_timeline_bars_are_scaled_to_the_axis_maximum_not_to_the_peak():
    rows = [(1, 30, 3), (2, 12, 1), (3, 7, 0)]
    chart = performance.timeline_chart(rows)
    scored, alerts = chart["panels"][0], chart["panels"][1]
    assert (scored["axis_max"], alerts["axis_max"]) == (50, 5)         # 30 -> 50 and 3 -> 5
    panel_h = performance.TL_PANEL_H
    heights = [float(b["height"]) for b in scored["bars"]]
    assert heights == pytest.approx([30 / 50 * panel_h, 12 / 50 * panel_h, 7 / 50 * panel_h], abs=0.06)
    heights = [float(b["height"]) for b in alerts["bars"]]
    assert heights == pytest.approx([3 / 5 * panel_h, 1 / 5 * panel_h], abs=0.06)
    for panel in chart["panels"]:
        for bar in panel["bars"]:
            assert float(bar["y"]) + float(bar["height"]) == pytest.approx(float(panel["bottom"]), abs=0.06)
    # the bars of step 1 and step 3 are two pitches apart
    xs = [float(b["x"]) for b in scored["bars"]]
    pitch = performance.TL_PLOT / 3
    pitch = min(pitch, performance.TL_MAX_PITCH)
    assert xs[2] - xs[0] == pytest.approx(2 * pitch, abs=0.06)


def test_a_peak_on_a_nice_number_fills_the_panel():
    chart = performance.timeline_chart([(1, 50, 5), (2, 10, 1)])
    assert float(chart["panels"][0]["bars"][0]["height"]) == performance.TL_PANEL_H
    assert float(chart["panels"][1]["bars"][0]["height"]) == performance.TL_PANEL_H


# ---------- review fixes: the histogram figures are checked against exact counts ----------

def hist_counts(low=0, mid=0, top=0):
    counts = [0] * 20
    counts[0], counts[5], counts[19] = low, 0, top
    counts[10] = mid
    return counts


def test_the_ends_are_the_six_lowest_bins_and_the_last_one():
    from shubha.console import dashboard
    counts = [1, 2, 3, 4, 5, 6, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 7]
    chart = dashboard.histogram_chart(counts)
    assert chart["ends"] == 1 + 2 + 3 + 4 + 5 + 6 + 7 == 28            # bins 0 to 5 (below 0.30) and bin 19 (0.95 up)
    assert chart["total"] == sum(counts) and chart["between"] == sum(counts) - 28
    assert chart["ends_share"] == f"{28 / sum(counts) * 100:.1f}%"
    assert dashboard.OUTER_LOW_BINS == 6


def test_the_bin_just_inside_each_end_is_between():
    from shubha.console import dashboard
    counts = [0] * 20
    counts[6], counts[18] = 3, 4                                      # 0.30 to 0.35 and 0.90 to 0.95
    chart = dashboard.histogram_chart(counts)
    assert chart["ends"] == 0 and chart["between"] == 7
    counts = [0] * 20
    counts[5], counts[19] = 3, 4
    assert dashboard.histogram_chart(counts)["ends"] == 7


def test_the_page_figures_match_exact_counts(tmp_path, runs):
    ps = [0.0, 0.1, 0.29, 0.30, 0.94, 0.95, 1.0]                      # bins 0, 2, 5, 6, 18, 19, 19
    text = text_of(page_of(tmp_path, [{"p": p} for p in ps], runs))
    assert "5 of 7 scored transactions (71.4%) got a probability below 0.30 or at least 0.95; only 2 (28.6%)" in text
    table = table_named(page_of(tmp_path, [{"p": p} for p in ps], runs), "Logged fraud probabilities")
    counts = [int(row[-1]) for row in table[1:]]                    # the first row holds the column names
    expected = [0] * 20
    for bin_number, number in {0: 1, 2: 1, 5: 1, 6: 1, 18: 1, 19: 2}.items():
        expected[bin_number] = number
    assert counts == expected


@pytest.mark.parametrize("mid, ends, binary", [(1, 9, True), (0, 10, True), (2, 8, False), (1, 8, False),
                                               (5, 5, False), (2, 10, False), (2, 17, False), (2, 18, True),
                                               (1, 10, True)])
def test_the_almost_binary_boundary_is_ten_percent_in_between(mid, ends, binary):
    from shubha.console import dashboard
    chart = dashboard.histogram_chart(hist_counts(low=ends, mid=mid))
    assert chart["binary"] is binary


def test_an_empty_histogram_is_not_called_binary():
    from shubha.console import dashboard
    assert dashboard.histogram_chart([0] * 20)["binary"] is False


def test_the_page_says_binary_exactly_at_ten_percent(tmp_path, runs):
    exactly = text_of(page_of(tmp_path, [{"p": 0.01}] * 9 + [{"p": 0.5}], runs))      # 1 of 10 in between
    over = text_of(page_of(tmp_path, [{"p": 0.01}] * 8 + [{"p": 0.5}] * 2, runs))     # 2 of 10
    assert "the model is almost binary" in exactly and "almost binary" not in over
