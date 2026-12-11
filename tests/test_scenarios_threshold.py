"""Scenario and hostile-input tests for the console threshold page (FR10, task B4b).

They go beyond tests/test_threshold.py: random data with many ties checked against the reference
shubha.ai.thresholds.confusion, float edge values, odd database cells, rows without a label or transaction,
version isolation, a concurrent writer, a 5,000-row slice, hostile ?t= and ?version= values, headers, the label
leak check, the page without JavaScript, and slider.js itself (run under node when node is installed).
Everything lives in tmp_path; no test reads data/ or a real database, none sleeps, all randomness is seeded.
"""
import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest

import tests.test_console as tc
from shubha.ai.thresholds import confusion
from shubha.console import metrics, queries
from shubha.web.app import create_app
from tests.test_console import KEY, build_db, login, make_console

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "src" / "shubha" / "console"
VERSION = "nb-t1"

CHOSEN = re.compile(
    r"Alerts (\d+) Real fraud among them (\d+) False alarms (\d+) Fraud missed (\d+) "
    r"Precision (n/a|[\d.]+%) \((\d+) of (\d+)\) Recall (n/a|[\d.]+%) \((\d+) of (\d+)\) F1 (n/a|[\d.]+%)")
PRESET_ROW = re.compile(r'<tr><td><a href="([^"]*)">([\d.]+)</a></td><td>(\d+)</td><td>(\d+)</td><td>(\d+)</td>')
STORED_ROW = re.compile(r"<tr><td>Stored verdicts</td><td>(\d+)</td><td>(\d+)</td><td>(\d+)</td>")


# ---------- helpers ----------

def text_of(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


def stable(page):
    """The page with the per-session CSRF token of the logout form removed (bytes or text)."""
    if isinstance(page, bytes):
        return re.sub(rb'name="csrf_token" value="[^"]*"', b'name="csrf_token" value=""', page)
    return re.sub(r'name="csrf_token" value="[^"]*"', 'name="csrf_token" value=""', page)


def chosen(html):
    match = CHOSEN.search(text_of(html))
    assert match, text_of(html)[:600]
    return match.groups()


def ref(data, t):
    """(alerts, true alerts, missed) from the reference confusion function."""
    tp, fp, fn, _ = confusion([r["label"] for r in data], [r["p"] for r in data], float(t))
    return tp + fp, tp, fn


def pct(x):
    return "n/a" if x is None else "{:.1f}%".format(x * 100)


def tie_rows(seed, n=400, steps=30):
    """Probabilities from a small set, so that many rows tie with each other and with grid values."""
    rnd = random.Random(seed)
    values = [0.0, 0.1, 0.25, 0.3, 0.5, 0.5, 0.7, 0.7, 0.9, 0.99, 1.0]
    out = []
    for i in range(n):
        p = rnd.choice(values)
        label = 1 if rnd.random() < (0.1 + 0.8 * p) * 0.4 else 0
        out.append({"p": p, "label": label, "step": 1 + i % steps, "verdict": "FRAUD" if p >= 0.5 else "NOT_FRAUD"})
    return out


def console_for(path):
    client = make_console(path)
    login(client)
    return client


def make_client(tmp_path, rows, name="s.db"):
    path = tmp_path / name
    build_db(path, rows)
    return path, console_for(path)


def sql(path, statement, params=()):
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(statement, params)
        conn.commit()


def without_csrf_token(body):
    """Cut out the random CSRF token: it is not user input, but 43 random characters can contain "-0" or "01"
    by chance."""
    return re.sub(r'name="csrf_token" value="[^"]*"', 'name="csrf_token"', body)


def snapshot(path):
    with closing(sqlite3.connect(path)) as conn:
        return {name: conn.execute(f"SELECT * FROM {name} ORDER BY 1").fetchall()
                for name in ("predictions_log", "fraud_labels", "transactions", "accounts")}


# ---------- exact counts against the reference ----------

@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_every_grid_value_matches_the_reference_on_tied_data(tmp_path, seed):
    data = tie_rows(seed)
    path = tmp_path / "g.db"
    build_db(path, data)
    grid = [f"{k / 100:.2f}" for k in range(101)]
    found = metrics.counts(path, VERSION, [float(t) for t in grid])
    assert found["rows"] == len(data)
    assert found["fraud"] == sum(r["label"] for r in data)
    for t, (alerts, true_alerts) in zip(grid, found["at"]):
        a, tp, _ = ref(data, t)
        assert (alerts, true_alerts) == (a, tp), t


def test_stored_verdict_counts_follow_the_verdict_column_not_the_probability(tmp_path):
    data = [{"p": 0.1, "label": 1, "verdict": "FRAUD"}, {"p": 0.99, "label": 1, "verdict": "NOT_FRAUD"},
            {"p": 0.6, "label": 0, "verdict": "FRAUD"}, {"p": 0.2, "label": 0, "verdict": "NOT_FRAUD"}]
    path = tmp_path / "v.db"
    build_db(path, data)
    found = metrics.counts(path, VERSION, [0.5])
    assert found["stored"] == (2, 1)
    assert found["at"][0] == (2, 1)                       # p >= 0.5: the 0.99 and 0.6 rows, one real


@pytest.mark.parametrize("make", [lambda k: k / 100, lambda k: k * 0.01, lambda k: round(k * 0.01, 2),
                                  lambda k: float(f"{k / 100:.2f}")])
def test_probabilities_built_by_different_arithmetic_still_agree_with_the_reference(tmp_path, make):
    """k*0.01 is not always the same double as k/100; the page must do exactly what Python's >= does."""
    data = [{"p": min(1.0, make(k)), "label": k % 2} for k in range(101)]
    path = tmp_path / "f.db"
    build_db(path, data)
    grid = [f"{k / 100:.2f}" for k in range(101)]
    found = metrics.counts(path, VERSION, [float(t) for t in grid])
    for t, pair in zip(grid, found["at"]):
        a, tp, _ = ref(data, t)
        assert pair == (a, tp), t


def test_zero_point_seven_stored_as_zero_point_seven_is_an_alert_at_zero_point_seven(tmp_path):
    path, client = make_client(tmp_path, [{"p": 0.7, "label": 1}, {"p": 0.7000000000000001, "label": 0},
                                          {"p": 0.6999999999999999, "label": 0}])
    html = client.get("/threshold?t=0.7").get_data(as_text=True)
    assert chosen(html)[:4] == ("2", "1", "1", "0")         # 0.6999999999999999 is below 0.7
    assert chosen(client.get("/threshold?t=0.70").get_data(as_text=True))[:4] == ("2", "1", "1", "0")


def test_the_sum_one_tenth_plus_two_tenths_is_above_zero_point_three(tmp_path):
    path, client = make_client(tmp_path, [{"p": 0.1 + 0.2, "label": 1}, {"p": 0.3, "label": 0}])
    assert 0.1 + 0.2 > 0.3
    assert chosen(client.get("/threshold?t=0.3").get_data(as_text=True))[:2] == ("2", "1")
    assert chosen(client.get("/threshold?t=0.31").get_data(as_text=True))[:2] == ("0", "0")


def test_probability_exactly_one_and_exactly_zero(tmp_path):
    data = [{"p": 1.0, "label": 1}, {"p": 1.0, "label": 0}, {"p": 0.0, "label": 1}, {"p": 0.0, "label": 0},
            {"p": 0.5, "label": 0}]
    path, client = make_client(tmp_path, data)
    got = {t: chosen(client.get(f"/threshold?t={t}").get_data(as_text=True))[:4] for t in ("0", "0.00", "1", "1.00")}
    assert got["0"] == got["0.00"] == ("5", "2", "3", "0")        # everything is an alert at 0
    assert got["1"] == got["1.00"] == ("2", "1", "1", "1")        # only the two 1.0 rows at 1


def test_integer_probabilities_are_stored_as_floats_and_counted(tmp_path):
    path = tmp_path / "i.db"
    build_db(path, [{"p": 1, "label": 1}, {"p": 0, "label": 0}])
    assert metrics.counts(path, VERSION, [1.0])["at"][0] == (1, 1)
    assert metrics.counts(path, VERSION, [0.0])["at"][0] == (2, 1)


def test_an_empty_threshold_list_and_odd_threshold_values_do_not_break_counts(tmp_path):
    path = tmp_path / "o.db"
    build_db(path, [{"p": 0.9, "label": 1}, {"p": 0.2, "label": 0}])
    assert metrics.counts(path, VERSION, [])["at"] == []
    nan, inf = float("nan"), float("inf")
    found = metrics.counts(path, VERSION, [nan, inf, -inf, 2.0, -1.0])
    assert found["at"] == [(0, 0), (0, 0), (2, 1), (0, 0), (2, 1)]


def test_a_version_that_looks_like_sql_is_only_a_value(tmp_path):
    path = tmp_path / "q.db"
    build_db(path, [{"p": 0.9, "label": 1}])
    before = snapshot(path)
    for evil in ("x' OR '1'='1", "x'; DROP TABLE predictions_log; --", "%", "_", "nb-t1' --", "\x00"):
        try:
            found = metrics.counts(path, evil, [0.5])
        except ValueError:
            continue                                       # the sqlite3 module refuses a NUL in a value
        assert found["rows"] == 0, evil
    assert snapshot(path) == before


def test_summary_numbers_match_a_second_implementation(tmp_path):
    data = tie_rows(9)
    path = tmp_path / "s.db"
    build_db(path, data)
    fraud = sum(r["label"] for r in data)
    for t in (0.0, 0.3, 0.5, 0.7, 0.99, 1.0):
        alerts, true_alerts = metrics.counts(path, VERSION, [t])["at"][0]
        s = metrics.summarize(fraud, 30, alerts, true_alerts)
        p = [r["p"] for r in data]
        flagged = [i for i, v in enumerate(p) if v >= t]
        tp = sum(data[i]["label"] for i in flagged)
        assert (s["alerts"], s["true_alerts"]) == (len(flagged), tp)
        assert s["false_alerts"] == len(flagged) - tp and s["missed"] == fraud - tp
        if flagged:
            assert s["precision"] == pytest.approx(tp / len(flagged))
        assert s["recall"] == pytest.approx(tp / fraud)
        assert s["f1"] == pytest.approx(2 * tp / (len(flagged) + fraud)) if (len(flagged) + fraud) else s["f1"] is None
        assert s["alerts_per_day"] == len(flagged) * 24 / 30


def test_summarize_never_divides_by_zero_for_any_small_combination():
    for fraud in range(0, 5):
        for alerts in range(0, 6):
            for tp in range(0, min(alerts, fraud) + 1):
                s = metrics.summarize(fraud, 48, alerts, tp)
                assert s["precision"] is None or 0 <= s["precision"] <= 1
                assert s["recall"] is None or 0 <= s["recall"] <= 1
                assert s["f1"] is None or 0 <= s["f1"] <= 1
                assert (s["precision"] is None) == (alerts == 0)
                assert (s["recall"] is None) == (fraud == 0)


# ---------- the page shows the right numbers ----------

HAND = [{"p": 0.9, "label": 1}, {"p": 0.8, "label": 1}, {"p": 0.8, "label": 0},
        {"p": 0.6, "label": 0}, {"p": 0.4, "label": 1}, {"p": 0.2, "label": 0}]


def test_hand_computed_page(tmp_path):
    path, client = make_client(tmp_path, HAND)
    got = chosen(client.get("/threshold?t=0.8").get_data(as_text=True))
    assert got == ("3", "2", "1", "1", "66.7%", "2", "3", "66.7%", "2", "3", "66.7%")
    got = chosen(client.get("/threshold?t=0.4").get_data(as_text=True))       # 5 alerts, 3 real, 0 missed
    assert got[:4] == ("5", "3", "2", "0") and got[4] == "60.0%" and got[7] == "100.0%"
    got = chosen(client.get("/threshold?t=1").get_data(as_text=True))          # no alerts, 3 fraud
    assert got[:4] == ("0", "0", "0", "3") and got[4] == "n/a" and got[7] == "0.0%" and got[10] == "0.0%"


def test_no_fraud_in_the_slice_and_no_alerts_gives_n_a_everywhere(tmp_path):
    path, client = make_client(tmp_path, [{"p": 0.2, "label": 0}, {"p": 0.3, "label": 0}])
    got = chosen(client.get("/threshold?t=0.9").get_data(as_text=True))
    assert got[4] == got[7] == got[10] == "n/a"
    got = chosen(client.get("/threshold?t=0.1").get_data(as_text=True))        # alerts, but no fraud at all
    assert got[:4] == ("2", "0", "2", "0") and got[4] == "0.0%" and got[7] == "n/a"


@pytest.mark.parametrize("fraud_count,warning", [(0, True), (1, True), (9, True), (10, False), (11, False)])
def test_few_fraud_warning_boundary(tmp_path, fraud_count, warning):
    data = [{"p": 0.9, "label": 1} for _ in range(fraud_count)] + [{"p": 0.1, "label": 0} for _ in range(20)]
    path, client = make_client(tmp_path, data)
    html = client.get("/threshold").get_data(as_text=True)
    assert ("percentages are very uncertain" in html) is warning


def test_presets_table_matches_the_reference_and_the_page_for_the_same_threshold(tmp_path):
    data = tie_rows(5)
    path, client = make_client(tmp_path, data)
    html = client.get("/threshold?t=0.3").get_data(as_text=True)
    rows = PRESET_ROW.findall(html)
    assert [r[1] for r in rows] == ["0.5", "0.7", "0.9", "0.95", "0.99"]
    for link, t, alerts, real, missed in rows:
        assert (int(alerts), int(real), int(missed)) == ref(data, t), t
        again = client.get(link.replace("&amp;", "&"))                       # the link works and agrees
        assert again.status_code == 200
        assert chosen(again.get_data(as_text=True))[:4] == (alerts, real, str(int(alerts) - int(real)), missed)


def test_stored_verdict_row_on_the_page(tmp_path):
    data = [{"p": 0.1, "label": 1, "verdict": "FRAUD"}, {"p": 0.99, "label": 1, "verdict": "NOT_FRAUD"},
            {"p": 0.6, "label": 0, "verdict": "FRAUD"}]
    path, client = make_client(tmp_path, data)
    html = client.get("/threshold").get_data(as_text=True)
    assert STORED_ROW.search(html).groups() == ("2", "1", "1")


def test_percentages_stay_in_range_and_no_python_junk_in_the_page(tmp_path):
    path, client = make_client(tmp_path, tie_rows(11))
    for k in range(0, 101, 5):
        text = text_of(client.get(f"/threshold?t={k / 100:.2f}").get_data(as_text=True))
        for value in re.findall(r"(\d+(?:\.\d+)?)%", text):
            assert 0 <= float(value) <= 100
        for junk in (r"\bNone\b", r"\bnan\b", r"\binf\b", "Traceback", r"\{\{", r"\{%"):
            assert not re.search(junk, text), (k, junk)


def test_alerts_per_day_arithmetic_and_formatting(tmp_path):
    path, client = make_client(tmp_path, [{"p": 0.9, "step": 1 + i % 30} for i in range(60)])
    assert "48.0 in this sample" in text_of(client.get("/threshold").get_data(as_text=True))
    big = [{"p": 0.9, "step": 1 + i % 24} for i in range(1200)]
    path2, client2 = make_client(tmp_path, big, "big.db")
    assert "1,200.0 in this sample" in text_of(client2.get("/threshold").get_data(as_text=True))


def test_alerts_per_day_uses_distinct_steps_with_data(tmp_path):
    two, client = make_client(tmp_path, [{"p": 0.9, "step": 1}, {"p": 0.9, "step": 1000}], "two.db")
    assert "needs at least 24 hours" in client.get("/threshold").get_data(as_text=True)
    exact, client = make_client(tmp_path, [{"p": 0.9, "step": s} for s in range(1, 25)], "e.db")
    assert "24.0 in this sample" in text_of(client.get("/threshold").get_data(as_text=True))
    short, client = make_client(tmp_path, [{"p": 0.9, "step": s} for s in range(1, 24)], "s.db")
    assert "needs at least 24 hours" in client.get("/threshold").get_data(as_text=True)


# ---------- rows that are not in the slice ----------

def test_rows_without_a_label_are_not_in_the_slice(tmp_path):
    data = [{"p": 0.9, "label": 1, "step": s} for s in range(1, 25)]
    path = tmp_path / "n.db"
    build_db(path, data)
    sql(path, "DELETE FROM fraud_labels WHERE transaction_id = 24")          # the only row of step 24
    found = metrics.counts(path, VERSION, [0.5])
    assert found["rows"] == 23 and found["fraud"] == 23 and found["steps"] == 23
    assert found["stored"] == (23, 23)
    client = console_for(path)
    assert "needs at least 24 hours" in client.get("/threshold").get_data(as_text=True)


def test_rows_whose_transaction_is_gone_or_dangling_are_not_in_the_slice(tmp_path):
    path = tmp_path / "d.db"
    build_db(path, [{"p": 0.9, "label": 1}, {"p": 0.9, "label": 1}, {"p": 0.9, "label": 0}])
    sql(path, "DELETE FROM transactions WHERE transaction_id = 1")           # foreign keys are off: dangling
    assert metrics.counts(path, VERSION, [0.5])["rows"] == 2
    with closing(sqlite3.connect(path)) as conn:                              # foreign keys on: label cascades
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("DELETE FROM transactions WHERE transaction_id = 2")
        conn.commit()
    found = metrics.counts(path, VERSION, [0.5])
    assert found["rows"] == 1 and found["fraud"] == 0
    assert chosen(console_for(path).get("/threshold").get_data(as_text=True))[:4] == ("1", "0", "1", "0")


def test_only_the_latest_scoring_of_a_transaction_counts_per_version(tmp_path):
    data = [
        {"p": 0.9, "label": 1},                                                         # tx 1, v1 id 1
        {"p": 0.1, "transaction_id": None, "tid_of": 1, "version": "v2"},               # tx 1, v2 id 2
        {"p": 0.2, "transaction_id": None, "tid_of": 1},                                # tx 1, v1 again id 3
        {"p": 0.8, "label": 0},                                                         # tx 2, v1 id 4
    ]
    path = tmp_path / "dup.db"
    build_db(path, data)
    v1 = metrics.counts(path, VERSION, [0.5])
    assert v1["rows"] == 2 and v1["fraud"] == 1 and v1["at"][0] == (1, 0)             # tx 1 counted at 0.2, not 0.9
    v2 = metrics.counts(path, "v2", [0.5])
    assert v2["rows"] == 1 and v2["at"][0] == (0, 0)
    v2_low = metrics.counts(path, "v2", [0.1])
    assert v2_low["at"][0] == (1, 1)


def test_scoring_the_same_transaction_many_times_counts_it_once(tmp_path):
    data = [{"p": 0.9, "label": 1}] + [{"p": 0.3 + i / 100, "transaction_id": None, "tid_of": 1} for i in range(40)]
    path = tmp_path / "many.db"
    build_db(path, data)
    found = metrics.counts(path, VERSION, [0.0])
    assert found["rows"] == 1 and found["at"][0] == (1, 1)
    assert metrics.counts(path, VERSION, [0.7])["at"][0] == (0, 0)                    # the last one, p = 0.69


def test_typed_predictions_never_count_even_with_a_matching_version(tmp_path):
    data = [{"p": 0.9, "label": 1}] + [{"p": 0.99, "transaction_id": None} for _ in range(5)]
    path = tmp_path / "typed.db"
    build_db(path, data)
    found = metrics.counts(path, VERSION, [0.5])
    assert found["rows"] == 1 and found["stored"] == (1, 1)


def test_other_versions_are_invisible(tmp_path):
    data = [{"p": 0.9, "label": 1, "version": "nb-old"} for _ in range(3)] + [{"p": 0.9, "label": 0}]
    path, client = make_client(tmp_path, data)
    assert metrics.counts(path, VERSION, [0.5])["rows"] == 1
    assert metrics.counts(path, "nb-old", [0.5])["rows"] == 3
    assert chosen(client.get("/threshold?version=nb-old").get_data(as_text=True))[:4] == ("3", "3", "0", "0")
    assert chosen(client.get(f"/threshold?version={VERSION}").get_data(as_text=True))[:4] == ("1", "0", "1", "0")


def test_a_versions_that_differ_only_by_case_or_prefix_are_not_mixed(tmp_path):
    data = [{"p": 0.9, "label": 1, "version": "nb-v1"}, {"p": 0.9, "label": 0, "version": "NB-V1"},
            {"p": 0.9, "label": 0, "version": "nb-v10"}, {"p": 0.9, "label": 0, "version": "nb-v1 "}]
    path = tmp_path / "ver.db"
    build_db(path, data)
    assert metrics.counts(path, "nb-v1", [0.5])["rows"] == 1
    assert metrics.counts(path, "NB-V1", [0.5])["rows"] == 1


def test_default_version_is_the_newest_prediction_and_an_explicit_one_overrides(tmp_path):
    data = [{"p": 0.9, "label": 1, "version": "nb-old"}, {"p": 0.9, "label": 0, "version": "nb-new"}]
    path, client = make_client(tmp_path, data)
    assert "Model version nb-new" in client.get("/threshold").get_data(as_text=True)
    assert "Model version nb-old" in client.get("/threshold?version=nb-old").get_data(as_text=True)


# ---------- odd cells ----------

@pytest.fixture
def relaxed_schema(tmp_path, monkeypatch):
    """The real schema without NOT NULL / CHECK on fraud_probability: a damaged database."""
    text = tc.SCHEMA.read_text(encoding="utf-8")
    relaxed = text.replace("REAL    NOT NULL CHECK (fraud_probability BETWEEN 0 AND 1)", "REAL")
    assert relaxed != text
    path = tmp_path / "relaxed_schema.sql"
    path.write_text(relaxed, encoding="utf-8")
    monkeypatch.setattr(tc, "SCHEMA", path)


def test_a_null_probability_is_never_an_alert_but_the_row_is_counted(tmp_path, relaxed_schema):
    path, client = make_client(tmp_path, [{"p": 0.9, "label": 1}, {"p": None, "label": 1}, {"p": 0.1, "label": 0}])
    found = metrics.counts(path, VERSION, [0.0, 0.5, 1.0])
    assert found["rows"] == 3 and found["fraud"] == 2
    assert found["at"] == [(2, 1), (1, 1), (0, 0)]                      # NULL >= t is NULL, not an alert
    assert client.get("/threshold").status_code == 200


def test_a_numeric_text_probability_is_read_as_a_number(tmp_path, relaxed_schema):
    path = tmp_path / "txt.db"
    build_db(path, [{"p": "0.9", "label": 1}, {"p": "0.1", "label": 0}])
    assert metrics.counts(path, VERSION, [0.5])["at"][0] == (1, 1)


@pytest.mark.parametrize("junk", ["abc", "", "n/a", "NaN"])
def test_a_non_numeric_text_probability_is_not_an_alert(tmp_path, relaxed_schema, junk):
    path = tmp_path / "junk.db"
    build_db(path, [{"p": junk, "label": 1}, {"p": 0.9, "label": 0}])
    assert metrics.counts(path, VERSION, [1.0])["at"][0] == (0, 0)


def test_the_page_survives_a_text_probability_cell(tmp_path, relaxed_schema):
    path, client = make_client(tmp_path, [{"p": "abc", "label": 1}, {"p": 0.9, "label": 0}])
    response = client.get("/threshold")
    assert response.status_code == 200 and "Traceback" not in response.get_data(as_text=True)


# ---------- broken or missing databases ----------

def test_missing_database_gives_a_friendly_503_and_creates_nothing(tmp_path):
    path = tmp_path / "missing.db"
    client = console_for(path)
    for url in ("/threshold", f"/threshold?version={VERSION}"):
        response = client.get(url)
        body = response.get_data(as_text=True)
        assert response.status_code == 503 and str(tmp_path) not in body and "Traceback" not in body
    assert not path.exists() and list(tmp_path.iterdir()) == []


def test_database_without_the_labels_table_is_a_friendly_error(tmp_path):
    path = tmp_path / "nolabels.db"
    build_db(path, [{"p": 0.9, "label": 1}])
    sql(path, "DROP TABLE fraud_labels")
    response = console_for(path).get(f"/threshold?version={VERSION}")
    body = response.get_data(as_text=True)
    assert response.status_code == 503 and "fraud_labels" not in body and "sqlite" not in body.lower()


def test_garbage_file_is_a_friendly_error_on_the_threshold_page(tmp_path):
    path = tmp_path / "junk.db"
    path.write_bytes(b"not a database" * 200)
    response = console_for(path).get(f"/threshold?version={VERSION}")
    assert response.status_code == 503 and str(path) not in response.get_data(as_text=True)


def test_database_path_with_odd_characters(tmp_path):
    folder = tmp_path / "we ird #dir"
    folder.mkdir()
    mark = "" if os.name == "nt" else "?"      # a question mark is not allowed in a Windows file name
    path = folder / f"q{mark}%20é#.db"
    build_db(path, HAND)
    got = chosen(console_for(path).get("/threshold?t=0.8").get_data(as_text=True))
    assert got[:4] == ("3", "2", "1", "1")
    assert metrics.counts(path, VERSION, [0.8])["at"][0] == (3, 2)


def test_page_never_writes_and_leaves_no_journal_files(tmp_path):
    path, client = make_client(tmp_path, tie_rows(2))
    before_bytes, before_files = path.read_bytes(), sorted(p.name for p in tmp_path.iterdir())
    for url in ("/threshold", "/threshold?t=0.9", "/threshold?t=zzz", "/threshold?version=nope"):
        client.get(url)
    assert path.read_bytes() == before_bytes
    assert sorted(p.name for p in tmp_path.iterdir()) == before_files


def test_a_locked_database_is_a_friendly_503_not_a_hang(tmp_path, monkeypatch):
    path, client = make_client(tmp_path, HAND)
    monkeypatch.setattr(metrics, "TIMEOUT_SECONDS", 0.2)
    writer = sqlite3.connect(path, timeout=0.1)
    writer.execute("BEGIN EXCLUSIVE")
    try:
        started = time.monotonic()
        response = client.get(f"/threshold?version={VERSION}")
        elapsed = time.monotonic() - started
    finally:
        writer.rollback()
        writer.close()
    assert response.status_code == 503 and "Traceback" not in response.get_data(as_text=True)
    assert elapsed < 5
    assert client.get(f"/threshold?version={VERSION}").status_code == 200       # recovers


# ---------- concurrency ----------

def test_a_writer_with_an_open_transaction_does_not_change_or_block_the_page(tmp_path):
    path, client = make_client(tmp_path, HAND)
    baseline = client.get("/threshold").get_data(as_text=True)
    writer = sqlite3.connect(path, timeout=0.1)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, "
                   "verdict, reasons) VALUES (1, 'x', 'nb-t1', 0.99, 'FRAUD', '[]')")
    try:
        during = client.get("/threshold").get_data(as_text=True)
    finally:
        writer.rollback()
        writer.close()
    assert during == baseline


def test_the_api_saving_decisions_while_the_page_reads(tmp_path):
    data = [{"p": 0.5 + (i % 50) / 100, "label": i % 3 == 0 and 1 or 0, "step": 1 + i % 24} for i in range(100)]
    path = tmp_path / "live.db"
    build_db(path, data)
    api = create_app(path, tc.FakeModel(), KEY)
    client = console_for(path)
    baseline = client.get("/threshold?t=0.7").get_data(as_text=True)
    queue_total_before = queries.alerts(path, VERSION)[1]
    errors, statuses, pages = [], [], []
    start = threading.Event()

    def writer(ids):
        c = api.test_client()
        start.wait()
        for pid in ids:
            r = c.post("/decisions", json={"prediction_id": pid, "decision": "fraud"},
                       headers={"Authorization": f"Bearer {KEY}"})
            if r.status_code != 200:
                errors.append(r.status_code)

    def reader():
        c = console_for(path)
        start.wait()
        for _ in range(25):
            r = c.get("/threshold?t=0.7")
            statuses.append(r.status_code)
            pages.append(r.get_data(as_text=True))

    threads = [threading.Thread(target=writer, args=(range(1 + k * 25, 26 + k * 25),)) for k in range(4)]
    threads += [threading.Thread(target=reader) for _ in range(2)]
    for t in threads:
        t.start()
    start.set()
    for t in threads:
        t.join(60)
    assert not any(t.is_alive() for t in threads)
    assert errors == [] and set(statuses) == {200}
    # decisions never move the page's numbers
    assert all(stable(page) == stable(baseline) for page in pages)
    assert queries.alerts(path, VERSION)[1] < queue_total_before      # but the writes really happened


def test_parallel_readers_with_different_thresholds_get_their_own_exact_answers(tmp_path):
    data = tie_rows(21)
    path = tmp_path / "par.db"
    build_db(path, data)
    results, errors = {}, []

    def work(k):
        try:
            c = console_for(path)
            for t in (f"{(k * 7 + j * 13) % 101 / 100:.2f}" for j in range(8)):
                results[(k, t)] = chosen(c.get(f"/threshold?t={t}").get_data(as_text=True))[:2]
        except Exception as exc:                                       # pragma: no cover
            errors.append(repr(exc))

    threads = [threading.Thread(target=work, args=(k,)) for k in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert errors == [] and len(results) >= 40
    for (k, t), (alerts, real) in results.items():
        a, tp, _ = ref(data, t)
        assert (int(alerts), int(real)) == (a, tp), t


# ---------- a big slice ----------

def test_five_thousand_rows_one_query_exact_and_fast(tmp_path):
    rnd = random.Random(7)
    data = []
    for i in range(5000):
        label = 1 if rnd.random() < 0.05 else 0
        p = round(min(1.0, max(0.0, rnd.gauss(0.8 if label else 0.2, 0.25))), 2)
        data.append({"p": p, "label": label, "step": 1 + i % 250, "verdict": "FRAUD" if p >= 0.5 else "NOT_FRAUD"})
    path = tmp_path / "big.db"
    build_db(path, data)
    seen = []
    original = metrics._connect

    def traced(db_path):
        conn = original(db_path)
        conn.set_trace_callback(seen.append)
        return conn

    metrics._connect = traced
    try:
        client = console_for(path)
        started = time.monotonic()
        html = client.get("/threshold?t=0.73").get_data(as_text=True)
        elapsed = time.monotonic() - started
    finally:
        metrics._connect = original
    assert len([s for s in seen if s.lstrip().upper().startswith("SELECT")]) == 1
    a, tp, missed = ref(data, "0.73")
    assert chosen(html)[:4] == (str(a), str(tp), str(a - tp), str(missed))
    assert elapsed < 5
    for _, t, alerts, real, miss in PRESET_ROW.findall(html):
        assert (int(alerts), int(real), int(miss)) == ref(data, t)


def test_the_query_uses_a_prediction_index_and_not_one_scan_per_row(tmp_path):
    """Doubling the slice must not make the query four times slower (a quadratic plan would)."""
    def run(n):
        path = tmp_path / f"scale{n}.db"
        build_db(path, [{"p": 0.9, "label": i % 2, "step": 1 + i % 24} for i in range(n)])
        started = time.perf_counter()
        metrics.counts(path, VERSION, [0.5])
        return time.perf_counter() - started
    run(200)                                                                     # warm up
    small, large = run(500), run(2000)
    assert large < max(small * 12, 0.5)


# ---------- hostile ?t= ----------

HOSTILE_T = [
    "٠.٥", "０.５", "0.５", "0.⁵", "¹", "0.5\x00", "\x00", "0.5\n", "0.5\r\n", "\n0.5", " 0.5", "0.5 ", "0.5\t",
    "0.5e0", "5e-1", "0x0.8", "0b1", "1e0", "+0.5", "-0", "-0.0", "--1", "1.5", "0.123", "0.", "1.", ".5", "00.5",
    "01", "1.000", "1.01", "1.1", "10", "100", "nan", "NaN", "inf", "-inf", "Infinity", "true", "null", "[]", "{}",
    "0.5;DROP TABLE predictions_log", "0.5' OR '1'='1", "<script>alert(1)</script>", "0.5%", "%", "%00", "%ZZ",
    "0,5", "0_5", "1_0", "9" * 5000, "0." + "5" * 5000, "‮0.5", "0.5​", "½", "0.5﻿",
    "😀", "../../etc/passwd", "a" * 50000,
]


@pytest.mark.parametrize("bad", HOSTILE_T, ids=[f"t{i}" for i in range(len(HOSTILE_T))])
def test_hostile_t_is_a_400_and_never_reflected(tmp_path, bad):
    path, client = make_client(tmp_path, HAND)
    before = snapshot(path)
    response = client.get("/threshold", query_string={"t": bad})
    body = without_csrf_token(response.get_data(as_text=True))
    body = re.sub(r'<svg class="(?:icon|brand-mark)".*?</svg>|<figure class="spark">.*?</figure>', "", body, flags=re.S)
    # (decorative icons and the sparkline are fixed shapes, never a reflection; every other element is still checked)
    assert response.status_code == 400
    assert "Traceback" not in body and str(tmp_path) not in body and "sqlite" not in body.lower()
    if len(bad) < 100 and not bad.isspace():
        assert bad not in body or bad in ("0", "1")
    assert snapshot(path) == before


def test_repeated_t_in_any_form_is_a_400(tmp_path):
    path, client = make_client(tmp_path, HAND)
    for query in ("t=0.5&t=0.5", "t=0.5&t=", "t=&t=0.5", "t=0.5&t=0.6&t=0.7", "&".join(["t=0.5"] * 500),
                  "t=0.5&t=nan"):
        assert client.get(f"/threshold?{query}").status_code == 400, query[:40]


def test_empty_t_and_near_miss_parameter_names(tmp_path):
    path, client = make_client(tmp_path, HAND)
    assert client.get("/threshold?t=").status_code == 400
    default = chosen(client.get("/threshold").get_data(as_text=True))
    for name in ("T", "t[]", "tt", " t", "t ", "threshold", "t.x"):
        response = client.get("/threshold", query_string={name: "0.99"})
        assert response.status_code == 200, name
        assert chosen(response.get_data(as_text=True)) == default, name       # ignored, default 0.5 used


def test_values_on_the_grid_are_accepted_in_every_spelling(tmp_path):
    path, client = make_client(tmp_path, HAND)
    for good in ("0", "0.0", "0.00", "0.5", "0.50", "0.05", "0.99", "1", "1.0", "1.00", "0.01"):
        assert client.get(f"/threshold?t={good}").status_code == 200, good
    assert chosen(client.get("/threshold?t=0.5").get_data(as_text=True)) == \
        chosen(client.get("/threshold?t=0.50").get_data(as_text=True))


def test_post_put_delete_on_threshold_are_405_without_internals(tmp_path):
    path, client = make_client(tmp_path, HAND)
    before = snapshot(path)
    for method in ("post", "put", "delete", "patch"):
        response = getattr(client, method)("/threshold?t=0.5", data={"t": "0.5"})
        assert response.status_code == 405, method
        assert "Traceback" not in response.get_data(as_text=True)
    assert snapshot(path) == before
    assert client.head("/threshold").status_code == 200


def test_empty_database_and_bad_t_is_still_a_400(tmp_path):
    path = tmp_path / "empty.db"
    build_db(path, [])
    client = console_for(path)
    assert client.get("/threshold?t=7").status_code == 400
    assert client.get("/threshold?t=0.5").status_code == 200


# ---------- hostile ?version= ----------

HOSTILE_VERSIONS = [
    "", " ", "nb t1", "nb-t1 ", " nb-t1", "nb-t1\n", "nb-t1\r\nSet-Cookie: x=1", "nb-t1\x00", "\x00", "ⅷ", "٣", "ｎｂ",
    "nb‮1", "nb-t1'; DROP TABLE predictions_log; --", "x' OR '1'='1", "<script>alert(1)</script>",
    "\"><img src=x onerror=alert(1)>", "../../etc/passwd", "nb/t1", "nb\\t1", "nb:t1", "nb?t1", "nb#t1", "nb%t1",
    "a" * 101, "a" * 5000, "😀", "nb-t1,nb-old", "nb-t1;", "{{7*7}}", "${7*7}", "%s%s%s", "nb-t1 ",
]


@pytest.mark.parametrize("bad", HOSTILE_VERSIONS, ids=[f"v{i}" for i in range(len(HOSTILE_VERSIONS))])
def test_hostile_version_is_a_400_and_never_reflected(tmp_path, bad):
    path, client = make_client(tmp_path, HAND)
    before = snapshot(path)
    response = client.get("/threshold", query_string={"version": bad})
    body = without_csrf_token(response.get_data(as_text=True))
    assert response.status_code == 400
    assert "Traceback" not in body and "49" not in re.findall(r"\b49\b", body)
    if 3 < len(bad) < 100:
        assert bad not in body
    assert snapshot(path) == before                                               # nothing dropped or written


@pytest.mark.parametrize("good", ["a" * 100, "..", ".", "-", "_", "0", "nb-v1.2_rc-3", "NB-V1", "nb-v99"])
def test_unusual_but_valid_versions_give_the_empty_state_not_an_error(tmp_path, good):
    path, client = make_client(tmp_path, HAND)
    response = client.get("/threshold", query_string={"version": good, "t": "0.5"})
    assert response.status_code == 200
    assert "no scored transactions" in response.get_data(as_text=True)


def test_repeated_version_uses_one_value_and_never_500s(tmp_path):
    path, client = make_client(tmp_path, HAND)
    assert client.get(f"/threshold?version={VERSION}&version=<x>").status_code == 400
    assert client.get(f"/threshold?version=<x>&version={VERSION}").status_code == 400
    assert client.get(f"/threshold?version={VERSION}&version={VERSION}").status_code == 400


def test_a_hostile_version_stored_in_the_database_is_never_put_in_the_page(tmp_path):
    evil = tc.BAD
    path, client = make_client(tmp_path, [{"p": 0.9, "label": 1, "version": evil},
                                          {"p": 0.2, "label": 0, "version": evil}])
    response = client.get("/threshold")
    html = response.get_data(as_text=True)
    assert response.status_code == 200
    # a version outside the pattern is not used
    assert "<script>alert(1)</script>" not in html and "&lt;script" not in html
    assert "No predictions have been logged yet" in html


def test_a_stored_version_with_a_space_is_treated_as_no_predictions(tmp_path):
    path, client = make_client(tmp_path, HAND and [dict(r, version="nb v1") for r in HAND])
    html = client.get("/threshold").get_data(as_text=True)
    assert "No predictions have been logged yet" in html and "nb v1" not in html


# ---------- headers, static file, login ----------

def test_headers_on_the_threshold_page_and_on_its_errors(tmp_path):
    path, client = make_client(tmp_path, HAND)
    for url in ("/threshold", "/threshold?t=0.9", "/threshold?t=bad", "/threshold?version=%20",
                "/threshold?version=none"):
        response = client.get(url)
        csp = response.headers["Content-Security-Policy"]
        assert "script-src 'self'" in csp and "default-src 'none'" in csp
        assert "unsafe-inline" not in csp and "unsafe-eval" not in csp and "*" not in csp
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["X-Frame-Options"] == "DENY"
        assert response.headers["Referrer-Policy"] == "no-referrer"
        assert response.headers["Cache-Control"] == "no-store"
        assert response.content_type.startswith("text/html")


def test_headers_on_the_static_script(tmp_path):
    path, client = make_client(tmp_path, HAND)
    response = client.get("/static/slider.js")
    assert response.status_code == 200
    assert "javascript" in response.content_type
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert "script-src 'self'" in response.headers["Content-Security-Policy"]
    assert response.data == (CONSOLE / "static" / "slider.js").read_bytes()   # bytes: a Windows checkout may have CRLF


def test_static_is_open_without_login_but_threshold_redirects(tmp_path):
    path = tmp_path / "o.db"
    build_db(path, HAND)
    anon = make_console(path)
    assert anon.get("/static/slider.js").status_code == 200
    for url in ("/threshold", "/threshold?t=0.9", "/threshold?t=garbage", "/threshold?version=%00"):
        response = anon.get(url)
        assert response.status_code == 302 and response.headers["Location"].endswith("/login"), url
        assert response.get_data(as_text=True).count("Alerts") == 0
    anon.set_cookie("shubha_console", "not-a-real-session")
    assert anon.get("/threshold").status_code == 302


def test_logout_closes_the_threshold_page(tmp_path):
    path, client = make_client(tmp_path, HAND)
    html = client.get("/queue").get_data(as_text=True)
    csrf = re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)
    client.post("/logout", data={"csrf_token": csrf})
    assert client.get("/threshold").status_code == 302


def test_static_path_tricks_are_404(tmp_path):
    path, client = make_client(tmp_path, HAND)
    for url in ("/static/../app.py", "/static/%2e%2e/app.py", "/static/..%2fqueries.py", "/static/threshold.js",
                "/static/", "/static/../../../etc/passwd", "/static/%00slider.js"):
        assert client.get(url).status_code in (404, 308), url
        assert "import" not in client.get(url).get_data(as_text=True)
    assert client.post("/static/slider.js").status_code == 405


# ---------- the labels never reach the page ----------

def test_no_label_values_or_row_data_in_the_html(tmp_path):
    data = tie_rows(13, n=120)
    path, client = make_client(tmp_path, data)
    for url in ("/threshold", "/threshold?t=0.1", "/threshold?t=0.99"):
        html = client.get(url).get_data(as_text=True)
        low = html.lower()
        sparkless = re.sub(r'<figure class="spark">.*?</figure>', "", html, flags=re.S)   # bounded (60 bars): own test
        for word in ("is_fraud", "fraud_labels", "is_flagged", '"labels"', "data-", "json", "<td>c1</td>"):
            assert word not in low, word
        assert not re.search(r"\[\s*[01](\s*,\s*[01]){3,}\s*\]", html)           # no label list
        assert not re.search(r"\b[CD]\d+\b", html)                               # no account names
        assert not re.search(r"\b0[01]{20,}\b|\b[01]{40,}\b", html)              # no bit string
        assert "transaction_id" not in low and "prediction_id" not in low
        assert len(sparkless) < 8000                                             # size does not grow with the slice


def test_page_size_does_not_depend_on_the_number_of_rows(tmp_path):
    sizes = []
    for n in (50, 600):
        path, client = make_client(tmp_path, tie_rows(3, n=n), f"sz{n}.db")
        page = client.get("/threshold").get_data(as_text=True)
        sizes.append(len(re.sub(r'<figure class="spark">.*?</figure>', "", page, flags=re.S)))   # sparkline: own test
    assert abs(sizes[0] - sizes[1]) < 400


def test_permuting_labels_without_moving_any_count_gives_a_byte_identical_page(tmp_path):
    """The page reveals counts, never which row is fraud: swap two labels inside the same alert bucket."""
    base = [{"p": 0.6, "label": 1, "step": 1}, {"p": 0.65, "label": 0, "step": 2}, {"p": 0.2, "label": 0, "step": 3},
            {"p": 0.95, "label": 1, "step": 4}, {"p": 0.1, "label": 1, "step": 5}]
    swapped = [dict(r) for r in base]
    swapped[0]["label"], swapped[1]["label"] = 0, 1
    one, c1 = make_client(tmp_path, base, "one.db")
    two, c2 = make_client(tmp_path, swapped, "two.db")
    for t in ("0.5", "0.6", "0.0", "0.7"):
        assert stable(c1.get(f"/threshold?t={t}").get_data()) == stable(c2.get(f"/threshold?t={t}").get_data()), t
    assert stable(c1.get("/threshold?t=0.62").get_data()) != stable(c2.get("/threshold?t=0.62").get_data())


def test_label_flips_touch_only_the_threshold_page_not_the_queue_or_decisions(tmp_path):
    path, client = make_client(tmp_path, tie_rows(8, n=100))
    queue = client.get("/queue").get_data(as_text=True)
    before = client.get("/threshold").get_data(as_text=True)
    predictions = snapshot(path)["predictions_log"]
    sql(path, "UPDATE fraud_labels SET is_fraud = 1 - is_fraud")
    assert client.get("/queue").get_data(as_text=True) == queue
    assert client.get("/threshold").get_data(as_text=True) != before
    assert snapshot(path)["predictions_log"] == predictions


def test_queue_page_never_shows_the_threshold_counts(tmp_path):
    path, client = make_client(tmp_path, HAND)
    queue = text_of(client.get("/queue").get_data(as_text=True))
    for word in ("Precision", "Recall", "Fraud missed", "Real fraud among them"):
        assert word not in queue


def test_metrics_returns_plain_numbers_only(tmp_path):
    path = tmp_path / "m.db"
    build_db(path, HAND)
    found = metrics.counts(path, VERSION, [0.5, 0.9])
    flat = [found["rows"], found["fraud"], found["steps"], *found["stored"], *[v for pair in found["at"] for v in pair]]
    assert all(type(v) is int for v in flat)
    assert set(found) == {"rows", "fraud", "steps", "stored", "at"}


def test_metrics_connection_reads_only_the_two_allowed_label_columns(tmp_path):
    path = tmp_path / "a.db"
    build_db(path, HAND)
    with closing(metrics._connect(path)) as conn:
        assert conn.execute("SELECT transaction_id, is_fraud FROM fraud_labels").fetchall()
        for column in ("is_flagged_fraud", "*"):
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute(f"SELECT {column} FROM fraud_labels").fetchall()
        for statement in ("INSERT INTO fraud_labels (transaction_id, is_fraud) VALUES (999, 1)",
                          "UPDATE fraud_labels SET is_fraud = 1", "DELETE FROM predictions_log",
                          "DROP TABLE fraud_labels", "CREATE TABLE x (a)"):
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute(statement)


# ---------- the page without JavaScript ----------

def form_fields(html):
    form = re.search(r'<form id="threshold-form"[^>]*>(.*?)</form>', html, re.S)
    assert form
    tag = re.search(r'<form id="threshold-form"[^>]*>', html).group(0)
    inputs = re.findall(r"<input[^>]*>", form.group(1))
    return tag, inputs, form.group(1)


def test_form_works_without_javascript(tmp_path):
    path, client = make_client(tmp_path, HAND)
    html = client.get("/threshold?t=0.8").get_data(as_text=True)
    tag, inputs, inner = form_fields(html)
    assert 'method="get"' in tag and 'action="/threshold"' in tag
    assert re.search(r'<button type="submit">Show</button>', inner)
    range_input = next(i for i in inputs if 'type="range"' in i)
    assert 'name="t"' in range_input and 'min="0"' in range_input and 'max="1"' in range_input
    assert 'step="0.01"' in range_input and 'value="0.8"' in range_input
    hidden = next(i for i in inputs if 'type="hidden"' in i)
    assert f'name="version" value="{VERSION}"' in hidden
    assert "csrf_token" not in inner                                              # a GET form needs no token
    # what a browser sends for this form
    response = client.get("/threshold", query_string={"version": VERSION, "t": "0.8"})
    assert response.status_code == 200 and chosen(response.get_data(as_text=True))[:4] == ("3", "2", "1", "1")


def test_every_slider_position_the_browser_can_send_is_accepted(tmp_path):
    """A range input with step 0.01 sends values like 0.07 or 1; none may give a 400."""
    path, client = make_client(tmp_path, HAND)
    for k in range(101):
        value = ("%g" % (k / 100))
        assert client.get("/threshold", query_string={"version": VERSION, "t": value}).status_code == 200, value


def test_output_and_range_show_the_same_value_in_the_markup(tmp_path):
    path, client = make_client(tmp_path, HAND)
    for t in ("0", "0.07", "0.5", "1"):
        html = client.get(f"/threshold?t={t}").get_data(as_text=True)
        assert f'value="{t}"' in html
        assert f'<output id="t-out">{float(t):.2f}</output>' in html
        assert f"<h2>At {float(t):.2f}</h2>" in html


def test_inline_script_style_and_event_handler_free_markup(tmp_path):
    path, client = make_client(tmp_path, tie_rows(4, n=60))
    html = client.get("/threshold").get_data(as_text=True)
    assert re.findall(r"<script[^>]*>", html) == ['<script src="/static/slider.js">']
    assert "</script>" in html and not re.search(r"<script[^>]*>\s*\S", html.replace('<script src="/static/slider.js">',
        "", 1)
                                                  .split("</script>")[0])
    assert not re.search(r"<style|\sstyle=|\son[a-z]+=|javascript:|https?://", html, re.I)


def test_the_page_says_what_it_must_say_honestly(tmp_path):
    path, client = make_client(tmp_path, HAND)
    text = text_of(client.get("/threshold").get_data(as_text=True))
    for phrase in ("test set", "validation split", "synthetic", "6.2%", "explore, not to choose",
                   "always starts at 0.50", "not independent of the labels", "per client",
                   "cost-based"):
        assert phrase in text, phrase


# ---------- slider.js (needs node) ----------

NODE = shutil.which("node")
HARNESS = r"""
const fs = require('fs'), vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const scenario = JSON.parse(process.argv[3]);
const listeners = {};
const slider = {value: scenario.value, addEventListener(n, f) { listeners[n] = f; }};
const out = {textContent: 'unchanged'};
let submitted = 0;
const form = {elements: scenario.noSlider ? {} : {t: slider}, submit() { submitted++; }};
const doc = {getElementById(id) {
  if (id === 'threshold-form') return scenario.noForm ? null : form;
  if (id === 't-out') return scenario.noOutput ? null : out;
  return null; }};
const calls = [];
vm.runInNewContext(src, {document: doc});
const result = {registered: Object.keys(listeners).sort()};
if (listeners.input) { listeners.input(); result.afterInput = out.textContent; result.submittedAfterInput = submitted; }
if (listeners.change) { listeners.change(); result.submittedAfterChange = submitted; }
console.log(JSON.stringify(result));
"""


def run_slider(tmp_path, **scenario):
    harness = tmp_path / "harness.js"
    harness.write_text(HARNESS, encoding="utf-8")
    done = subprocess.run([NODE, str(harness), str(CONSOLE / "static" / "slider.js"), json.dumps(scenario)],
                          capture_output=True, text=True, timeout=30, cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
@pytest.mark.parametrize("value,shown", [("0.7", "0.70"), ("0", "0.00"), ("1", "1.00"), ("0.07", "0.07"),
                                         ("0.5", "0.50"), ("0.99", "0.99")])
def test_slider_mirrors_the_value_while_moving_and_submits_only_on_release(tmp_path, value, shown):
    result = run_slider(tmp_path, value=value)
    assert result["registered"] == ["change", "input"]
    assert result["afterInput"] == shown and result["submittedAfterInput"] == 0
    assert result["submittedAfterChange"] == 1


@pytest.mark.skipif(NODE is None, reason="node is not installed")
@pytest.mark.parametrize("missing", ["noForm", "noSlider", "noOutput"])
def test_slider_does_nothing_and_does_not_throw_when_the_page_parts_are_missing(tmp_path, missing):
    result = run_slider(tmp_path, value="0.5", **{missing: True})
    assert result["registered"] == []


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_slider_text_goes_into_textcontent_even_for_hostile_values(tmp_path):
    result = run_slider(tmp_path, value="<img src=x onerror=alert(1)>")
    assert result["afterInput"] == "NaN"                                         # Number() of text, written as text


def test_the_script_file_is_small_and_has_no_network_or_html_building():
    js = (CONSOLE / "static" / "slider.js").read_text("utf-8")
    assert len(js.splitlines()) < 30
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval", "Function(",
                   "setAttribute",
                   "fetch", "XMLHttpRequest", "WebSocket", "sendBeacon", "import(", "http://", "https://", "//cdn",
                   "localStorage", "sessionStorage", "document.cookie", "location", "window.open", "postMessage"):
        assert banned not in js, banned
