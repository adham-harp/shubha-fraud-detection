"""Tests for the dashboard page (FR6, route /dashboard), its label counts per type and its probability histogram.

Every number the page shows is compared with a reference worked out here in plain Python from the list of rows
that built the database (not with the same SQL). Everything lives in tmp_path; no test reads data/ or the real
experiment log.
"""
import html as htmllib
import json
import math
import random
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest

import tests.test_console as tc
from shubha.console import metrics, queries, results, settings
from shubha.console.app import create_console
from tests.test_console import KEY, PASSWORD, SECRET, build_db, login, make_console

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "src" / "shubha" / "console"
VERSION = "nb-t1"
TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]       # the order build_db creates them in
Z = 1.959963984540054


# ---------- helpers ----------

def valid_p(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1


def reference_slice(specs, version, last_step=250):
    """[(type, label, p_raw)] of the slice, worked out from the specs: the latest prediction of each stored
    transaction of this version, console range only (the same rule as the page, written independently)."""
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
        latest[this] = spec                       # a later prediction replaces an earlier one
    return [(info[t].get("type", "TRANSFER"), info[t].get("label", 1), spec.get("p_raw", spec.get("p", 0.9)))
            for t, spec in sorted(latest.items()) if info[t].get("step", 1) <= last_step and info[t].get("step",
            1) >= 1]


def reference_histogram(specs, version=VERSION):
    counts = [0] * 20
    for _, _, p in reference_slice(specs, version):
        if valid_p(p):
            counts[min(math.floor(p * 20), 19)] += 1
    return counts


def wilson(k, n):
    p = k / n
    den = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / den
    spread = Z / den * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return max(0.0, centre - spread), min(1.0, centre + spread)


def reference_types(specs, version=VERSION):
    out = {}
    for type_name, label, _ in reference_slice(specs, version):
        rows, fraud = out.get(type_name, (0, 0))
        out[type_name] = (rows + 1, fraud + (1 if label == 1 else 0))
    return out


def make_specs(seed, n=300):
    """Random rows: all types, steps beyond 250, ties, duplicates, typed predictions and another version."""
    rnd = random.Random(seed)
    specs = []
    for i in range(n):
        label = 1 if rnd.random() < 0.2 else 0
        specs.append({"type": rnd.choice(TYPES), "step": rnd.choice([1, 2, 100, 249, 250, 251, 300, 743]),
                      "label": label, "p": rnd.choice([0.0, 0.05, 0.1, 0.5, 0.97, 1.0, rnd.random(), rnd.random()]),
                      "version": rnd.choice([VERSION, VERSION, VERSION, "nb-other"])})
        if i and rnd.random() < 0.15:               # a second prediction for an earlier transaction
            specs.append({"transaction_id": None, "tid_of": rnd.randint(1, sum(1 for s in specs
                if s.get("transaction_id", True) is not None)),
                          "p": rnd.random(), "version": rnd.choice([VERSION, "nb-other"])})
        if rnd.random() < 0.05:                     # a typed prediction (no transaction)
            specs.append({"transaction_id": None, "p": 0.99})
    return specs


LEGACY_CAPTIONS = ("Fraud rate by transaction type", "Logged fraud probabilities", "Naive Bayes nb-v3 against",
                   "The same systems on all steps")


def all_tables(page):
    """Every <table> of the page as (caption, rows of cell texts), in page order."""
    found = []
    for table in re.findall(r"<table>(.*?)</table>", page, re.S):
        rows = []
        for row in re.findall(r"<tr>(.*?)</tr>", table, re.S):
            rows.append([htmllib.unescape(re.sub(r"<[^>]+>", "", c)).strip()
                         for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)])
        caption = re.search(r"<caption>(.*?)</caption>", table, re.S)
        found.append((htmllib.unescape(caption.group(1)) if caption else "", rows))
    return found


def tables(page):
    """The tables that the page had before the analysis redesign, in their old order (types, probabilities, final
    results, all-steps results), picked by caption. The new tables (funnel, per step) are tested in
    test_console_performance.py."""
    found = all_tables(page)
    return [next(rows for caption, rows in found if caption.startswith(prefix))
            for prefix in LEGACY_CAPTIONS if any(c.startswith(prefix) for c, _ in found)]


def text_of(page):
    return htmllib.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", page)))


def run_line(range_name, tp, fp, fn, tn, *, rules=(0.14, 0.99, 0.25), when="2026-12-06T10:28:12+00:00",
             name="final-test-nb-v3", **extra):
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    record = {"time": when, "name": name, "model_version": "nb-v3", "params": {"range": range_name},
              "metrics": {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "precision": precision, "recall": recall, "f1": f1,
                          "rules_only": {"precision": rules[0], "recall": rules[1], "f1": rules[2]}}}
    record.update(extra)
    return json.dumps(record)


GOOD_RUNS = "\n".join([
    run_line("all steps (1-743)", 1596, 0, 47, 1270881, when="2026-12-06T10:28:06+00:00"),
    run_line("held-out (251-743)", 1046, 0, 31, 621544),
])


@pytest.fixture
def runs(tmp_path):
    path = tmp_path / "runs.jsonl"
    path.write_text(GOOD_RUNS + "\n", encoding="utf-8")
    return path


def open_page(db, runs_log, path=f"/dashboard?version={VERSION}"):
    client = make_console(db, runs_log=runs_log)
    login(client)
    return client, client.get(path)


@pytest.fixture
def data_db(tmp_path):
    specs = make_specs(7)
    path = tmp_path / "d.db"
    build_db(path, specs)
    return path, specs


# ---------- chart 1: metrics.type_counts ----------

@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_type_counts_equal_an_independent_reference(tmp_path, seed):
    specs = make_specs(seed)
    build_db(tmp_path / "t.db", specs)
    for version in (VERSION, "nb-other"):
        found = metrics.type_counts(tmp_path / "t.db", version)
        assert {t["type"]: (t["rows"], t["fraud"]) for t in found["types"]} == reference_types(specs, version)
        assert [t["rows"] for t in found["types"]] == sorted((t["rows"] for t in found["types"]), reverse=True)
        assert found["more"] is False


def test_steps_above_250_are_never_counted(tmp_path):
    specs = [{"step": 250, "type": "TRANSFER", "label": 1}, {"step": 251, "type": "TRANSFER", "label": 1},
             {"step": 743, "type": "CASH_OUT", "label": 1}, {"step": 250, "type": "CASH_OUT", "label": 0}]
    build_db(tmp_path / "s.db", specs)
    found = metrics.type_counts(tmp_path / "s.db", VERSION)
    assert {t["type"]: (t["rows"], t["fraud"]) for t in found["types"]} == {"TRANSFER": (1, 1), "CASH_OUT": (1, 0)}


def test_type_counts_empty_database_unknown_version_and_no_predictions(tmp_path):
    build_db(tmp_path / "e.db", [])
    assert metrics.type_counts(tmp_path / "e.db", VERSION) == {"types": [], "more": False}
    build_db(tmp_path / "v.db", [{"type": "TRANSFER"}])
    assert metrics.type_counts(tmp_path / "v.db", "nb-missing")["types"] == []


def test_single_type_and_zero_fraud(tmp_path):
    build_db(tmp_path / "z.db", [{"type": "PAYMENT", "label": 0}] * 3)
    assert metrics.type_counts(tmp_path / "z.db", VERSION)["types"] == [{"type": "PAYMENT", "rows": 3, "fraud": 0}]


def test_a_transaction_scored_twice_counts_once_and_typed_predictions_not_at_all(tmp_path):
    specs = [{"type": "TRANSFER", "label": 1, "p": 0.2}, {"transaction_id": None, "tid_of": 1, "p": 0.9},
             {"transaction_id": None, "p": 0.99}]
    build_db(tmp_path / "d.db", specs)
    assert metrics.type_counts(tmp_path / "d.db", VERSION)["types"] == [{"type": "TRANSFER", "rows": 1, "fraud": 1}]


def test_more_than_the_maximum_number_of_types_is_flagged(tmp_path):
    path = tmp_path / "m.db"
    build_db(path, [{"type": "TRANSFER"}] * 3)
    with closing(sqlite3.connect(path)) as conn:
        for n in range(metrics.MAX_TYPES + 5):
            conn.execute("INSERT INTO transaction_types (type_name) VALUES (?)", (f"X{n}",))
        for n in range(metrics.MAX_TYPES + 5):
            conn.execute("INSERT INTO transactions (step, type_id, amount, sender_id, receiver_id, old_balance_orig, "
                         "new_balance_orig, old_balance_dest, new_balance_dest) VALUES (1, ?, 1, 1, 1, 0, 0, 0, 0)",
                         (6 + n,))
            tid = conn.execute("SELECT MAX(transaction_id) FROM transactions").fetchone()[0]
            conn.execute("INSERT INTO fraud_labels (transaction_id, is_fraud) VALUES (?, 0)", (tid,))
            conn.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, "
                         "verdict) VALUES (?, 'f', ?, 0.1, 'NOT_FRAUD')", (tid, VERSION))
        conn.commit()
    found = metrics.type_counts(path, VERSION)
    assert (len(found["types"]) == metrics.MAX_TYPES and found["more"] is True
            and found["types"][0]["type"] == "TRANSFER")


def test_a_hostile_type_name_comes_back_as_plain_text(tmp_path):
    path = tmp_path / "h.db"
    build_db(path, [{"type": "TRANSFER"}])
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE transaction_types SET type_name = ? WHERE type_name = 'TRANSFER'", ('"><svg onload=x>',))
        conn.commit()
    assert metrics.type_counts(path, VERSION)["types"][0]["type"] == '"><svg onload=x>'


# ---------- the label connection of metrics.py ----------

def test_is_flagged_fraud_and_other_label_columns_are_still_denied_on_the_metrics_connection(tmp_path):
    build_db(tmp_path / "a.db", [{"type": "TRANSFER"}])
    with closing(metrics._connect(tmp_path / "a.db")) as conn:
        assert conn.execute("SELECT COUNT(is_fraud) FROM fraud_labels").fetchone()[0] == 1
        for column in ("is_flagged_fraud", "*"):
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute(f"SELECT {column} FROM fraud_labels").fetchall()
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("SELECT type_id, is_flagged_fraud FROM transactions t JOIN fraud_labels f "
                         "ON f.transaction_id = t.transaction_id").fetchall()
        for statement in ("UPDATE fraud_labels SET is_fraud = 0", "DELETE FROM predictions_log"):
            with pytest.raises(sqlite3.OperationalError):
                conn.execute(statement)


def test_the_type_query_reads_only_the_two_allowed_label_columns(tmp_path, monkeypatch):
    build_db(tmp_path / "r.db", [{"type": "TRANSFER"}] * 2)
    seen = set()
    real = metrics._label_authorizer

    def spy(action, arg1, arg2, db_name, source):
        if action == sqlite3.SQLITE_READ and arg1 == "fraud_labels":
            seen.add(arg2)
        return real(action, arg1, arg2, db_name, source)

    monkeypatch.setattr(metrics, "_label_authorizer", spy)
    metrics.type_counts(tmp_path / "r.db", VERSION)
    assert seen and seen <= set(metrics.ALLOWED_LABEL_COLUMNS)


# ---------- chart 2: queries.probability_histogram ----------

@pytest.mark.parametrize("seed", [11, 12, 13, 14, 15])
def test_histogram_equals_an_independent_reference(tmp_path, seed):
    specs = make_specs(seed)
    build_db(tmp_path / "h.db", specs)
    for version in (VERSION, "nb-other"):
        assert queries.probability_histogram(tmp_path / "h.db", version, 1, 250) == reference_histogram(specs, version)


@pytest.mark.parametrize("p, bin_number", [(0.0, 0), (0.04999, 0), (0.05, 1), (0.5, 10), (0.949, 18), (0.95, 19),
                                           (0.975, 19), (0.99999, 19), (1.0, 19), (1, 19), (0, 0)])
def test_bin_edges(tmp_path, p, bin_number):
    build_db(tmp_path / "b.db", [{"p": p}])
    counts = queries.probability_histogram(tmp_path / "b.db", VERSION, 1, 250)
    assert counts[bin_number] == 1 and sum(counts) == 1


def test_histogram_steps_250_251_and_743(tmp_path):
    build_db(tmp_path / "s.db", [{"step": 250, "p": 0.1}, {"step": 251, "p": 0.1}, {"step": 743, "p": 0.1},
                                 {"step": 1, "p": 0.9}])
    counts = queries.probability_histogram(tmp_path / "s.db", VERSION, 1, 250)
    assert counts[2] == 1 and counts[18] == 1 and sum(counts) == 2


def test_histogram_empty_cases(tmp_path):
    build_db(tmp_path / "e.db", [])
    assert queries.probability_histogram(tmp_path / "e.db", VERSION, 1, 250) == [0] * 20
    build_db(tmp_path / "v.db", [{"p": 0.5}])
    assert queries.probability_histogram(tmp_path / "v.db", "nb-missing", 1, 250) == [0] * 20


@pytest.fixture
def loose_schema(tmp_path, monkeypatch):
    """The schema without the CHECK on the probability and the NOT NULL on the step, to be able to damage cells."""
    text = tc.SCHEMA.read_text(encoding="utf-8")
    assert "CHECK (fraud_probability BETWEEN 0 AND 1)" in text and "step             INTEGER NOT NULL," in text
    path = tmp_path / "loose.sql"
    path.write_text(text.replace("CHECK (fraud_probability BETWEEN 0 AND 1)", "")
                    .replace("step             INTEGER NOT NULL,", "step INTEGER,"), encoding="utf-8")
    monkeypatch.setattr(tc, "SCHEMA", path)


def damage(path, prediction_id, value):
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE predictions_log SET fraud_probability = ? WHERE prediction_id = ?", (value, prediction_id))
        conn.commit()


def test_damaged_probability_cells_are_not_counted(loose_schema, tmp_path):
    path = tmp_path / "c.db"
    build_db(path, [{"p": 0.5}] * 9)
    for prediction_id, value in ((1, "0.5x"), (2, "abc"), (3, 1.5), (4, -0.1), (5, "nan"), (6, b"\x00"), (7, 2), (8,
        "")):
        damage(path, prediction_id, value)
    counts = queries.probability_histogram(path, VERSION, 1, 250)
    assert sum(counts) == 1 and counts[10] == 1                       # only the untouched row 9


def test_a_null_or_text_step_is_not_in_the_console_range(loose_schema, tmp_path):
    path = tmp_path / "n.db"
    build_db(path, [{"p": 0.5}] * 4)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE transactions SET step = NULL WHERE transaction_id = 1")
        conn.execute("UPDATE transactions SET step = 'abc' WHERE transaction_id = 2")
        conn.execute("UPDATE transactions SET step = 0 WHERE transaction_id = 3")
        conn.commit()
    assert sum(queries.probability_histogram(path, VERSION, 1, 250)) == 1
    assert sum(t["rows"] for t in metrics.type_counts(path, VERSION)["types"]) == 1


def test_typed_predictions_and_a_transaction_scored_twice(tmp_path):
    specs = [{"p": 0.1}, {"transaction_id": None, "tid_of": 1, "p": 0.9}, {"transaction_id": None, "p": 0.5},
             {"p": 0.5}]
    build_db(tmp_path / "d.db", specs)
    counts = queries.probability_histogram(tmp_path / "d.db", VERSION, 1, 250)
    assert counts[18] == 1 and counts[10] == 1 and counts[2] == 0 and sum(counts) == 2


def test_the_histogram_code_cannot_read_the_label_table(tmp_path, monkeypatch):
    specs = make_specs(21, 80)
    build_db(tmp_path / "l.db", specs)
    reads = []

    real_connect = queries.connect

    def watching(path):
        conn = real_connect(path)
        inner = conn  # the real connection keeps the denying authorizer; add a second look at what was asked

        def spy(action, arg1, arg2, db_name, source):
            if action == sqlite3.SQLITE_READ:
                reads.append(arg1)
            return queries._deny_label_reads(action, arg1, arg2, db_name, source)
        inner.set_authorizer(spy)
        return inner

    monkeypatch.setattr(queries, "connect", watching)
    assert queries.probability_histogram(tmp_path / "l.db", VERSION, 1, 250) == reference_histogram(specs)
    assert reads and "fraud_labels" not in reads
    with closing(queries.connect(tmp_path / "l.db")) as conn:       # and the real connection refuses it
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("SELECT is_fraud FROM fraud_labels").fetchall()
    assert "fraud_labels" not in queries.HISTOGRAM_SQL and "is_fraud" not in queries.HISTOGRAM_SQL


def test_the_histogram_does_not_change_when_the_labels_change(tmp_path):
    specs = make_specs(22, 120)
    build_db(tmp_path / "l.db", specs)
    before = queries.probability_histogram(tmp_path / "l.db", VERSION, 1, 250)
    with closing(sqlite3.connect(tmp_path / "l.db")) as conn:
        conn.execute("UPDATE fraud_labels SET is_fraud = 1 - is_fraud")
        conn.commit()
    assert queries.probability_histogram(tmp_path / "l.db", VERSION, 1, 250) == before


def test_the_bins_are_counted_in_sql_not_in_python():
    assert "GROUP BY bin" in queries.HISTOGRAM_SQL and "COUNT(*)" in queries.HISTOGRAM_SQL
    body = (CONSOLE / "queries.py").read_text(encoding="utf-8").split("def probability_histogram")[1]
    assert "fetchall" in body and "math" not in body and "floor" not in body       # Python only copies 20 numbers


# ---------- results.py ----------

def write(tmp_path, text, name="runs.jsonl"):
    path = tmp_path / name
    path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    return path


def test_results_read_the_logged_numbers(runs):
    found = results.load_final_results(runs)
    assert found["date"] == "2026-12-06" and found["main"]["range"] == "held-out (251-743)"
    assert found["main"]["positives"] == 1077 and found["all"]["positives"] == 1643
    never, rules, nb = found["main"]["systems"]
    assert never == {"key": "never", "name": "Never fraud", "precision": None, "recall": 0.0, "f1": 0.0}
    assert (rules["precision"], rules["recall"], rules["f1"]) == (0.14, 0.99, 0.25)
    assert nb["name"] == "Naive Bayes nb-v3" and nb["precision"] == 1.0 and nb["recall"] == pytest.approx(1046 / 1077)
    assert nb["f1"] == pytest.approx(2 * 1046 / (2 * 1046 + 31))


def test_never_fraud_with_no_fraud_cases_is_undefined(tmp_path):
    path = write(tmp_path, run_line("held-out (251-743)", 0, 0, 0, 10))
    never = results.load_final_results(path)["main"]["systems"][0]
    assert never["precision"] is None and never["recall"] is None and never["f1"] is None


@pytest.mark.parametrize("content", [b"", b"\n\n", b"not json\n{broken", b"\xff\xfe\x00garbage",
                                     b"[1,2,3]\n42\nnull\n\"x\"",
                                     b"{" * 5000, b"[" * 100000])
def test_unusable_files_give_no_result(tmp_path, content):
    assert results.load_final_results(write(tmp_path, content)) is None


def test_missing_file_and_a_folder_give_no_result(tmp_path):
    assert results.load_final_results(tmp_path / "nope.jsonl") is None
    assert results.load_final_results(tmp_path) is None
    assert results.load_final_results("") is None and results.load_final_results(None) is None


@pytest.mark.parametrize("change", [
    lambda r: r.update(name="final-test-nb-v2"),
    lambda r: r["params"].update(range="held-out (1-250)"),
    lambda r: r["params"].update(range=None),
    lambda r: r.update(params="x"),
    lambda r: r.update(metrics=None),
    lambda r: r.update(time="yesterday"),
    lambda r: r.update(time=5),
    lambda r: r["metrics"].update(precision=1.2),
    lambda r: r["metrics"].update(recall=-0.1),
    lambda r: r["metrics"].update(f1=True),
    lambda r: r["metrics"].update(f1="0.5"),
    lambda r: r["metrics"].pop("recall"),
    lambda r: r["metrics"]["rules_only"].update(precision=7),
    lambda r: r["metrics"].update(rules_only=None),
    lambda r: r["metrics"].update(tp=-1),
    lambda r: r["metrics"].update(fn=1.5),
    lambda r: r["metrics"].update(tp=True),
    lambda r: r["metrics"].update(fn=10**30),
])
def test_a_damaged_held_out_run_gives_no_result(tmp_path, change):
    record = json.loads(run_line("held-out (251-743)", 10, 1, 2, 100))
    change(record)
    assert results.load_final_results(write(tmp_path, json.dumps(record))) is None


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_nan_and_infinity_are_refused(tmp_path, token):
    line = re.sub(r'"f1": [0-9.]+', f'"f1": {token}', run_line("held-out (251-743)", 10, 1, 2, 100), count=1)
    assert token in line
    assert results.load_final_results(write(tmp_path, line)) is None


def test_a_bad_line_does_not_hide_a_good_one(tmp_path):
    text = "garbage\n" + run_line("held-out (251-743)", 10, 0, 2, 100) + "\n{\"name\": \"final-test-nb-v3\"\n"
    assert results.load_final_results(write(tmp_path, text))["main"]["positives"] == 12


def test_only_the_all_steps_run_is_not_enough(tmp_path):
    assert results.load_final_results(write(tmp_path, run_line("all steps (1-743)", 10, 0, 2, 100))) is None


def test_the_newest_duplicate_wins_whatever_its_place_in_the_file(tmp_path):
    old = run_line("held-out (251-743)", 10, 5, 2, 100, when="2026-12-01T08:00:00+00:00")
    new = run_line("held-out (251-743)", 20, 0, 2, 100, when="2026-12-09T08:00:00+00:00")
    for text in (old + "\n" + new, new + "\n" + old):
        found = results.load_final_results(write(tmp_path, text))
        assert found["date"] == "2026-12-09" and found["main"]["positives"] == 22
    mixed = run_line("held-out (251-743)", 30, 0, 2, 100, when="2026-12-10T08:00:00")      # no time zone: read as UTC
    assert results.load_final_results(write(tmp_path, new + "\n" + mixed))["main"]["positives"] == 32


def test_a_file_that_is_too_big_is_ignored(tmp_path, monkeypatch):
    path = write(tmp_path, GOOD_RUNS)
    monkeypatch.setattr(results, "MAX_FILE_BYTES", 10)
    assert results.load_final_results(path) is None


# ---------- the page ----------

def test_the_dashboard_needs_login(data_db, runs):
    client = make_console(data_db[0], runs_log=runs)
    response = client.get("/dashboard")
    assert response.status_code == 302 and response.headers["Location"].endswith("/login")


def test_the_queue_stays_the_home_page_and_the_nav_marks_the_current_page(data_db, runs):
    client = make_console(data_db[0], runs_log=runs)
    response = login(client)
    assert response.headers["Location"].endswith("/overview")
    page = client.get("/dashboard").get_data(as_text=True)
    assert re.search(r'<a href="/dashboard" aria-current="page"><svg\b.*?</svg><span>Performance</span></a>',
                     page, re.S)
    assert page.count("aria-current") == 1
    assert re.search(r'<a href="/queue"><svg\b.*?</svg><span>Alerts</span></a>', page, re.S)
    queue = client.get("/queue").get_data(as_text=True)
    assert re.search(r'<a href="/queue" aria-current="page"><svg\b.*?</svg><span>Alerts</span></a>',
                     queue, re.S) and "/dashboard\" aria-current" not in queue
    assert client.get("/").headers["Location"].endswith("/overview")


def test_the_label_note_and_the_honesty_texts_are_on_the_page(data_db, runs):
    _, response = open_page(*[data_db[0], runs])
    text = text_of(response.get_data(as_text=True))
    assert "This page shows label counts: decisions you make after reading it are not independent of the labels" in text
    assert "Logged on 2026-12-06, not recomputed by this page" in text
    assert "synthetic" in text and "scored three times" in text
    assert "after the nb-v1 test results were known" in text and "not fully untouched for nb-v3" in text
    assert "precision of 100% on synthetic data does not mean the system is perfect" in text


def test_the_note_is_there_even_without_data(tmp_path):
    build_db(tmp_path / "e.db", [])
    _, response = open_page(tmp_path / "e.db", tmp_path / "missing.jsonl")
    assert ("This page shows label counts: decisions you make after reading it"
            in text_of(response.get_data(as_text=True)))


@pytest.mark.parametrize("seed", [31, 32, 33])
def test_chart_one_and_two_tables_equal_the_reference(tmp_path, runs, seed):
    specs = make_specs(seed)
    build_db(tmp_path / "p.db", specs)
    _, response = open_page(tmp_path / "p.db", runs)
    page = response.get_data(as_text=True)
    assert response.status_code == 200
    by_type, histogram, final, _ = tables(page)
    expected = reference_types(specs)
    assert {row[0] for row in by_type[1:]} == set(expected)
    for name, rows, fraud, rate, interval in by_type[1:]:
        n, k = expected[name]
        low, high = wilson(k, n)
        assert (int(rows), int(fraud)) == (n, k)
        assert rate == f"{k / n * 100:.2f}%" and interval == f"{low * 100:.2f}% to {high * 100:.2f}%"
    assert [int(row[1]) for row in histogram[1:]] == reference_histogram(specs)
    assert sum(int(row[1]) for row in histogram[1:]) == sum(reference_histogram(specs))


def test_chart_three_equals_the_logged_numbers(data_db, runs):
    _, response = open_page(data_db[0], runs)
    _, _, final, other = tables(response.get_data(as_text=True))
    nb_p, nb_r, nb_f = 1.0, 1046 / 1077, 2 * 1046 / (2 * 1046 + 31)
    assert final[1:] == [["Never fraud", "n/a", "0.0%", "0.0%"],
                         ["Rules only", "14.0%", "99.0%", "25.0%"],
                         ["Naive Bayes nb-v3", f"{nb_p * 100:.1f}%", f"{nb_r * 100:.1f}%", f"{nb_f * 100:.1f}%"]]
    assert other[0][0] == "System" and other[1][0] == "Never fraud" and other[1][1] == "n/a"
    page = text_of(response.get_data(as_text=True))
    assert "1077 fraud cases" in page and "1643 fraud cases" in page


def test_steps_above_250_never_show_up_in_any_chart(tmp_path, runs):
    specs = [{"step": 250, "type": "TRANSFER", "label": 1, "p": 0.9}, {"step": 251, "type": "CASH_OUT", "label": 1,
        "p": 0.9},
             {"step": 743, "type": "CASH_OUT", "label": 1, "p": 0.1}]
    build_db(tmp_path / "x.db", specs)
    _, response = open_page(tmp_path / "x.db", runs)
    page = response.get_data(as_text=True)
    by_type, histogram, _, _ = tables(page)
    assert [row[0] for row in by_type[1:]] == ["TRANSFER"] and by_type[1][1] == "1"
    assert sum(int(row[1]) for row in histogram[1:]) == 1 and "CASH_OUT" not in page


def test_empty_database_gives_friendly_empty_states(tmp_path, runs):
    build_db(tmp_path / "e.db", [])
    _, response = open_page(tmp_path / "e.db", runs, "/dashboard")
    page = response.get_data(as_text=True)
    assert response.status_code == 200 and "No predictions have been logged yet" in page
    assert "<svg" in page and page.count('<svg class="chart"') == 1   # only chart 3 (it does not need predictions)


def test_version_without_rows_and_unknown_version(tmp_path, runs):
    build_db(tmp_path / "v.db", [{"type": "TRANSFER", "step": 251}])
    client, response = open_page(tmp_path / "v.db", runs)
    text = text_of(response.get_data(as_text=True))
    assert response.status_code == 200 and f"Model version {VERSION} has no scored transactions" in text
    assert f"Model version {VERSION} has no logged probabilities" in text
    other = client.get("/dashboard?version=nb-nothing")
    assert (other.status_code == 200
            and "Model version nb-nothing has no scored" in text_of(other.get_data(as_text=True)))


def test_version_parameter_handling(data_db, runs):
    client = make_console(data_db[0], runs_log=runs)
    login(client)
    newest = queries.latest_version(data_db[0])            # the default is the version of the newest prediction
    assert f"model version: {newest}" in text_of(client.get("/dashboard").get_data(as_text=True)) or \
        f"version: {newest}" in text_of(client.get("/dashboard").get_data(as_text=True))
    assert client.get("/dashboard?version=nb-other").status_code == 200
    assert client.get("/dashboard?version=nb-t1&version=nb-other").status_code == 400
    for bad in ("a b", "x" * 101, "<script>", "", "%00", "nb/v1"):
        assert client.get("/dashboard", query_string={"version": bad}).status_code == 400


def test_other_version_gives_other_numbers(data_db, runs):
    specs = data_db[1]
    client, _ = open_page(data_db[0], runs)
    page = client.get("/dashboard?version=nb-other").get_data(as_text=True)
    _, histogram, _, _ = tables(page)
    assert [int(row[1]) for row in histogram[1:]] == reference_histogram(specs, "nb-other")


def test_single_type_and_zero_fraud_show_zero_with_its_interval(tmp_path, runs):
    build_db(tmp_path / "z.db", [{"type": "PAYMENT", "label": 0, "p": 0.1}] * 5)
    _, response = open_page(tmp_path / "z.db", runs)
    by_type = tables(response.get_data(as_text=True))[0]
    low, high = wilson(0, 5)
    assert by_type[1:] == [["PAYMENT", "5", "0", "0.00%", f"{low * 100:.2f}% to {high * 100:.2f}%"]]


def test_a_type_with_no_row_is_not_listed_and_the_real_fraud_types_come_from_the_data(tmp_path, runs):
    build_db(tmp_path / "t.db", [{"type": "DEBIT", "label": 1}, {"type": "CASH_IN", "label": 1}, {"type": "DEBIT",
        "label": 0}])
    page = open_page(tmp_path / "t.db", runs)[1].get_data(as_text=True)
    names = [row[0] for row in tables(page)[0][1:]]
    assert names == ["DEBIT", "CASH_IN"] and "TRANSFER" not in page and "PAYMENT" not in page
    assert dict((r[0], r[2]) for r in tables(page)[0][1:]) == {"DEBIT": "1", "CASH_IN": "1"}


def test_damaged_cells_do_not_break_the_page(loose_schema, tmp_path, runs):
    path = tmp_path / "c.db"
    build_db(path, [{"p": 0.5, "type": "TRANSFER"}] * 8)
    for prediction_id, value in ((1, "abc"), (2, 1.5), (3, -2), (4, "inf"), (5, "0.5x")):
        damage(path, prediction_id, value)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE transactions SET step = NULL WHERE transaction_id = 6")
        conn.commit()
    _, response = open_page(path, runs)
    page = response.get_data(as_text=True)
    assert response.status_code == 200
    _, histogram, _, _ = tables(page)
    assert sum(int(row[1]) for row in histogram[1:]) == 2               # only rows 7 and 8 have a good cell
    assert not re.search(r"\b(nan|inf)\b", page, re.I)


def test_hostile_type_names_are_escaped_and_nothing_is_executable(tmp_path, runs):
    hostile = {"PAYMENT": "<script>alert(1)</script>", "TRANSFER": '"><svg onload=x>', "CASH_OUT": "x" * 200,
               "CASH_IN": "A&B 'q'"}
    path = tmp_path / "h.db"
    build_db(path, [{"type": name, "label": n % 2} for n, name in enumerate(list(hostile) * 2)])
    with closing(sqlite3.connect(path)) as conn:
        for old, new in hostile.items():
            conn.execute("UPDATE transaction_types SET type_name = ? WHERE type_name = ?", (new, old))
        conn.commit()
    _, response = open_page(path, runs)
    page = response.get_data(as_text=True)
    assert response.status_code == 200
    assert "<script" not in page and "<svg onload" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page and "&#34;&gt;&lt;svg onload=x&gt;" in page
    assert len(re.findall(r'<svg class="chart"', page)) == 5
    labels = re.findall(r'<text class="label"[^>]*>([^<]*)</text>', page)
    assert labels and all(len(htmllib.unescape(label)) <= 24 for label in labels)
    assert "x" * 200 in [row[0] for row in tables(page)[0]]                          # the table keeps the full name
    assert not re.search(r"<[a-zA-Z][^>]*\son[a-z]+=", page)                  # no tag has an event attribute


def test_the_page_has_no_inline_script_or_style_or_external_address(data_db, runs):
    page = open_page(data_db[0], runs)[1].get_data(as_text=True)
    assert not re.search(r"<script|<style|\sstyle=|\son[a-z]+=|https?://|javascript:", page, re.I)
    for path in (CONSOLE / "templates").glob("dashboard.html"):
        assert not re.search(r"<script|<style|\sstyle=|\son[a-z]+=|https?://|\|\s*safe|Markup",
                             path.read_text(encoding="utf-8"))
    assert "Markup" not in (CONSOLE / "dashboard.py").read_text(encoding="utf-8")


def test_headers_of_the_dashboard(data_db, runs):
    response = open_page(data_db[0], runs)[1]
    assert response.headers["Content-Security-Policy"].startswith("default-src 'none'; script-src 'self'")
    assert response.headers["Cache-Control"] == "no-store"


def numbers_in_svg(page):
    values = []
    for svg in re.findall(r"<svg.*?</svg>", page, re.S):
        for name, value in re.findall(r'\s(x|y|x1|x2|y1|y2|width|height)="([^"]*)"', svg):
            values.append((name, value))
    return values


def test_every_number_in_the_drawings_is_finite_and_bars_stay_inside(data_db, runs):
    page = open_page(data_db[0], runs)[1].get_data(as_text=True)
    values = numbers_in_svg(page)
    assert values
    for name, value in values:
        number = float(value)                         # raises for text like 'nan' that is not a number
        assert math.isfinite(number) and number >= 0, (name, value)
    for svg in re.findall(r"<svg.*?</svg>", page, re.S):
        width, height = (float(v) for v in re.search(r'viewBox="0 0 (\S+) (\S+)"', svg).groups())
        for tag in re.findall(r"<rect[^>]*>", svg):
            x, y, w, h = (float(re.search(rf'\s{k}="([^"]*)"', tag).group(1)) for k in ("x", "y", "width", "height"))
            assert x + w <= width + 0.2 and y + h <= height + 0.2


def test_no_rate_above_100_percent_is_drawn_or_listed(tmp_path, runs):
    # every row is fraud: 100%, interval to 1
    build_db(tmp_path / "r.db", [{"type": "TRANSFER", "label": 1}] * 4)
    page = open_page(tmp_path / "r.db", runs)[1].get_data(as_text=True)
    row = tables(page)[0][1]
    assert row[3] == "100.00%" and row[4].endswith("to 100.00%")
    assert not re.search(r"(?<![\d.])(10[1-9]|1[1-9]\d|[2-9]\d\d)\.\d+%", " ".join(c for r in tables(page)[0]
        for c in r))
    dot = re.search(r'<circle class="dot s1" cx="([^"]*)"', page)
    assert 0 <= float(dot.group(1)) - 140 <= metrics_axis_width()
    whisker = re.search(r'<line class="whisker" x1="([^"]*)" x2="([^"]*)"', page)
    assert float(whisker.group(2)) - 140 <= metrics_axis_width()


def metrics_axis_width():
    from shubha.console import dashboard
    return dashboard.RATE_WIDTH


def test_the_charts_have_aria_labels_and_a_table_each(data_db, runs):
    page = open_page(data_db[0], runs)[1].get_data(as_text=True)
    page = re.sub(r'<figure class="spark">.*?</figure>', "", page, flags=re.S)  # the sparkline is no chart
    assert page.count('role="img"') == 5 and page.count("<table>") == 6
    for n in (1, 2, 3, 4, 5):
        assert (f'aria-labelledby="c{n}-title c{n}-desc"' in page and f'id="c{n}-title"' in page
                and f'id="c{n}-desc"' in page)
    assert page.count("<caption>") == 6


# ---------- the experiment log through the page ----------

@pytest.mark.parametrize("content", [None, b"", b"garbage\n{", GOOD_RUNS.replace("held-out", "held-in").encode(),
                                     run_line("held-out (251-743)", 10, 0, 2, 100).replace('"f1": 0.9090909090909091',
                                     '"f1": NaN').encode(),
                                     run_line("held-out (251-743)", 10, 0, 2, 100).replace(
                                         '"recall": 0.8333333333333334', '"recall": Infinity').encode(),
                                     b"\xff\xfe"])
def test_a_missing_empty_or_damaged_log_gives_the_empty_state_not_a_500(tmp_path, content):
    build_db(tmp_path / "e.db", [{"type": "TRANSFER"}])
    log = tmp_path / "log.jsonl"
    if content is not None:
        log.write_bytes(content)
    _, response = open_page(tmp_path / "e.db", log)
    text = text_of(response.get_data(as_text=True))
    assert response.status_code == 200
    assert "No usable final test result for Naive Bayes nb-v3 is logged" in text
    assert "Logged on" not in text and len(tables(response.get_data(as_text=True))) == 2


def test_a_folder_as_the_log_path_is_an_empty_state(tmp_path):
    build_db(tmp_path / "e.db", [{"type": "TRANSFER"}])
    assert "No usable final test result" in open_page(tmp_path / "e.db", tmp_path)[1].get_data(as_text=True)


def test_nothing_from_the_log_is_echoed_except_numbers(tmp_path):
    build_db(tmp_path / "e.db", [{"type": "TRANSFER"}])
    line = json.loads(run_line("held-out (251-743)", 10, 0, 2, 100))
    line["secret"] = "<script>alert(1)</script>"
    line["model_version"] = "<b>x</b>"
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps(line), encoding="utf-8")
    page = open_page(tmp_path / "e.db", log)[1].get_data(as_text=True)
    assert "alert(1)" not in page and "<b>x</b>" not in page


def test_the_default_log_is_experiments_runs_jsonl_in_the_working_directory(tmp_path, monkeypatch):
    build_db(tmp_path / "e.db", [])
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "runs.jsonl").write_text(GOOD_RUNS, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    app = create_console(str(tmp_path / "e.db"), "http://127.0.0.1:1", KEY, SECRET, PASSWORD, secure_cookie=False,
                         login_delay=0)
    client = app.test_client()
    login(client)
    assert "Logged on 2026-12-06" in text_of(client.get("/dashboard").get_data(as_text=True))
    monkeypatch.chdir(tmp_path / "experiments")                    # relative to the working directory at request time
    assert "No usable final test result" in client.get("/dashboard").get_data(as_text=True)


# ---------- settings ----------

def good_env(db, **extra):
    return {"SHUBHA_DB": str(db), "SHUBHA_API_KEY": KEY, "SHUBHA_CONSOLE_SECRET": SECRET,
            "SHUBHA_CONSOLE_PASSWORD": PASSWORD, **extra}


def test_runs_log_setting_default_and_value(data_db, tmp_path):
    assert settings.load_runs_log(good_env(data_db[0])) == Path("experiments/runs.jsonl")
    assert settings.load_runs_log(good_env(data_db[0], SHUBHA_RUNS_LOG="  ")) == Path("experiments/runs.jsonl")
    assert (settings.load_runs_log(good_env(data_db[0], SHUBHA_RUNS_LOG=str(tmp_path / "missing.jsonl")))
            == tmp_path / "missing.jsonl")


@pytest.mark.parametrize("bad", ["a\x00b", "x" * 5000])
def test_runs_log_setting_refuses_unusable_text(data_db, bad):
    with pytest.raises(settings.ConfigError):
        settings.load_runs_log(good_env(data_db[0], SHUBHA_RUNS_LOG=bad))


def test_runs_log_setting_refuses_a_folder(data_db, tmp_path):
    with pytest.raises(settings.ConfigError) as error:
        settings.load_runs_log(good_env(data_db[0], SHUBHA_RUNS_LOG=str(tmp_path)))
    assert str(tmp_path) not in str(error.value)


def test_a_missing_log_is_not_a_start_up_error_and_load_settings_is_unchanged(data_db, tmp_path):
    env = good_env(data_db[0], SHUBHA_RUNS_LOG=str(tmp_path / "missing.jsonl"))
    assert "runs_log" not in settings.load_settings(env)
    app = settings.app_from_env(env)
    client = app.test_client()
    assert client.get("/login").status_code == 200


def test_app_from_env_passes_the_log_to_the_dashboard(data_db, runs):
    app = settings.app_from_env(good_env(data_db[0], SHUBHA_CONSOLE_INSECURE_COOKIE="1", SHUBHA_RUNS_LOG=str(runs)))
    client = app.test_client()
    assert client.post("/login", data={"password": PASSWORD}).status_code == 302
    assert "Logged on 2026-12-06" in text_of(client.get("/dashboard").get_data(as_text=True))


# ---------- label hygiene ----------

def test_only_metrics_and_the_denying_module_name_the_label_table():
    mentions = [p.name for p in CONSOLE.rglob("*") if p.suffix in {".py", ".html", ".js"}
                and "fraud_labels" in p.read_text("utf-8")]
    assert sorted(mentions) == ["metrics.py", "queries.py"]
    for name in ("dashboard.py", "results.py"):
        assert not re.search(r"fraud_labels|is_fraud|is_flagged", (CONSOLE / name).read_text("utf-8")), name
    assert not re.search(r"fraud_labels|is_fraud|is_flagged",
                         (CONSOLE / "templates" / "dashboard.html").read_text("utf-8"))


def test_the_page_never_prints_label_column_names(data_db, runs):
    page = open_page(data_db[0], runs)[1].get_data(as_text=True)
    assert "is_fraud" not in page and "fraud_labels" not in page and "is_flagged" not in page


def test_the_dashboard_never_writes_to_the_database(data_db, runs):
    def snapshot():
        with closing(sqlite3.connect(data_db[0])) as conn:
            return [conn.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall()
                    for t in ("predictions_log", "fraud_labels", "transactions")]
    before = snapshot()
    client, _ = open_page(data_db[0], runs)
    client.get("/dashboard?version=nb-other")
    assert snapshot() == before


def test_a_locked_or_broken_database_gives_a_fixed_error_page(tmp_path, runs):
    (tmp_path / "bad.db").write_bytes(b"not a database" * 100)
    client = make_console(tmp_path / "bad.db", runs_log=runs)
    login(client)
    response = client.get("/dashboard")
    assert response.status_code == 503 and "sqlite" not in response.get_data(as_text=True).lower()


# ---------- size ----------

def test_a_database_with_100k_scored_rows(tmp_path, runs, capsys):
    """Correctness on a bigger slice (checked against numbers counted while generating); the time is printed."""
    path = tmp_path / "big.db"
    build_db(path, [{"type": "TRANSFER", "p": 0.5}])
    rnd = random.Random(5)
    n = 100_000
    want_hist, want_types = [0] * 20, {}
    with closing(sqlite3.connect(path)) as conn:
        type_ids = {name: tid for tid, name in conn.execute("SELECT type_id, type_name FROM transaction_types")}
        txs, labels, preds = [], [], []
        for i in range(n):
            type_name, step = rnd.choice(TYPES), rnd.randint(1, 400)
            label = 1 if rnd.random() < 0.03 else 0
            p = rnd.random() ** 3
            tid = i + 2
            txs.append((tid, step, type_ids[type_name], 1.0, 1, 1, 0.0, 0.0, 0.0, 0.0))
            labels.append((tid, label))
            preds.append((tid, "f", VERSION, p, "NOT_FRAUD"))
            if step <= 250:
                want_hist[min(math.floor(p * 20), 19)] += 1
                rows, fraud = want_types.get(type_name, (0, 0))
                want_types[type_name] = (rows + 1, fraud + label)
        conn.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", txs)
        conn.executemany("INSERT INTO fraud_labels (transaction_id, is_fraud) VALUES (?, ?)", labels)
        conn.executemany("INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, "
                         "verdict) VALUES (?, ?, ?, ?, ?)", preds)
        conn.commit()
    want_types["TRANSFER"] = (want_types["TRANSFER"][0] + 1, want_types["TRANSFER"][1] + 1)     # the first fixture row
    want_hist[10] += 1
    client = make_console(path, runs_log=runs)
    login(client)
    started = time.perf_counter()
    response = client.get("/dashboard")
    elapsed = time.perf_counter() - started
    by_type, histogram, _, _ = tables(response.get_data(as_text=True))
    assert {r[0]: (int(r[1]), int(r[2])) for r in by_type[1:]} == want_types
    assert [int(r[1]) for r in histogram[1:]] == want_hist
    with capsys.disabled():
        print(f"\n[dashboard] {n + 1} scored rows: GET /dashboard took {elapsed:.2f} s")


def test_the_console_wilson_interval_matches_the_statistics_module():
    from shubha.console.dashboard import wilson_interval as console_wilson
    from shubha.stats import wilson_interval as reference

    for k, n in [(0, 5), (1, 5), (5, 5), (3, 250), (0, 1), (1, 1), (7, 10_000), (9_999, 10_000), (131, 10_000_000)]:
        assert console_wilson(k, n) == pytest.approx(reference(k, n), abs=1e-12)
