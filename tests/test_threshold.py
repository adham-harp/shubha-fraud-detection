"""Tests for the console threshold page (FR10): exact counts, label isolation, input checks, script safety."""
import random
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from shubha.ai.thresholds import confusion
from shubha.console import metrics
from tests.test_console import build_db, login, make_console
from tests.test_console import rows as decision_rows

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "src" / "shubha" / "console"


def make_rows(n=300, seed=3, steps=30):
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        label = 1 if rnd.random() < 0.2 else 0
        p = round(min(0.999, max(0.0, rnd.gauss(0.8 if label else 0.3, 0.2))), 2)
        out.append({"p": p, "label": label, "step": 1 + i % steps, "verdict": "FRAUD" if p >= 0.5 else "NOT_FRAUD"})
    return out


@pytest.fixture
def big(tmp_path):
    data = make_rows()
    path = tmp_path / "t.db"
    build_db(path, data)
    return path, data


def numbers(html):
    """The page text with tags removed, for simple 'contains' checks."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


@pytest.mark.parametrize("t", ["0", "0.29", "0.57", "0.5", "0.9", "0.99", "1", "1.0", "1.00", "0.70"])
def test_counts_match_the_reference_confusion(big, t):
    path, data = big
    y = [r["label"] for r in data]
    p = [r["p"] for r in data]
    tp, fp, fn, tn = confusion(y, p, float(t))
    found = metrics.counts(path, "nb-t1", [float(t)])
    assert found["rows"] == len(data) and found["fraud"] == sum(y)
    assert found["at"][0] == (tp + fp, tp)


def test_a_probability_equal_to_the_threshold_is_an_alert(tmp_path):
    path = tmp_path / "e.db"
    build_db(path, [{"p": 0.7, "label": 1}, {"p": 0.69, "label": 0}])
    assert metrics.counts(path, "nb-t1", [0.7])["at"][0] == (1, 1)
    assert metrics.counts(path, "nb-t1", [0.71])["at"][0] == (0, 0)


def test_summaries_and_empty_denominators():
    s = metrics.summarize(4, 48, 5, 3)
    assert (s["false_alerts"], s["missed"]) == (2, 1)
    assert s["precision"] == 3 / 5 and s["recall"] == 3 / 4 and s["f1"] == 2 * 3 / (6 + 2 + 1)
    assert s["alerts_per_day"] == 5 * 24 / 48
    none = metrics.summarize(4, 5, 0, 0)               # no alerts, fraud present
    assert none["precision"] is None and none["recall"] == 0 and none["f1"] == 0 and none["alerts_per_day"] is None
    nofraud = metrics.summarize(0, 30, 0, 0)
    assert nofraud["recall"] is None and nofraud["f1"] is None


def test_true_positives_zero_gives_zero_not_none():
    s = metrics.summarize(3, 30, 4, 0)
    assert s["precision"] == 0 and s["recall"] == 0 and s["f1"] == 0


def test_stored_verdict_alerts_are_at_least_the_queue_total(tmp_path):
    path = tmp_path / "s.db"
    build_db(path, make_rows(80, seed=5))
    from shubha.console import queries
    _, total = queries.alerts(path, "nb-t1")
    found = metrics.counts(path, "nb-t1", [0.5])
    assert found["stored"][0] >= total
    assert found["stored"] == found["at"][0]          # make_rows gives verdict FRAUD exactly when p >= 0.5


def test_version_isolation_duplicates_typed_rows(tmp_path):
    path = tmp_path / "v.db"
    build_db(path, [
        {"p": 0.9, "label": 1}, {"p": 0.9, "label": 0, "version": "nb-old"},
        {"p": 0.9, "label": 1, "transaction_id": None},                      # typed: no transaction
    ])
    with closing(sqlite3.connect(path)) as conn:                              # score transaction 1 a second time
        conn.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, "
                     "verdict, reasons) VALUES (1, 'fake', 'nb-t1', 0.2, 'NOT_FRAUD', '[]')")
        conn.commit()
    found = metrics.counts(path, "nb-t1", [0.5])
    assert found["rows"] == 1 and found["at"][0] == (0, 0)                   # only the latest prediction counts


def test_page_needs_login_and_checks_inputs(big):
    path, _ = big
    client = make_console(path)
    assert client.get("/threshold").status_code == 302
    login(client)
    assert client.get("/threshold").status_code == 200
    for bad in ("nan", "inf", "-1", "2", "a", "", "1e999", "0,5", "%EF%BC%90.5", "%20%200.5%20", "0.555", "1.01",
                "00.5", ".5"):
        assert client.get(f"/threshold?t={bad}").status_code == 400, bad
    assert client.get("/threshold?t=0.5&t=0.6").status_code == 400
    assert client.get("/threshold?version=bad%20version").status_code == 400
    assert client.get("/threshold?version=nb-t1&version=nb-t1").status_code == 400
    for good in ("0", "1", "0.5", "0.05", "1.0", "1.00"):
        assert client.get(f"/threshold?t={good}").status_code == 200, good


def test_page_shows_the_counts_and_honest_text(big):
    path, data = big
    client = make_console(path)
    login(client)
    text = numbers(client.get("/threshold?t=0.7").get_data(as_text=True))
    y = [r["label"] for r in data]
    tp, fp, fn, _ = confusion(y, [r["p"] for r in data], 0.7)
    assert f"Alerts {tp + fp}" in text and f"Real fraud among them {tp}" in text and f"Fraud missed {fn}" in text
    assert "test set" in text and "validation split" in text and "synthetic" in text
    assert "useful thresholds are high" not in text
    assert "always starts at 0.50" in text and "not read from the model" in text
    assert "steps 1 to 250" in text and "not independent of the labels" in text


def test_empty_slice_and_no_predictions(tmp_path):
    path = tmp_path / "x.db"
    build_db(path, [{"p": 0.9}])
    client = make_console(path)
    login(client)
    assert "no scored transactions" in client.get("/threshold?version=nothing").get_data(as_text=True)
    empty = tmp_path / "empty.db"
    build_db(empty, [])
    client2 = make_console(empty)
    login(client2)
    assert "No predictions" in client2.get("/threshold").get_data(as_text=True)


def test_alerts_per_day_only_with_a_full_day(tmp_path):
    short, long_ = tmp_path / "a.db", tmp_path / "b.db"
    build_db(short, [{"p": 0.9, "step": 1 + i % 5} for i in range(20)])
    build_db(long_, [{"p": 0.9, "step": 1 + i % 24} for i in range(48)])
    c1, c2 = make_console(short), make_console(long_)
    login(c1), login(c2)
    assert "needs at least 24 hours" in c1.get("/threshold").get_data(as_text=True)
    assert "needs at least 24 hours" not in c2.get("/threshold").get_data(as_text=True)


def test_flipping_labels_changes_only_the_threshold_page(big):
    path, _ = big
    client = make_console(path)
    login(client)
    queue_before = client.get("/queue").get_data(as_text=True)
    before = client.get("/threshold?t=0.7").get_data(as_text=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE fraud_labels SET is_fraud = 1 - is_fraud")
        conn.commit()
    assert client.get("/queue").get_data(as_text=True) == queue_before
    assert client.get("/threshold?t=0.7").get_data(as_text=True) != before


def test_labels_are_read_only_in_metrics_and_only_two_columns():
    mentions = [p.name for p in CONSOLE.rglob("*") if p.suffix in {".py", ".html", ".js"}
                and "fraud_labels" in p.read_text("utf-8")]
    # queries.py only names the table to deny it; metrics.py is the one place that reads it
    assert sorted(mentions) == ["metrics.py", "queries.py"]
    assert "FORBIDDEN_TABLES" in (CONSOLE / "queries.py").read_text("utf-8")
    assert "fraud_labels" not in (CONSOLE / "threshold.py").read_text("utf-8")


def test_metrics_connection_refuses_other_label_columns(big):
    path, _ = big
    with closing(metrics._connect(path)) as conn:
        assert conn.execute("SELECT COUNT(is_fraud) FROM fraud_labels").fetchone()[0] > 0
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("SELECT is_flagged_fraud FROM fraud_labels").fetchall()
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM fraud_labels")


def test_queue_connection_still_refuses_the_labels(big):
    from shubha.console import queries
    path, _ = big
    with closing(queries.connect(path)) as conn:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("SELECT is_fraud FROM fraud_labels").fetchall()


def test_one_query_for_the_whole_page(big):
    path, _ = big
    seen = []
    original = metrics._connect

    def traced(db_path):
        conn = original(db_path)
        conn.set_trace_callback(seen.append)
        return conn

    metrics._connect = traced
    try:
        client = make_console(path)
        login(client)
        client.get("/threshold?t=0.7")
    finally:
        metrics._connect = original
    assert len([s for s in seen if s.lstrip().upper().startswith("SELECT")]) == 1


def test_script_is_one_local_file_and_the_js_is_safe(big):
    path, _ = big
    client = make_console(path)
    login(client)
    html = client.get("/threshold").get_data(as_text=True)
    assert re.findall(r"<script[^>]*>", html) == ['<script src="/static/slider.js">']
    assert "script-src 'self'" in client.get("/threshold").headers["Content-Security-Policy"]
    js = (CONSOLE / "static" / "slider.js").read_text("utf-8")
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval", "Function(",
                   "setAttribute",
                   "fetch", "XMLHttpRequest", "http://", "https://", "localStorage", "cookie"):
        assert banned not in js, banned
    assert client.get("/static/slider.js").status_code == 200


def test_viewing_the_threshold_page_writes_nothing(big):
    path, _ = big
    client = make_console(path)
    login(client)
    before = decision_rows(path)
    client.get("/threshold?t=0.9")
    assert decision_rows(path) == before                  # viewing never writes anything


def test_an_unlabelled_transaction_is_outside_the_slice(tmp_path):
    path = tmp_path / "u.db"
    build_db(path, [{"p": 0.9, "label": 1}, {"p": 0.9, "label": 1}])
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("DELETE FROM fraud_labels WHERE transaction_id = 2")
        conn.commit()
    found = metrics.counts(path, "nb-t1", [0.5])
    assert found["rows"] == 1 and found["at"][0] == (1, 1)


def test_only_the_console_range_is_counted(tmp_path):
    path = tmp_path / "r.db"
    build_db(path, [{"p": 0.9, "step": 1}, {"p": 0.9, "step": 250}, {"p": 0.9, "step": 251}, {"p": 0.9, "step": 743}])
    assert metrics.counts(path, "nb-t1", [0.5])["rows"] == 2


def test_distinct_steps_not_rows_decide_the_daily_figure(tmp_path):
    path = tmp_path / "d.db"
    build_db(path, [{"p": 0.9, "step": 1 + i % 5} for i in range(40)])      # 40 rows but only 5 steps
    assert metrics.counts(path, "nb-t1", [0.5])["steps"] == 5
    client = make_console(path)
    login(client)
    assert "needs at least 24 hours" in client.get("/threshold").get_data(as_text=True)


def test_the_alerts_per_day_value_is_shown(tmp_path):
    path = tmp_path / "p.db"
    build_db(path, [{"p": 0.9 if i < 12 else 0.1, "step": 1 + i % 24, "label": 0} for i in range(48)])
    client = make_console(path)
    login(client)
    assert "12.0 in this sample" in numbers(client.get("/threshold?t=0.5").get_data(as_text=True))


def test_a_transaction_scored_by_two_versions_is_in_both_slices_once(tmp_path):
    path = tmp_path / "w.db"
    build_db(path, [{"p": 0.9, "label": 1}])
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, "
                     "verdict, reasons) VALUES (1, 'fake', 'nb-new', 0.1, 'NOT_FRAUD', '[]')")
        conn.commit()
    assert metrics.counts(path, "nb-t1", [0.5])["at"][0] == (1, 1)
    assert metrics.counts(path, "nb-new", [0.5])["at"][0] == (0, 0)
    assert metrics.counts(path, "nb-new", [0.5])["rows"] == 1


def test_the_preset_rows_and_the_stored_row_are_in_the_page(big):
    path, data = big
    client = make_console(path)
    login(client)
    html = client.get("/threshold").get_data(as_text=True)
    y, p = [r["label"] for r in data], [r["p"] for r in data]
    for preset in metrics.PRESETS:
        tp, fp, fn, _ = confusion(y, p, preset)
        assert re.search(rf">{preset:g}</a></td><td>{tp + fp}</td><td>{tp}</td><td>{fn}</td>", html), preset
    stored = [i for i, r in enumerate(data) if r["verdict"] == "FRAUD"]
    assert f"<td>Stored verdicts</td><td>{len(stored)}</td><td>{sum(y[i] for i in stored)}</td>" in html


def test_the_version_in_the_page_is_escaped_and_no_label_list_is_present(big):
    path, _ = big
    client = make_console(path)
    login(client)
    html = client.get("/threshold").get_data(as_text=True)
    assert "<script>alert" not in html and "is_fraud" not in html and "fraud_labels" not in html


def test_a_newer_unusual_version_does_not_hide_the_usable_one(tmp_path):
    path = tmp_path / "n.db"
    build_db(path, [{"p": 0.9, "sender": "SGOOD", "version": "nb-v2"}, {"p": 0.9, "sender": "SBAD",
        "version": "nb v3 (x)"}])
    client = make_console(path)
    login(client)
    assert "SGOOD" in client.get("/queue").get_data(as_text=True)
    page = client.get("/threshold").get_data(as_text=True)
    assert "Model version nb-v2" in page and "No predictions" not in page


def test_the_readme_and_data_split_carry_the_training_label_warning():
    assert "must not be used as independent training labels" in (ROOT / "README.md").read_text("utf-8")
    assert "not independent of the labels" in (ROOT / "docs" / "data_split.md").read_text("utf-8")
