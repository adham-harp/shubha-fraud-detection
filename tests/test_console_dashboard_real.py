"""The Dashboard page (real IEEE-CIS data): empty state, a full render, hostile files, the what-if form, XSS."""
import copy
import json
import re

import pytest

from shubha.console import dashboard
from tests.test_console import build_db, login, make_console

XSS = "<script>alert(1)</script>"


def analysis():
    group = [{"value": "W", "rows": 1000, "fraud": 20, "fraud_rate": 0.02},
             {"value": "C", "rows": 500, "fraud": 40, "fraud_rate": 0.08}]
    return {
        "rows": 2000, "fraud": 60, "fraud_rate": 0.03, "columns": 400, "columns_over_50_missing": 200,
        "columns_with_no_missing": 20, "most_missing": [{"column": "id_24", "missing_share": 0.99}],
        "days": [{"day": d, "fraud_rate": 0.02 + d / 100} for d in range(1, 6)],
        "hours": [{"hour": h, "fraud_rate": 0.01 + h / 1000} for h in range(24)],
        "groups": {"ProductCD": group, "card4": group, "card6": group, "P_emaildomain": group, "DeviceType": group},
        "identity": {"with": {"rows": 500, "fraud_rate": 0.07}, "without": {"rows": 1500, "fraud_rate": 0.02}},
        "amount": {"legit_mean": 100.0, "fraud_mean": 120.0, "legit_median": 50.0, "fraud_median": 60.0,
                   "quantiles": [{"q": 0.5, "legit": 50.0, "fraud": 60.0}]},
        "amount_bands": [{"from": 0, "to": 50, "rows": 900, "fraud_rate": 0.02},
                         {"from": 50, "to": None, "rows": 1100, "fraud_rate": 0.04}],
        "analysed_share": 0.85, "cutoff_dt": 12345,
    }


def metrics(pr, test=False):
    return {"pr_auc": pr, "roc_auc": 0.9, "precision": 0.5, "recall": 0.6, "f1": 0.55, "alerts": 120,
            "top1pct_precision": 0.7, "top1pct_recall": 0.1}


def curve_rows(n=11):
    rows = []
    for i in range(n):
        t = i / (n - 1)
        alerts = 100 - i * 9
        tp = max(0, 50 - i * 4)
        rows.append({"threshold": t, "alerts": alerts, "tp": tp, "fp": alerts - tp, "fn": 50 - tp,
                     "precision": tp / alerts if alerts else None, "recall": tp / 50, "f1": 0.5})
    return rows


def payload(test=True):
    models = [{"name": n, "validation": metrics(p), "test": metrics(p - 0.01) if test else None}
              for n, p in (("Never fraud", 0.03), ("Naive Bayes", 0.3), ("Gradient boosting", 0.6))]
    return {"version": 1, "analysis": analysis(),
            "main_model": {"version": "gbm-v3", "feature_set": "v3", "threshold": 0.5, "best_iteration": 100,
                           "rows": {"train": 1000, "validation": 300, "test": 300}, "features": 40,
                           "test_fraud": 10, "test_fraud_rate": 0.03, "test_scored": test},
            "models": models,
            "curve": {"grid": [i / 10 for i in range(11)], "validation": curve_rows(),
                      "test": curve_rows() if test else None},
            "top_features": []}


def client_for(tmp_path, data=None, raw=None):
    db = tmp_path / "d.db"
    build_db(db, [])
    client = make_console(db)
    path = tmp_path / "rd.json"
    if raw is not None:
        path.write_text(raw, encoding="utf-8")
    elif data is not None:
        path.write_text(json.dumps(data), encoding="utf-8")
    client.application.config["REAL_DASHBOARD_PATH"] = path
    login(client)
    return client


def page(client, query=""):
    response = client.get("/dashboard" + query)
    assert response.status_code == 200
    return response.get_data(as_text=True)


def test_login_is_required(tmp_path):
    db = tmp_path / "d.db"
    build_db(db, [])
    response = make_console(db).get("/dashboard")
    assert response.status_code == 302 and "/login" in response.headers["Location"]


def test_empty_state_shows_the_command(tmp_path):
    html = page(client_for(tmp_path))
    assert dashboard.EMPTY_TEXT["missing"] in html and "shubha.ai.real_dashboard" in html
    assert "gbm_ieee_v3_final.report.json" in html and "<svg class=\"chart\"" not in html


def test_full_render(tmp_path):
    html = page(client_for(tmp_path, payload()))
    assert "<script" not in html
    for text in ("Models compared", "What-if threshold", "The data", "2,000", "Never fraud", "Gradient boosting",
                 "Test slice scored: yes", "Show the numbers", "overall 3.00%", "one processor"):
        assert text in html
    assert 'name="i"' in html and 'type="range"' in html and ">Show<" in html


def test_every_chart_has_a_table(tmp_path):
    html = page(client_for(tmp_path, payload()))
    sections = re.split(r"(?=<section)", html)
    charts = [s for s in sections if 'class="chart"' in s]
    assert len(charts) >= 8 and all("<table" in s for s in charts)


def test_nav_has_exactly_the_six_pages(tmp_path):
    """The brief said seven, but its own list (Review, Alerts, Dashboard, Evidence, Try it, About) has six."""
    html = page(client_for(tmp_path, payload()))
    nav = re.search(r'<nav class="nav".*?</nav>', html, re.S).group(0)
    assert re.findall(r"<span>([^<]+)</span>", nav) == ["Review", "Alerts", "Dashboard", "Evidence", "Try it", "About"]
    assert nav.count("<li>") == 6 and 'aria-current="page"' in nav


@pytest.mark.parametrize("path", ["/performance", "/threshold", "/real-data"])
def test_removed_pages_are_gone(tmp_path, path):
    assert client_for(tmp_path, payload()).get(path).status_code == 404


def chosen_mark(html):
    circle = re.search(r'<circle class="mark" cx="([\d.]+)" cy="([\d.]+)"', html)
    return float(circle.group(1)), float(circle.group(2))


def test_chart_point_equals_the_chosen_row(tmp_path):
    data = payload()
    client = client_for(tmp_path, data)
    for i in (0, 3, 7):
        html = page(client, f"?i={i}")
        row = data["curve"]["validation"][i]
        cx, cy = chosen_mark(html)
        assert cx == pytest.approx(56 + row["recall"] * (640 - 56 - 24), abs=0.06)
        assert cy == pytest.approx(16 + (1 - row["precision"]) * (360 - 16 - 46), abs=0.06)
        assert f"Chosen threshold {row['threshold']:.3f}" in html
        assert f'value="{i}"' in html


def test_default_row_is_nearest_to_the_saved_threshold(tmp_path):
    html = page(client_for(tmp_path, payload()))
    assert 'name="i" min="0" max="10" step="1" value="5"' in html


@pytest.mark.parametrize("query", ["?i=999", "?i=-1", "?i=%D9%A3", "?i=3&i=4", "?i=abc", "?i=1.5", "?i=",
                                   "?i=" + "9" * 40, "?slice=bogus", "?slice=test&slice=validation", "?slice=%00",
                                   "?i=%EF%BC%93"])
def test_bad_query_values_fall_back_to_the_default(tmp_path, query):
    html = page(client_for(tmp_path, payload()), query)
    assert 'value="5"' in html and "Traceback" not in html


def test_slice_test_when_present(tmp_path):
    html = page(client_for(tmp_path, payload()), "?slice=test&i=2")
    assert "test slice" in html and 'name="slice" value="test"' in html


def test_slice_test_with_no_test_curve_falls_back(tmp_path):
    html = page(client_for(tmp_path, payload(test=False)), "?slice=test")
    assert 'name="slice" value="validation"' in html and "Test slice scored: no" in html
    assert "on the validation slice" in html


def test_labels_are_escaped_and_cut(tmp_path):
    data = payload()
    data["models"][1]["name"] = XSS + "x" * 60
    data["analysis"]["groups"]["ProductCD"][0]["value"] = XSS
    data["analysis"]["most_missing"][0]["column"] = "a\x00b" + XSS
    data["main_model"]["version"] = XSS
    html = page(client_for(tmp_path, data))
    assert XSS not in html and "<script" not in html and "&lt;script&gt;" in html
    assert "\x00" not in html


def hostile(mutate):
    data = payload()
    mutate(data)
    return data


HOSTILE = [
    lambda d: d.update(version=2),
    lambda d: d.update(version=True),
    lambda d: d["analysis"].update(rows=-1),
    lambda d: d["analysis"].update(fraud_rate=2),
    lambda d: d["analysis"].update(rows="12"),
    lambda d: d["main_model"].update(threshold=1.5),
    lambda d: d["main_model"].update(test_scored="yes"),
    lambda d: d["models"][0]["validation"].update(pr_auc=7),
    lambda d: d["models"][0]["validation"].update(pr_auc="0.5"),
    lambda d: d.update(models=[]),
    lambda d: d.update(models="x"),
    lambda d: d["curve"].update(validation=[{"threshold": 2}]),
    lambda d: d["curve"]["validation"][0].update(tp=-3),
    lambda d: d["curve"].update(grid="no"),
    lambda d: d.pop("curve"),
    lambda d: d.update(analysis=[]),
]


@pytest.mark.parametrize("mutate", HOSTILE)
def test_hostile_values_are_refused_with_the_fixed_sentence(tmp_path, mutate):
    html = page(client_for(tmp_path, hostile(mutate)))
    assert dashboard.EMPTY_TEXT["unreadable"] in html and "Traceback" not in html


@pytest.mark.parametrize("raw", ["", "not json", "[]", "null", '{"version": 1, "x": NaN}', "[" * 5000,
                                 '{"version": Infinity}'])
def test_hostile_text_is_refused(tmp_path, raw):
    assert dashboard.EMPTY_TEXT["unreadable"] in page(client_for(tmp_path, raw=raw))


def test_nan_inside_the_curve_is_refused(tmp_path):
    raw = json.dumps(payload()).replace('"f1": 0.5', '"f1": NaN', 1)
    assert dashboard.EMPTY_TEXT["unreadable"] in page(client_for(tmp_path, raw=raw))


def test_huge_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, "MAX_BYTES", 100)
    assert dashboard.EMPTY_TEXT["unreadable"] in page(client_for(tmp_path, payload()))


def test_a_folder_is_not_a_file(tmp_path):
    client = client_for(tmp_path)
    client.application.config["REAL_DASHBOARD_PATH"] = tmp_path
    assert dashboard.EMPTY_TEXT["missing"] in page(client)


def test_no_alert_row_draws_no_point(tmp_path):
    data = payload()
    data["curve"]["validation"][10].update(alerts=0, tp=0, fp=0, precision=None, recall=0.0)
    html = page(client_for(tmp_path, data), "?i=10")
    assert 'class="mark"' not in html and "precision is not defined" in html


def test_missing_optional_numbers_do_not_break_the_page(tmp_path):
    data = copy.deepcopy(payload())
    data["models"][0]["validation"] = {"pr_auc": None}
    data["models"][0]["test"] = None
    data["main_model"]["test_fraud"] = None
    html = page(client_for(tmp_path, data))
    assert "n/a" in html and "on the validation slice" in html
