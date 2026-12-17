"""The Real data page: not-generated state, a real summary rendered, hostile files, login."""
import json

import pytest

from shubha.ai import real_analysis
from shubha.console import real_data_page
from tests.test_console import build_db, login, make_console
from tests.test_dashboard import make_specs
from tests.test_real_analysis import _tables


@pytest.fixture
def summary(tmp_path):
    t, i, _ = _tables(tmp_path)
    return real_analysis.analyse(t, i)


def client_for(tmp_path, path=None):
    db = tmp_path / "d.db"
    build_db(db, make_specs(7))
    client = make_console(db)
    client.application.config["REAL_ANALYSIS_PATH"] = path
    login(client)
    return client


def write(tmp_path, payload, name="s.json"):
    path = tmp_path / name
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
    return path


def test_login_is_required(tmp_path):
    db = tmp_path / "d.db"
    build_db(db, make_specs(7))
    response = make_console(db).get("/real-data")
    assert response.status_code == 302 and "/login" in response.headers["Location"]


def test_missing_file_shows_the_command(tmp_path):
    html = client_for(tmp_path, tmp_path / "nope.json").get("/real-data").get_data(as_text=True)
    assert real_data_page.EMPTY_TEXT["missing"] in html and "shubha.ai.real_analysis" in html


def test_a_real_summary_is_drawn(tmp_path, summary):
    html = client_for(tmp_path, write(tmp_path, summary)).get("/real-data").get_data(as_text=True)
    assert f"{summary['rows']:,}" in html and "<svg" in html and "What the data says" in html
    assert "<script" not in html and "Real data" in html
    assert "Fraud rate by Product type" in html and "Missing values" in html


def test_nav_link_is_present_on_other_pages(tmp_path):
    html = client_for(tmp_path).get("/overview").get_data(as_text=True)
    assert 'href="/real-data"' in html


@pytest.mark.parametrize("mutate", [
    lambda s: s.update(rows=-1),
    lambda s: s.update(fraud_rate=2),
    lambda s: s.update(rows="9"),
    lambda s: s.update(days=None),
    lambda s: s["groups"].update(ProductCD=[{"value": 5, "rows": 1, "fraud_rate": 0.1}]),
    lambda s: s["amount"].pop("quantiles"),
])
def test_damaged_files_get_the_fixed_sentence(tmp_path, summary, mutate):
    mutate(summary)
    html = client_for(tmp_path, write(tmp_path, summary)).get("/real-data").get_data(as_text=True)
    assert real_data_page.EMPTY_TEXT["unreadable"] in html


@pytest.mark.parametrize("text", ["not json", "[]", '{"rows": NaN}', "", "{" * 2000])
def test_garbage_files_never_raise(tmp_path, text):
    response = client_for(tmp_path, write(tmp_path, text)).get("/real-data")
    assert response.status_code == 200
    assert real_data_page.EMPTY_TEXT["unreadable"] in response.get_data(as_text=True)


def test_huge_file_is_refused(tmp_path):
    path = tmp_path / "big.json"
    path.write_text(" " * (real_data_page.MAX_BYTES + 1))
    assert real_data_page.load_summary(path) == (None, "unreadable")


def test_labels_are_escaped_and_cut(tmp_path, summary):
    summary["groups"]["ProductCD"][0]["value"] = "<script>alert(1)</script>" + "x" * 80
    summary["groups"]["ProductCD"][0]["rows"] = 500
    html = client_for(tmp_path, write(tmp_path, summary)).get("/real-data").get_data(as_text=True)
    assert "<script>alert" not in html and "&lt;script&gt;" in html


def test_a_directory_is_not_a_file(tmp_path):
    assert real_data_page.load_summary(tmp_path) == (None, "missing")


def test_charts_never_contain_nan(tmp_path, summary):
    summary["hours"][0]["fraud_rate"] = None
    html = client_for(tmp_path, write(tmp_path, summary)).get("/real-data").get_data(as_text=True)
    assert "NaN" not in html and "nan%" not in html and "Infinity" not in html


def test_findings_and_notes_follow_the_numbers(tmp_path, summary):
    view = real_data_page._clean(json.loads(json.dumps(summary)))
    derived = real_data_page.derive(view)
    text = " ".join(derived["findings"])
    assert "columns are more than half empty" in text
    assert "highest fraud rate is in hour" in derived["hour_note"]
    assert "times the average legitimate amount" in derived["amount_note"]
    view["amount"]["fraud_mean"] = view["amount"]["legit_mean"]
    assert "barely separate" in " ".join(real_data_page.derive(view)["findings"])
