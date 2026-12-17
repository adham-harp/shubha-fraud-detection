"""real_dashboard: JSON shape, Power BI CSVs, refusals and defensive reading."""
import copy
import csv
import json

import pytest

from shubha.ai import real_analysis, real_dashboard
from shubha.ai.real_data import DataError
from tests.test_scenarios_real_train import go, make_tables, write

HEADERS = {
    "kpis.csv": ["metric", "value"],
    "models.csv": ["model", "slice", "pr_auc", "roc_auc", "precision", "recall", "f1", "alerts"],
    "threshold_curve.csv": ["slice", "threshold", "alerts", "tp", "fp", "fn", "precision", "recall", "f1"],
    "fraud_by_group.csv": ["group", "value", "rows", "fraud", "fraud_rate"],
    "fraud_by_hour.csv": ["hour", "rows", "fraud_rate"],
    "fraud_by_day.csv": ["day", "rows", "fraud", "fraud_rate"],
    "amount_bands.csv": ["from", "to", "rows", "fraud_rate"],
    "missing_columns.csv": ["column", "missing_share"],
    "amount_quantiles.csv": ["q", "legit", "fraud"],
}


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("dash")
    df, ident = make_tables(n=800)
    t, i = write(tmp, df, ident)
    report, _ = go(tmp, t, i)
    vreport, _ = go(tmp, t, i, version="v2", validation_only=True, runs=False)
    return report, vreport, real_analysis.analyse(t, i, chunksize=300)


def test_json_shape(inputs):
    report, _, analysis = inputs
    before = copy.deepcopy((report, analysis))
    d = real_dashboard.build(report, analysis)
    assert (report, analysis) == before
    assert list(d) == ["version", "analysis", "main_model", "models", "curve", "top_features"]
    assert d["version"] == 1 and d["analysis"] == analysis and d["top_features"] == []
    mm = d["main_model"]
    assert set(mm) == {"version", "feature_set", "threshold", "best_iteration", "rows", "features", "test_fraud",
                       "test_fraud_rate", "test_scored"}
    assert mm["test_scored"] is True and mm["features"] == len(report["features"])
    assert mm["test_fraud"] == report["results"]["gbm"]["test"]["fraud_rows"]
    assert [m["name"] for m in d["models"]] == ["Never fraud", "Naive Bayes", "Gradient boosting"]
    assert all(m["test"] is not None and "pr_auc" in m["validation"] for m in d["models"])
    assert set(d["curve"]) == {"grid", "validation", "test"} and d["curve"]["test"]
    json.dumps(d, allow_nan=False)


def test_validation_only_report(inputs):
    _, vreport, analysis = inputs
    d = real_dashboard.build(vreport, analysis)
    assert d["main_model"]["test_scored"] is False and d["main_model"]["test_fraud"] is None
    assert d["main_model"]["test_fraud_rate"] is None
    assert all(m["test"] is None for m in d["models"]) and d["curve"]["test"] is None


def test_nan_becomes_none(inputs):
    report, _, analysis = inputs
    bad = copy.deepcopy(report)
    bad["results"]["gbm"]["test"]["pr_auc"] = float("nan")
    bad["results"]["gbm"]["validation"]["roc_auc"] = float("inf")
    d = real_dashboard.build(bad, analysis)
    assert d["models"][2]["test"]["pr_auc"] is None and d["models"][2]["validation"]["roc_auc"] is None


def test_missing_parts_refused(inputs):
    report, _, analysis = inputs
    for key in ("results", "rows", "model_version", "features"):
        bad = {k: v for k, v in report.items() if k != key}
        with pytest.raises(DataError, match="missing"):
            real_dashboard.build(bad, analysis)
    with pytest.raises(DataError, match="missing"):
        real_dashboard.build(report, {"rows": 1})
    old = {k: v for k, v in report.items() if k != "curves"}
    with pytest.raises(DataError, match="curves"):
        real_dashboard.build(old, analysis)


def _files(tmp_path, inputs):
    report, _, analysis = inputs
    r, a = tmp_path / "r.json", tmp_path / "a.json"
    r.write_text(json.dumps(report))
    a.write_text(json.dumps(analysis))
    return r, a


def test_cli_writes_json_and_csvs(tmp_path, inputs):
    r, a = _files(tmp_path, inputs)
    out, folder = tmp_path / "d.json", tmp_path / "csv"
    argv = ["--report", str(r), "--analysis", str(a), "--out", str(out), "--csv-dir", str(folder)]
    assert real_dashboard.main(argv) == 0
    d = json.loads(out.read_text())
    assert sorted(p.name for p in folder.iterdir()) == sorted(HEADERS)
    for name, header in HEADERS.items():
        with open(folder / name, encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
        assert rows[0] == header
        assert all(len(row) == len(header) for row in rows)
    count = lambda n: sum(1 for _ in open(folder / n, encoding="utf-8")) - 1  # noqa: E731
    assert count("threshold_curve.csv") == len(d["curve"]["validation"]) + len(d["curve"]["test"])
    assert count("models.csv") == 6 and count("fraud_by_hour.csv") == 24
    assert count("fraud_by_day.csv") == len(d["analysis"]["days"])
    assert count("amount_bands.csv") == len(d["analysis"]["amount_bands"])
    assert count("amount_quantiles.csv") == len(d["analysis"]["amount"]["quantiles"])
    assert count("fraud_by_group.csv") == sum(len(v) for v in d["analysis"]["groups"].values())
    text = (folder / "kpis.csv").read_text(encoding="utf-8")
    assert "e+" not in text


def test_refuses_to_overwrite(tmp_path, inputs, capsys):
    r, a = _files(tmp_path, inputs)
    out = tmp_path / "d.json"
    out.write_text("keep")
    assert real_dashboard.main(["--report", str(r), "--analysis", str(a), "--out", str(out)]) == 2
    assert out.read_text() == "keep"
    out2, folder = tmp_path / "d2.json", tmp_path / "csv"
    folder.mkdir()
    (folder / "kpis.csv").write_text("keep")
    assert real_dashboard.main(["--report", str(r), "--analysis", str(a), "--out", str(out2),
                                "--csv-dir", str(folder)]) == 2
    assert not out2.exists() and (folder / "kpis.csv").read_text() == "keep"
    assert len(list(folder.iterdir())) == 1
    assert "already exists" in capsys.readouterr().out


def test_damaged_huge_and_nan_inputs(tmp_path, inputs, monkeypatch, capsys):
    r, a = _files(tmp_path, inputs)
    secret = tmp_path / "bad.json"
    secret.write_text("SECRET-CONTENT {")
    assert real_dashboard.main(["--report", str(secret), "--analysis", str(a), "--out", str(tmp_path / "o1")]) == 2
    nan = tmp_path / "nan.json"
    nan.write_text('{"x": NaN}')
    assert real_dashboard.main(["--report", str(r), "--analysis", str(nan), "--out", str(tmp_path / "o2")]) == 2
    arr = tmp_path / "arr.json"
    arr.write_text("[1]")
    assert real_dashboard.main(["--report", str(arr), "--analysis", str(a), "--out", str(tmp_path / "o3")]) == 2
    monkeypatch.setattr(real_dashboard, "MAX_BYTES", 10)
    assert real_dashboard.main(["--report", str(r), "--analysis", str(a), "--out", str(tmp_path / "o4")]) == 2
    assert real_dashboard.main(["--report", str(tmp_path / "none.json"), "--analysis", str(a),
                                "--out", str(tmp_path / "o5")]) == 2
    out = capsys.readouterr().out
    assert "SECRET" not in out and "larger than 20 MB" in out
    assert not list(tmp_path.glob("o*"))




def test_csv_cells_starting_with_formula_characters_are_quoted():
    for bad in ("=HYPERLINK(1)", "+1", "-1+2", "@x", "\tx"):
        assert real_dashboard._cell(bad) == "'" + bad
    assert real_dashboard._cell(-0.5) == "-0.5" and real_dashboard._cell("gmail.com") == "gmail.com"
