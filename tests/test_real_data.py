"""IEEE-CIS offline pipeline on synthetic IEEE-shaped CSVs: split, leakage, refusals, CLI, logging."""
import json

import numpy as np
import pandas as pd
import pytest

from shubha.ai import real_data as rd
from shubha.ai.gbm import GradientBoosting
from shubha.ai.registry import load_model
from shubha.ai.train_real import main
from shubha.tracking import load_runs
from tests.ieee_fixture import make_ieee

FAST = ["--n-trees", "15", "--max-depth", "3"]


def cli(t, i, out, version="gbm-ieee-t", runs=None, extra=()):
    args = ["--dataset", "ieee-cis", "--transaction", str(t), "--identity", str(i), "--out", str(out),
            "--version", version, "--runs", str(runs), *FAST, *extra]
    return main(args)


@pytest.fixture
def tables(tmp_path):
    return make_ieee(tmp_path)


def test_time_split_orders_by_time_and_keeps_ties_together():
    dt = np.array([5, 1, 1, 2, 2, 2, 3, 9, 9, 10] * 10, dtype=float)
    ids = np.arange(len(dt))
    tr, va, te = rd.time_split(dt, ids)
    assert dt[tr].max() < dt[va].min() and dt[va].max() < dt[te].min()
    assert len(tr) + len(va) + len(te) == len(dt)
    with pytest.raises(rd.DataError):
        rd.time_split(np.ones(20), np.arange(20))


def test_categories_and_amount_bands_come_from_train_only():
    s = pd.Series(["a"] * 5 + ["b"] * 3 + ["c"] + [None])
    cats = rd.fit_categories(s, top=2)
    assert cats == ["a", "b"]
    codes = rd.encode_categorical(pd.Series(["a", "b", "zzz", None]), cats)
    assert codes[:3].tolist() == [0.0, 1.0, 2.0] and np.isnan(codes[3])
    assert len(rd.amount_edges(np.arange(100, dtype=float))) == rd.AMOUNT_BANDS - 1


def test_v_column_rule_drops_missing_constant_and_duplicates(tables):
    frame, _, _ = rd.read_tables(*tables)
    tr, _, _ = rd.time_split(frame["TransactionDT"].to_numpy(), frame["TransactionID"].to_numpy())
    kept = rd.select_v_columns(frame, tr)
    assert "V1" in kept and "V4" in kept
    assert "V2" not in kept and "V3" not in kept and "V5" not in kept


def test_left_join_ignores_unknown_ids_and_flags_identity(tables):
    frame, skipped, has_id = rd.read_tables(*tables)
    assert len(frame) == 4000 and 9_000_000 not in set(frame["TransactionID"])
    assert 0 < has_id.sum() < len(frame) and "id_01" in frame.columns and "C3" in skipped


def test_end_to_end_writes_model_report_and_three_runs(tables, tmp_path, capsys):
    out, runs = tmp_path / "models" / "gbm_t.json", tmp_path / "runs.jsonl"
    out.parent.mkdir()
    assert cli(*tables, out, runs=runs) == 0
    model = load_model(out)
    assert isinstance(model, GradientBoosting) and 0 <= model.threshold <= 1
    report = json.loads(out.with_suffix(".report.json").read_text())
    assert report["rows"]["train"] > report["rows"]["validation"] > 0 and report["test_scored_once"] is True
    assert report["dt_ranges"]["train"][1] < report["dt_ranges"]["validation"][0]
    assert report["dt_ranges"]["validation"][1] < report["dt_ranges"]["test"][0]
    assert "V2" not in report["features"] and report["v_columns_kept"] == 2
    got = {r["name"]: r for r in load_runs(runs)}
    assert set(got) == {"real-ieee-never", "real-ieee-nb", "real-ieee-gbm"}
    gbm_metrics = got["real-ieee-gbm"]["metrics"]
    for key in ("pr_auc", "roc_auc", "precision", "recall", "f1", "alerts", "top1pct_precision", "top1pct_recall",
                "fraud_rate", "rows"):
        assert key in gbm_metrics
    assert gbm_metrics["pr_auc"] > got["real-ieee-never"]["metrics"]["pr_auc"]
    assert report["results"]["gbm"]["test"]["intervals"]["precision"] is not None
    assert "Done." in capsys.readouterr().out
    assert not any(n.startswith("final-test-") for n in got)


def test_second_scoring_of_the_same_version_and_file_is_refused(tables, tmp_path, capsys):
    runs = tmp_path / "runs.jsonl"
    assert cli(*tables, tmp_path / "gbm_a.json", runs=runs) == 0
    assert cli(*tables, tmp_path / "gbm_b.json", runs=runs) == 2
    assert "one look" in capsys.readouterr().err and not (tmp_path / "gbm_b.json").exists()
    assert cli(*tables, tmp_path / "gbm_c.json", version="gbm-ieee-other", runs=runs) == 0
    assert cli(*tables, tmp_path / "gbm_d.json", runs=runs, extra=["--allow-repeat"]) == 0
    assert len(load_runs(runs)) == 9


def test_existing_output_is_never_overwritten(tables, tmp_path, capsys):
    out = tmp_path / "gbm_m.json"
    out.write_text("keep me")
    assert cli(*tables, out, runs=tmp_path / "r.jsonl") == 2
    assert out.read_text() == "keep me" and not (tmp_path / "r.jsonl").exists()


def test_out_inside_data_and_paysim_inputs_are_refused(tables, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    assert cli(*tables, tmp_path / "data" / "gbm_m.json", runs=tmp_path / "r.jsonl") == 2
    assert cli(*tables, "data/m.json", runs=tmp_path / "r.jsonl") == 2
    processed = tmp_path / "data" / "processed"
    processed.mkdir()
    (processed / "train_sample.csv").write_text("a\n1\n")
    assert cli(processed / "train_sample.csv", tables[1], tmp_path / "gbm_ok.json", runs=tmp_path / "r.jsonl") == 2
    assert "PaySim" in capsys.readouterr().err and not (tmp_path / "gbm_ok.json").exists()


@pytest.mark.parametrize("mutate,text", [
    (lambda d: d.drop(columns=["isFraud"]), "isFraud"),
    (lambda d: d.drop(columns=["TransactionDT"]), "TransactionDT"),
    (lambda d: d.drop(columns=["TransactionID"]), "TransactionID"),
    (lambda d: pd.concat([d, d.iloc[:1]]), "duplicate"),
    (lambda d: d.assign(TransactionDT=d["TransactionDT"].where(d.index != 3)), "TransactionDT"),
    (lambda d: d.assign(isFraud=d["isFraud"] + 2), "isFraud"),
])
def test_bad_tables_are_refused_with_a_fixed_sentence(tables, tmp_path, capsys, mutate, text):
    t, i = tables
    mutate(pd.read_csv(t)).to_csv(t, index=False)
    assert cli(t, i, tmp_path / "gbm_m.json", runs=tmp_path / "r.jsonl") == 2
    err = capsys.readouterr().err
    assert text in err and not (tmp_path / "gbm_m.json").exists() and not (tmp_path / "r.jsonl").exists()


def test_garbage_csv_is_refused_without_echoing_it(tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    bad.write_bytes(b"\xff\xfe\x00SECRETSTUFF")
    ok = tmp_path / "ok.csv"
    ok.write_text("TransactionID\n1\n")
    assert cli(bad, ok, tmp_path / "gbm_m.json", runs=tmp_path / "r.jsonl") == 2
    assert "SECRETSTUFF" not in capsys.readouterr().err


def test_validation_and_test_never_leak_into_the_model_or_threshold(tmp_path):
    """Flip only the TEST labels: the saved model and threshold must be byte-identical; test metrics must change."""
    a = make_ieee(tmp_path, name="a")
    b = make_ieee(tmp_path, name="b", flip_test_labels=True)
    rep = {}
    for key, (t, i) in (("a", a), ("b", b)):
        out = tmp_path / f"gbm_{key}.json"
        assert cli(t, i, out, runs=tmp_path / f"{key}.jsonl") == 0
        rep[key] = json.loads(out.with_suffix(".report.json").read_text())
    assert (tmp_path / "gbm_a.json").read_bytes().replace(b"gbm-ieee-t", b"") == \
        (tmp_path / "gbm_b.json").read_bytes().replace(b"gbm-ieee-t", b"")
    assert rep["a"]["results"]["gbm"]["validation"] == rep["b"]["results"]["gbm"]["validation"]
    assert rep["a"]["results"]["nb"]["validation"]["threshold"] == rep["b"]["results"]["nb"]["validation"]["threshold"]
    assert rep["a"]["results"]["gbm"]["test"]["pr_auc"] != rep["b"]["results"]["gbm"]["test"]["pr_auc"]


def test_threshold_comes_from_validation_only(tables, tmp_path, monkeypatch):
    """Mutation check: if the threshold were chosen on test rows the saved value would follow the test labels."""
    seen = {}
    real = rd.best_f1_threshold

    def spy(y, p):
        seen.setdefault("calls", []).append(len(y))
        return real(y, p)

    monkeypatch.setattr(rd, "best_f1_threshold", spy)
    assert cli(*tables, tmp_path / "gbm_m.json", runs=tmp_path / "r.jsonl") == 0
    report = json.loads((tmp_path / "gbm_m.report.json").read_text())
    assert seen["calls"] == [report["rows"]["validation"]] * 2


def test_never_fraud_baseline_and_metric_edge_cases():
    base = rd.never_fraud_metrics([0, 0, 1, 0])
    assert base["pr_auc"] == 0.25 and base["roc_auc"] == 0.5 and base["recall"] == 0.0
    none = rd.score_metrics([0, 0, 0], [0.1, 0.2, 0.3], 0.5)
    assert none["pr_auc"] is None and none["roc_auc"] is None and none["alerts"] == 0
    assert rd.never_fraud_metrics([0, 0])["pr_auc"] is None
