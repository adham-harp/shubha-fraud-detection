"""threshold_table: hand-computed rows, monotonic alerts, and agreement with score_metrics."""
import json

import numpy as np

from shubha.ai import real_data
from tests.test_scenarios_real_train import go, make_tables, write

Y = [1, 1, 0, 0, 1, 0]
S = [0.9, 0.6, 0.6, 0.2, 0.1, 0.05]


def test_hand_computed_rows():
    rows = real_data.threshold_table(Y, S, [0.5, 0.95, 0.0])
    a, b, c = rows
    assert (a["alerts"], a["tp"], a["fp"], a["fn"]) == (3, 2, 1, 1)
    assert a["precision"] == 2 / 3 and a["recall"] == 2 / 3 and abs(a["f1"] - 2 / 3) < 1e-12
    assert (b["alerts"], b["precision"], b["recall"], b["f1"], b["fn"]) == (0, None, 0.0, 0.0, 3)
    assert (c["alerts"], c["tp"], c["fp"], c["fn"]) == (6, 3, 3, 0) and c["recall"] == 1.0


def test_score_equal_to_threshold_is_an_alert():
    assert real_data.threshold_table([1], [0.5], [0.5])[0]["alerts"] == 1


def test_no_fraud_slice_stays_finite():
    row = real_data.threshold_table([0, 0], [0.3, 0.9], [0.5])[0]
    assert row["recall"] == 0.0 and row["f1"] == 0.0 and row["precision"] == 0.0
    json.dumps(row, allow_nan=False)


def test_alerts_fall_as_threshold_rises():
    r = np.random.default_rng(1)
    rows = real_data.threshold_table(r.integers(0, 2, 500), r.random(500), real_data.THRESHOLD_GRID)
    alerts = [x["alerts"] for x in rows]
    assert alerts == sorted(alerts, reverse=True)
    assert all(x["tp"] + x["fp"] == x["alerts"] for x in rows)


def test_grid_adds_chosen_threshold_once():
    assert real_data.curve_grid(0.2) == real_data.THRESHOLD_GRID
    g = real_data.curve_grid(0.123456)
    assert 0.1235 in g and g == sorted(g) and len(g) == len(real_data.THRESHOLD_GRID) + 1


def test_chosen_threshold_row_equals_score_metrics():
    r = np.random.default_rng(2)
    y, s = r.integers(0, 2, 400), np.round(r.random(400), 3)
    m = real_data.score_metrics(y, s, 0.4)
    row = real_data.threshold_table(y, s, [0.4])[0]
    assert (row["tp"], row["fp"], row["fn"], row["alerts"]) == (m["tp"], m["fp"], m["fn"], m["alerts"])


def test_report_curves_match_score_metrics(tmp_path):
    df, ident = make_tables()
    report, _ = go(tmp_path, *write(tmp_path, df, ident))
    json.dumps(report, allow_nan=False)
    curves = report["curves"]
    assert set(curves) == {"grid", "validation", "test"}
    for part in ("validation", "test"):
        m = report["results"]["gbm"][part]
        row = next(r for r in curves[part] if r["threshold"] == round(m["threshold"], 4))
        assert row["alerts"] >= 0 and row["tp"] + row["fn"] == m["fraud_rows"]
        assert len(curves[part]) == len(curves["grid"])


def test_validation_only_report_has_no_test_curve(tmp_path):
    df, ident = make_tables()
    report, _ = go(tmp_path, *write(tmp_path, df, ident), validation_only=True)
    assert set(report["curves"]) == {"grid", "validation"}
