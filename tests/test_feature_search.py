"""experiments/feature_search/run.py: candidate features and the counting shortcut used to score 1.27 million rows."""

import importlib.util
import random
from pathlib import Path

import pandas as pd
import pytest

from shubha.ai.features import extract_features
from shubha.ai.features_v2 import extract_features_v2

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("feature_search_run", ROOT / "experiments" / "feature_search" / "run.py")
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)  # importing must have no side effects: main() only runs from the command line


def row(**kw):
    base = {"step": 30, "type": "TRANSFER", "amount": 100.0, "nameOrig": "C1", "oldbalanceOrg": 100.0,
            "newbalanceOrig": 0.0, "nameDest": "C2", "oldbalanceDest": 0.0, "newbalanceDest": 100.0}
    base.update(kw)
    return base


def test_the_base_and_orig_state_features_come_from_the_project_code():
    r = row()
    features = run.row_features(r)
    assert list(features) == run.ALL
    assert [features[name] for name in run.BASE] == extract_features(r)
    assert features["orig_state"] == extract_features_v2(r)[2] == "exact_empty"


@pytest.mark.parametrize("amount, expected", [(0.5, "0"), (100, "0"), (100.01, "1"), (1000, "1"), (1000.01, "2"),
                                              (10_000, "2"), (31_622.7, "3"), (31_622.8, "4"), (100_000, "4"),
                                              (1_000_000, "6"),
                                              (10_000_000, "8"), (1e8, "9")])
def test_amount_fine_uses_the_search_bins(amount, expected):
    assert run.row_features(row(amount=amount))["amount_fine"] == expected


@pytest.mark.parametrize("step, expected", [(1, "0"), (5, "0"), (6, "1"), (23, "3"), (24, "0"), (30, "1"), (743, "3")])
def test_hour_is_the_six_hour_block_of_the_day(step, expected):
    assert run.row_features(row(step=step))["hour"] == expected


def test_destination_and_origin_consistency_features():
    ok = run.row_features(row(oldbalanceDest=50.0, newbalanceDest=150.0, newbalanceOrig=0.0))
    assert (ok["dest_consistent"], ok["orig_consistent"], ok["dest_new_zero"], ok["dest_kind"]) == ("yes", "yes", "no",
        "C")
    off = run.row_features(row(nameDest="M7", oldbalanceDest=50.0, newbalanceDest=0.0, newbalanceOrig=20.0))
    assert (off["dest_consistent"], off["orig_consistent"], off["dest_new_zero"], off["dest_kind"]) == ("no", "no",
        "yes", "M")


def _toy_frame(n, seed):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        fraud = rng.random() < 0.2
        old = rng.choice([0.0, 50.0, 5_000.0, 200_000.0, 2_000_000.0])
        amount = old if fraud and old else rng.choice([10.0, 400.0, 20_000.0, 150_000.0])
        new = 0.0 if fraud else max(old - amount, 0.0) + rng.choice([0.0, 5.0])
        rows.append(row(step=rng.randint(1, 743), type=rng.choice(["TRANSFER", "CASH_OUT", "PAYMENT"]), amount=amount,
                        oldbalanceOrg=old, newbalanceOrig=new, nameDest=rng.choice(["C1", "M1"]),
                        oldbalanceDest=rng.choice([0.0, 300.0]), newbalanceDest=rng.choice([0.0, 300.0, 700.0]),
                        isFraud=int(fraud)))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("cols", [run.BASE, ["type", "amount_band", "orig_state"], run.BASE + ["hour", "amount_fine"]])
def test_counting_unique_combinations_equals_scoring_every_row(cols):
    fit, dev = _toy_frame(300, 1), _toy_frame(500, 2)
    context = run.make_context(fit, fit, dev)  # the toy "validation" is the fit frame
    model = run.fit_model(cols, context)
    threshold = 0.5

    got = run.dev_metrics(model, cols, context["dev_counts"], threshold)

    features = [run.row_features(r) for r in dev.to_dict("records")]
    probabilities = model.predict_proba([[f[c] for c in cols] for f in features])
    labels = dev["isFraud"].tolist()
    expected = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for p, y in zip(probabilities, labels):
        expected[("tp" if y else "fp") if p >= threshold else ("fn" if y else "tn")] += 1
    assert {k: got[k] for k in expected} == expected
    assert got["precision"] == pytest.approx(expected["tp"] / max(expected["tp"] + expected["fp"], 1))


def test_search_run_chooses_the_threshold_on_validation_only():
    fit, val, dev = _toy_frame(300, 1), _toy_frame(200, 3), _toy_frame(500, 2)
    context = run.make_context(fit, val, dev)
    result = run.search_run(run.BASE, context)
    from shubha.ai.evaluate import choose_threshold

    model = run.fit_model(run.BASE, context)
    probabilities = model.predict_proba([[f[c] for c in run.BASE] for f in context["val_features"]])
    assert result["threshold"] == choose_threshold(val["isFraud"].tolist(), probabilities, min_recall=0.8)["threshold"]
    assert result["dev_fraud"] == int(dev["isFraud"].sum()) and result["dev_legit"] == int((dev["isFraud"] == 0).sum())
