"""Final test-set check: each model, on the whole test set and on the held-out range, logged."""

import pandas as pd
import pytest

from shubha.ai.feature_sets import get_extractor
from shubha.ai.final_eval import RANGES, final_evaluation
from shubha.ai.naive_bayes import NaiveBayes
from shubha.tracking import load_runs


@pytest.fixture
def setup(tmp_path):
    rows = pd.DataFrame([
        {"step": 10, "type": "TRANSFER", "amount": 20, "amount_vs_avg": 4.0, "new_device": 1,
         "location_change": "foreign", "isFraud": 1},
        {"step": 300, "type": "TRANSFER", "amount": 20, "amount_vs_avg": 4.0, "new_device": 1,
         "location_change": "foreign", "isFraud": 1},
        {"step": 400, "type": "PAYMENT", "amount": 10, "amount_vs_avg": 1.0, "new_device": 0,
         "location_change": "same_city", "isFraud": 0},
    ])
    csv = tmp_path / "test.csv"
    rows.to_csv(csv, index=False)
    extract = get_extractor("v3")
    model = NaiveBayes(model_version="nb-a").fit([extract(r) for r in rows.to_dict("records")],
                                                 rows["isFraud"].tolist())
    model.threshold = 0.5
    a = tmp_path / "a.json"
    model.save(a)
    model.model_version, model.threshold = "nb-b", 0.6
    b = tmp_path / "b.json"
    model.save(b)
    return csv, a, b


def test_ranges_match_docs_data_split():
    assert RANGES == {"all steps (1-720)": None, "held-out (241-720)": (241, 720)}


def test_every_model_and_range_is_reported_and_logged(setup, tmp_path):
    csv, a, b = setup
    runs_path = tmp_path / "runs.jsonl"
    table = final_evaluation(csv, [a, b], runs_path=runs_path)
    assert [(r["model_version"], r["range"]) for r in table] == [
        ("nb-a", "all steps (1-720)"), ("nb-a", "held-out (241-720)"),
        ("nb-b", "all steps (1-720)"), ("nb-b", "held-out (241-720)")]
    assert table[0]["threshold"] == 0.5 and table[2]["threshold"] == 0.6  # the threshold saved in the model is used
    assert table[0]["tp"] + table[0]["fn"] == 2 and table[1]["tp"] + table[1]["fn"] == 1
    runs = load_runs(runs_path)
    assert len(runs) == 4 and all(r["name"].startswith("final-test-") for r in runs)
    assert runs[1]["params"]["step_range"] == [241, 720]


def test_a_model_without_a_saved_threshold_is_refused(setup, tmp_path):
    csv, a, _ = setup
    bare = NaiveBayes.load(a)
    bare.threshold = None
    bare.model_version = "nb-bare"
    path = tmp_path / "bare.json"
    bare.save(path)
    with pytest.raises(ValueError, match="no saved threshold"):
        final_evaluation(csv, [path], runs_path=None)


def test_a_model_already_evaluated_on_the_test_set_is_refused(setup, tmp_path):
    csv, a, b = setup
    runs_path = tmp_path / "runs.jsonl"
    final_evaluation(csv, [a], runs_path=runs_path)
    before = load_runs(runs_path)
    with pytest.raises(ValueError, match="already"):
        final_evaluation(csv, [a, b], runs_path=runs_path)
    assert load_runs(runs_path) == before  # nothing new was scored or logged, not even for the new model
    again = final_evaluation(csv, [a], runs_path=runs_path, allow_repeat=True)
    assert len(again) == 2 and len(load_runs(runs_path)) == 4


def test_the_same_model_listed_twice_is_refused_before_scoring(setup, tmp_path):
    csv, a, _ = setup
    runs_path = tmp_path / "runs.jsonl"
    with pytest.raises(ValueError, match="twice"):
        final_evaluation(csv, [a, a], runs_path=runs_path)
    assert load_runs(runs_path) == []


def test_the_guard_compares_resolved_test_paths(setup, tmp_path, monkeypatch):
    csv, a, _ = setup
    runs_path = tmp_path / "runs.jsonl"
    monkeypatch.chdir(tmp_path)
    final_evaluation(csv.name, [a], runs_path=runs_path)  # relative path
    with pytest.raises(ValueError, match="already"):
        final_evaluation(csv, [a], runs_path=runs_path)  # the same file by its absolute path
