"""Final test-set check: each model, on the whole test set and on the held-out range, logged."""

import pandas as pd
import pytest

from shubha.ai.final_eval import RANGES, final_evaluation
from shubha.ai.naive_bayes import NaiveBayes
from shubha.tracking import load_runs


@pytest.fixture
def setup(tmp_path):
    rows = pd.DataFrame([
        {"step": 10, "type": "TRANSFER", "amount": 20, "oldbalanceOrg": 20, "oldbalanceDest": 0, "isFraud": 1},
        {"step": 300, "type": "TRANSFER", "amount": 20, "oldbalanceOrg": 20, "oldbalanceDest": 0, "isFraud": 1},
        {"step": 400, "type": "PAYMENT", "amount": 10, "oldbalanceOrg": 20, "oldbalanceDest": 10, "isFraud": 0},
    ])
    csv = tmp_path / "test.csv"
    rows.to_csv(csv, index=False)
    model = NaiveBayes(model_version="nb-a").fit([["PAYMENT", "low", "0-25", "no"],
                                                  ["TRANSFER", "low", "100", "yes"]], [0, 1])
    old = tmp_path / "a.json"
    model.save(old)
    model.model_version, model.threshold = "nb-b", 0.6
    new = tmp_path / "b.json"
    model.save(new)
    return csv, old, new


def test_ranges_match_docs_data_split():
    assert RANGES == {"all steps (1-720)": None, "held-out (241-720)": (241, 720)}


def test_every_model_and_range_is_reported_and_logged(setup, tmp_path):
    csv, old, new = setup
    runs_path = tmp_path / "runs.jsonl"
    table = final_evaluation(csv, [(old, 0.5), (new, None)], runs_path=runs_path)
    assert [(r["model_version"], r["range"]) for r in table] == [
        ("nb-a", "all steps (1-720)"), ("nb-a", "held-out (241-720)"),
        ("nb-b", "all steps (1-720)"), ("nb-b", "held-out (241-720)")]
    assert table[2]["threshold"] == 0.6  # the threshold saved in the model is used
    assert table[0]["tp"] + table[0]["fn"] == 2 and table[1]["tp"] + table[1]["fn"] == 1
    runs = load_runs(runs_path)
    assert len(runs) == 4 and all(r["name"].startswith("final-test-") for r in runs)
    assert runs[1]["params"]["step_range"] == [241, 720]


def test_a_model_without_threshold_needs_one(setup, tmp_path):
    csv, old, _ = setup
    with pytest.raises(ValueError):
        final_evaluation(csv, [(old, None)], runs_path=None)


@pytest.mark.parametrize("text, expected", [
    ("models/old_model.json:0.5", ("models/old_model.json", 0.5)),
    ("models/nb_v3.json", ("models/nb_v3.json", None)),
    (r"C:\models\nb_v3.json", (r"C:\models\nb_v3.json", None)),
    (r"C:\models\old_model.json:0.5", (r"C:\models\old_model.json", 0.5)),
])
def test_model_argument_parsing(text, expected):
    from shubha.ai.final_eval import parse_model_arg

    assert parse_model_arg(text) == expected


def test_every_threshold_is_checked_before_any_model_is_scored(setup, tmp_path):
    csv, old, new = setup
    runs_path = tmp_path / "runs.jsonl"
    with pytest.raises(ValueError):
        final_evaluation(csv, [(old, 0.5), (new, 5.0)], runs_path=runs_path)
    assert load_runs(runs_path) == []  # nothing was scored or logged


def test_a_model_already_evaluated_on_the_test_set_is_refused(setup, tmp_path):
    csv, old, new = setup
    runs_path = tmp_path / "runs.jsonl"
    final_evaluation(csv, [(old, 0.5)], runs_path=runs_path)
    before = load_runs(runs_path)
    with pytest.raises(ValueError, match="already"):
        final_evaluation(csv, [(old, 0.5), (new, None)], runs_path=runs_path)
    assert load_runs(runs_path) == before  # nothing new was scored or logged, not even for the new model
    again = final_evaluation(csv, [(old, 0.5)], runs_path=runs_path, allow_repeat=True)
    assert len(again) == 2 and len(load_runs(runs_path)) == 4


def test_the_same_model_listed_twice_is_refused_before_scoring(setup, tmp_path):
    csv, old, _ = setup
    runs_path = tmp_path / "runs.jsonl"
    with pytest.raises(ValueError, match="twice"):
        final_evaluation(csv, [(old, 0.5), (old, 0.5)], runs_path=runs_path)
    assert load_runs(runs_path) == []


def test_the_guard_compares_resolved_test_paths(setup, tmp_path, monkeypatch):
    csv, old, _ = setup
    runs_path = tmp_path / "runs.jsonl"
    monkeypatch.chdir(tmp_path)
    final_evaluation(csv.name, [(old, 0.5)], runs_path=runs_path)  # relative path
    with pytest.raises(ValueError, match="already"):
        final_evaluation(csv, [(old, 0.5)], runs_path=runs_path)  # the same file by its absolute path


def test_a_threshold_override_is_refused_for_a_model_that_has_a_saved_threshold(setup, tmp_path):
    csv, old, new = setup  # `new` saved its threshold (0.6) inside the file; `old` did not
    runs_path = tmp_path / "runs.jsonl"
    for override in (0.2, 0.6):
        with pytest.raises(ValueError, match="saved threshold"):
            final_evaluation(csv, [(new, override)], runs_path=runs_path)
    assert load_runs(runs_path) == []  # refused before anything was scored
    assert final_evaluation(csv, [(new, None)], runs_path=runs_path)[0]["threshold"] == 0.6
    # an old file without a saved threshold: allowed
    assert final_evaluation(csv, [(old, 0.5)], runs_path=runs_path)[0]["threshold"] == 0.5


def test_a_threshold_outside_0_1_is_refused_for_a_model_without_a_saved_threshold(setup, tmp_path):
    csv, old, _ = setup
    with pytest.raises(ValueError, match="between 0 and 1"):
        final_evaluation(csv, [(old, 5.0)], runs_path=tmp_path / "runs.jsonl")
