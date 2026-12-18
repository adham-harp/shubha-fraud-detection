"""The four course notebooks analyse Shubha-Sim, are saved executed, and never touch a test file.

00, 01 and 02 read only the training sample. 03 scores nothing: it reads experiments/runs.jsonl.
"""

import json
import re
from pathlib import Path

import pytest

from shubha.tracking import log_run

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("00_data_inspection", "01_eda", "02_statistics", "03_model_results")
FORBIDDEN_FILES = ("test_natural", "held_out", "console_range", "clean.csv")
FORBIDDEN_CALLS = ("evaluate_csv", "final_evaluation", "predict_proba", "train_model", ".save(", ".fit(",
                   "SHUBHA_ALLOW_TEST_SCORING")
OTHER_DATA = ("paysim", "ealaxi", "ieee", "PS_log", "nb_v3")


def cells(name):
    return json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text(encoding="utf-8"))["cells"]


def source(cell):
    return "".join(cell["source"])


def code_cells(name):
    return [c for c in cells(name) if c["cell_type"] == "code"]


def output_text(cell):
    if cell["cell_type"] != "code":
        return ""
    parts = []
    for out in cell.get("outputs", []):
        parts.append("".join(out.get("text", [])))
        parts.append("".join(out.get("data", {}).get("text/plain", [])))
    return "\n".join(parts)


@pytest.mark.parametrize("name", NAMES)
def test_the_notebook_is_saved_executed_without_errors(name):
    for cell in code_cells(name):
        assert cell["execution_count"] is not None, "run the notebook with nbclient and save it"
        assert all(out["output_type"] != "error" for out in cell["outputs"])
    assert any(c["outputs"] for c in code_cells(name))


@pytest.mark.parametrize("name", NAMES)
def test_no_notebook_opens_a_test_file_or_scores_anything(name):
    for cell in code_cells(name):
        text = source(cell)
        for word in FORBIDDEN_FILES + FORBIDDEN_CALLS:
            assert word not in text, f"{name}: {word!r} must not appear"


@pytest.mark.parametrize("name", NAMES)
def test_no_notebook_mentions_another_data_set(name):
    whole = "\n".join(source(c) + output_text(c) for c in cells(name) if c["cell_type"] != "raw").lower()
    for word in OTHER_DATA:
        assert word.lower() not in whole, f"{name} still mentions {word}"
    assert re.search(r"[\u0600-\u06FF]", whole) is None


@pytest.mark.parametrize("name", NAMES[:3])
def test_the_data_notebooks_read_the_training_sample(name):
    assert any("train_sample.csv" in source(c) for c in code_cells(name))
    assert any("sim_spec" in source(c) or "Shubha-Sim" in source(c) for c in cells(name))


def test_the_saved_results_match_the_experiment_log():
    runs = [json.loads(line) for line in (ROOT / "experiments" / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    validation = next(r for r in reversed(runs) if r["name"] == "validation-nb-v4")
    finals = [r for r in runs if r["name"] == "final-test-nb-v4"]
    assert finals
    shown = "\n".join(output_text(c) for c in code_cells("03_model_results"))
    assert f"validation threshold: {validation['metrics']['threshold']}" in shown
    for run in finals:
        assert run["params"]["range"] in shown
    first = {}
    for run in finals:
        first.setdefault(run["params"]["range"], run)
    html = json.dumps([c["outputs"] for c in code_cells("03_model_results")])
    for run in first.values():
        assert f"{run['metrics']['tp']:,}" in html
        assert f"{run['metrics']['precision']:.2%}" in html


@pytest.fixture
def project(tmp_path):
    (tmp_path / "notebooks").mkdir()
    runs = tmp_path / "experiments" / "runs.jsonl"
    table = [{"threshold": t / 10, "precision": 0.5 + t / 30, "recall": 1 - t / 20, "f1": 0.7, "tp": 9, "fp": 1,
              "fn": 2, "tn": 88} for t in range(1, 10)]
    log_run("validation-nb-v4", {}, {"threshold": 0.9, "table": table}, path=runs, model_version="nb-v4")
    part = {"precision": 0.9, "recall": 0.8, "f1": 0.85, "tp": 8, "fp": 1, "fn": 2, "tn": 89}
    for name in ("all steps (1-10)", "held-out (5-10)"):
        log_run("final-test-nb-v4", {"range": name, "threshold": 0.9},
                {**part, "rules_only": dict(part), "nb_or_rules": dict(part)}, path=runs, model_version="nb-v4")
    return tmp_path


def run_03(project, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    monkeypatch.chdir(project / "notebooks")
    namespace = {"__name__": "__main__"}
    for cell in code_cells("03_model_results"):
        exec(compile(source(cell), "<notebook cell>", "exec"), namespace)
    return namespace


def test_notebook_03_runs_on_the_log_alone_and_scores_nothing(monkeypatch, project):
    def boom(*args, **kwargs):
        raise AssertionError("notebook 03 must not score, train, read a CSV or save a model")

    for target in ("shubha.ai.evaluate.evaluate_csv", "shubha.ai.final_eval.final_evaluation",
                   "shubha.ai.train.train_model", "shubha.ai.naive_bayes.NaiveBayes.save",
                   "shubha.ai.naive_bayes.NaiveBayes.predict_proba", "shubha.ai.naive_bayes.NaiveBayes.fit",
                   "pandas.read_csv"):
        monkeypatch.setattr(target, boom)
    before = sorted(p.relative_to(project).as_posix() for p in project.rglob("*"))
    namespace = run_03(project, monkeypatch)
    assert sorted(p.relative_to(project).as_posix() for p in project.rglob("*")) == before
    assert list(namespace["final"]) == ["all steps (1-10)", "held-out (5-10)"]
    assert len(namespace["result"]) == 6


def test_notebook_03_shows_the_first_look_not_a_repeat(monkeypatch, project):
    log_run("final-test-nb-v4", {"range": "held-out (5-10)", "threshold": 0.9},
            {"precision": 0.1, "recall": 0.1, "f1": 0.1, "tp": 1, "fp": 1, "fn": 1, "tn": 1,
             "rules_only": {"precision": 0.1, "recall": 0.1, "f1": 0.1, "tp": 1, "fp": 1, "fn": 1, "tn": 1},
             "nb_or_rules": {"precision": 0.1, "recall": 0.1, "f1": 0.1, "tp": 1, "fp": 1, "fn": 1, "tn": 1}},
            path=project / "experiments" / "runs.jsonl", model_version="nb-v4")
    namespace = run_03(project, monkeypatch)
    assert namespace["final"]["held-out (5-10)"]["metrics"]["precision"] == 0.9


def test_a_clear_error_when_runs_jsonl_cannot_be_found(monkeypatch, tmp_path):
    (tmp_path / "notebooks").mkdir()
    with pytest.raises(FileNotFoundError, match="experiments/runs.jsonl"):
        run_03(tmp_path, monkeypatch)
