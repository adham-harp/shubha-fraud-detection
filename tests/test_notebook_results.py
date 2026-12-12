"""notebooks/03_model_results.ipynb, last section: shows the logged final-test-* rows, scores nothing."""

import json
from pathlib import Path

import pandas as pd
import pytest

from shubha.tracking import log_run

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "03_model_results.ipynb"
HEADING = "## Final test results logged so far"
NOTE_START = "The held-out range has been scored three times"
NOTE = (NOTE_START + ": nb-v1 and nb-v2 in Phase 1, and nb-v3 after the feature search. "
        "No further model may be scored on it.")
FORBIDDEN = ("evaluate_csv", "final_evaluation", "predict_proba", ".save(", "read_csv", "test_natural", "train_model")


def new_section():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    start = next((i for i, c in enumerate(cells)
                  if c["cell_type"] == "markdown" and "".join(c["source"]).startswith(HEADING)), None)
    assert start is not None, f"the notebook has no section starting with {HEADING!r}"
    return cells[start:]


def source(cell):
    return "".join(cell["source"])


@pytest.fixture
def project(tmp_path):
    """A tiny project folder: experiments/runs.jsonl with three models' final runs, docs/data_split.md, notebooks/."""
    (tmp_path / "notebooks").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "data_split.md").write_text("# Split\n\nIntro.\n\n" + NOTE + "\n\nEnd.\n", encoding="utf-8")
    runs = tmp_path / "experiments" / "runs.jsonl"
    log_run("validation-natural", {"strategy": "natural"}, {"precision": 0.5}, path=runs)  # not a final-test run
    for version, threshold, fp in (("nb-v1", 0.5, 432), ("nb-v2", 0.5, 432), ("nb-v3", 0.9, 0)):
        for name, extra in (("all steps (1-743)", 0), ("held-out (251-743)", 1)):
            log_run(f"final-test-{version}", {"range": name, "threshold": threshold, "step_range": None},
                    {"precision": 0.79, "recall": 0.99, "f1": 0.88, "tp": 1628 - extra, "fp": fp, "fn": 15,
                     "tn": 10_000},
                    path=runs, model_version=version)
    return tmp_path


class _Markdown:
    """Stand-in for IPython.display.Markdown when IPython is not installed (only .data is used)."""

    def __init__(self, data):
        self.data = data


_Markdown.__name__ = "Markdown"


def _ensure_ipython_display(monkeypatch):
    """The notebook imports IPython.display. IPython comes with ipykernel (requirements.txt), but these tests
    only need its display() and Markdown, so they also run in an environment without it."""
    try:
        import IPython.display  # noqa: F401
    except ImportError:
        import sys
        import types

        package = types.ModuleType("IPython")
        display_module = types.ModuleType("IPython.display")
        display_module.Markdown = _Markdown
        display_module.display = lambda *objects, **kwargs: None
        package.display = display_module
        monkeypatch.setitem(sys.modules, "IPython", package)
        monkeypatch.setitem(sys.modules, "IPython.display", display_module)


def run_cells(cells, monkeypatch, project):
    """Execute the code cells like a notebook would, collecting what they display."""
    shown = []
    _ensure_ipython_display(monkeypatch)
    monkeypatch.setattr("IPython.display.display", lambda *objects, **kwargs: shown.extend(objects))
    monkeypatch.chdir(project / "notebooks")
    namespace = {"__name__": "__main__"}
    for cell in cells:
        if cell["cell_type"] == "code":
            exec(compile(source(cell), "<notebook cell>", "exec"), namespace)
    return shown


def test_the_notebook_has_a_final_results_section_with_code():
    cells = new_section()
    assert any(c["cell_type"] == "code" for c in cells)
    intro = source(cells[0])
    assert "experiments/runs.jsonl" in intro and "scores nothing" in intro and "writes no model file" in intro


def test_the_new_section_never_scores_trains_or_saves():
    for cell in new_section():
        if cell["cell_type"] == "code":
            for word in FORBIDDEN:
                assert word not in source(cell), f"{word!r} must not appear in the new section"


def test_it_shows_the_three_models_side_by_side_for_each_range(monkeypatch, project):
    shown = run_cells(new_section(), monkeypatch, project)
    frames = [o for o in shown if isinstance(o, pd.DataFrame)]
    texts = [o.data for o in shown if o.__class__.__name__ == "Markdown"]
    assert len(frames) == 2  # one table per step range
    for frame in frames:
        assert list(frame.columns) == ["nb-v1", "nb-v2", "nb-v3"]
        assert list(frame.index)[:4] == ["threshold", "precision", "recall", "f1"]
        assert frame.loc["threshold"].tolist() == ["0.5", "0.5", "0.9"]
        assert frame.loc["fp"].tolist() == ["432", "432", "0"]
    joined = "\n".join(texts)
    assert "all steps (1-743)" in joined and "held-out (251-743)" in joined  # the range of every number is named
    assert frames[0].loc["tp"].tolist()[0] == "1,628" and frames[1].loc["tp"].tolist()[0] == "1,627"


def test_it_shows_the_honest_note_exactly_as_written_in_docs_data_split(monkeypatch, project):
    shown = run_cells(new_section(), monkeypatch, project)
    joined = "\n".join(o.data for o in shown if o.__class__.__name__ == "Markdown")
    assert NOTE in joined
    (project / "docs" / "data_split.md").write_text(
        (project / "docs" / "data_split.md").read_text(encoding="utf-8").replace("three times", "four times"),
        encoding="utf-8")
    shown = run_cells(new_section(), monkeypatch, project)
    assert "four times" in "\n".join(o.data for o in shown if o.__class__.__name__ == "Markdown")


def test_a_missing_note_stops_the_notebook_instead_of_dropping_it(monkeypatch, project):
    (project / "docs" / "data_split.md").write_text("# Split\n\nNothing about the held-out range here.\n",
                                                    encoding="utf-8")
    with pytest.raises(AssertionError, match="honest note is missing"):
        run_cells(new_section(), monkeypatch, project)


def test_running_the_section_writes_no_file(monkeypatch, project):
    before = sorted(p.relative_to(project).as_posix() for p in project.rglob("*"))
    run_cells(new_section(), monkeypatch, project)
    assert sorted(p.relative_to(project).as_posix() for p in project.rglob("*")) == before


def test_the_saved_notebook_already_shows_the_executed_section():
    code_cells = [c for c in new_section() if c["cell_type"] == "code"]
    outputs = json.dumps([c.get("outputs") for c in code_cells])
    for needle in ("nb-v1", "nb-v2", "nb-v3", "held-out (251-743)", NOTE_START):
        assert needle in outputs, f"the saved outputs do not contain {needle!r}; execute the new cells"


def test_the_section_still_works_when_every_scoring_and_saving_function_raises(monkeypatch, project):
    """Behaviour, not a word list: even through an alias, nothing in the section may score, train, read CSVs or save."""
    def boom(*args, **kwargs):
        raise AssertionError("the final-results section must not score, train, read a CSV or save a model")

    for target in ("shubha.ai.evaluate.evaluate_csv", "shubha.ai.final_eval.final_evaluation",
                   "shubha.ai.train.train_model",
                   "shubha.ai.naive_bayes.NaiveBayes.save", "shubha.ai.naive_bayes.NaiveBayes.predict_proba",
                   "shubha.ai.naive_bayes.NaiveBayes.fit", "pandas.read_csv"):
        monkeypatch.setattr(target, boom)
    shown = run_cells(new_section(), monkeypatch, project)
    assert len([o for o in shown if isinstance(o, pd.DataFrame)]) == 2


def test_the_cell_that_scores_the_test_set_refuses_to_run_without_an_explicit_flag(monkeypatch):
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    scoring = [c for c in cells if c["cell_type"] == "code" and "evaluate_csv(test_path" in source(c)]
    assert len(scoring) == 1
    monkeypatch.delenv("SHUBHA_ALLOW_TEST_SCORING", raising=False)
    with pytest.raises(RuntimeError, match="held-out"):
        exec(compile(source(scoring[0]), "<cell 5>", "exec"), {})
    # with the flag the guard lets go; the empty namespace then stops at the first name, so nothing is scored
    monkeypatch.setenv("SHUBHA_ALLOW_TEST_SCORING", "1")
    with pytest.raises(NameError):
        exec(compile(source(scoring[0]), "<cell 5>", "exec"), {})


def test_models_are_ordered_by_version_number_and_thresholds_are_not_rounded(monkeypatch, tmp_path):
    (tmp_path / "notebooks").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "data_split.md").write_text(NOTE + "\n", encoding="utf-8")
    runs = tmp_path / "experiments" / "runs.jsonl"
    for version, threshold in (("nb-v10", 0.85), ("nb-v2", 0.5), ("nb-v1", 0.5)):
        log_run(f"final-test-{version}", {"range": "held-out (251-743)", "threshold": threshold},
                {"precision": 0.9, "recall": 0.9, "f1": 0.9, "tp": 9, "fp": 1, "fn": 1, "tn": 99}, path=runs,
                model_version=version)
    frame = [o for o in run_cells(new_section(), monkeypatch, tmp_path) if isinstance(o, pd.DataFrame)][0]
    assert list(frame.columns) == ["nb-v1", "nb-v2", "nb-v10"]
    assert frame.loc["threshold"].tolist() == ["0.5", "0.5", "0.85"]


def test_repeated_and_incomplete_log_rows_are_reported_not_hidden(monkeypatch, project, capsys):
    runs = project / "experiments" / "runs.jsonl"
    log_run("final-test-nb-v1", {"range": "held-out (251-743)", "threshold": 0.5},
            {"precision": 0.1, "recall": 0.1, "f1": 0.1, "tp": 1, "fp": 1, "fn": 1, "tn": 1}, path=runs,
            model_version="nb-v1")
    log_run("final-test-nb-v9", {"threshold": 0.5}, {"precision": 0.1}, path=runs, model_version="nb-v9")  # no range
    shown = run_cells(new_section(), monkeypatch, project)
    printed = capsys.readouterr().out
    assert "1 repeated run(s)" in printed and "nb-v1" in printed
    assert "without a range were skipped" in printed
    held_out = [o for o in shown if isinstance(o, pd.DataFrame)][1]
    assert held_out.loc["precision", "nb-v1"] == "79.00%"  # the first look is shown, not the repeat


def test_a_clear_error_when_runs_jsonl_cannot_be_found(monkeypatch, tmp_path):
    (tmp_path / "notebooks").mkdir()
    with pytest.raises(FileNotFoundError, match="experiments/runs.jsonl"):
        run_cells(new_section(), monkeypatch, tmp_path)


def test_the_section_was_executed_separately_so_it_claims_no_execution_number():
    for cell in new_section():
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None
