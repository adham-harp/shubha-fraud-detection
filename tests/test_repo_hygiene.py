"""CLAUDE.md rule 1: data, databases and pickles must never be committed. .gitignore has to cover them."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@pytest.mark.parametrize("path", [
    "data/shubha.db", "data/shubha.db-journal", "data/shubha.db-wal", "data/shubha.db-shm",
    "data/shubha.db.loading", "data/other.sqlite", "data/raw/PS_20174392719_1491204439457_log.csv",
    "data/processed/train_sample.csv", "data/x.csv", "data/external/a.csv", "notebooks/dump.csv",
    "models/model.pkl", "models/model.pickle", "experiments/feature_search/cache.pkl",
])
def test_data_and_generated_files_are_ignored(path):
    result = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT)
    assert result.returncode == 0, f"{path} is not covered by .gitignore"


def test_no_data_or_database_file_is_tracked():
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    bad = [p for p in tracked if p.lower().endswith((".csv", ".db", ".sqlite", ".sqlite3", ".pkl", ".pickle"))]
    assert bad == []


def test_no_notebook_saves_a_file_without_checking_it_does_not_exist():
    """CLAUDE.md: model files are never overwritten (re-running a notebook headless must not replace nb_v1.json)."""
    import json

    for notebook in sorted((ROOT / "notebooks").glob("*.ipynb")):
        for number, cell in enumerate(json.loads(notebook.read_text(encoding="utf-8"))["cells"]):
            source = "".join(cell["source"]) if cell["cell_type"] == "code" else ""
            if ".save(" in source:
                assert ".exists()" in source, f"{notebook.name} cell {number} saves without an exists() check"


def test_claude_md_says_nb_v1_has_no_saved_threshold():
    """nb_v1.json has no threshold key; 0.5 is given by hand (nb_v1.json:0.5). CLAUDE.md must not say otherwise."""
    import json

    assert "threshold" not in json.loads((ROOT / "models" / "nb_v1.json").read_text(encoding="utf-8"))
    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert "nb_v1.json`: first saved model (no threshold inside; use 0.5)" in claude


def test_the_test_scoring_flag_is_documented_where_people_will_look():
    """The guard on notebook 03 cell 5 is explained in data_split.md (Rules) and in CLAUDE.md (Gotchas)."""
    flag = "SHUBHA_ALLOW_TEST_SCORING=1"
    split = (ROOT / "docs" / "data_split.md").read_text(encoding="utf-8")  # read_text turns CRLF into LF
    rules = split.split("## Rules")[1].split("## Effect on reported results")[0]
    assert flag in rules and "251 to 743" in rules and "never" in rules.lower() and "cell 5" in rules

    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    gotchas = claude.split("## Gotchas")[1]
    line = next(line for line in gotchas.splitlines() if flag in line)
    assert "251-743" in line and "never" in line.lower() and "cell 5" in line and "refuses" in line

    import json

    cells = json.loads((ROOT / "notebooks" / "03_model_results.ipynb").read_text(encoding="utf-8"))["cells"]
    scoring = next("".join(c["source"]) for c in cells if c["cell_type"] == "code" and "evaluate_csv(test_path" in "".join(c["source"]))
    assert "SHUBHA_ALLOW_TEST_SCORING" in scoring.split("evaluate_csv(test_path")[0]  # the guard comes before the scoring
