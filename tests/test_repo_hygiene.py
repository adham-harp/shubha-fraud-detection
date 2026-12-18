"""CLAUDE.md rule 1: data, databases and pickles must never be committed. .gitignore has to cover them."""

import re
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
    "models/model.pkl", "models/model.pickle",
])
def test_data_and_generated_files_are_ignored(path):
    result = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT)
    assert result.returncode == 0, f"{path} is not covered by .gitignore"


def test_no_data_or_database_file_is_tracked():
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    bad = [p for p in tracked if p.lower().endswith((".csv", ".db", ".sqlite", ".sqlite3", ".pkl", ".pickle"))]
    assert bad == []


def test_no_notebook_saves_a_file_without_checking_it_does_not_exist():
    """CLAUDE.md: model files are never overwritten (re-running a notebook headless must not replace a model file).
    No notebook may save to models/nb_v4.json, the only model kept in the repository."""
    import json

    for notebook in sorted((ROOT / "notebooks").glob("*.ipynb")):
        for number, cell in enumerate(json.loads(notebook.read_text(encoding="utf-8"))["cells"]):
            source = "".join(cell["source"]) if cell["cell_type"] == "code" else ""
            if ".save(" in source:
                assert ".exists()" in source, f"{notebook.name} cell {number} saves without an exists() check"
                assert "nb_v4" not in source, f"{notebook.name} cell {number} could overwrite models/nb_v4.json"


def test_the_retired_models_stay_out_of_the_repository():
    """nb_v1.json to nb_v3.json trained on other data sets and were removed (they stay in git history). Re-running an
    old command must not bring them back unnoticed."""
    for name in ("nb_v1.json", "nb_v2.json", "nb_v3.json"):
        assert not (ROOT / "models" / name).exists(), f"models/{name} is retired; recover it from git history if needed"


def test_claude_md_describes_the_latest_model():
    """CLAUDE.md names models/nb_v4.json (feature set v3, threshold saved inside), and no retired file as present."""
    import json

    saved = json.loads((ROOT / "models" / "nb_v4.json").read_text(encoding="utf-8"))
    assert 0 < saved["threshold"] <= 1 and saved["feature_set"] == "v3" and saved["model_version"] == "nb-v4"
    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert "`models/nb_v4.json`" in claude and "feature set v3" in claude
    assert "Never overwrite a model file; train a new version." in claude
    assert ("`models/nb_v1.json`" not in claude and "`models/nb_v2.json`" not in claude
            and "models/nb_v2.json\"" not in claude)


def test_notebook_03_has_no_scoring_cell_and_no_test_scoring_flag():
    """Notebook 03 only reads experiments/runs.jsonl; nothing in the notebooks scores the test set."""
    import json

    for notebook in sorted((ROOT / "notebooks").glob("*.ipynb")):
        for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
            source = "".join(cell["source"])
            assert "SHUBHA_ALLOW_TEST_SCORING" not in source and "evaluate_csv" not in source, notebook.name


def test_only_the_current_model_file_is_tracked():
    tracked = subprocess.run(["git", "ls-files", "models"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert tracked and all(re.fullmatch(r"models/nb_[A-Za-z0-9_]+\.json", name) for name in tracked), tracked
