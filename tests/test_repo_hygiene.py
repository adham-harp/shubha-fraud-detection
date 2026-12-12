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
    """CLAUDE.md: model files are never overwritten (re-running a notebook headless must not replace a model file).
    No notebook may save to models/nb_v3.json, the only model kept in the repository."""
    import json

    for notebook in sorted((ROOT / "notebooks").glob("*.ipynb")):
        for number, cell in enumerate(json.loads(notebook.read_text(encoding="utf-8"))["cells"]):
            source = "".join(cell["source"]) if cell["cell_type"] == "code" else ""
            if ".save(" in source:
                assert ".exists()" in source, f"{notebook.name} cell {number} saves without an exists() check"
                assert "nb_v3" not in source, f"{notebook.name} cell {number} could overwrite models/nb_v3.json"


# sha256 of models/nb_v3.json (line endings normalised to LF). A model file is never overwritten: a changed
# model is a NEW file (nb_v4.json), so this value only changes if someone overwrites nb_v3.json by mistake.
NB_V3_SHA256 = "595af56f9118553b9027e2b9227265b99756bac9b9b290b85fbbd830c5026eb9"


def test_the_latest_model_file_is_unchanged():
    import hashlib

    data = (ROOT / "models" / "nb_v3.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == NB_V3_SHA256, "models/nb_v3.json was overwritten; train a new version"


def test_the_retired_models_stay_out_of_the_repository():
    """nb_v1.json and nb_v2.json were retired on 2026-12-11 (they stay in git history). Re-running the training cell of
    notebook 03 or an old command must not bring them back unnoticed."""
    for name in ("nb_v1.json", "nb_v2.json"):
        assert not (ROOT / "models" / name).exists(), f"models/{name} is retired; recover it from git history if needed"


def test_claude_md_describes_the_latest_model():
    """CLAUDE.md names models/nb_v3.json with its feature set and saved threshold, and no retired file as present."""
    import json

    saved = json.loads((ROOT / "models" / "nb_v3.json").read_text(encoding="utf-8"))
    assert saved["threshold"] == 0.9 and saved["feature_set"] == "v2" and saved["model_version"] == "nb-v3"
    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert ("`models/nb_v3.json`: feature set v2 (`type`, `amount_band`, `orig_state`), threshold 0.9 saved inside"
            in claude)
    assert "Never overwrite a model file; train a new version." in claude
    assert 'SHUBHA_MODEL="models/nb_v3.json"' in claude and "--model-version nb-v3" in claude
    assert ("`models/nb_v1.json`" not in claude and "`models/nb_v2.json`" not in claude
            and "models/nb_v2.json\"" not in claude)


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
    scoring = next("".join(c["source"]) for c in cells if c["cell_type"] == "code"
                   and "evaluate_csv(test_path" in "".join(c["source"]))
    # the guard comes before the scoring
    assert "SHUBHA_ALLOW_TEST_SCORING" in scoring.split("evaluate_csv(test_path")[0]


def test_real_data_models_and_reports_are_ignored_and_not_tracked():
    """Models trained on the user's real IEEE-CIS files stay on the user's computer (docs/real_data.md)."""
    import subprocess
    root = Path(__file__).resolve().parents[1]
    for name in ("models/gbm_ieee_v1.json", "models/gbm_ieee_v1.report.json", "models/anything.report.json"):
        ignored = subprocess.run(["git", "check-ignore", "-q", name], cwd=root).returncode
        assert ignored == 0, name
    tracked = subprocess.run(["git", "ls-files", "models"], cwd=root, capture_output=True, text=True).stdout.split()
    assert tracked and all(re.fullmatch(r"models/nb_[A-Za-z0-9_]+\.json", name) for name in tracked), tracked
