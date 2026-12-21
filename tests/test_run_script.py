"""The one-command launcher (run.ps1 and run.bat).

Static checks only: the tests read the two files as text, so they run everywhere and start no PowerShell and no server.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PS1 = (ROOT / "run.ps1").read_text(encoding="utf-8")
BAT = (ROOT / "run.bat").read_text(encoding="utf-8")
GITIGNORE = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()


def test_both_files_are_plain_ascii():
    # Windows PowerShell 5.1 reads a script without a byte-order mark as ANSI: non-ASCII text would be garbled.
    for text in (PS1, BAT):
        text.encode("ascii")


def test_the_batch_file_calls_the_script_with_its_arguments():
    assert "run.ps1" in BAT
    assert "%*" in BAT
    assert "-ExecutionPolicy Bypass" in BAT


def test_no_secret_value_is_written_in_the_script():
    assignments = re.findall(r"SHUBHA_(?:API_KEY|CONSOLE_SECRET|CONSOLE_PASSWORD)\s*=\s*(\S+)", PS1)
    for value in assignments:
        assert value.startswith(("@", "$", "\"$")), value


def test_the_script_never_touches_what_must_stay_untouched():
    forbidden = ("final_eval", "SHUBHA_ALLOW_TEST_SCORING", "SHUBHA_ALLOW_NO_AUTH", "held_out", "--rebuild",
                 "test_natural", "train_sample")
    for word in forbidden:
        assert word not in PS1, word


def test_both_servers_listen_on_localhost_only():
    assert "0.0.0.0" not in PS1
    assert "--host" not in PS1


def test_every_python_module_the_script_starts_exists():
    modules = set(re.findall(r"'(shubha(?:\.[a-z_]+)+)'", PS1))
    assert {"shubha.sim.generator", "shubha.sim.prepare", "shubha.db.load", "shubha.replay_score",
            "shubha.web.wsgi", "shubha.console.wsgi"} <= modules
    for module in modules:
        path = ROOT / "src" / Path(*module.split("."))
        assert path.with_suffix(".py").exists() or path.is_dir(), module


def test_the_model_file_the_script_uses_is_in_the_repository():
    match = re.search(r"\$ModelFile = '([^']+)'", PS1)
    assert match and (ROOT / match.group(1)).is_file()


def test_the_generated_folders_and_secrets_are_ignored_by_git():
    assert ".env" in GITIGNORE
    assert ".run/" in GITIGNORE
