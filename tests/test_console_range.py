"""shubha.console_range: only steps 1-240 of the test set may reach the console file."""

import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from shubha import console_range
from shubha.console_range import main
from shubha.db.load import load_csv

COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
           "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]


def make_row(step, fraud=0, name="C1"):
    return [step, "TRANSFER", 10.5, name, 20.0, 9.5, "C9", 0.0, 10.5, fraud, 0]


def write_input(path, steps, frauds=(), columns=COLUMNS, extra=None):
    """Write a small test-set CSV; `frauds` lists the indexes of fraud rows."""
    rows = [make_row(s, 1 if i in frauds else 0, f"C{i}") for i, s in enumerate(steps)]
    frame = pd.DataFrame(rows, columns=COLUMNS)
    if extra is not None:
        frame.insert(3, "extra", extra)
    frame[[c for c in frame.columns if c in columns or c == "extra"]].to_csv(path, index=False)
    return path


def run(tmp_path, steps=(1, 2), name="test_natural.csv", **kwargs):
    src = write_input(tmp_path / name, steps, **kwargs)
    out = tmp_path / "console_range.csv"
    return main(["--input", str(src), "--out", str(out)]), src, out


def test_keeps_only_steps_1_to_240_in_any_order(tmp_path):
    code, _, out = run(tmp_path, steps=[720, 240, 0, 1, 241, 5])
    assert code == 0
    assert sorted(pd.read_csv(out)["step"]) == [1, 5, 240]
    assert not out.with_name(out.name + ".part").exists()


def test_header_only_input_fails_without_output(tmp_path):
    src = tmp_path / "test_natural.csv"
    src.write_text(",".join(COLUMNS) + "\n")
    out = tmp_path / "out.csv"
    assert main(["--input", str(src), "--out", str(out)]) == 1
    assert not out.exists() and not out.with_name("out.csv.part").exists()


@pytest.mark.parametrize("bad", ["", "abc", "1.5"])
def test_bad_step_value_fails_without_output(tmp_path, bad, capsys):
    src = write_input(tmp_path / "test_natural.csv", [1, 2])
    text = src.read_text().replace("\n2,", f"\n{bad},", 1)
    src.write_text(text)
    out = tmp_path / "out.csv"
    assert main(["--input", str(src), "--out", str(out)]) == 1
    assert not out.exists() and not out.with_name("out.csv.part").exists()
    assert "Traceback" not in capsys.readouterr().err


def test_failed_verification_removes_part_file(tmp_path, monkeypatch):
    def boom(part):
        assert part.exists()
        raise RuntimeError("verification broke")
    monkeypatch.setattr(console_range, "verify_output", boom)
    src = write_input(tmp_path / "test_natural.csv", [1, 2])
    out = tmp_path / "out.csv"
    with pytest.raises(RuntimeError):
        console_range.build_console_range(src, out)
    assert not out.exists() and not out.with_name("out.csv.part").exists()


def test_existing_output_is_left_untouched(tmp_path):
    src = write_input(tmp_path / "test_natural.csv", [1, 2])
    out = tmp_path / "out.csv"
    out.write_bytes(b"keep me\r\n")
    assert main(["--input", str(src), "--out", str(out)]) == 2
    assert out.read_bytes() == b"keep me\r\n"


@pytest.mark.parametrize("name", ["train_sample.csv", "clean.csv", "Clean.CSV"])
def test_training_files_are_refused(tmp_path, name):
    code, _, out = run(tmp_path, name=name)
    assert code == 2 and not out.exists()


def test_out_equal_to_input_is_refused(tmp_path):
    src = write_input(tmp_path / "test_natural.csv", [1, 2])
    before = src.read_bytes()
    assert main(["--input", str(src), "--out", str(src)]) == 2
    assert src.read_bytes() == before


def test_missing_out_folder_and_missing_input_are_refused(tmp_path):
    src = write_input(tmp_path / "test_natural.csv", [1])
    assert main(["--input", str(src), "--out", str(tmp_path / "nope" / "o.csv")]) == 2
    assert not (tmp_path / "nope").exists()
    assert main(["--input", str(tmp_path / "none.csv"), "--out", str(tmp_path / "o.csv")]) == 2


def test_missing_column_is_refused(tmp_path):
    src = write_input(tmp_path / "test_natural.csv", [1, 2], columns=[c for c in COLUMNS if c != "isFraud"])
    out = tmp_path / "out.csv"
    assert main(["--input", str(src), "--out", str(out)]) == 2
    assert not out.exists()


def test_extra_column_is_kept_in_place(tmp_path):
    code, _, out = run(tmp_path, steps=[1, 300], extra=["a", "b"])
    assert code == 0
    frame = pd.read_csv(out)
    assert list(frame.columns)[:5] == ["step", "type", "amount", "extra", "nameOrig"]
    assert list(frame["extra"]) == ["a"]


def test_printed_counts_match(tmp_path, capsys):
    code, _, out = run(tmp_path, steps=[1, 2, 3, 400], frauds={0, 3})
    text = capsys.readouterr().out
    assert code == 0
    assert "rows read: 4" in text and "rows kept (steps 1-240): 3" in text
    assert "rows skipped: 1" in text and "fraud rows kept: 1" in text
    assert "33.3333%" in text


def test_output_loads_with_load_csv(tmp_path):
    code, _, out = run(tmp_path, steps=[240, 1, 600, 3], frauds={0})
    assert code == 0
    db = tmp_path / "console.db"
    counts = load_csv(out, db)
    assert counts["transactions"] == 3
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT MAX(step) FROM transactions").fetchone()[0] <= 240


def test_a_link_to_a_training_file_is_refused(tmp_path):
    import os

    import pytest as _pytest

    from shubha.console_range import RefusedError, check_paths

    target = tmp_path / "train_sample.csv"
    target.write_text("x\n", encoding="utf-8")
    link = tmp_path / "innocent.csv"
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        _pytest.skip("this system does not allow creating symlinks (Windows without the right)")
    with _pytest.raises(RefusedError):
        check_paths(link, tmp_path / "out.csv")


def test_the_held_out_file_is_refused_as_input(tmp_path, capsys):
    code, _, out = run(tmp_path, steps=[300, 400], name="held_out.csv")
    assert code == 2 and not out.exists()
    assert "holds training rows" in capsys.readouterr().err
