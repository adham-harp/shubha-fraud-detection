"""Scenario 7: the offline tools (shubha.ai.error_analysis, shubha.stats_report) and the shipped statistics file.
Bad inputs are refused with a short message and no output file; an existing output is never replaced by
error_analysis; the written files hold only aggregates. Everything lives in tmp_path; the shipped
src/shubha/console/data/statistics.json is only ever read (its hash is checked before and after)."""
import copy
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from shubha import stats_report as R
from shubha.ai import error_analysis as ea
from shubha.ai.naive_bayes import NaiveBayes
from shubha.console.statistics_page import DEFAULT_PATH, EMPTY_TEXT, FIT_STATUS_TEXT, derive, load_statistics
from shubha.stats_schema import SCHEMA_VERSION, unexpected_keys
from tests.stats_fixtures import write_csv
from tests.test_error_analysis import ACCOUNT_PREFIX, ODD_AMOUNT, synthetic_sample

SHIPPED = Path(R.SHIPPED_JSON)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def folder_state(folder):
    return {p.name: sha(p) for p in sorted(Path(folder).iterdir()) if p.is_file()}


# =====================================================================================
# error_analysis
# =====================================================================================

@pytest.fixture(scope="module")
def sample_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ea")
    synthetic_sample().to_csv(folder / "train_sample.csv", index=False)
    return folder


@pytest.fixture
def work(tmp_path, sample_folder):
    """A fresh folder with the synthetic training sample in it."""
    target = tmp_path / "train_sample.csv"
    target.write_bytes((sample_folder / "train_sample.csv").read_bytes())
    return tmp_path, target


def run_ea(capsys, *argv):
    code = ea.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.mark.parametrize("name", ["test_natural.csv", "TEST_NATURAL.CSV", "console_range.csv", "clean.csv",
                                  "my_clean_data.csv", "test_natural_copy.csv", "unclean.csv", "cleaning_x.csv"])
def test_error_analysis_refuses_files_named_like_test_console_or_clean_data(work, capsys, name):
    folder, source = work
    renamed = folder / name
    source.rename(renamed)
    before = folder_state(folder)
    code, out, err = run_ea(capsys, "--train", str(renamed), "--out", str(folder / "o.md"))
    assert code == 2 and err.startswith("Refused:") and "Traceback" not in err
    assert folder_state(folder) == before and not (folder / "o.md.part").exists()


def test_error_analysis_refuses_a_symlink_that_points_at_a_test_file(work, capsys):
    folder, source = work
    hidden = folder / "test_natural.csv"
    source.rename(hidden)
    link = folder / "innocent.csv"
    link.symlink_to(hidden)
    code, _, err = run_ea(capsys, "--train", str(link), "--out", str(folder / "o.md"))
    assert code == 2 and not (folder / "o.md").exists()


def test_error_analysis_refuses_a_missing_file_a_folder_and_a_missing_output_folder(work, capsys):
    folder, source = work
    assert run_ea(capsys, "--train", str(folder / "nope.csv"), "--out", str(folder / "o.md"))[0] == 2
    (folder / "dir.csv").mkdir()
    assert run_ea(capsys, "--train", str(folder / "dir.csv"), "--out", str(folder / "o.md"))[0] == 2
    assert run_ea(capsys, "--train", str(source), "--out", str(folder / "missing" / "o.md"))[0] == 2
    assert not (folder / "missing").exists() and not (folder / "o.md").exists()


def test_error_analysis_refuses_out_equal_to_train_and_keeps_the_sample(work, capsys):
    folder, source = work
    before = sha(source)
    code, _, err = run_ea(capsys, "--train", str(source), "--out", str(source))
    assert code == 2 and sha(source) == before


def test_error_analysis_refuses_an_existing_output_and_leaves_it_unchanged(work, capsys):
    folder, source = work
    out = folder / "report.md"
    out.write_text("PRECIOUS", encoding="utf-8")
    code, _, err = run_ea(capsys, "--train", str(source), "--out", str(out))
    assert code == 2 and out.read_text(encoding="utf-8") == "PRECIOUS" and "already exists" in err


def test_error_analysis_refuses_a_leftover_part_file_and_a_symlink_output(work, capsys):
    folder, source = work
    (folder / "r.md.part").write_text("old", encoding="utf-8")
    assert run_ea(capsys, "--train", str(source), "--out", str(folder / "r.md"))[0] == 2
    assert (folder / "r.md.part").read_text(encoding="utf-8") == "old" and not (folder / "r.md").exists()
    target = folder / "elsewhere.md"
    target.write_text("keep", encoding="utf-8")
    (folder / "link.md").symlink_to(target)
    assert run_ea(capsys, "--train", str(source), "--out", str(folder / "link.md"))[0] == 2
    assert target.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("columns", [["step"], ["isFraud"], ["type", "amount"], []])
def test_error_analysis_refuses_wrong_columns(work, capsys, columns):
    folder, source = work
    frame = pd.read_csv(source)
    frame[[c for c in columns if c in frame.columns]].to_csv(source, index=False) if columns else \
        pd.DataFrame().to_csv(source, index=False)
    code, _, err = run_ea(capsys, "--train", str(source), "--out", str(folder / "o.md"))
    assert code in (1, 2) and not (folder / "o.md").exists() and "Traceback" not in err
    assert not (folder / "o.md.part").exists()


def test_error_analysis_refuses_an_empty_file_a_header_only_file_and_binary_junk(work, capsys):
    folder, source = work
    header = ",".join(pd.read_csv(source, nrows=0).columns)
    for content in (b"", (header + "\n").encode(), b"\x00\xff\xfe" * 100, b"a,b\n1,2,3,4\n", b"\xef\xbb\xbf"):
        source.write_bytes(content)
        code, _, err = run_ea(capsys, "--train", str(source), "--out", str(folder / "o.md"))
        assert code in (1, 2) and "Traceback" not in err
        assert not (folder / "o.md").exists() and not (folder / "o.md.part").exists()


@pytest.mark.parametrize("label", ["yes", "2", "-1", "0.5", "nan", ""])
def test_error_analysis_refuses_labels_that_are_not_zero_or_one(work, capsys, label):
    folder, source = work
    frame = pd.read_csv(source, dtype=str)
    frame.loc[0, "isFraud"] = label
    frame.to_csv(source, index=False)
    code, _, err = run_ea(capsys, "--train", str(source), "--out", str(folder / "o.md"))
    assert code == 1 and "isFraud" in err and not (folder / "o.md").exists()


def test_error_analysis_refuses_a_step_that_is_not_a_number(work, capsys):
    folder, source = work
    frame = pd.read_csv(source, dtype=str)
    frame.loc[3, "step"] = "soon"
    frame.to_csv(source, index=False)
    assert run_ea(capsys, "--train", str(source), "--out", str(folder / "o.md"))[0] == 1


@pytest.mark.parametrize("fraud_rows", [0, 1, 3])
def test_error_analysis_refuses_a_low_fraud_share_like_the_test_set(work, capsys, fraud_rows):
    """Under 1% fraud looks like the natural-rate test set or the console range: refused."""
    folder, source = work
    frame = pd.read_csv(source)
    legit = frame[frame["isFraud"] == 0].head(1000 if len(frame[frame["isFraud"] == 0]) >= 1000 else None)
    legit = pd.concat([legit] * 5, ignore_index=True)
    mixed = pd.concat([frame[frame["isFraud"] == 1].head(fraud_rows), legit], ignore_index=True)
    assert mixed["isFraud"].mean() < 0.01
    mixed.to_csv(source, index=False)
    code, _, err = run_ea(capsys, "--train", str(source), "--out", str(folder / "o.md"))
    assert code == 2 and "under 1%" in err and not (folder / "o.md").exists()


def test_error_analysis_refuses_a_held_out_shaped_file_by_its_fraud_share_even_with_a_neutral_name(work, capsys):
    folder, source = work
    rows = []
    rng = np.random.default_rng(5)
    for n in range(2000):
        rows.append({"step": int(251 + n % 493), "type": "PAYMENT", "amount": float(rng.integers(1, 5000)),
                     "nameOrig": f"C{n}", "oldbalanceOrg": 9000.0, "newbalanceOrig": 4000.0, "nameDest": f"M{n}",
                     "oldbalanceDest": 0.0, "newbalanceDest": 0.0, "isFraud": int(n == 7), "isFlaggedFraud": 0})
    shaped = folder / "innocent_name.csv"
    pd.DataFrame(rows).to_csv(shaped, index=False)
    code, _, err = run_ea(capsys, "--train", str(shaped), "--out", str(folder / "o.md"))
    assert code == 2 and not (folder / "o.md").exists()


def test_error_analysis_refuses_an_unknown_feature_set_or_a_bad_seed_before_reading(work, capsys):
    folder, source = work
    with pytest.raises(SystemExit) as stop:
        ea.main(["--train", str(source), "--out", str(folder / "o.md"), "--features", "v9"])
    assert stop.value.code == 2
    with pytest.raises(SystemExit):
        ea.main(["--train", str(source), "--out", str(folder / "o.md"), "--seed", "abc"])
    assert not (folder / "o.md").exists()
    capsys.readouterr()


@pytest.fixture(scope="module")
def report(tmp_path_factory, sample_folder):
    folder = tmp_path_factory.mktemp("ea_run")
    source = folder / "train_sample.csv"
    source.write_bytes((sample_folder / "train_sample.csv").read_bytes())
    out = folder / "report.md"
    code = ea.main(["--train", str(source), "--out", str(out), "--features", "v2"])
    assert code == 0
    return folder, source, out


def test_error_analysis_writes_a_markdown_report_and_no_part_file(report):
    folder, source, out = report
    assert out.read_text(encoding="utf-8").startswith("# Error analysis")
    assert not (folder / "report.md.part").exists()


def test_error_analysis_report_holds_counts_only_no_account_amount_or_row(report):
    folder, source, out = report
    body = out.read_text(encoding="utf-8")
    assert ACCOUNT_PREFIX not in body and str(ODD_AMOUNT) not in body
    assert not re.search(r"\bC\d{6,}\b", body)
    frame = pd.read_csv(source)
    for amount in frame["amount"].head(30):
        assert f"{amount:.2f}" not in body.replace(",", "") or amount < 100
    assert "synthetic" in body and "PaySim" in body
    assert str(source) not in body


def test_error_analysis_report_confusion_matrix_adds_up(report):
    folder, source, out = report
    body = out.read_text(encoding="utf-8")
    cells = [int(x.replace(",", "")) for x in re.findall(r"\| ([\d,]+) \((?:TP|FN|FP|TN)\)", body)]
    assert len(cells) == 4
    validation = int(re.search(r"Validation rows analysed \| ([\d,]+)", body).group(1).replace(",", ""))
    assert sum(cells) == validation


def test_error_analysis_never_overwrites_its_own_report_on_a_rerun(report, capsys):
    folder, source, out = report
    before = sha(out)
    assert ea.main(["--train", str(source), "--out", str(out)]) == 2
    assert sha(out) == before
    capsys.readouterr()


def test_error_analysis_is_deterministic_for_one_seed(report, tmp_path):
    folder, source, out = report
    again = tmp_path / "again.md"
    assert ea.main(["--train", str(source), "--out", str(again), "--features", "v2"]) == 0
    assert again.read_text(encoding="utf-8") == out.read_text(encoding="utf-8")


def test_error_analysis_never_reads_a_saved_model_or_any_other_file(work, capsys, monkeypatch):
    folder, source = work
    opened = []
    real_read_csv = pd.read_csv

    def spy(path, *a, **k):
        opened.append(Path(path).name)
        return real_read_csv(path, *a, **k)
    monkeypatch.setattr(pd, "read_csv", spy)
    monkeypatch.setattr(NaiveBayes, "load", classmethod(lambda cls, p: (_ for _ in ()).throw(AssertionError("model read"))))
    assert run_ea(capsys, "--train", str(source), "--out", str(folder / "o.md"))[0] == 0
    assert opened == ["train_sample.csv"]


def test_a_failure_while_processing_leaves_no_output_and_prints_only_the_error_type(work, capsys, monkeypatch):
    folder, source = work
    monkeypatch.setattr(ea, "analyse", lambda *a, **k: (_ for _ in ()).throw(KeyError("SECRET-COLUMN-xyz")))
    code, _, err = run_ea(capsys, "--train", str(source), "--out", str(folder / "o.md"))
    assert code == 1 and "SECRET-COLUMN-xyz" not in err and "KeyError" in err
    assert not (folder / "o.md").exists() and not (folder / "o.md.part").exists()


# =====================================================================================
# stats_report
# =====================================================================================

@pytest.fixture(scope="module")
def stats_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sr")
    write_csv(folder / "clean.csv", n=3000, seed=21)
    return folder


@pytest.fixture(scope="module")
def fresh(stats_folder):
    """A fresh run of the report tool: (folder, csv, json path, markdown path)."""
    out, md = stats_folder / "stats.json", stats_folder / "stats.md"
    assert R.main(["--input", str(stats_folder / "clean.csv"), "--out", str(out), "--markdown", str(md)]) == 0
    return stats_folder, stats_folder / "clean.csv", out, md


def run_sr(capsys, *argv):
    code = R.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.mark.parametrize("name", ["train_sample.csv", "test_natural.csv", "console_range.csv", "TEST_NATURAL.CSV"])
def test_stats_report_refuses_samples_and_test_parts_by_name(tmp_path, capsys, name):
    write_csv(tmp_path / name, n=200, seed=1)
    code, out, err = run_sr(capsys, "--input", str(tmp_path / name), "--out", str(tmp_path / "o.json"))
    assert code == 2 and "Error:" in err and not (tmp_path / "o.json").exists()


def test_stats_report_refuses_a_missing_input_and_a_folder(tmp_path, capsys):
    (tmp_path / "dir.csv").mkdir()
    for path in (tmp_path / "nope.csv", tmp_path / "dir.csv"):
        code, _, err = run_sr(capsys, "--input", str(path), "--out", str(tmp_path / "o.json"))
        assert code == 2 and "Traceback" not in err
    assert not (tmp_path / "o.json").exists()


@pytest.mark.parametrize("drop", ["type", "amount", "oldbalanceOrg", "newbalanceOrig", "isFraud"])
def test_stats_report_refuses_a_missing_column(tmp_path, capsys, drop):
    write_csv(tmp_path / "clean.csv", n=300, seed=2)
    frame = pd.read_csv(tmp_path / "clean.csv").drop(columns=[drop])
    frame.to_csv(tmp_path / "clean.csv", index=False)
    code, _, err = run_sr(capsys, "--input", str(tmp_path / "clean.csv"), "--out", str(tmp_path / "o.json"))
    assert code == 2 and "Traceback" not in err and not (tmp_path / "o.json").exists()


@pytest.mark.parametrize("content", [b"", b"type,amount,oldbalanceOrg,newbalanceOrig,isFraud\n", b"\x00\xff\xfe" * 50,
                                     b"type,amount,oldbalanceOrg,newbalanceOrig,isFraud\nA,1,2,3\n"])
def test_stats_report_refuses_empty_header_only_and_broken_files(tmp_path, capsys, content):
    path = tmp_path / "clean.csv"
    path.write_bytes(content)
    code, _, err = run_sr(capsys, "--input", str(path), "--out", str(tmp_path / "o.json"))
    assert code == 2 and "Traceback" not in err and not (tmp_path / "o.json").exists()


@pytest.mark.parametrize("column,value", [("amount", "nan"), ("amount", "inf"), ("oldbalanceOrg", "-inf"),
                                          ("newbalanceOrig", "nan"), ("isFraud", "2"), ("isFraud", "-1"),
                                          ("isFraud", "0.5"), ("amount", "abc"), ("isFraud", "yes")])
def test_stats_report_refuses_non_finite_money_and_labels_outside_zero_one(tmp_path, capsys, column, value):
    write_csv(tmp_path / "clean.csv", n=400, seed=3)
    frame = pd.read_csv(tmp_path / "clean.csv", dtype=str)
    frame.loc[5, column] = value
    frame.to_csv(tmp_path / "clean.csv", index=False)
    code, _, err = run_sr(capsys, "--input", str(tmp_path / "clean.csv"), "--out", str(tmp_path / "o.json"))
    assert code == 2 and "Traceback" not in err and not (tmp_path / "o.json").exists()


def test_stats_report_refuses_to_write_the_shipped_file_from_a_small_input(stats_folder, capsys):
    before = sha(SHIPPED)
    code, _, err = run_sr(capsys, "--input", str(stats_folder / "clean.csv"), "--out", str(SHIPPED))
    assert code == 2 and "needs at least" in err
    assert sha(SHIPPED) == before


def test_stats_report_also_refuses_the_shipped_file_from_any_input_that_is_not_paysim_sized(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(R, "MIN_ROWS_FOR_SHIPPED_FILE", 10)
    write_csv(tmp_path / "clean.csv", n=300, seed=4)
    before = sha(SHIPPED)
    code, _, err = run_sr(capsys, "--input", str(tmp_path / "clean.csv"), "--out", str(SHIPPED))
    assert code == 2 and "6,362,620" in err and sha(SHIPPED) == before


def test_stats_report_json_holds_only_aggregates_and_the_input_file_name_without_a_folder(fresh):
    folder, csv, out, md = fresh
    document = json.loads(out.read_text(encoding="utf-8"))
    assert unexpected_keys(document) == [] and document["meta"]["input_file"] == "clean.csv"
    assert str(folder) not in out.read_text(encoding="utf-8") and str(folder) not in md.read_text(encoding="utf-8")
    assert document["schema_version"] == SCHEMA_VERSION and document["meta"]["rows"] == 3000
    assert document["meta"]["sha256"] == sha(csv)


def test_stats_report_writes_no_row_data(fresh):
    folder, csv, out, md = fresh
    frame = pd.read_csv(csv)
    text = out.read_text(encoding="utf-8") + md.read_text(encoding="utf-8")
    assert not re.search(r"\bC\d{3,}\b", text)
    for name in frame["nameOrig"].head(20):
        assert str(name) not in text


def test_stats_report_leaves_no_temporary_file_behind(fresh):
    folder, *_ = fresh
    assert not [p for p in folder.iterdir() if p.suffix == ".tmp" or ".tmp" in p.name]


def test_check_passes_on_a_fresh_run(fresh, capsys):
    folder, csv, out, md = fresh
    code, stdout, err = run_sr(capsys, "--input", str(csv), "--out", str(out), "--markdown", str(md), "--check")
    assert code == 0 and "match" in stdout and err == ""


def test_check_does_not_modify_the_files(fresh, capsys):
    folder, csv, out, md = fresh
    before = (sha(out), sha(md), sha(csv))
    run_sr(capsys, "--input", str(csv), "--out", str(out), "--markdown", str(md), "--check")
    assert (sha(out), sha(md), sha(csv)) == before


CHANGES = [
    ("groups.fraud_n", lambda v: v + 1), ("groups.rows", lambda v: v - 1), ("difference.welch.t", lambda v: v * 1.001),
    ("difference.effect_sizes.cohens_d", lambda v: v + 0.01), ("association.cramers_v", lambda v: v * 0.99),
    ("regression.ml.terms.0.coef", lambda v: v + 0.5), ("intervals.wilson.1.upper", lambda v: v / 2),
    ("meta.sha256", lambda v: "0" * 64), ("meta.input_file", lambda v: "other.csv"),
    ("regression.ml.status", lambda v: "not_converged"), ("correlation.spearman.r", lambda v: -v),
]


def edit(document, dotted, change):
    node = document
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node[int(part)] if isinstance(node, list) else node[part]
    last = parts[-1]
    key = int(last) if isinstance(node, list) else last
    node[key] = change(node[key])


@pytest.mark.parametrize("dotted,change", CHANGES, ids=[c[0] for c in CHANGES])
def test_check_fails_when_one_stored_number_is_changed(fresh, tmp_path, capsys, dotted, change):
    folder, csv, out, md = fresh
    document = json.loads(out.read_text(encoding="utf-8"))
    edit(document, dotted, change)
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(document), encoding="utf-8")
    code, _, err = run_sr(capsys, "--input", str(csv), "--out", str(changed), "--check")
    assert code == 1 and "differ" in err


def test_check_fails_when_a_key_is_removed_or_added(fresh, tmp_path, capsys):
    folder, csv, out, md = fresh
    document = json.loads(out.read_text(encoding="utf-8"))
    removed = copy.deepcopy(document)
    del removed["difference"]["welch"]["t"]
    added = copy.deepcopy(document)
    added["groups"]["extra"] = 5
    for n, variant in enumerate((removed, added)):
        path = tmp_path / f"v{n}.json"
        path.write_text(json.dumps(variant), encoding="utf-8")
        assert run_sr(capsys, "--input", str(csv), "--out", str(path), "--check")[0] == 1


def test_check_tolerates_a_change_below_the_tolerance_but_not_above(fresh, tmp_path, capsys):
    folder, csv, out, md = fresh
    document = json.loads(out.read_text(encoding="utf-8"))
    document["difference"]["welch"]["t"] *= 1 + 1e-9
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    assert run_sr(capsys, "--input", str(csv), "--out", str(path), "--check")[0] == 0
    assert run_sr(capsys, "--input", str(csv), "--out", str(path), "--check", "--tolerance", "1e-12")[0] == 1


def test_check_fails_when_the_input_data_is_different(fresh, tmp_path, capsys):
    folder, csv, out, md = fresh
    other = write_csv(tmp_path / "clean.csv", n=3000, seed=22)
    code, _, err = run_sr(capsys, "--input", str(other), "--out", str(out), "--check")
    assert code == 1 and "differ" in err


def test_check_fails_when_the_markdown_tables_differ(fresh, tmp_path, capsys):
    folder, csv, out, md = fresh
    changed = tmp_path / "tables.md"
    changed.write_text(md.read_text(encoding="utf-8").replace("Fraud", "Frauds", 1), encoding="utf-8")
    assert run_sr(capsys, "--input", str(csv), "--out", str(out), "--markdown", str(changed), "--check")[0] == 1


@pytest.mark.xfail(strict=True, reason="BUG: --check with a --markdown file that does not exist crashes with a "
                   "TypeError (_without_date(None)) instead of reporting a difference. "
                   "src/shubha/stats_report.py:466-469")
def test_check_with_a_missing_markdown_file_reports_a_difference(fresh, tmp_path, capsys):
    folder, csv, out, md = fresh
    code, _, err = run_sr(capsys, "--input", str(csv), "--out", str(out), "--markdown", str(tmp_path / "none.md"),
                          "--check")
    assert code in (1, 2) and "Traceback" not in err


@pytest.mark.parametrize("content", [None, b"", b"not json", b"[1,2]", b"null", b'{"a": NaN}', b"\xff\xfe"])
def test_check_with_a_missing_or_broken_stored_file_is_exit_2(fresh, tmp_path, capsys, content):
    folder, csv, out, md = fresh
    path = tmp_path / "stored.json"
    if content is not None:
        path.write_bytes(content)
    code, _, err = run_sr(capsys, "--input", str(csv), "--out", str(path), "--check")
    assert code in (1, 2) and "Traceback" not in err
    assert (content is None) == (not path.exists())


def test_check_against_the_shipped_file_with_a_small_input_fails_and_changes_nothing(stats_folder, capsys):
    before = sha(SHIPPED)
    code, _, err = run_sr(capsys, "--input", str(stats_folder / "clean.csv"), "--out", str(SHIPPED), "--check")
    assert code == 1 and "differ" in err and sha(SHIPPED) == before


def test_a_rerun_with_the_same_input_gives_the_same_numbers(fresh, tmp_path):
    folder, csv, out, md = fresh
    again = tmp_path / "again.json"
    assert R.main(["--input", str(csv), "--out", str(again)]) == 0
    assert R.differences(json.loads(out.read_text(encoding="utf-8")), json.loads(again.read_text(encoding="utf-8"))) == []


@pytest.mark.xfail(strict=True, reason="BUG: --out equal to --input is not refused: the report is written over the "
                   "cleaned CSV (the 6.3 million row clean.csv would be destroyed), exit code 0. "
                   "src/shubha/stats_report.py:444-488 (main has no same-file check, unlike error_analysis/console_range)")
def test_stats_report_refuses_an_output_that_is_the_input_file(tmp_path, capsys):
    csv = write_csv(tmp_path / "clean.csv", n=600, seed=8)
    before = sha(csv)
    code, _, _ = run_sr(capsys, "--input", str(csv), "--out", str(csv))
    assert code == 2 and sha(csv) == before


@pytest.mark.xfail(strict=True, reason="BUG: --markdown equal to --input is not refused: the tables are written "
                   "over the input CSV. src/shubha/stats_report.py:490-492")
def test_stats_report_refuses_a_markdown_file_that_is_the_input_file(tmp_path, capsys):
    csv = write_csv(tmp_path / "clean.csv", n=600, seed=9)
    before = sha(csv)
    code, _, _ = run_sr(capsys, "--input", str(csv), "--out", str(tmp_path / "o.json"), "--markdown", str(csv))
    assert code == 2 and sha(csv) == before


@pytest.mark.xfail(strict=True, reason="BUG: an existing file that is not a statistics file (here a CSV that looks "
                   "like a training sample) is silently replaced by --out; error_analysis, demo_data and "
                   "console_range refuse every existing output. src/shubha/stats_report.py:488 "
                   "(write_text_atomically uses os.replace)")
def test_stats_report_does_not_replace_an_existing_file_that_is_not_a_statistics_file(tmp_path, capsys):
    csv = write_csv(tmp_path / "clean.csv", n=600, seed=10)
    precious = tmp_path / "train_sample.csv"
    precious.write_text("step,isFraud\n1,0\n", encoding="utf-8")
    code, _, _ = run_sr(capsys, "--input", str(csv), "--out", str(precious))
    assert code == 2 and precious.read_text(encoding="utf-8") == "step,isFraud\n1,0\n"


def test_stats_report_replaces_an_older_statistics_json_atomically_on_purpose(tmp_path, capsys):
    """The documented way to refresh statistics.json: an old stats file is replaced in one step."""
    csv = write_csv(tmp_path / "clean.csv", n=600, seed=11)
    out = tmp_path / "stats.json"
    out.write_text('{"schema_version": 0}', encoding="utf-8")
    assert run_sr(capsys, "--input", str(csv), "--out", str(out))[0] == 0
    assert json.loads(out.read_text(encoding="utf-8"))["schema_version"] == SCHEMA_VERSION
    assert [p.name for p in tmp_path.iterdir() if ".tmp" in p.name] == []


# =====================================================================================
# the shipped statistics file, as the page loads it
# =====================================================================================

def flat(value, prefix=""):
    return R.flatten(value, prefix)


@pytest.fixture(scope="module")
def shipped_view():
    view, reason = load_statistics(DEFAULT_PATH)
    assert reason is None, reason
    return view


def test_the_shipped_file_passes_the_page_loader(shipped_view):
    assert shipped_view["meta"]["rows"] == R.PAYSIM_ROWS == 6_362_620
    assert shipped_view["meta"]["input_file"] == "clean.csv" and len(shipped_view["meta"]["sha256"]) == 64


def test_the_shipped_file_is_whitelisted_strict_json_and_small():
    body = SHIPPED.read_text(encoding="utf-8")
    document = json.loads(body, parse_constant=lambda name: (_ for _ in ()).throw(ValueError(name)))
    assert unexpected_keys(document) == [] and len(body.encode("utf-8")) < 60_000
    assert document["schema_version"] == SCHEMA_VERSION


def test_every_number_of_the_shipped_view_is_present_except_the_documented_gaps(shipped_view):
    missing = sorted(key for key, value in flat(shipped_view).items() if value is None)
    allowed = ["meta.git_commit", "fits.fraud.norm.params.a", "fits.legit.norm.params.a"]
    unexpected = [k for k in missing if k not in allowed and not k.startswith("regression.penalised.")]
    assert unexpected == []
    for key, value in flat(shipped_view).items():
        if isinstance(value, float):
            assert math.isfinite(value), key


def test_the_fit_status_is_shown_in_words(shipped_view):
    status = shipped_view["regression"]["ml"]["status"]
    assert status in FIT_STATUS_TEXT and shipped_view["regression"]["ml"]["terms"]
    assert shipped_view["regression"]["within_emptied"]["status"] in FIT_STATUS_TEXT


def test_the_shipped_counts_agree_with_each_other_and_with_the_project_guide(shipped_view):
    groups, wilson = shipped_view["groups"], {r["type"]: r for r in shipped_view["intervals"]["wilson"]}
    assert groups["rows"] == groups["analysed_rows"] + groups["zero_amount_rows"] == wilson["OVERALL"]["n"]
    assert groups["fraud_n"] + groups["legit_n"] == groups["analysed_rows"]
    assert groups["fraud_n"] + groups["zero_amount_fraud"] == wilson["OVERALL"]["fraud"] == 8213
    assert sum(r["n"] for t, r in wilson.items() if t != "OVERALL") == groups["rows"]
    assert sum(r["fraud"] for t, r in wilson.items() if t != "OVERALL") == 8213
    assert {t for t, r in wilson.items() if r["fraud"]} == {"CASH_OUT", "TRANSFER", "OVERALL"}


def test_the_shipped_intervals_contain_their_estimates(shipped_view):
    for row in shipped_view["intervals"]["wilson"]:
        assert 0 <= row["lower"] <= row["rate"] <= row["upper"] <= 1
    welch = shipped_view["difference"]["welch"]
    assert welch["lower"] < welch["diff"] < welch["upper"] and welch["ratio_lower"] < welch["ratio"] < welch["ratio_upper"]
    assert welch["ratio"] == pytest.approx(10 ** welch["diff"], rel=1e-9)


def test_the_shipped_words_for_the_numbers_are_derived(shipped_view):
    derived = derive(shipped_view)
    assert derived["d_label"] == "large" and derived["fraud_types"] == ["CASH_OUT", "TRANSFER"]
    assert 1.1 < shipped_view["difference"]["effect_sizes"]["cohens_d"] < 1.2         # CLAUDE.md: Cohen's d 1.15


def test_the_loader_never_raises_for_odd_files(tmp_path):
    base = json.loads(SHIPPED.read_text(encoding="utf-8"))
    variants = {
        "empty": b"", "list": b"[]", "nan": b'{"schema_version": NaN}', "inf": b'{"schema_version": 1, "x": 1e999}',
        "future": json.dumps({**base, "schema_version": SCHEMA_VERSION + 1}).encode(),
        "bool version": json.dumps({**base, "schema_version": True}).encode(),
        "no groups": json.dumps({k: v for k, v in base.items() if k != "groups"}).encode(),
        "deep": b"[" * 5000 + b"]" * 5000, "utf16": "{}".encode("utf-16"), "big": b" " * 1_100_000,
    }
    for name, content in variants.items():
        path = tmp_path / f"{name}.json"
        path.write_bytes(content)
        view, reason = load_statistics(path)
        assert view is None and reason in EMPTY_TEXT, name
    assert load_statistics(tmp_path / "missing.json") == (None, "missing")
