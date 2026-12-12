"""Tests for `python -m shubha.stats_report`: numbers, meta block, whitelist, --check, the 1M-row guard."""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sp

from shubha import stats_report as R
from shubha.stats_schema import format_count, normalise, unexpected_keys
from tests.stats_fixtures import paysim_like, write_csv

ROOT = Path(__file__).resolve().parents[1]
MAX_JSON_BYTES = 60_000


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("stats") / "clean.csv"
    write_csv(path, n=8000, seed=11)
    return path


@pytest.fixture(scope="module")
def document(csv_path):
    return R.build_report(csv_path)


@pytest.fixture(scope="module")
def quasi_document(tmp_path_factory):
    path = tmp_path_factory.mktemp("quasi") / "clean.csv"
    write_csv(path, n=8000, seed=12, emptied_leak=False)
    return R.build_report(path)


# ---------- the numbers ----------

def test_group_and_test_numbers_match_independent_scipy_computations(csv_path, document):
    df = pd.read_csv(csv_path)
    valid = df[df["amount"] > 0]
    fraud = np.log10(valid.loc[valid["isFraud"] == 1, "amount"].to_numpy())
    legit = np.log10(valid.loc[valid["isFraud"] == 0, "amount"].to_numpy())
    welch = sp.ttest_ind(fraud, legit, equal_var=False)
    d = document["difference"]["welch"]
    assert d["t"] == pytest.approx(welch.statistic,
                                   rel=1e-9) and d["diff"] == pytest.approx(fraud.mean() - legit.mean())
    assert d["ratio"] == pytest.approx(10 ** d["diff"]) and d["ratio_lower"] < d["ratio"] < d["ratio_upper"]
    groups = document["groups"]
    assert (groups["fraud_n"], groups["legit_n"]) == (len(fraud), len(legit))
    assert groups["zero_amount_rows"] == int((df["amount"] == 0).sum()) == 3
    assert groups["rows"] == len(df) and groups["analysed_rows"] == len(valid)
    assert groups["fraud"]["median_amount"] == pytest.approx(float(np.median(10 ** fraud)))
    u = sp.mannwhitneyu(fraud, legit).statistic
    assert document["difference"]["mann_whitney"]["u"] == pytest.approx(u)
    assert document["difference"]["effect_sizes"]["cles"] == pytest.approx(u / (len(fraud) * len(legit)))
    assert (document["difference"]["effect_sizes"]["rank_biserial"]
            == pytest.approx(2 * u / (len(fraud) * len(legit)) - 1))


def test_chi_square_and_wilson_rows_match_scipy_and_the_data(csv_path, document):
    df = pd.read_csv(csv_path)
    table = pd.crosstab(df["type"], df["isFraud"])
    chi2, p, dof, expected = sp.chi2_contingency(table)
    chi = document["association"]["chi_square"]
    assert chi["statistic"] == pytest.approx(chi2) and chi["df"] == dof == 4
    assert chi["min_expected"] == pytest.approx(expected.min()) and chi["cells_below_five"] == int((expected < 5).sum())
    assert document["association"]["cramers_v"] == pytest.approx(math.sqrt(chi2 / len(df)))
    wilson = {r["type"]: r for r in document["intervals"]["wilson"]}
    assert set(wilson) == {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER", "OVERALL"}
    for kind, row in wilson.items():
        assert 0 <= row["lower"] <= row["rate"] <= row["upper"] <= 1
    assert wilson["PAYMENT"]["fraud"] == 0 and wilson["PAYMENT"]["upper"] > 0      # zero fraud still has a bound
    assert wilson["OVERALL"]["n"] == len(df) and wilson["OVERALL"]["fraud"] == int(df["isFraud"].sum())


def test_correlation_block_matches_point_biserial_identity(document):
    corr = document["correlation"]
    welch_like = corr["point_biserial"]
    assert welch_like["method"] == "point-biserial" and corr["spearman"]["method"] == "spearman"
    assert corr["rows"] == document["groups"]["analysed_rows"] and corr["fraud"] == document["groups"]["fraud_n"]
    student = document["difference"]["student"]
    assert welch_like["r"] == pytest.approx(student["t"] / math.sqrt(student["t"] ** 2 + student["df"]), rel=1e-9)
    assert welch_like["lower"] < welch_like["r"] < welch_like["upper"]
    assert "approximate" in corr["spearman"]["ci_method"]


def test_regression_block_uses_only_transfer_and_cash_out(csv_path, document):
    df = pd.read_csv(csv_path)
    risky = df[df["type"].isin(["TRANSFER", "CASH_OUT"]) & (df["amount"] > 0)]
    reg = document["regression"]
    assert reg["population"]["n"] == len(risky)
    assert reg["population"]["rows_other_types"] == int((~df["type"].isin(["TRANSFER", "CASH_OUT"])).sum())
    assert reg["population"]["rows_dropped_nonpositive_amount"] == 3
    emptied = (risky["oldbalanceOrg"] > 0) & (risky["newbalanceOrig"] == 0)
    assert reg["emptied_table"]["emptied_fraud"] == int((emptied & (risky["isFraud"] == 1)).sum())
    assert reg["ml"]["status"] == "ok" and [t["name"] for t in reg["ml"]["terms"]] == [
        "intercept", "log10_amount", "account_emptied"]
    assert reg["penalised"] is None or reg["penalised"]["status"] in ("ok", "not_converged")


def test_nearly_separating_data_shows_a_status_and_a_penalised_fit_in_the_report(quasi_document):
    reg = quasi_document["regression"]
    assert reg["emptied_table"]["not_emptied_fraud"] == 0
    assert reg["ml"]["status"] == "quasi_separation" and reg["ml"]["terms"] == []
    assert reg["penalised"]["status"] == "ok" and "ml_not_reliable" in reg["notes"]


def test_distribution_fits_follow_the_documented_shape(document):
    for label in ("fraud", "legit"):
        for name in ("norm", "skewnorm"):
            fit = document["fits"][label][name]
            assert 0 <= fit["ks_d"] <= 1 and fit["params"]["scale"] > 0
        assert document["fits"][label]["norm"]["params"]["a"] is None
        assert document["fits"][label]["skewnorm"]["params"]["a"] is not None


# ---------- meta, whitelist, size ----------

def test_meta_block(csv_path, document):
    meta = document["meta"]
    assert meta["input_file"] == "clean.csv" and "/" not in meta["input_file"]
    assert meta["rows"] == 8000
    assert meta["sha256"] == hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert len(meta["date"]) == 10 and meta["date"][4] == "-"
    assert meta["python"].count(".") >= 1 and set(meta["packages"]) == {"numpy", "pandas", "scipy", "statsmodels"}
    assert meta["git_commit"] is None or len(meta["git_commit"]) >= 40


@pytest.mark.parametrize("name", ["document", "quasi_document"])
def test_the_file_holds_only_whitelisted_keys_and_stays_small(name, request):
    doc = request.getfixturevalue(name)
    assert unexpected_keys(doc) == []
    text = R.dumps(doc)
    assert len(text.encode("utf-8")) < MAX_JSON_BYTES
    assert json.loads(text) == doc                                   # strict JSON, no NaN, round trip
    # nothing that looks like a row or an account: no long list, no account-like string
    def walk(value):
        if isinstance(value, dict):
            for v in value.values():
                yield from walk(v)
        elif isinstance(value, list):
            assert len(value) <= 50
            for v in value:
                yield from walk(v)
        else:
            yield value
    for leaf in walk(doc):
        if isinstance(leaf, str) and leaf not in ("OVERALL",):
            assert not (leaf[:1] == "C" and leaf[1:].isdigit())


def test_a_key_outside_the_whitelist_is_found():
    assert unexpected_keys({"meta": {"rows": 1, "secret": 2}, "extra": 1}) == ["meta.secret", "extra"]
    assert unexpected_keys({"intervals": {"wilson": [{"type": "A", "name_orig": "C1"}]}}) == [
        "intervals.wilson.[0].name_orig"]


def test_the_report_refuses_to_write_a_non_whitelisted_key(csv_path, monkeypatch):
    original = R.compute_statistics
    monkeypatch.setattr(R, "compute_statistics", lambda df, c=0.95: {**original(df, c), "rows": [1, 2, 3]})
    with pytest.raises(R.ReportError, match="whitelist"):
        R.build_report(csv_path)


def test_normalise_always_returns_the_whole_schema_shape(document):
    full = normalise(document)
    assert unexpected_keys(full) == [] and full["meta"]["rows"] == 8000
    empty = normalise({})
    assert empty["regression"]["ml"]["terms"] == [] and empty["groups"]["fraud_n"] is None
    assert normalise("not a dict")["meta"]["sha256"] is None


def test_the_stored_file_in_the_repository_if_any_is_whitelisted_small_and_from_real_data():
    shipped = R.SHIPPED_JSON
    if not shipped.exists():
        pytest.skip("statistics.json has not been generated (the owner runs the command on clean.csv)")
    text = shipped.read_text(encoding="utf-8")
    doc = json.loads(text)
    assert unexpected_keys(doc) == [] and len(text.encode("utf-8")) < MAX_JSON_BYTES
    assert doc["meta"]["rows"] >= R.MIN_ROWS_FOR_SHIPPED_FILE and doc["meta"]["input_file"] == "clean.csv"


# ---------- reading the CSV ----------

def test_read_input_reads_only_the_needed_columns_with_compact_types(csv_path):
    df = R.read_input(csv_path)
    assert list(df.columns) == R.COLUMNS
    assert str(df["type"].dtype) == "category" and str(df["isFraud"].dtype) == "int8"
    assert len(df) == 8000


@pytest.mark.parametrize("name", ["train_sample.csv", "test_natural.csv", "console_range.csv", "TRAIN_SAMPLE.CSV"])
def test_samples_and_test_parts_are_refused(tmp_path, name):
    path = write_csv(tmp_path / name, n=200, seed=1)
    with pytest.raises(R.ReportError, match="sample|test set"):
        R.read_input(path)


def test_missing_file_wrong_columns_and_bad_values_are_clear_errors(tmp_path):
    with pytest.raises(R.ReportError, match="does not exist"):
        R.read_input(tmp_path / "none.csv")
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(R.ReportError, match="columns"):
        R.read_input(bad)
    letters = tmp_path / "letters.csv"
    letters.write_text("type,amount,oldbalanceOrg,newbalanceOrig,isFraud\nTRANSFER,x,1,0,1\n", encoding="utf-8")
    with pytest.raises(R.ReportError, match="PaySim CSV"):
        R.read_input(letters)


@pytest.mark.parametrize("change,message", [
    (lambda d: d.assign(amount=d["amount"].where(d.index != 5, np.nan)), "NaN or infinity"),
    (lambda d: d.assign(oldbalanceOrg=d["oldbalanceOrg"].where(d.index != 5, np.inf)), "NaN or infinity"),
    (lambda d: d.assign(isFraud=d["isFraud"].where(d.index != 5, 2)), "0 and 1"),
    (lambda d: d.assign(isFraud=0), "two fraud"),
    (lambda d: d.assign(isFraud=1), "two fraud"),
    (lambda d: d.iloc[0:0], "no rows"),
    (lambda d: d.drop(columns=["amount"]), "missing columns"),
])
def test_compute_statistics_rejects_unusable_tables(change, message):
    with pytest.raises(R.ReportError, match=message):
        R.compute_statistics(change(paysim_like(n=500, seed=2)))


def test_a_table_without_one_of_the_types_still_works():
    df = paysim_like(n=3000, seed=3)
    df = df[df["type"] != "DEBIT"]
    types = [r["type"] for r in R.compute_statistics(df)["intervals"]["wilson"]]
    assert "DEBIT" not in types and types[-1] == "OVERALL"


def test_zero_fraud_type_is_present_and_handled_by_the_regression_and_the_table():
    df = paysim_like(n=3000, seed=4)
    body = R.compute_statistics(df)
    assert any(r["fraud"] == 0 for r in body["intervals"]["wilson"] if r["type"] != "OVERALL")
    assert body["regression"]["population"]["rows_other_types"] > 0


def test_to_jsonable_turns_non_finite_numbers_into_null_and_numpy_into_python():
    out = R.to_jsonable({"a": float("nan"), "b": [float("inf"), -float("inf"), np.float64(1.5), np.int64(3)],
                         "c": (1, 2), "d": np.bool_(True)})
    assert out == {"a": None, "b": [None, None, 1.5, 3], "c": [1, 2], "d": True}
    json.dumps(out, allow_nan=False)


# ---------- command line, --check, the guard ----------

def test_cli_writes_the_json_and_the_markdown_without_leaving_a_temporary_file(csv_path, tmp_path, capsys):
    out, md = tmp_path / "out" / "statistics.json", tmp_path / "tables.md"
    assert R.main(["--input", str(csv_path), "--out", str(out), "--markdown", str(md)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["meta"]["rows"] == 8000
    assert "# Statistics tables" in md.read_text(encoding="utf-8")
    assert sorted(p.name for p in out.parent.iterdir()) == ["statistics.json"]
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_markdown_and_out_must_not_be_the_same_file(csv_path, tmp_path, capsys):
    target = tmp_path / "same.json"
    assert R.main(["--input", str(csv_path), "--out", str(target), "--markdown", str(target)]) == 2
    assert not target.exists()
    assert "same file" in capsys.readouterr().err


def test_markdown_numbers_come_from_the_json(document):
    text = R.render_markdown(document)
    assert format_count(document["meta"]["rows"]) in text and document["meta"]["sha256"] in text
    assert "synthetic" in text.lower() and "Cramer" in text and "Penalised" not in text.split("###")[0]
    assert f"{document['difference']['effect_sizes']['cohens_d']:.4f}" in text


def test_the_markdown_of_a_quasi_separated_document_shows_the_status(quasi_document):
    text = R.render_markdown(quasi_document)
    assert "status `quasi_separation`" in text and "Penalised (Firth)" in text


def test_check_passes_on_an_unchanged_file_and_fails_on_a_changed_number(csv_path, tmp_path, capsys):
    out = tmp_path / "statistics.json"
    assert R.main(["--input", str(csv_path), "--out", str(out)]) == 0
    assert R.main(["--input", str(csv_path), "--out", str(out), "--check"]) == 0
    assert "match" in capsys.readouterr().out
    stored = json.loads(out.read_text(encoding="utf-8"))
    stored["difference"]["welch"]["t"] += 0.5
    out.write_text(json.dumps(stored), encoding="utf-8")
    assert R.main(["--input", str(csv_path), "--out", str(out), "--check"]) == 1
    err = capsys.readouterr().err
    assert "difference.welch.t" in err and "stored" in err and "recomputed" in err


def test_check_ignores_the_volatile_meta_fields_but_not_the_input_fingerprint(csv_path, tmp_path):
    out = tmp_path / "statistics.json"
    R.main(["--input", str(csv_path), "--out", str(out)])
    stored = json.loads(out.read_text(encoding="utf-8"))
    stored["meta"].update({"date": "1999-01-01", "git_commit": "abc", "python": "2.7", "packages": {"numpy": "0"}})
    out.write_text(json.dumps(stored), encoding="utf-8")
    assert R.main(["--input", str(csv_path), "--out", str(out), "--check"]) == 0
    stored["meta"]["sha256"] = "0" * 64
    out.write_text(json.dumps(stored), encoding="utf-8")
    assert R.main(["--input", str(csv_path), "--out", str(out), "--check"]) == 1


def test_check_fails_on_a_different_input_file(csv_path, tmp_path):
    out = tmp_path / "statistics.json"
    R.main(["--input", str(csv_path), "--out", str(out)])
    other = write_csv(tmp_path / "clean.csv", n=8000, seed=99)
    assert R.main(["--input", str(other), "--out", str(out), "--check"]) == 1


@pytest.mark.parametrize("content", [None, "not json", "[1, 2]", ""])
def test_check_with_a_missing_or_broken_stored_file_is_a_usage_error(csv_path, tmp_path, content):
    out = tmp_path / "statistics.json"
    if content is not None:
        out.write_text(content, encoding="utf-8")
    assert R.main(["--input", str(csv_path), "--out", str(out), "--check"]) == 2


def test_check_notices_a_removed_or_added_key(csv_path, tmp_path):
    out = tmp_path / "statistics.json"
    R.main(["--input", str(csv_path), "--out", str(out)])
    stored = json.loads(out.read_text(encoding="utf-8"))
    del stored["association"]["cramers_v"]
    stored["groups"]["surprise"] = 1
    out.write_text(json.dumps(stored), encoding="utf-8")
    assert R.main(["--input", str(csv_path), "--out", str(out), "--check"]) == 1


def test_check_covers_the_markdown_file(csv_path, tmp_path):
    out, md = tmp_path / "s.json", tmp_path / "t.md"
    R.main(["--input", str(csv_path), "--out", str(out), "--markdown", str(md)])
    assert R.main(["--input", str(csv_path), "--out", str(out), "--markdown", str(md), "--check"]) == 0
    md.write_text(md.read_text(encoding="utf-8").replace("Cramer", "Kramer"), encoding="utf-8")
    assert R.main(["--input", str(csv_path), "--out", str(out), "--markdown", str(md), "--check"]) == 1
    text = md.read_bytes().replace(b"Kramer", b"Cramer").replace(b"\r\n", b"\n")   # Windows text mode may have added CR
    md.write_bytes(text.replace(b"\n", b"\r\n"))   # CRLF is not a change
    assert R.main(["--input", str(csv_path), "--out", str(out), "--markdown", str(md), "--check"]) == 0


def test_check_does_not_fail_the_day_after_generation(csv_path, tmp_path):
    out, md = tmp_path / "s.json", tmp_path / "t.md"
    R.main(["--input", str(csv_path), "--out", str(out), "--markdown", str(md)])
    text = md.read_text(encoding="utf-8")
    assert re.search(r"date \d{4}-\d{2}-\d{2}\.", text)
    md.write_text(re.sub(r"date \d{4}-\d{2}-\d{2}\.", "date 2020-01-01.", text), encoding="utf-8")
    assert R.main(["--input", str(csv_path), "--out", str(out), "--markdown", str(md), "--check"]) == 0


def test_differences_uses_a_relative_tolerance_for_numbers_only():
    base = {"meta": {"rows": 5}, "x": {"v": 1.0, "w": [1.0, 2.0]}, "s": "a"}
    assert R.differences(base, {**base, "x": {"v": 1.0 + 1e-9, "w": [1.0, 2.0]}}) == []
    assert len(R.differences(base, {**base, "x": {"v": 1.001, "w": [1.0, 2.0]}})) == 1
    assert len(R.differences(base, {**base, "s": "b"})) == 1
    assert len(R.differences(base, {**base, "x": {"v": None, "w": [1.0, 2.0]}})) == 1
    assert len(R.differences(base, {**base, "x": {"v": 1.0, "w": [1.0]}})) == 1
    assert R.differences(base, {**base, "x": {"v": 1.001, "w": [1.0, 2.0]}}, tolerance=0.01) == []


def test_the_small_input_guard_protects_the_shipped_file(csv_path, tmp_path, monkeypatch, capsys):
    shipped = tmp_path / "shipped" / "statistics.json"
    monkeypatch.setattr(R, "SHIPPED_JSON", shipped)
    assert R.main(["--input", str(csv_path), "--out", str(shipped)]) == 2
    assert not shipped.exists() and "1,000,000" in capsys.readouterr().err
    # the default out is the shipped file
    assert R.main(["--input", str(csv_path)]) == 2 and not shipped.exists()
    assert R.main(["--input", str(csv_path), "--out", str(shipped), "--allow-small"]) == 0 and shipped.exists()


def test_the_guard_lets_a_large_enough_input_write_the_shipped_file(csv_path, tmp_path, monkeypatch):
    shipped = tmp_path / "statistics.json"
    monkeypatch.setattr(R, "SHIPPED_JSON", shipped)
    monkeypatch.setattr(R, "MIN_ROWS_FOR_SHIPPED_FILE", 8000)
    monkeypatch.setattr(R, "PAYSIM_ROWS", 8000)
    assert R.main(["--input", str(csv_path), "--out", str(shipped)]) == 0
    monkeypatch.setattr(R, "MIN_ROWS_FOR_SHIPPED_FILE", 8001)
    shipped.unlink()
    assert R.main(["--input", str(csv_path), "--out", str(shipped)]) == 2


def test_the_guard_does_not_apply_to_other_paths_and_the_limit_is_one_million():
    assert R.MIN_ROWS_FOR_SHIPPED_FILE == 1_000_000
    assert R.SHIPPED_JSON.parts[-4:] == ("shubha", "console", "data", "statistics.json")


def test_a_path_that_resolves_to_the_shipped_file_is_guarded_too(csv_path, tmp_path, monkeypatch):
    shipped = tmp_path / "data" / "statistics.json"
    shipped.parent.mkdir()
    monkeypatch.setattr(R, "SHIPPED_JSON", shipped)
    sneaky = tmp_path / "data" / ".." / "data" / "statistics.json"
    assert R.main(["--input", str(csv_path), "--out", str(sneaky)]) == 2 and not shipped.exists()


def test_bad_input_gives_exit_code_two_and_a_message_without_a_traceback(tmp_path, capsys):
    assert R.main(["--input", str(tmp_path / "missing.csv"), "--out", str(tmp_path / "o.json")]) == 2
    err = capsys.readouterr().err
    assert err.startswith("Error:") and "Traceback" not in err


def test_flatten_marks_empty_lists_and_lists_of_dicts():
    flat = R.flatten({"a": [], "b": [{"c": 1}, {"c": 2}], "d": {"e": None}})
    assert flat == {"a[]": 0, "b[0].c": 1, "b[1].c": 2, "d.e": None}


def test_the_command_runs_as_a_module(csv_path, tmp_path):
    import subprocess
    import sys

    out = tmp_path / "s.json"
    env = {**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}
    done = subprocess.run([sys.executable, "-m", "shubha.stats_report", "--input", str(csv_path), "--out", str(out)],
                          capture_output=True, text=True, env=env, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["meta"]["rows"] == 8000


def test_the_shipped_file_is_made_only_from_exactly_the_paysim_rows(csv_path, tmp_path, monkeypatch, capsys):
    """A renamed copy of another large file (for example the 1.27 million-row test set) must not replace it."""
    shipped = tmp_path / "statistics.json"
    monkeypatch.setattr(R, "SHIPPED_JSON", shipped)
    monkeypatch.setattr(R, "MIN_ROWS_FOR_SHIPPED_FILE", 100)
    assert R.PAYSIM_ROWS == 6_362_620
    assert R.main(["--input", str(csv_path), "--out", str(shipped)]) == 2
    assert not shipped.exists() and "6,362,620" in capsys.readouterr().err


def test_the_temporary_file_is_new_and_a_link_at_the_old_fixed_name_is_not_followed(tmp_path):
    target = tmp_path / "victim.txt"
    target.write_text("keep", encoding="utf-8")
    link = tmp_path / "out.json.tmp"
    try:
        link.symlink_to(target)
    except OSError:   # no symbolic links on this machine
        pytest.skip("symbolic links are not available")
    R.write_text_atomically(tmp_path / "out.json", "{}\n")
    assert target.read_text(encoding="utf-8") == "keep"
    assert (tmp_path / "out.json").read_text(encoding="utf-8") == "{}\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.json", "out.json.tmp", "victim.txt"]
