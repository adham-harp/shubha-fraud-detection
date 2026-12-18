"""Tests for `python -m shubha.stats_report`: numbers, meta block, whitelist, --check, the row guard."""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats as sp

from shubha import stats_report as R
from shubha.stats_schema import format_count, normalise, unexpected_keys
from tests.stats_fixtures import sim_like, write_csv

ROOT = Path(__file__).resolve().parents[1]
MAX_JSON_BYTES = 60_000


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("stats") / "train_sample.csv"
    write_csv(path, n=8000, seed=11)
    return path


@pytest.fixture(scope="module")
def document(csv_path):
    return R.build_report(csv_path)


# ---------- the numbers ----------

def test_group_and_test_numbers_match_independent_scipy_computations(csv_path, document):
    df = pd.read_csv(csv_path)
    fraud = np.log10(df.loc[df["isFraud"] == 1, "amount_vs_avg"].to_numpy())
    legit = np.log10(df.loc[df["isFraud"] == 0, "amount_vs_avg"].to_numpy())
    welch = sp.ttest_ind(fraud, legit, equal_var=False)
    d = document["difference"]["welch"]
    assert (
        d["t"] == pytest.approx(welch.statistic, rel=1e-9)
        and d["diff"] == pytest.approx(fraud.mean() - legit.mean())
    )
    assert d["ratio"] == pytest.approx(10 ** d["diff"]) and d["ratio_lower"] < d["ratio"] < d["ratio_upper"]
    groups = document["groups"]
    assert (groups["fraud_n"], groups["legit_n"]) == (len(fraud), len(legit))
    assert groups["rows"] == len(df) == groups["analysed_rows"]
    assert groups["fraud"]["median_ratio"] == pytest.approx(float(np.median(10 ** fraud)))
    u = sp.mannwhitneyu(fraud, legit).statistic
    assert document["difference"]["mann_whitney"]["u"] == pytest.approx(u)
    assert document["difference"]["effect_sizes"]["cles"] == pytest.approx(u / (len(fraud) * len(legit)))
    assert (document["difference"]["effect_sizes"]["rank_biserial"]
            == pytest.approx(2 * u / (len(fraud) * len(legit)) - 1))
    assert document["difference"]["effect_sizes"]["cohens_d"] > 0.5                  # the fixture has a real signal


def test_chi_square_and_wilson_rows_match_scipy_and_the_data(csv_path, document):
    df = pd.read_csv(csv_path)
    table = pd.crosstab(df["type"], df["isFraud"])
    chi2, p, dof, expected = sp.chi2_contingency(table)
    chi = document["association"]["chi_square"]
    assert chi["statistic"] == pytest.approx(chi2) and chi["df"] == dof == 5
    assert chi["min_expected"] == pytest.approx(expected.min()) and chi["cells_below_five"] == int((expected < 5).sum())
    assert document["association"]["cramers_v"] == pytest.approx(math.sqrt(chi2 / len(df)), rel=0.05)
    wilson = {r["type"]: r for r in document["intervals"]["wilson"]}
    assert set(wilson) == {"PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "BILL_PAY", "AIRTIME", "OVERALL"}
    for row in wilson.values():
        assert 0 <= row["lower"] <= row["rate"] <= row["upper"] <= 1
    assert wilson["OVERALL"]["n"] == len(df) and wilson["OVERALL"]["fraud"] == int(df["isFraud"].sum())
    assert wilson["TRANSFER"]["rate"] > wilson["CASH_IN"]["rate"]


def test_the_other_association_tests_match_scipy(csv_path, document):
    df = pd.read_csv(csv_path)
    others = {o["name"]: o for o in document["association"]["others"]}
    assert set(others) == {"new_device", "location_change"}
    for name in others:
        chi2, p, dof, _ = sp.chi2_contingency(pd.crosstab(df[name], df["isFraud"]))
        assert others[name]["statistic"] == pytest.approx(chi2) and others[name]["df"] == dof
        assert others[name]["n"] == len(df) and 0 < others[name]["cramers_v"] <= 1
    assert others["new_device"]["df"] == 1 and others["location_change"]["df"] == 2


def test_correlation_block_matches_scipy(csv_path, document):
    df = pd.read_csv(csv_path)
    block = document["correlation"]
    assert block["rows"] == len(df) and block["fraud"] == int(df["isFraud"].sum())
    assert block["point_biserial"]["r"] == pytest.approx(sp.pointbiserialr(df["isFraud"], df["amount_vs_avg"])[0])
    assert block["spearman"]["r"] == pytest.approx(sp.spearmanr(df["amount_vs_avg"], df["isFraud"])[0])
    assert block["point_biserial"]["lower"] < block["point_biserial"]["r"] < block["point_biserial"]["upper"]


def test_regression_block_matches_a_direct_statsmodels_fit(csv_path, document):
    df = pd.read_csv(csv_path)
    x = pd.DataFrame({"new_device": df["new_device"], "new_recipient": df["new_recipient"],
                      "recipient_reports_1plus": (df["recipient_reports"] >= 1).astype(float),
                      "failed_logins_1plus": (df["failed_logins_24h"] >= 1).astype(float),
                      "log2_amount_vs_avg": np.log2(df["amount_vs_avg"]),
                      "tx_count_1h_2plus": (df["tx_count_1h"] >= 2).astype(float)})
    direct = sm.Logit(df["isFraud"], sm.add_constant(x)).fit(disp=0)
    fit = document["regression"]["fit"]
    assert fit["status"] == "ok" and fit["n"] == len(df) and fit["events"] == int(df["isFraud"].sum())
    terms = {t["name"]: t for t in fit["terms"]}
    assert list(terms) == ["intercept", *R.TERMS]
    for name in R.TERMS:
        assert terms[name]["odds_ratio"] == pytest.approx(math.exp(direct.params[name]), rel=1e-5)
        assert terms[name]["or_lower"] < terms[name]["odds_ratio"] < terms[name]["or_upper"]
        assert terms[name]["odds_ratio"] > 1                                          # the fixture has a real signal
    assert {v["name"] for v in document["regression"]["vif"]} == set(R.TERMS)
    assert "rows_not_independent" in document["regression"]["notes"]


def test_rates_follow_the_data(csv_path, document):
    df = pd.read_csv(csv_path)
    rates = {(r["variable"], r["value"]): r for r in document["rates"]}
    assert {v for v, _ in rates} == {"type", "location_change", "new_device", "hour_band"}
    assert rates[("new_device", "new device")]["n"] == int(df["new_device"].sum())
    assert rates[("type", "TRANSFER")]["rate"] == pytest.approx(df.loc[df["type"] == "TRANSFER", "isFraud"].mean())
    assert rates[("location_change", "foreign")]["fraud"] == int(
        ((df["location_change"] == "foreign") & (df["isFraud"] == 1)).sum())
    night = ((df["step"] - 1) % 24 <= 5)
    assert rates[("hour_band", "night (00-05)")]["n"] == int(night.sum())
    for variable in ("type", "location_change", "new_device", "hour_band"):
        assert sum(r["n"] for (v, _), r in rates.items() if v == variable) == len(df)


def test_data_without_a_signal_gives_odds_ratios_near_one(tmp_path):
    body = R.compute_statistics(sim_like(n=20000, seed=5, fraud_signal=False))
    for term in body["regression"]["fit"]["terms"][1:]:
        assert 0.8 < term["odds_ratio"] < 1.25 or term["or_lower"] < 1 < term["or_upper"], term["name"]


def test_meta_block(csv_path, document):
    meta = document["meta"]
    assert meta["input_file"] == "train_sample.csv" and "/" not in meta["input_file"]
    assert meta["rows"] == 8000
    assert meta["sha256"] == hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert len(meta["date"]) == 10 and meta["date"][4] == "-"
    assert meta["python"].count(".") >= 1 and set(meta["packages"]) == {"numpy", "pandas", "scipy", "statsmodels"}
    assert meta["git_commit"] is None or len(meta["git_commit"]) >= 40


def test_the_file_holds_only_whitelisted_keys_and_stays_small(document):
    assert unexpected_keys(document) == []
    text = R.dumps(document)
    assert len(text.encode("utf-8")) < MAX_JSON_BYTES
    assert json.loads(text) == document                              # strict JSON, no NaN, round trip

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
    for leaf in walk(document):                                      # no row and no account name in the file
        if isinstance(leaf, str):
            assert not (leaf[:1] == "C" and leaf[1:].isdigit())


def test_a_key_outside_the_whitelist_is_found():
    assert unexpected_keys({"meta": {"rows": 1, "secret": 2}, "extra": 1}) == ["meta.secret", "extra"]
    assert unexpected_keys({"rates": [{"variable": "A", "name_orig": "C1"}]}) == ["rates.[0].name_orig"]


def test_the_report_refuses_to_write_a_non_whitelisted_key(csv_path, monkeypatch):
    original = R.compute_statistics
    monkeypatch.setattr(R, "compute_statistics", lambda df, c=0.95: {**original(df, c), "rows": [1, 2, 3]})
    with pytest.raises(R.ReportError, match="whitelist"):
        R.build_report(csv_path)


def test_normalise_always_returns_the_whole_schema_shape(document):
    full = normalise(document)
    assert unexpected_keys(full) == [] and full["meta"]["rows"] == 8000
    empty = normalise({})
    assert empty["regression"]["fit"]["terms"] == [] and empty["groups"]["fraud_n"] is None and empty["rates"] == []
    assert normalise("not a dict")["meta"]["sha256"] is None


def test_the_stored_file_in_the_repository_if_any_is_whitelisted_small_and_from_the_training_sample():
    shipped = R.SHIPPED_JSON
    if not shipped.exists():
        pytest.skip("statistics.json has not been generated (run the command on train_sample.csv)")
    text = shipped.read_text(encoding="utf-8")
    doc = json.loads(text)
    assert unexpected_keys(doc) == [] and len(text.encode("utf-8")) < MAX_JSON_BYTES
    assert doc["meta"]["rows"] >= R.MIN_ROWS_FOR_SHIPPED_FILE and doc["meta"]["input_file"] == "train_sample.csv"


# ---------- reading the CSV ----------

def test_read_input_reads_only_the_needed_columns_with_compact_types(csv_path):
    df = R.read_input(csv_path)
    assert list(df.columns) == R.COLUMNS
    assert str(df["type"].dtype) == "category" and str(df["isFraud"].dtype) == "int8"
    assert len(df) == 8000


@pytest.mark.parametrize("name", ["test_natural.csv", "held_out.csv", "console_range.csv", "clean.csv",
                                  "HELD_OUT.CSV"])
def test_test_data_is_refused(tmp_path, name):
    path = write_csv(tmp_path / name, n=200, seed=1)
    with pytest.raises(R.ReportError, match="test data|training sample"):
        R.read_input(path)


def test_missing_file_wrong_columns_and_bad_values_are_clear_errors(tmp_path):
    with pytest.raises(R.ReportError, match="does not exist"):
        R.read_input(tmp_path / "none.csv")
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(R.ReportError, match="columns"):
        R.read_input(bad)
    letters = tmp_path / "letters.csv"
    letters.write_text(",".join(R.COLUMNS) + "\n" + ",".join(["x"] * len(R.COLUMNS)) + "\n", encoding="utf-8")
    with pytest.raises(R.ReportError, match="Shubha-Sim CSV"):
        R.read_input(letters)


@pytest.mark.parametrize("change,message", [
    (lambda d: d.assign(amount_vs_avg=d["amount_vs_avg"].where(d.index != 5, np.nan)), "NaN or infinity"),
    (lambda d: d.assign(amount_vs_avg=d["amount_vs_avg"].where(d.index != 5, np.inf)), "NaN or infinity"),
    (lambda d: d.assign(isFraud=d["isFraud"].where(d.index != 5, 2)), "0 and 1"),
    (lambda d: d.assign(new_device=d["new_device"].where(d.index != 5, 3)), "0 and 1"),
    (lambda d: d.assign(isFraud=0), "two fraud"),
    (lambda d: d.assign(isFraud=1), "two fraud"),
    (lambda d: d.iloc[0:0], "no rows"),
    (lambda d: d.drop(columns=["amount_vs_avg"]), "missing columns"),
])
def test_compute_statistics_rejects_unusable_tables(change, message):
    with pytest.raises(R.ReportError, match=message):
        R.compute_statistics(change(sim_like(n=500, seed=2)))


def test_a_table_without_one_of_the_types_still_works():
    df = sim_like(n=3000, seed=3)
    df = df[df["type"] != "AIRTIME"]
    types = [r["type"] for r in R.compute_statistics(df)["intervals"]["wilson"]]
    assert "AIRTIME" not in types and types[-1] == "OVERALL"


def test_a_zero_amount_ratio_row_is_left_out_of_the_amount_tests_but_not_of_the_rates():
    df = sim_like(n=3000, seed=4)
    df.loc[df.index[:5], "amount_vs_avg"] = 0.0
    body = R.compute_statistics(df)
    assert body["groups"]["rows"] == 3000 and body["groups"]["analysed_rows"] == 2995
    assert body["regression"]["fit"]["n"] == 2995
    assert sum(r["n"] for r in body["rates"] if r["variable"] == "type") == 3000


def test_to_jsonable_turns_non_finite_numbers_into_null_and_numpy_into_python():
    out = R.to_jsonable({"a": float("nan"), "b": [float("inf"), -float("inf"), np.float64(1.5), np.int64(3)],
                         "c": (1, 2), "d": np.bool_(True)})
    assert out == {"a": None, "b": [None, None, 1.5, 3], "c": [1, 2], "d": True}
    json.dumps(out, allow_nan=False)


# ---------- command line, --check, the guard ----------

def test_cli_writes_the_json_and_the_markdown_without_leaving_a_temporary_file(csv_path, tmp_path):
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
    assert "synthetic" in text.lower() and "Cramer" in text and "paysim" not in text.lower()
    assert f"{document['difference']['effect_sizes']['cohens_d']:.4f}" in text
    for term in document["regression"]["fit"]["terms"]:
        assert term["name"] in text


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
    other = write_csv(tmp_path / "train_sample.csv", n=8000, seed=99)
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
    text = md.read_bytes().replace(b"Kramer", b"Cramer").replace(b"\r\n", b"\n")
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
    assert not shipped.exists() and "400,000" in capsys.readouterr().err
    assert R.main(["--input", str(csv_path)]) == 2 and not shipped.exists()        # the default out is the shipped file
    assert R.main(["--input", str(csv_path), "--out", str(shipped), "--allow-small"]) == 0 and shipped.exists()


def test_the_guard_lets_a_large_enough_input_write_the_shipped_file(csv_path, tmp_path, monkeypatch):
    shipped = tmp_path / "statistics.json"
    monkeypatch.setattr(R, "SHIPPED_JSON", shipped)
    monkeypatch.setattr(R, "MIN_ROWS_FOR_SHIPPED_FILE", 8000)
    assert R.main(["--input", str(csv_path), "--out", str(shipped)]) == 0
    monkeypatch.setattr(R, "MIN_ROWS_FOR_SHIPPED_FILE", 8001)
    shipped.unlink()
    assert R.main(["--input", str(csv_path), "--out", str(shipped)]) == 2


def test_the_limit_is_the_size_of_the_training_sample_and_the_shipped_path_is_fixed():
    assert R.MIN_ROWS_FOR_SHIPPED_FILE == 400_000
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
    import os
    import subprocess
    import sys

    out = tmp_path / "s.json"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    done = subprocess.run([sys.executable, "-m", "shubha.stats_report", "--input", str(csv_path), "--out", str(out)],
                          capture_output=True, text=True, env=env, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["meta"]["rows"] == 8000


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
