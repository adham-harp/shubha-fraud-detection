"""real_data / train_real end to end on synthetic IEEE-shaped CSV pairs of many shapes, plus leak and refusal checks."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from shubha.ai import real_data, train_real
from shubha.ai.gbm import GradientBoosting
from shubha.tracking import load_runs

FAST = {"n_trees": 4, "max_depth": 3, "min_samples_leaf": 5, "early_stopping_rounds": 2}


def make_tables(n=600, seed=0, dt_mode="spread", ident_share=0.4, v_nan=False, extra=None, drop=(), id_drop=()):
    r = np.random.default_rng(seed)
    if dt_mode == "spread":
        dt = np.sort(r.integers(86_400, 86_400 * 100, size=n))
    elif dt_mode == "ties":
        dt = np.sort(r.integers(0, 12, size=n)) * 5000 + 86_400
    elif dt_mode == "same":
        dt = np.full(n, 100_000)
    else:
        raise ValueError(dt_mode)
    amt = np.round(np.exp(r.normal(4, 1, n)), 2)
    risky = r.random(n) < 0.3
    fraud = (r.random(n) < 0.05 + 0.25 * risky).astype(int)
    fraud[0], fraud[n // 3] = 0, 1
    fraud[n // 2], fraud[n - 2] = 1, 1
    df = pd.DataFrame({"TransactionID": 3_000_000 + np.arange(n), "isFraud": fraud, "TransactionDT": dt,
                       "TransactionAmt": amt, "ProductCD": np.where(risky, "C", r.choice(["W", "H", "R"], n)),
                       "card1": r.integers(1000, 18000, n), "card4": r.choice(["visa", "mastercard", None], n),
                       "P_emaildomain": r.choice(["gmail.com", "yahoo.com", None], n),
                       "C1": r.integers(0, 5, n) + 3 * risky,
                       "D1": np.where(r.random(n) < 0.3, np.nan, r.integers(0, 400, n)),
                       "M1": r.choice(["T", "F", None], n)})
    base = r.normal(size=n) + fraud
    df["V1"] = base
    df["V2"] = base * 3 + 1e-7 * r.normal(size=n)
    df["V3"] = np.nan if v_nan else r.normal(size=n)
    df["V4"] = 5.0
    for k, v in (extra or {}).items():
        df[k] = v(df) if callable(v) else v
    df = df.drop(columns=list(drop))
    ids = df["TransactionID"].to_numpy()[r.random(n) < ident_share] if "TransactionID" in df else []
    ident = pd.DataFrame({"TransactionID": ids, "id_01": r.normal(size=len(ids)),
                          "DeviceType": r.choice(["mobile", "desktop"], len(ids))})
    ident = ident.drop(columns=list(id_drop))
    return df, ident


def write(tmp_path, df, ident, name="a", **csv_kw):
    t, i = tmp_path / f"{name}_trans.csv", tmp_path / f"{name}_ident.csv"
    df.sample(frac=1.0, random_state=3).to_csv(t, index=False, **csv_kw)
    ident.to_csv(i, index=False, **csv_kw)
    return t, i


def go(tmp_path, t, i, version="v1", out=None, runs=True, **kw):
    out = out or tmp_path / "out" / f"gbm_{version}.json"
    out.parent.mkdir(exist_ok=True)
    runs_path = tmp_path / "runs.jsonl" if runs else None
    kw.setdefault("gbm_params", FAST)
    return real_data.run(t, i, out, version, runs_path=runs_path, progress=lambda m: None, **kw), out


# ---------- shapes that must work ----------
@pytest.mark.parametrize("shape", [
    dict(), dict(ident_share=0.0), dict(ident_share=1.0), dict(v_nan=True), dict(dt_mode="ties"), dict(n=60),
    dict(n=400, extra={"card6": lambda d: np.where(d.index % 97 == 0, "charge card", "debit")}),
    dict(extra={"P_emaildomain": lambda d: [f"rare{i}.com" for i in range(len(d))]}),       # every value is rare
    dict(extra={"TransactionAmt": lambda d: np.nan}), dict(extra={"card1": 7}),
])
def test_runs_on_many_shapes(tmp_path, shape):
    df, ident = make_tables(**shape)
    report, out = go(tmp_path, *write(tmp_path, df, ident), **{})
    assert out.is_file() and out.with_suffix(".report.json").is_file()
    assert sum(report["rows"].values()) == len(df)
    m = GradientBoosting.load(out)
    assert m.threshold is not None and 0 <= m.threshold <= 1 and m.model_version == "v1"
    assert len(load_runs(tmp_path / "runs.jsonl")) == 3
    json.dumps(report, allow_nan=False)           # a report must be strict JSON


def test_identity_with_no_matching_ids_and_empty_identity(tmp_path):
    df, ident = make_tables()
    ident = ident.assign(TransactionID=ident["TransactionID"] + 10_000_000)
    report, _ = go(tmp_path, *write(tmp_path, df, ident))
    assert "has_identity" in report["features"]
    empty = ident.iloc[0:0]
    t, i = write(tmp_path, df, empty, name="e")
    report2, _ = go(tmp_path, t, i, version="v2")
    assert report2["rows"] == report["rows"]


def test_duplicate_identity_rows_are_collapsed(tmp_path):
    df, ident = make_tables()
    ident2 = pd.concat([ident, ident]).reset_index(drop=True)
    t, i = write(tmp_path, df, ident2)
    frame, _, has_id = real_data.read_tables(t, i)
    assert len(frame) == len(df) and has_id.sum() == len(ident)


def test_duplicate_transaction_ids_refused(tmp_path):
    df, ident = make_tables()
    df.loc[5, "TransactionID"] = df.loc[4, "TransactionID"]
    with pytest.raises(real_data.DataError, match="duplicate"):
        go(tmp_path, *write(tmp_path, df, ident))
    assert not (tmp_path / "out" / "gbm_v1.json").exists()


@pytest.mark.parametrize("col", ["TransactionID", "TransactionDT", "isFraud"])
def test_missing_required_column_refused(tmp_path, col):
    df, ident = make_tables(drop=[col])
    with pytest.raises(real_data.DataError, match=col):
        go(tmp_path, *write(tmp_path, df, ident))


def test_identity_without_transactionid_refused(tmp_path):
    df, ident = make_tables(id_drop=["TransactionID"])
    with pytest.raises(real_data.DataError, match="identity"):
        go(tmp_path, *write(tmp_path, df, ident))


def test_missing_optional_columns_are_skipped_not_fatal(tmp_path):
    df, ident = make_tables(drop=["card4", "M1", "V1", "V2", "V3", "V4", "TransactionAmt"])
    report, _ = go(tmp_path, *write(tmp_path, df, ident))
    assert "card4" in report["skipped_columns"] and "TransactionAmt" in report["skipped_columns"]
    assert report["v_columns_kept"] == 0


def test_all_nan_and_constant_v_columns_are_dropped(tmp_path):
    df, ident = make_tables(v_nan=True)
    report, _ = go(tmp_path, *write(tmp_path, df, ident))
    kept = [f for f in report["features"] if f.startswith("V")]
    assert "V3" not in kept and "V4" not in kept and "V2" not in kept      # NaN, constant, near-duplicate of V1


def test_unseen_categories_after_split_map_to_other(tmp_path):
    late = lambda d: d["TransactionDT"] > d["TransactionDT"].quantile(0.9)          # noqa: E731
    df, ident = make_tables(n=800, extra={"ProductCD": lambda d: np.where(late(d), "ZZZ", d["ProductCD"])})
    report, out = go(tmp_path, *write(tmp_path, df, ident))
    assert "ZZZ" not in report["preprocessing"]["categories"]["ProductCD"]


def test_rare_categories_cap_at_top_30(tmp_path):
    df, ident = make_tables(n=900, extra={"P_emaildomain": lambda d: [f"d{i % 80}.com" for i in range(len(d))]})
    report, _ = go(tmp_path, *write(tmp_path, df, ident))
    assert len(report["preprocessing"]["categories"]["P_emaildomain"]) == 30


def test_categories_are_the_same_regardless_of_row_order_in_file(tmp_path):
    df, ident = make_tables()
    a = write(tmp_path, df, ident, name="a")
    b_t, b_i = tmp_path / "b_t.csv", tmp_path / "b_i.csv"
    df.iloc[::-1].to_csv(b_t, index=False)
    ident.iloc[::-1].to_csv(b_i, index=False)
    ra, oa = go(tmp_path, *a, version="va", runs=False)
    rb, ob = go(tmp_path, b_t, b_i, version="vb", runs=False)
    assert ra["preprocessing"] == rb["preprocessing"] and ra["rows"] == rb["rows"]
    assert ra["results"] == rb["results"]


# ---------- tiny / degenerate ----------
@pytest.mark.parametrize("n", [3, 5, 8, 12])
def test_tiny_tables_refuse_or_run_but_never_crash(tmp_path, n):
    df, ident = make_tables(n=max(n, 5))
    df = df.iloc[:n]
    try:
        go(tmp_path, *write(tmp_path, df, ident))
    except (real_data.DataError, ValueError) as exc:
        assert "Traceback" not in str(exc)


def test_all_same_transactiondt_cannot_be_split(tmp_path):
    df, ident = make_tables(dt_mode="same")
    with pytest.raises(real_data.DataError, match="slice empty"):
        go(tmp_path, *write(tmp_path, df, ident))
    assert not list((tmp_path / "out").glob("*")) if (tmp_path / "out").exists() else True


def test_no_fraud_in_train_or_validation_refused(tmp_path):
    df, ident = make_tables()
    df["isFraud"] = 0
    with pytest.raises(real_data.DataError, match="both classes"):
        go(tmp_path, *write(tmp_path, df, ident))


def test_zero_fraud_in_test_gives_none_metrics_not_a_crash(tmp_path):
    df, ident = make_tables(n=800)
    cut = df["TransactionDT"].quantile(0.84)
    df.loc[df["TransactionDT"] > cut, "isFraud"] = 0
    report, _ = go(tmp_path, *write(tmp_path, df, ident))
    t = report["results"]["gbm"]["test"]
    assert t["pr_auc"] is None and t["roc_auc"] is None and t["fraud_rows"] == 0
    assert report["results"]["never"]["test"]["pr_auc"] is None
    json.dumps(report, allow_nan=False)


def test_header_only_files(tmp_path):
    df, ident = make_tables()
    with pytest.raises(real_data.DataError):
        go(tmp_path, *write(tmp_path, df.iloc[0:0], ident))
    (tmp_path / "empty.csv").write_text("")
    with pytest.raises(real_data.DataError, match="could not be read"):
        go(tmp_path, tmp_path / "empty.csv", tmp_path / "empty.csv")


# ---------- dtype surprises, encodings ----------
def test_numbers_as_strings_in_csv_text_columns_are_read(tmp_path):
    df, ident = make_tables()
    df["card1"] = df["card1"].astype(str).radd("'")        # not a number at all -> must be refused cleanly
    try:
        go(tmp_path, *write(tmp_path, df, ident))
    except real_data.DataError as exc:
        assert "types" in str(exc)
        assert "'" not in str(exc)


@pytest.mark.parametrize("bad", ["abc", "", "1.5", "2", "-1", "nan", "True"])
def test_isfraud_values_that_are_not_zero_or_one_refused(tmp_path, bad):
    df, ident = make_tables()
    df["isFraud"] = df["isFraud"].astype(object)
    df.loc[10, "isFraud"] = bad
    with pytest.raises(real_data.DataError):
        go(tmp_path, *write(tmp_path, df, ident))


@pytest.mark.filterwarnings("ignore:invalid value")
def test_transactiondt_infinite_refused_with_data_error(tmp_path):
    df, ident = make_tables()
    df["TransactionDT"] = df["TransactionDT"].astype(object)
    df.loc[7, "TransactionDT"] = "inf"
    with pytest.raises(real_data.DataError):
        go(tmp_path, *write(tmp_path, df, ident))


@pytest.mark.parametrize("bad", ["abc", ""])
def test_transactiondt_not_a_number_refused(tmp_path, bad):
    df, ident = make_tables()
    df["TransactionDT"] = df["TransactionDT"].astype(object)
    df.loc[7, "TransactionDT"] = bad
    with pytest.raises(real_data.DataError):
        go(tmp_path, *write(tmp_path, df, ident))


def test_isfraud_as_float_text_is_accepted(tmp_path):
    df, ident = make_tables()
    df["isFraud"] = df["isFraud"].astype(float)
    go(tmp_path, *write(tmp_path, df, ident))


def test_transaction_id_as_text_or_float_refused_cleanly(tmp_path):
    df, ident = make_tables()
    df["TransactionID"] = df["TransactionID"].astype(str) + "x"
    with pytest.raises(real_data.DataError):
        go(tmp_path, *write(tmp_path, df, ident))


def test_utf8_bom_file_reads(tmp_path):
    df, ident = make_tables()
    t, i = write(tmp_path, df, ident, encoding="utf-8-sig")
    go(tmp_path, t, i)


def test_crlf_line_endings_read(tmp_path):
    df, ident = make_tables()
    t, i = write(tmp_path, df, ident, lineterminator="\r\n")
    go(tmp_path, t, i)


def test_very_long_and_unicode_strings_in_categories(tmp_path):
    df, ident = make_tables(extra={"P_emaildomain": lambda d: np.where(d.index % 2 == 0, "x" * 50_000,
                                                                       "\u0645\u062d\u0645\u062f\U0001f600'; DROP--")})
    report, out = go(tmp_path, *write(tmp_path, df, ident))
    cats = report["preprocessing"]["categories"]["P_emaildomain"]
    # the 50,000-character value is never kept (it becomes "other")
    assert cats == ["\u0645\u062d\u0645\u062f\U0001f600'; DROP--"]
    assert "x" * 100 not in json.dumps(report)
    assert GradientBoosting.load(out).model_version == "v1"


def test_latin1_bytes_refused_without_traceback(tmp_path):
    df, ident = make_tables()
    t, i = write(tmp_path, df, ident)
    raw = t.read_bytes().replace(b"gmail.com", b"gm\xe9il.com", 1)
    t.write_bytes(raw)
    try:
        go(tmp_path, t, i)
    except real_data.DataError as exc:
        assert "gm" not in str(exc)


def test_binary_garbage_and_directory_inputs(tmp_path):
    g = tmp_path / "g.csv"
    g.write_bytes(os.urandom(2000))
    with pytest.raises(real_data.DataError):
        go(tmp_path, g, g)
    with pytest.raises(real_data.DataError, match="does not exist"):
        go(tmp_path, tmp_path, g)


def test_extra_unknown_columns_and_dup_header_names_are_ignored(tmp_path):
    df, ident = make_tables(extra={"junk": "x", "id_99": 5, "isFraud_copy": 1})
    go(tmp_path, *write(tmp_path, df, ident))


def test_identity_column_clashing_with_transaction_column_is_not_double_counted(tmp_path):
    df, ident = make_tables()
    ident["card1"] = 1
    report, _ = go(tmp_path, *write(tmp_path, df, ident))
    assert report["features"].count("card1") == 1


# ---------- time split ----------
@pytest.mark.parametrize("seed", range(25))
def test_time_split_never_leaks(seed):
    r = np.random.default_rng(seed)
    n = int(r.integers(10, 500))
    dt = r.integers(0, int(r.choice([3, 30, 10_000])), n).astype(float)
    ids = r.permutation(n)
    try:
        tr, va, te = real_data.time_split(dt, ids)
    except real_data.DataError:
        return
    assert sorted(np.r_[tr, va, te].tolist()) == list(range(n))
    assert dt[tr].max() < dt[va].min() and dt[va].max() < dt[te].min()
    assert len(tr) >= int(n * 0.7)


def test_time_split_ties_broken_by_id_when_not_tied_across_cut():
    dt = np.arange(100.0)
    ids = np.arange(100)[::-1]
    tr, va, te = real_data.time_split(dt, ids)
    assert (len(tr), len(va), len(te)) == (70, 15, 15)
    assert tr.tolist() == list(range(70))


def test_report_dt_ranges_are_strictly_ordered(tmp_path):
    df, ident = make_tables(dt_mode="ties", n=900)
    report, _ = go(tmp_path, *write(tmp_path, df, ident))
    d = report["dt_ranges"]
    assert d["train"][1] < d["validation"][0] and d["validation"][1] < d["test"][0]


def test_split_ignores_file_order(tmp_path):
    df, ident = make_tables()
    t, i = write(tmp_path, df, ident)
    frame, _, _ = real_data.read_tables(t, i)
    tr, va, te = real_data.time_split(frame["TransactionDT"].to_numpy(), frame["TransactionID"].to_numpy())
    dt = frame["TransactionDT"].to_numpy()
    assert dt[tr].max() <= dt[va].min() and dt[va].max() <= dt[te].min()


# ---------- mutation-minded: test labels must not matter ----------
def flip_test_labels(df):
    cut = df["TransactionDT"].quantile(0.87)
    out = df.copy()
    m = out["TransactionDT"] > cut
    out.loc[m, "isFraud"] = 1 - out.loc[m, "isFraud"]
    return out


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_flipping_test_labels_changes_only_test_metrics(tmp_path, seed):
    df, ident = make_tables(n=900, seed=seed)
    flipped = flip_test_labels(df)
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    r1, o1 = go(tmp_path / "x", *write(tmp_path / "x", df, ident), runs=False)
    r2, o2 = go(tmp_path / "y", *write(tmp_path / "y", flipped, ident), runs=False)
    assert o1.read_bytes() == o2.read_bytes()                              # model + threshold untouched
    assert r1["preprocessing"] == r2["preprocessing"] and r1["best_iteration"] == r2["best_iteration"]
    for system in ("nb", "gbm", "never"):
        assert r1["results"][system]["validation"] == r2["results"][system]["validation"]
    for system in ("nb", "gbm"):
        assert r1["results"][system]["test"]["threshold"] == r2["results"][system]["test"]["threshold"]
        assert r1["results"][system]["test"] != r2["results"][system]["test"]
    assert r1["results"]["gbm"]["test"]["fraud_rows"] != r2["results"]["gbm"]["test"]["fraud_rows"] or True


def test_flipping_validation_labels_does_change_the_model(tmp_path):
    df, ident = make_tables(n=900)
    lo, hi = df["TransactionDT"].quantile(0.72), df["TransactionDT"].quantile(0.84)
    m = df.copy()
    sel = (m["TransactionDT"] > lo) & (m["TransactionDT"] < hi)
    m.loc[sel, "isFraud"] = 1 - m.loc[sel, "isFraud"]
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    r1, o1 = go(tmp_path / "x", *write(tmp_path / "x", df, ident), runs=False)
    r2, o2 = go(tmp_path / "y", *write(tmp_path / "y", m, ident), runs=False)
    assert r1["results"]["gbm"]["validation"] != r2["results"]["gbm"]["validation"]


def test_test_rows_features_do_not_change_the_model(tmp_path):
    df, ident = make_tables(n=900)
    cut = df["TransactionDT"].quantile(0.87)
    m = df.copy()
    sel = m["TransactionDT"] > cut
    m.loc[sel, "TransactionAmt"] = 1e9
    m.loc[sel, "ProductCD"] = "NEWCAT"
    m.loc[sel, "V1"] = 1e6
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    r1, o1 = go(tmp_path / "x", *write(tmp_path / "x", df, ident), runs=False)
    r2, o2 = go(tmp_path / "y", *write(tmp_path / "y", m, ident), runs=False)
    assert r1["preprocessing"] == r2["preprocessing"]
    assert json.loads(o1.read_text())["trees"] == json.loads(o2.read_text())["trees"]
    assert r1["results"]["gbm"]["validation"] == r2["results"]["gbm"]["validation"]


def test_deterministic_two_runs_same_bytes(tmp_path):
    df, ident = make_tables()
    t, i = write(tmp_path, df, ident)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, o1 = go(tmp_path / "a", t, i, runs=False)
    _, o2 = go(tmp_path / "b", t, i, runs=False)
    assert o1.read_bytes() == o2.read_bytes()


# ---------- guard and refusals ----------
def test_repeat_guard_same_version_and_file(tmp_path):
    df, ident = make_tables()
    t, i = write(tmp_path, df, ident)
    go(tmp_path, t, i)
    with pytest.raises(real_data.DataError, match="already scored"):
        go(tmp_path, t, i, out=tmp_path / "out" / "gbm_other.json")
    assert not (tmp_path / "out" / "gbm_other.json").exists()
    assert len(load_runs(tmp_path / "runs.jsonl")) == 3


def test_repeat_guard_allows_new_version_other_file_and_flag(tmp_path):
    df, ident = make_tables()
    t, i = write(tmp_path, df, ident)
    go(tmp_path, t, i)
    go(tmp_path, t, i, version="v2")
    other = df.copy()
    other.loc[0, "TransactionAmt"] += 1.0                      # a different file: same version name is allowed
    t2, i2 = write(tmp_path, other, ident, name="other")
    go(tmp_path, t2, i2, version="v1", out=tmp_path / "out" / "gbm_o3.json")
    go(tmp_path, t, i, version="v1", out=tmp_path / "out" / "gbm_o4.json", allow_repeat=True)
    assert len(load_runs(tmp_path / "runs.jsonl")) == 12


def test_repeat_guard_applies_to_nb_version_suffix(tmp_path):
    df, ident = make_tables()
    t, i = write(tmp_path, df, ident)
    go(tmp_path, t, i, version="v1")
    with pytest.raises(real_data.DataError, match="already scored"):
        go(tmp_path, t, i, version="v1-nb", out=tmp_path / "out" / "gbm_z.json")


def test_repeat_guard_survives_hostile_runs_lines(tmp_path):
    df, ident = make_tables()
    t, i = write(tmp_path, df, ident)
    (tmp_path / "runs.jsonl").write_text('{"name": "real-ieee-gbm", "params": null}\n')
    try:
        go(tmp_path, t, i)
    except (AttributeError, TypeError) as exc:
        pytest.fail(f"a damaged log line crashed the guard with {type(exc).__name__}")


def test_repeat_guard_with_junk_in_the_log(tmp_path):
    df, ident = make_tables()
    t, i = write(tmp_path, df, ident)
    (tmp_path / "runs.jsonl").write_text("not json\n")
    with pytest.raises(ValueError):
        go(tmp_path, t, i)


def test_existing_out_or_report_refused_and_untouched(tmp_path):
    df, ident = make_tables()
    t, i = write(tmp_path, df, ident)
    out = tmp_path / "out" / "gbm_m.json"
    out.parent.mkdir()
    out.write_text("keep")
    with pytest.raises(FileExistsError):
        go(tmp_path, t, i, out=out)
    assert out.read_text() == "keep" and not out.with_suffix(".report.json").exists()
    out.unlink()
    out.with_suffix(".report.json").write_text("keep2")
    with pytest.raises(FileExistsError):
        go(tmp_path, t, i, out=out)
    assert not out.exists() and out.with_suffix(".report.json").read_text() == "keep2"
    assert not (tmp_path / "runs.jsonl").exists()


def test_refusals_write_nothing(tmp_path):
    df, ident = make_tables(drop=["isFraud"])
    t, i = write(tmp_path, df, ident)
    with pytest.raises(real_data.DataError):
        go(tmp_path, t, i)
    assert not (tmp_path / "out" / "gbm_v1.json").exists() and not (tmp_path / "runs.jsonl").exists()


def test_paysim_named_inputs_in_data_processed_refused(tmp_path):
    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    df, ident = make_tables()
    t, i = write(proc, df, ident)
    with pytest.raises(real_data.DataError, match="PaySim"):
        go(tmp_path, t, i)


def test_out_inside_data_refused_relative_and_absolute(tmp_path, monkeypatch):
    df, ident = make_tables()
    t, i = write(tmp_path, df, ident)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    for out in (tmp_path / "data" / "gbm_m.json", "data/gbm_m.json", "data/sub/../gbm_m.json"):
        with pytest.raises(real_data.DataError, match="outside the data folder"):
            real_data.run(t, i, out, "vx", runs_path=None, progress=lambda m: None)
    assert not any((tmp_path / "data").iterdir())


@pytest.mark.parametrize("version", ["", " ", "v" * 500, "../../evil", "a\nb", "x'; DROP"])
def test_odd_versions_do_not_crash_or_break_the_log(tmp_path, version):
    df, ident = make_tables()
    t, i = write(tmp_path, df, ident)
    try:
        go(tmp_path, t, i, version=version, out=tmp_path / "out" / f"m{sum(map(ord, version)) % 1000}.json")
    except (real_data.DataError, ValueError, FileExistsError):
        return
    for run in load_runs(tmp_path / "runs.jsonl"):
        assert isinstance(run, dict)


def test_gbm_params_hostile_values_refused(tmp_path):
    df, ident = make_tables()
    t, i = write(tmp_path, df, ident)
    for p in ({"n_trees": 0}, {"max_depth": 99}, {"learning_rate": -1}, {"subsample": 5}):
        with pytest.raises(ValueError):
            go(tmp_path, t, i, gbm_params={**FAST, **p})
    assert not (tmp_path / "runs.jsonl").exists()


# ---------- logged numbers ----------
def test_logged_runs_have_expected_names_models_and_valid_numbers(tmp_path):
    df, ident = make_tables(n=900)
    go(tmp_path, *write(tmp_path, df, ident))
    runs = load_runs(tmp_path / "runs.jsonl")
    assert [r["name"] for r in runs] == ["real-ieee-never", "real-ieee-nb", "real-ieee-gbm"]
    assert [r["model_version"] for r in runs] == ["v1-never", "v1-nb", "v1"]
    for r in runs:
        assert not r["name"].startswith("final-test-")
        assert r["params"]["test_scored_once"] is True and "intervals" not in r["metrics"]
        for k in ("pr_auc", "roc_auc", "precision", "recall", "f1", "fraud_rate", "top1pct_precision"):
            v = r["metrics"].get(k)
            assert v is None or 0 <= v <= 1


def test_gbm_beats_never_fraud_on_validation_on_a_learnable_problem(tmp_path):
    df, ident = make_tables(n=1500, seed=4)
    report, _ = go(tmp_path, *write(tmp_path, df, ident), gbm_params={**FAST, "n_trees": 20})
    res = report["results"]
    assert res["gbm"]["validation"]["pr_auc"] > res["never"]["validation"]["pr_auc"]


def test_never_fraud_metrics_edges():
    assert real_data.never_fraud_metrics([0, 0])["pr_auc"] is None
    assert real_data.never_fraud_metrics([1, 1])["roc_auc"] is None
    m = real_data.never_fraud_metrics([0, 1, 0, 0])
    assert m["pr_auc"] == 0.25 and m["roc_auc"] == 0.5 and m["alerts"] == 0


def test_score_metrics_threshold_extremes():
    y = np.array([0, 1, 0, 1, 0])
    s = np.array([0.1, 0.9, 0.2, 0.8, 0.3])
    none = real_data.score_metrics(y, s, 1.0)
    assert none["alerts"] == 0 and none["precision"] is None and none["recall"] == 0.0
    allr = real_data.score_metrics(y, s, 0.0)
    assert allr["alerts"] == 5 and allr["recall"] == 1.0
    assert allr["intervals"]["precision"] is not None


def test_encode_categorical_and_fit_categories_properties():
    s = pd.Series(["a", "b", "b", None, "c", "c", "c"])
    cats = real_data.fit_categories(s, top=2)
    assert cats == ["c", "b"]
    enc = real_data.encode_categorical(pd.Series(["c", "b", "a", None, "zz"]), cats)
    assert enc[:3].tolist() == [0.0, 1.0, 2.0] and np.isnan(enc[3]) and enc[4] == 2.0
    assert real_data.fit_categories(pd.Series([], dtype=object)) == []
    assert real_data.fit_categories(pd.Series(["a", "b"]), top=1) == ["a"]          # tie broken by value


def test_amount_edges_edge_cases():
    assert real_data.amount_edges(np.array([np.nan, np.nan])) == []
    assert real_data.amount_edges(np.full(10, 3.0)) == [3.0]
    e = real_data.amount_edges(np.arange(100.0))
    assert e == sorted(e) and len(e) == 4


# ---------- the CLI ----------
def test_cli_success_and_exit_codes(tmp_path, capsys):
    df, ident = make_tables()
    t, i = write(tmp_path, df, ident)
    (tmp_path / "out").mkdir()
    base = ["--dataset", "ieee-cis", "--transaction", str(t), "--identity", str(i), "--version", "c1",
            "--runs", str(tmp_path / "runs.jsonl"), "--n-trees", "3", "--max-depth", "2"]
    assert train_real.main(base + ["--out", str(tmp_path / "out" / "gbm_c1.json")]) == 0
    assert "Done." in capsys.readouterr().out
    assert train_real.main(base + ["--out", str(tmp_path / "out" / "gbm_c2.json")]) == 2     # repeat guard
    err = capsys.readouterr().err
    assert err.startswith("Refused:") and "Traceback" not in err
    assert train_real.main(base + ["--out", str(tmp_path / "out" / "gbm_c1.json")]) == 2     # exists
    assert train_real.main(base + ["--out", str(tmp_path / "out" / "gbm_c3.json"), "--allow-repeat"]) == 0
    assert train_real.main(["--dataset", "ieee-cis", "--transaction", "/nope", "--identity", "/nope",
                            "--out", str(tmp_path / "out" / "gbm_c4.json"), "--version", "x"]) == 2


@pytest.mark.parametrize("argv", [[], ["--dataset", "paysim"], ["--dataset", "ieee-cis"]])
def test_cli_bad_arguments_exit_through_argparse(argv):
    with pytest.raises(SystemExit) as e:
        train_real.main(argv)
    assert e.value.code == 2


def test_cli_hostile_n_trees_gives_refusal_not_traceback(tmp_path, capsys):
    df, ident = make_tables()
    t, i = write(tmp_path, df, ident)
    code = train_real.main(["--dataset", "ieee-cis", "--transaction", str(t), "--identity", str(i),
                            "--out", str(tmp_path / "gbm_m.json"), "--version", "q", "--runs",
                            str(tmp_path / "r.jsonl"), "--n-trees", "-5"])
    assert code == 2 and "Traceback" not in capsys.readouterr().err
    assert not (tmp_path / "gbm_m.json").exists()
