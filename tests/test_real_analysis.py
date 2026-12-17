import json

import numpy as np
import pandas as pd
import pytest

from shubha.ai import real_analysis
from shubha.ai.real_data import DataError


def _tables(tmp_path, n=2000, seed=1):
    rng = np.random.default_rng(seed)
    dt = np.arange(n) * 3600
    fraud = (rng.random(n) < 0.05).astype(int)
    trans = pd.DataFrame({
        "TransactionID": np.arange(n), "isFraud": fraud, "TransactionDT": dt,
        "TransactionAmt": np.where(fraud == 1, 300.0, 40.0) + rng.random(n),
        "ProductCD": rng.choice(["W", "C"], n), "card4": rng.choice(["visa", None], n),
    })
    ident = pd.DataFrame({"TransactionID": np.arange(0, n, 2), "DeviceType": "mobile"})
    t, i = tmp_path / "t.csv", tmp_path / "i.csv"
    trans.to_csv(t, index=False)
    ident.to_csv(i, index=False)
    return t, i, trans


def test_counts_cover_only_the_first_85_percent(tmp_path):
    t, i, trans = _tables(tmp_path)
    s = real_analysis.analyse(t, i, chunksize=300)
    assert s["rows"] == 1700
    assert s["fraud"] == int(trans["isFraud"].iloc[:1700].sum())
    assert sum(d["rows"] for d in s["days"]) == s["rows"]


def test_chunk_size_does_not_change_the_result(tmp_path):
    t, i, _ = _tables(tmp_path)
    assert real_analysis.analyse(t, i, chunksize=137) == real_analysis.analyse(t, i, chunksize=5000)


def test_amount_and_missing_numbers(tmp_path):
    t, i, _ = _tables(tmp_path)
    s = real_analysis.analyse(t, i)
    assert s["amount"]["fraud_mean"] > 5 * s["amount"]["legit_mean"]
    assert any(m["column"] == "card4" and 0.3 < m["missing_share"] < 0.7 for m in s["most_missing"])
    assert s["identity"]["with"]["rows"] + s["identity"]["without"]["rows"] == s["rows"]


def test_summary_is_valid_json_and_refuses_overwrite(tmp_path):
    t, i, _ = _tables(tmp_path)
    out = tmp_path / "o.json"
    real_analysis.write_summary(real_analysis.analyse(t, i), out)
    assert json.loads(out.read_text())["rows"] == 1700
    with pytest.raises(DataError):
        real_analysis.write_summary({}, out)


def test_missing_column_and_no_fraud_are_refused(tmp_path):
    t, i, trans = _tables(tmp_path)
    trans.drop(columns=["isFraud"]).to_csv(t, index=False)
    with pytest.raises(DataError):
        real_analysis.analyse(t, i)
    trans["isFraud"] = 0
    trans.to_csv(t, index=False)
    with pytest.raises(DataError):
        real_analysis.analyse(t, i)


def test_bad_labels_and_unreadable_files_are_refused_cleanly(tmp_path):
    t, i, trans = _tables(tmp_path)
    trans.loc[3, "isFraud"] = 2
    trans.to_csv(t, index=False)
    with pytest.raises(DataError):
        real_analysis.analyse(t, i)
    assert real_analysis.main(["--transactions", str(tmp_path / "none.csv"), "--identity", str(i),
                               "--out", str(tmp_path / "o.json")]) == 2


def test_a_stale_temporary_file_blocks_the_write_and_is_kept(tmp_path):
    out = tmp_path / "o.json"
    stale = tmp_path / "o.json.tmp"
    stale.write_text("old")
    with pytest.raises(DataError):
        real_analysis.write_summary({"a": 1}, out)
    assert stale.read_text() == "old" and not out.exists()


def test_band_edges_small_groups_and_identity_rates(tmp_path):
    n = 2000
    ids = np.arange(n)
    amt = np.where(ids % 4 == 0, 25.0, np.where(ids % 4 == 1, 50.0, 10.0))
    fraud = (ids % 2 == 0).astype(int)
    group = np.where(ids < 199, "tiny", "big")
    trans = pd.DataFrame({"TransactionID": ids, "isFraud": fraud, "TransactionDT": ids * 3600,
                          "TransactionAmt": amt, "ProductCD": group})
    ident = pd.DataFrame({"TransactionID": ids[ids % 2 == 0], "DeviceType": "mobile"})
    t, i = tmp_path / "t.csv", tmp_path / "i.csv"
    trans.to_csv(t, index=False)
    ident.to_csv(i, index=False)
    s = real_analysis.analyse(t, i)
    bands = {b["from"]: b for b in s["amount_bands"]}
    assert bands[25.0]["rows"] > 0 and bands[50.0]["rows"] > 0 and bands[0.0]["rows"] > 0
    assert [g["value"] for g in s["groups"]["ProductCD"]] == ["big"]
    assert s["identity"]["with"]["fraud_rate"] == 1.0 and s["identity"]["without"]["fraud_rate"] == 0.0
    assert s["hours"][5]["rows"] == s["hours"][6]["rows"] or abs(s["hours"][5]["rows"] - s["hours"][6]["rows"]) <= 1
