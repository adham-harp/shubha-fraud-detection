import inspect
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from shubha.sim import generator as g

N = 50_000
SPEC = Path(__file__).resolve().parents[1] / "docs" / "sim_spec.md"


@pytest.fixture(scope="module")
def data():
    return g.generate_with_mechanism(N, 2026)


@pytest.fixture(scope="module")
def df(data):
    return data[0]


def test_same_seed_identical_and_other_seed_differs():
    a = g.generate(20_000, 7).to_csv(index=False)
    assert a == g.generate(20_000, 7).to_csv(index=False)
    assert a != g.generate(20_000, 8).to_csv(index=False)


def test_columns_and_ranges(df):
    assert list(df.columns) == g.COLUMNS and len(df) == N
    assert (df["sender_account_age_days"] >= 0).all() and (df["recipient_account_age_days"] >= 0).all()
    assert df["step"].between(1, 720).all()
    assert ((df["step"] - 1) % 24).between(0, 23).all()
    assert (df["tx_count_1h"] >= 0).all() and (df["failed_logins_24h"] >= 0).all()
    assert (df["recipient_reports"] >= 0).all()
    for c in ("new_device", "new_recipient", "isFraud", "isFlaggedFraud"):
        assert set(df[c].unique()) <= {0, 1}
    assert (df["isFlaggedFraud"] == 0).all()
    assert set(df["location_change"]) <= {"same_city", "other_city", "foreign"}
    assert set(df["channel"]) <= {"app", "ussd", "agent"}
    assert set(df["kyc_level"]) <= {"basic", "verified"}
    assert set(df["type"]) <= set(g.TYPES)
    assert (df["amount"] > 0).all()
    for c in ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        assert (df[c] >= 0).all()
    assert df["step"].is_monotonic_increasing
    assert df["nameOrig"].str.match(r"^C\d{7}$").all()


def test_balance_consistency(df):
    ci = df["type"] == "CASH_IN"
    assert np.allclose(df.loc[ci, "newbalanceOrig"], df.loc[ci, "oldbalanceOrg"] + df.loc[ci, "amount"], atol=0.02)
    d = df[~ci]
    assert np.allclose(d["newbalanceOrig"], d["oldbalanceOrg"] - d["amount"], atol=0.02)
    co = df["type"] == "CASH_OUT"
    exp = np.maximum(0, df.loc[co, "oldbalanceDest"] - df.loc[co, "amount"])
    assert np.allclose(df.loc[co, "newbalanceDest"], exp, atol=0.02)
    nco = ~co
    assert np.allclose(df.loc[nco, "newbalanceDest"], df.loc[nco, "oldbalanceDest"] + df.loc[nco, "amount"], atol=0.02)


def test_fraud_rate_and_type_rates(df):
    assert 0.35 <= df["isFraud"].mean() <= 0.45
    ci = df[df["type"] == "CASH_IN"]
    assert ci["isFraud"].mean() < 0.2


def test_direction_of_features(df):
    f, leg = df[df.isFraud == 1], df[df.isFraud == 0]
    for c in ("new_device", "tx_count_1h", "failed_logins_24h", "new_recipient", "recipient_reports"):
        assert f[c].mean() > leg[c].mean(), c
    assert f["recipient_account_age_days"].mean() < leg["recipient_account_age_days"].mean()


def test_quiet_and_lookalikes_exist(df, data):
    f, leg = df[df.isFraud == 1], df[df.isFraud == 0]
    assert ((f.new_device == 0) & (f.tx_count_1h <= 1)).sum() > 0
    assert (data[1] == 3).sum() > 0
    assert (leg.new_device == 1).sum() > 0
    assert (leg.location_change == "foreign").sum() > 0
    # overlap: legitimate rows that look like account takeover on the main signals
    assert ((leg.new_device == 1) & (leg.new_recipient == 1)).sum() > 0
    assert ((f.new_device == 0) & (f.failed_logins_24h == 0) & (f.recipient_reports == 0)).sum() > 0


def _auc(x, y):
    ranks = pd.Series(x).rank().to_numpy()
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def test_balances_do_not_separate_classes(df):
    y = df["isFraud"].to_numpy()
    assert abs(_auc((df.oldbalanceOrg / df.amount).to_numpy(), y) - 0.5) < 0.06
    tr = df[df["type"] == "TRANSFER"]  # within one type: the receiver balance depends on the type, so compare inside it
    assert abs(_auc(tr["oldbalanceDest"].to_numpy(), tr["isFraud"].to_numpy()) - 0.5) < 0.06
    debit = df[df["type"] != "CASH_IN"]  # CASH_IN credits the sender, and its fraud rate differs by type
    assert abs(_auc((debit.newbalanceOrig / debit.oldbalanceOrg).to_numpy(), debit["isFraud"].to_numpy()) - 0.5) < 0.06


def test_label_path_reads_no_balance():
    for fn in (g._draw_labels, g._draw_features):
        assert "balance" not in inspect.getsource(fn).lower()
    src = inspect.getsource(g.generate_with_mechanism)
    assert src.index("_draw_labels") < src.index("_draw_features") < src.index("_make_balances")
    assert "balance" not in inspect.signature(g._draw_labels).parameters


def test_refuses_overwrite_and_bad_rows(tmp_path):
    out = tmp_path / "x.csv"
    out.write_text("keep")
    assert g.main(["--out", str(out), "--rows", "600000"]) == 2
    assert out.read_text() == "keep"
    assert g.main(["--out", str(tmp_path / "y.csv"), "--rows", "1000"]) == 2
    for bad in (0, -5):
        with pytest.raises(ValueError, match="positive"):
            g.generate(bad)
    with pytest.raises(ValueError):
        g.generate(10)


def test_constants_match_spec():
    assert abs(sum(g.TYPE_SHARE.values()) - 1) < 1e-12
    assert abs(sum(g.MECHANISM_SHARE.values()) - 1) < 1e-12
    text = SPEC.read_text()
    found = {}
    for m in re.finditer(r"^\| ([A-Z_]+) \| (\d+(?:\.\d+)?)% \| (\d+(?:\.\d+)?)% \|", text, re.M):
        found[m.group(1)] = (float(m.group(2)) / 100, float(m.group(3)) / 100)
    assert set(found) == set(g.TYPES)
    for t, (share, rate) in found.items():
        assert g.TYPE_SHARE[t] == pytest.approx(share) and g.TYPE_FRAUD_RATE[t] == pytest.approx(rate)
    assert g.MECHANISM_SHARE == {"ato": 0.55, "mule": 0.30, "quiet": 0.15}
