"""Synthetic IEEE-CIS-shaped tables for tests (no real data is used anywhere in this repository)."""
import numpy as np
import pandas as pd


def make_ieee(tmp_path, n=4000, seed=0, flip_test_labels=False, name="t"):
    """Write train_transaction.csv / train_identity.csv shaped like the real ones; returns (transaction, identity)."""
    r = np.random.default_rng(seed)
    dt = np.sort(r.integers(86_400, 86_400 * 150, size=n))
    amt = np.round(np.exp(r.normal(4, 1, n)), 2)
    risky = r.random(n) < 0.3
    prob = 0.02 + 0.25 * risky + 0.1 * (amt > 150)
    fraud = (r.random(n) < prob).astype(int)
    df = pd.DataFrame({"TransactionID": 2_987_000 + np.arange(n), "isFraud": fraud, "TransactionDT": dt,
                       "TransactionAmt": amt,
                       "ProductCD": np.where(risky, "C", r.choice(["W", "H", "R"], n)),
                       "card1": r.integers(1000, 18000, n), "card4": r.choice(["visa", "mastercard", None], n),
                       "card6": r.choice(["debit", "credit"], n),
                       "P_emaildomain": r.choice(["gmail.com", "yahoo.com", "rare%d.com" % 1, None], n),
                       "C1": r.integers(0, 5, n) + 3 * risky, "C2": r.integers(0, 5, n),
                       "D1": np.where(r.random(n) < 0.3, np.nan, r.integers(0, 400, n)),
                       "M1": r.choice(["T", "F", None], n)})
    base = r.normal(size=n) + 2 * fraud
    df["V1"], df["V2"] = base, base * 2 + 1e-6 * r.normal(size=n)          # V2 is a near copy of V1
    df["V3"] = np.where(r.random(n) < 0.95, np.nan, r.normal(size=n))       # almost always missing
    df["V4"] = r.normal(size=n)
    df["V5"] = 7.0                                                           # constant
    if flip_test_labels:
        cut = int(n * 0.85)
        df.loc[df.index[cut + 5:], "isFraud"] = 1 - df.loc[df.index[cut + 5:], "isFraud"]
    ident_ids = np.r_[df["TransactionID"].to_numpy()[r.random(n) < 0.4], [9_000_000, 9_000_001]]
    ident = pd.DataFrame({"TransactionID": ident_ids, "id_01": r.normal(size=len(ident_ids)),
                          "DeviceType": r.choice(["mobile", "desktop"], len(ident_ids))})
    t_path, i_path = tmp_path / f"{name}_transaction.csv", tmp_path / f"{name}_identity.csv"
    df.sample(frac=1.0, random_state=1).to_csv(t_path, index=False)         # file order is not time order
    ident.to_csv(i_path, index=False)
    return t_path, i_path
