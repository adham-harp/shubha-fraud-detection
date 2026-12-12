"""Synthetic PaySim-like data for the statistics tests (never real data, never written into a shipped file)."""
import numpy as np
import pandas as pd

TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


def paysim_like(n=6000, seed=7, emptied_leak=True, zero_amount=3, fraud_rate=0.06):
    """A small table with the five columns the report reads.

    Fraud only in TRANSFER and CASH_OUT; fraud amounts are larger and fraud usually empties the sender's account
    (when emptied_leak is False every fraud row empties it, which makes the 'emptied' flag separate the classes).
    A few rows have amount 0, like the 16 in PaySim.
    """
    rng = np.random.default_rng(seed)
    kind = rng.choice(TYPES, size=n, p=[0.22, 0.35, 0.01, 0.34, 0.08])
    risky = np.isin(kind, ["TRANSFER", "CASH_OUT"])
    fraud = np.zeros(n, dtype=np.int8)
    fraud[risky & (rng.random(n) < fraud_rate)] = 1
    log_amount = np.where(fraud == 1, rng.normal(5.7, 0.8, n), rng.normal(4.9, 0.8, n))
    amount = np.round(10 ** log_amount, 2)
    old = np.round(amount * rng.uniform(1.0, 3.0, n), 2)
    new = np.round(old - amount, 2)
    empties = fraud == 1
    if emptied_leak:
        empties = empties & (rng.random(n) < 0.9)
    old[empties] = amount[empties]
    new[empties] = 0.0
    legit_empties = (fraud == 0) & risky & (rng.random(n) < 0.2)
    old[legit_empties] = amount[legit_empties]
    new[legit_empties] = 0.0
    if zero_amount:
        zero_rows = np.flatnonzero(fraud == 1)[:zero_amount]
        amount[zero_rows], old[zero_rows], new[zero_rows] = 0.0, 0.0, 0.0
    return pd.DataFrame({"type": kind, "amount": amount, "oldbalanceOrg": old, "newbalanceOrig": new,
                         "isFraud": fraud})


def write_csv(path, frame=None, **kwargs):
    """Write a PaySim-like CSV with the five needed columns plus two extra ones the reader must skip."""
    frame = paysim_like(**kwargs) if frame is None else frame
    full = frame.copy()
    full["nameOrig"] = ["C" + str(i) for i in range(len(full))]
    full["step"] = 1
    full.to_csv(path, index=False)
    return path
