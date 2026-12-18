"""Synthetic Shubha-Sim-like data for the statistics tests (never real data, never written into a shipped file)."""
import numpy as np
import pandas as pd

TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "BILL_PAY", "AIRTIME"]
FRAUD_RATE = {"PAYMENT": 0.35, "TRANSFER": 0.6, "CASH_OUT": 0.55, "CASH_IN": 0.1, "BILL_PAY": 0.3, "AIRTIME": 0.25}


def sim_like(n=6000, seed=7, fraud_signal=True):
    """A small training-like table with the columns the report reads.

    Fraud rate per type follows the specification; fraud rows have a new device, a new recipient, reported
    recipients, failed sign-ins, bursts and a larger amount than usual more often than legitimate rows
    (when fraud_signal is False the features do not depend on the label)."""
    rng = np.random.default_rng(seed)
    kind = rng.choice(TYPES, size=n, p=[0.28, 0.22, 0.16, 0.14, 0.12, 0.08])
    fraud = (rng.random(n) < np.array([FRAUD_RATE[k] for k in kind])).astype(np.int8)
    signal = fraud if fraud_signal else np.zeros(n, dtype=np.int8)
    return pd.DataFrame({
        "step": rng.integers(1, 721, n).astype(np.int32),
        "type": kind,
        "isFraud": fraud,
        "amount_vs_avg": np.round(np.exp(rng.normal(0.8 * signal, 0.5)), 4),
        "new_device": (rng.random(n) < np.where(signal == 1, 0.6, 0.05)).astype(np.int8),
        "location_change": np.where(rng.random(n) < np.where(signal == 1, 0.5, 0.07),
                                    rng.choice(["other_city", "foreign"], n), "same_city"),
        "new_recipient": (rng.random(n) < np.where(signal == 1, 0.8, 0.15)).astype(np.int8),
        "recipient_reports": rng.poisson(np.where(signal == 1, 1.5, 0.03)).astype(np.int32),
        "failed_logins_24h": rng.poisson(np.where(signal == 1, 1.0, 0.05)).astype(np.int32),
        "tx_count_1h": rng.poisson(np.where(signal == 1, 1.8, 0.3)).astype(np.int32),
    })


def write_csv(path, frame=None, **kwargs):
    """Write a Shubha-Sim-like CSV with the needed columns plus two extra ones the reader must skip."""
    frame = sim_like(**kwargs) if frame is None else frame
    full = frame.copy()
    full["nameOrig"] = ["C" + str(i) for i in range(len(full))]
    full["amount"] = 100.0
    full.to_csv(path, index=False)
    return path
