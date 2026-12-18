"""Generator for Shubha-Sim, written exactly to docs/sim_spec.md.

Order of work: type, label (by type fraud rate), mechanism, then features, and only then balances.
No balance is read before the label exists.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SPEC_ROWS = 600_000
MIN_CLI_ROWS = 500_000
MIN_FUNCTION_ROWS = 1_000
DEFAULT_SEED = 2026
N_STEPS = 720
N_CUSTOMERS = 40_000
N_MERCHANTS = 2_000
N_AGENTS = 500

TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "BILL_PAY", "AIRTIME"]
TYPE_SHARE = {"PAYMENT": 0.28, "TRANSFER": 0.22, "CASH_OUT": 0.16, "CASH_IN": 0.14, "BILL_PAY": 0.12, "AIRTIME": 0.08}
TYPE_FRAUD_RATE = {"PAYMENT": 0.010, "TRANSFER": 0.026, "CASH_OUT": 0.022, "CASH_IN": 0.0005,
                   "BILL_PAY": 0.006, "AIRTIME": 0.004}
TYPE_RECEIVER = {"PAYMENT": "merchant", "TRANSFER": "customer", "CASH_OUT": "agent", "CASH_IN": "agent",
                 "BILL_PAY": "merchant", "AIRTIME": "merchant"}
AMOUNT_MEDIAN = {"PAYMENT": 250, "TRANSFER": 800, "CASH_OUT": 1000, "CASH_IN": 1200, "BILL_PAY": 400, "AIRTIME": 50}
AMOUNT_SIGMA = {"PAYMENT": 0.9, "TRANSFER": 1.0, "CASH_OUT": 0.9, "CASH_IN": 0.9, "BILL_PAY": 0.7, "AIRTIME": 0.5}
CUSTOMER_SCALE_SIGMA = 0.6

MECHANISMS = ["ato", "mule", "quiet"]  # codes 1, 2, 3 (0 = legitimate)
MECHANISM_SHARE = {"ato": 0.55, "mule": 0.30, "quiet": 0.15}

SENDER_AGE = (400, 1.0)          # median, sigma of the log (customers)
RECEIVER_AGE_CUSTOMER = (450, 1.0)
RECEIVER_AGE_ORG = (900, 1.0)    # merchants and agents
MULE_RECEIVER_AGE = (25, 0.8)
NEW_CUSTOMER_AGE_RANGE = (1, 30)  # inclusive

# Per class parameters, index: legit, ato, mule, quiet
NEW_DEVICE_P = {"legit": 0.04, "ato": 0.75, "mule": 0.08, "quiet": 0.04}
LOCATION_P = {"legit": (0.93, 0.06, 0.01), "ato": (0.40, 0.35, 0.25),
              "mule": (0.93, 0.06, 0.01), "quiet": (0.93, 0.06, 0.01)}  # same_city, other_city, foreign
LOCATIONS = ["same_city", "other_city", "foreign"]
TX_COUNT_LAMBDA = {"legit": 0.3, "ato": 2.2, "mule": 0.3, "quiet": 0.3}
FAILED_LOGINS_LAMBDA = {"legit": 0.05, "ato": 1.5, "mule": 0.05, "quiet": 0.05}
RECIPIENT_REPORTS_LAMBDA = {"legit": 0.02, "ato": 0.02, "mule": 2.5, "quiet": 0.02}
NEW_RECIPIENT_LEGIT = {"TRANSFER": 0.25, "PAYMENT": 0.10, "OTHER": 0.05}
NEW_RECIPIENT_P = {"ato": 0.80, "mule": 0.95, "quiet": 0.50}
AMOUNT_VS_AVG = {"legit": (0.0, 0.5), "ato": (1.0, 0.8), "mule": (0.5, 0.7), "quiet": (0.6, 0.8),
                 "large": (1.2, 0.6)}  # mu, sigma of the log
CHANNELS = ["app", "ussd", "agent"]
CHANNEL_P = (0.55, 0.30, 0.15)
CHANNEL_P_CASH = (0.25, 0.15, 0.60)
CASH_TYPES = ("CASH_OUT", "CASH_IN")
KYC_VERIFIED_P = 0.75

HOUR_WEIGHTS_LEGIT = [0.4] * 6 + [1.0] * 3 + [2.0] * 13 + [1.0] * 2
HOUR_WEIGHTS_ATO = [1.2] * 6 + [1.0] * 3 + [2.0] * 13 + [1.0] * 2

LOOKALIKE_SHARE = {"traveller": 0.03, "large_purchase": 0.02, "new_customer": 0.05, "reported_receiver": 0.01}
TRAVELLER_LOCATION_P = (0.0, 0.60, 0.40)

BALANCE = {"debit_extra": 1.02, "debit_lognormal": (1.0, 0.9), "cash_in_old": (1500, 1.0),
           "dest_customer": (3000, 1.2), "dest_org": 50_000}

COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
           "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud", "sender_account_age_days",
           "recipient_account_age_days", "new_device", "location_change", "tx_count_1h", "amount_vs_avg",
           "new_recipient", "recipient_reports", "failed_logins_24h", "channel", "kyc_level"]


def _draw_labels(rng, n):
    """Draw type, label (by the type fraud rate) and mechanism code (0 legit, 1 ato, 2 mule, 3 quiet)."""
    types = rng.choice(len(TYPES), size=n, p=[TYPE_SHARE[t] for t in TYPES])
    rate = np.array([TYPE_FRAUD_RATE[t] for t in TYPES])[types]
    label = (rng.random(n) < rate).astype(np.int8)
    mech = np.zeros(n, dtype=np.int8)
    k = int(label.sum())
    mech[label == 1] = 1 + rng.choice(3, size=k, p=[MECHANISM_SHARE[m] for m in MECHANISMS])
    return types, label, mech


def _by_class(table, mech):
    """Pick a per-row value from a dict keyed legit/ato/mule/quiet."""
    return np.array([table["legit"], table["ato"], table["mule"], table["quiet"]])[mech]


def _hours(rng, mech):
    n = len(mech)
    out = np.empty(n, dtype=np.int64)
    for ato, weights in ((False, HOUR_WEIGHTS_LEGIT), (True, HOUR_WEIGHTS_ATO)):
        idx = np.flatnonzero((mech == 1) == ato)
        cdf = np.cumsum(weights) / np.sum(weights)
        out[idx] = np.minimum(np.searchsorted(cdf, rng.random(len(idx)), side="right"), 23)
    return out


def _choice3(rng, probs):
    """Draw 0/1/2 per row from an (n, 3) probability matrix."""
    u = rng.random(len(probs))[:, None]
    return np.minimum((u >= np.cumsum(probs, axis=1)).sum(axis=1), 2)


def _draw_features(rng, n, types, mech):
    """Draw every causal feature from the class (mechanism) distributions."""
    leg = mech == 0
    type_names = np.array(TYPES)[types]
    f = {}
    # per-account fixed attributes
    cust_scale = rng.lognormal(0, CUSTOMER_SCALE_SIGMA, N_CUSTOMERS)
    cust_base_age = np.maximum(1, np.rint(rng.lognormal(np.log(SENDER_AGE[0]), SENDER_AGE[1], N_CUSTOMERS)))
    cust_recv_age = np.maximum(1, np.rint(rng.lognormal(np.log(RECEIVER_AGE_CUSTOMER[0]),
                                                        RECEIVER_AGE_CUSTOMER[1], N_CUSTOMERS)))
    merch_age = np.maximum(1, np.rint(rng.lognormal(np.log(RECEIVER_AGE_ORG[0]), RECEIVER_AGE_ORG[1], N_MERCHANTS)))
    agent_age = np.maximum(1, np.rint(rng.lognormal(np.log(RECEIVER_AGE_ORG[0]), RECEIVER_AGE_ORG[1], N_AGENTS)))
    # look-alike groups (legitimate rows only)
    traveller = leg & (rng.random(n) < LOOKALIKE_SHARE["traveller"])
    large = leg & (rng.random(n) < LOOKALIKE_SHARE["large_purchase"])
    newcust = leg & (rng.random(n) < LOOKALIKE_SHARE["new_customer"])
    reported = leg & (rng.random(n) < LOOKALIKE_SHARE["reported_receiver"])
    # time
    hour = _hours(rng, mech)
    day = rng.integers(0, N_STEPS // 24, n)
    step = day * 24 + hour + 1
    elapsed_days = (step - 1) // 24
    # parties
    sender = rng.integers(0, N_CUSTOMERS, n)
    recv_kind = np.array([TYPE_RECEIVER[t] for t in TYPES])[types]
    recv_idx = np.where(recv_kind == "merchant", rng.integers(0, N_MERCHANTS, n),
                        np.where(recv_kind == "agent", rng.integers(0, N_AGENTS, n), rng.integers(0, N_CUSTOMERS, n)))
    same = (recv_kind == "customer") & (recv_idx == sender)
    recv_idx = np.where(same, (recv_idx + 1) % N_CUSTOMERS, recv_idx)
    prefix = np.where(recv_kind == "merchant", "M", np.where(recv_kind == "agent", "A", "C"))
    f["nameOrig"] = np.char.add("C", np.char.zfill((sender + 1).astype(str), 7))
    f["nameDest"] = np.char.add(prefix, np.char.zfill((recv_idx + 1).astype(str), 7))
    # ages
    s_age = cust_base_age[sender] + elapsed_days
    s_age = np.where(newcust, rng.integers(NEW_CUSTOMER_AGE_RANGE[0], NEW_CUSTOMER_AGE_RANGE[1] + 1, n), s_age)
    base_r = np.where(recv_kind == "merchant", merch_age[np.minimum(recv_idx, N_MERCHANTS - 1)],
                      np.where(recv_kind == "agent", agent_age[np.minimum(recv_idx, N_AGENTS - 1)],
                               cust_recv_age[recv_idx]))
    r_age = base_r + elapsed_days
    mule = mech == 2
    mule_age = np.maximum(1, np.rint(rng.lognormal(np.log(MULE_RECEIVER_AGE[0]), MULE_RECEIVER_AGE[1], n)))
    r_age = np.where(mule, mule_age + elapsed_days, r_age)
    f["sender_account_age_days"] = s_age.astype(np.int64)
    f["recipient_account_age_days"] = r_age.astype(np.int64)
    # device, location
    nd = rng.random(n) < _by_class(NEW_DEVICE_P, mech)
    nd = nd | traveller
    f["new_device"] = nd.astype(np.int8)
    probs = np.array([LOCATION_P["legit"], LOCATION_P["ato"], LOCATION_P["mule"], LOCATION_P["quiet"]])[mech]
    probs = np.where(traveller[:, None], np.array(TRAVELLER_LOCATION_P), probs)
    f["location_change"] = np.array(LOCATIONS)[_choice3(rng, probs)]
    # counts
    f["tx_count_1h"] = rng.poisson(_by_class(TX_COUNT_LAMBDA, mech)).astype(np.int64)
    f["failed_logins_24h"] = rng.poisson(_by_class(FAILED_LOGINS_LAMBDA, mech)).astype(np.int64)
    rep = rng.poisson(_by_class(RECIPIENT_REPORTS_LAMBDA, mech)).astype(np.int64)
    f["recipient_reports"] = np.where(reported, 1, rep)
    # new recipient
    p_leg = np.where(type_names == "TRANSFER", NEW_RECIPIENT_LEGIT["TRANSFER"],
                     np.where(type_names == "PAYMENT", NEW_RECIPIENT_LEGIT["PAYMENT"], NEW_RECIPIENT_LEGIT["OTHER"]))
    p_nr = np.where(leg, p_leg, np.where(mech == 1, NEW_RECIPIENT_P["ato"],
                                         np.where(mech == 2, NEW_RECIPIENT_P["mule"], NEW_RECIPIENT_P["quiet"])))
    f["new_recipient"] = (rng.random(n) < p_nr).astype(np.int8)
    # amount
    mu = np.array([AMOUNT_VS_AVG[k][0] for k in ("legit", "ato", "mule", "quiet")])[mech]
    sg = np.array([AMOUNT_VS_AVG[k][1] for k in ("legit", "ato", "mule", "quiet")])[mech]
    mu = np.where(large, AMOUNT_VS_AVG["large"][0], mu)
    sg = np.where(large, AMOUNT_VS_AVG["large"][1], sg)
    ratio = rng.lognormal(mu, sg)
    typical = np.array([AMOUNT_MEDIAN[t] for t in TYPES], dtype=float)[types] * cust_scale[sender]
    amount = np.maximum(0.01, np.round(typical * ratio, 2))
    f["amount"] = amount
    f["amount_vs_avg"] = np.round(amount / typical, 4)
    # channel, kyc
    cash = np.isin(type_names, CASH_TYPES)
    chp = np.where(cash[:, None], np.array(CHANNEL_P_CASH), np.array(CHANNEL_P))
    f["channel"] = np.array(CHANNELS)[_choice3(rng, chp)]
    f["kyc_level"] = np.where(rng.random(n) < KYC_VERIFIED_P, "verified", "basic")
    f["step"] = step
    f["type"] = type_names
    return f


def _make_balances(rng, n, type_names, amount):
    """Balances come from the amount only, identically for fraud and legitimate rows."""
    cash_in = type_names == "CASH_IN"
    old_o = amount * (BALANCE["debit_extra"] + rng.lognormal(*BALANCE["debit_lognormal"], n))
    old_ci = rng.lognormal(np.log(BALANCE["cash_in_old"][0]), BALANCE["cash_in_old"][1], n)
    old_o = np.round(np.where(cash_in, old_ci, old_o), 2)
    new_o = np.round(np.where(cash_in, old_o + amount, old_o - amount), 2)
    customer_dest = type_names == "TRANSFER"
    old_d = np.where(customer_dest, rng.lognormal(np.log(BALANCE["dest_customer"][0]), BALANCE["dest_customer"][1], n),
                     float(BALANCE["dest_org"]))
    old_d = np.round(old_d, 2)
    new_d = np.where(type_names == "CASH_OUT", np.maximum(0.0, old_d - amount), old_d + amount)
    return old_o, new_o, old_d, np.round(new_d, 2)


def generate(rows: int = SPEC_ROWS, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Return the Shubha-Sim data frame (rows >= 1000) sorted by step, byte-identical for the same arguments."""
    return generate_with_mechanism(rows, seed)[0]


def generate_with_mechanism(rows: int, seed: int):
    """Like generate, also returns the mechanism code per row (0 legit, 1 ato, 2 mule, 3 quiet) for checks."""
    if not isinstance(rows, (int, np.integer)) or rows <= 0:
        raise ValueError("rows must be a positive whole number")
    if rows < MIN_FUNCTION_ROWS:
        raise ValueError(f"rows must be at least {MIN_FUNCTION_ROWS}")
    rng = np.random.default_rng(seed)
    types, label, mech = _draw_labels(rng, rows)
    f = _draw_features(rng, rows, types, mech)
    old_o, new_o, old_d, new_d = _make_balances(rng, rows, f["type"], f["amount"])
    f["oldbalanceOrg"], f["newbalanceOrig"] = old_o, new_o
    f["oldbalanceDest"], f["newbalanceDest"] = old_d, new_d
    f["isFraud"] = label
    f["isFlaggedFraud"] = np.zeros(rows, dtype=np.int8)
    df = pd.DataFrame({c: f[c] for c in COLUMNS})
    order = np.argsort(df["step"].to_numpy(), kind="stable")
    return df.iloc[order].reset_index(drop=True), mech[order]


def main(argv=None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description="Generate the Shubha-Sim data set.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=SPEC_ROWS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"error: {out} already exists; refusing to overwrite", file=sys.stderr)
        return 2
    if args.rows <= 0:
        print("error: --rows must be a positive number", file=sys.stderr)
        return 2
    if args.rows < MIN_CLI_ROWS:
        print(f"error: --rows must be at least {MIN_CLI_ROWS}", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate(args.rows, args.seed)
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
