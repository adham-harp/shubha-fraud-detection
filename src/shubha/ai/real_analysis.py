"""Descriptive analysis of the IEEE-CIS tables (real data). Reads the files in chunks and writes one JSON summary.

Only the train and validation part of the time split (the first 85% of rows by TransactionDT) is described, so the
analysis never looks at the test slice labels. It never touches the API, the database or the model. Every number in
the summary comes from this code; the dashboard and the notebook only display it.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from shubha.ai.real_data import REQUIRED, DataError

ANALYSED_SHARE = 0.85
CHUNK = 50_000
CATEGORY_COLUMNS = ["ProductCD", "card4", "card6", "P_emaildomain", "DeviceType"]
TOP_VALUES = 8
MIN_GROUP_ROWS = 200
AMOUNT_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
AMOUNT_BAND_EDGES = (0, 25, 50, 100, 250, 1000, float("inf"))
SECONDS_PER_DAY = 86_400


def _fix(value):
    """JSON-safe number: NaN and infinity become None, numpy types become Python numbers."""
    if value is None:
        return None
    value = float(value)
    return None if (math.isnan(value) or math.isinf(value)) else value


def _rate(fraud, rows):
    return _fix(fraud / rows) if rows else None


def _cutoff(transaction_path):
    """TransactionDT of the last analysed row: the 85% point of the time-sorted rows."""
    dt = pd.read_csv(transaction_path, usecols=["TransactionDT"])["TransactionDT"].to_numpy()
    if len(dt) == 0:
        raise DataError("The transaction table has no rows.")
    ordered = np.sort(dt)
    return float(ordered[max(int(len(ordered) * ANALYSED_SHARE) - 1, 0)])


def _identity_ids(identity_path, extra):
    cols = ["TransactionID"] + extra
    return pd.read_csv(identity_path, usecols=lambda c: c in cols).drop_duplicates("TransactionID")


def analyse(transaction_path, identity_path, chunksize: int = CHUNK) -> dict:
    """Return the summary dictionary described in docs/real_data.md (section Data analysis page)."""
    transaction_path, identity_path = Path(transaction_path), Path(identity_path)
    header = list(pd.read_csv(transaction_path, nrows=0).columns)
    for col in REQUIRED:
        if col not in header:
            raise DataError(f"The transaction table is missing the column {col}.")
    cutoff = _cutoff(transaction_path)
    ident = _identity_ids(identity_path, ["DeviceType"]).set_index("TransactionID")
    ident_ids = set(ident.index)

    rows = fraud = 0
    missing = np.zeros(len(header), dtype=np.int64)
    days: dict = {}
    hours = np.zeros((24, 2), dtype=np.int64)
    groups = {c: {} for c in CATEGORY_COLUMNS}
    identity = {"with": [0, 0], "without": [0, 0]}
    amounts = {0: [], 1: []}
    bands = np.zeros((len(AMOUNT_BAND_EDGES) - 1, 2), dtype=np.int64)
    for chunk in pd.read_csv(transaction_path, chunksize=chunksize, low_memory=False):
        chunk = chunk[chunk["TransactionDT"] <= cutoff]
        if chunk.empty:
            continue
        labels = chunk["isFraud"].to_numpy()
        if not np.isin(labels, (0, 1)).all():
            raise DataError("The isFraud column must hold only 0 and 1.")
        y = labels.astype(int)
        rows += len(chunk)
        fraud += int(y.sum())
        missing += chunk.isna().sum().to_numpy()
        day = (chunk["TransactionDT"].to_numpy() // SECONDS_PER_DAY).astype(int)
        for d, f in zip(day, y):
            slot = days.setdefault(int(d), [0, 0])
            slot[0] += 1
            slot[1] += int(f)
        hour = ((chunk["TransactionDT"].to_numpy() // 3600) % 24).astype(int)
        for h, f in zip(hour, y):
            hours[h, 0] += 1
            hours[h, 1] += f
        has = chunk["TransactionID"].isin(ident_ids).to_numpy()
        for flag, name in ((True, "with"), (False, "without")):
            m = has == flag
            identity[name][0] += int(m.sum())
            identity[name][1] += int(y[m].sum())
        device = chunk["TransactionID"].map(ident["DeviceType"]) if "DeviceType" in ident.columns else None
        for col in CATEGORY_COLUMNS:
            series = device if col == "DeviceType" else chunk.get(col)
            if series is None:
                continue
            values = series.fillna("missing").astype(str).to_numpy()
            for v, f in zip(values, y):
                slot = groups[col].setdefault(v[:64], [0, 0])
                slot[0] += 1
                slot[1] += int(f)
        amt = chunk["TransactionAmt"].to_numpy(dtype=float)
        ok = np.isfinite(amt)
        for label in (0, 1):
            amounts[label].append(amt[ok & (y == label)])
        idx = np.clip(np.digitize(amt[ok], AMOUNT_BAND_EDGES[1:-1], right=False), 0, len(bands) - 1)
        for i, f in zip(idx, y[ok]):
            bands[i, 0] += 1
            bands[i, 1] += f
    if rows == 0 or fraud == 0:
        raise DataError("The analysed rows hold no fraud.")

    legit, bad = (np.concatenate(amounts[k]) if amounts[k] else np.array([]) for k in (0, 1))
    top_groups = {}
    for col, table in groups.items():
        kept = [(v, n, f) for v, (n, f) in table.items() if n >= MIN_GROUP_ROWS]
        kept.sort(key=lambda t: -t[1])
        top_groups[col] = [{"value": v, "rows": n, "fraud": f, "fraud_rate": _rate(f, n)}
                           for v, n, f in kept[:TOP_VALUES]]
    share = missing / rows
    order = np.argsort(-share)
    return {
        "analysed_share": ANALYSED_SHARE,
        "cutoff_dt": cutoff,
        "rows": rows,
        "fraud": fraud,
        "fraud_rate": _rate(fraud, rows),
        "columns": len(header),
        "columns_over_50_missing": int((share > 0.5).sum()),
        "columns_with_no_missing": int((share == 0).sum()),
        "most_missing": [{"column": header[i], "missing_share": _fix(share[i])} for i in order[:15]],
        "days": [{"day": d, "rows": n, "fraud": f, "fraud_rate": _rate(f, n)} for d, (n, f) in sorted(days.items())],
        "hours": [{"hour": h, "rows": int(hours[h, 0]), "fraud_rate": _rate(hours[h, 1], hours[h, 0])}
                  for h in range(24)],
        "groups": top_groups,
        "identity": {k: {"rows": v[0], "fraud": v[1], "fraud_rate": _rate(v[1], v[0])} for k, v in identity.items()},
        "amount": {
            "legit_mean": _fix(legit.mean()) if len(legit) else None,
            "fraud_mean": _fix(bad.mean()) if len(bad) else None,
            "legit_median": _fix(np.median(legit)) if len(legit) else None,
            "fraud_median": _fix(np.median(bad)) if len(bad) else None,
            "quantiles": [{"q": q, "legit": _fix(np.quantile(legit, q)) if len(legit) else None,
                           "fraud": _fix(np.quantile(bad, q)) if len(bad) else None} for q in AMOUNT_QUANTILES],
        },
        "amount_bands": [{"from": _fix(AMOUNT_BAND_EDGES[i]), "to": _fix(AMOUNT_BAND_EDGES[i + 1]),
                          "rows": int(bands[i, 0]), "fraud_rate": _rate(bands[i, 1], bands[i, 0])}
                         for i in range(len(bands))],
    }


def write_summary(summary: dict, out) -> None:
    """Write the summary to a new JSON file (never overwrites)."""
    out = Path(out)
    tmp = out.with_suffix(out.suffix + ".tmp")
    made = False
    try:
        with open(tmp, "x", encoding="utf-8") as fh:        # "x": never reuse a stale or planted temporary file
            made = True
            json.dump(summary, fh, indent=1, allow_nan=False)
        try:
            os.link(tmp, out)                                # fails if the output exists, so it is never replaced
        except FileExistsError:
            raise DataError("The output file already exists; choose a new name.") from None
    except FileExistsError:
        raise DataError("A temporary file from an earlier run is in the way; delete it and try again.") from None
    finally:
        if made:
            tmp.unlink(missing_ok=True)


def main(argv=None) -> int:
    """Command line entry point."""
    import argparse
    parser = argparse.ArgumentParser(description="Describe the IEEE-CIS tables (train and validation part only).")
    parser.add_argument("--transactions", required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        write_summary(analyse(args.transactions, args.identity), args.out)
    except DataError as err:
        print(f"Cannot analyse: {err}")
        return 2
    except (OSError, ValueError, KeyError, pd.errors.ParserError):
        print("Cannot analyse: the tables could not be read as IEEE-CIS tables.")
        return 2
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
