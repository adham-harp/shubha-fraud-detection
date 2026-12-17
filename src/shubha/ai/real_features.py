"""Label-free "behaviour so far" features for the IEEE-CIS gradient boosting model (feature set v2).

Every feature of a transaction uses only that transaction and the rows that come BEFORE it in time (sorted by
TransactionDT, then TransactionID). No label is ever used and nothing that happens later can change a value, so the
features are available at the moment the transaction is scored. They describe how a card (and a card-with-address
"client") behaved earlier:

  * how many transactions it had before, and how long ago the previous one was;
  * the average amount before, and this amount compared with it;
  * how often the same e-mail domain was seen on the card.

The "client" key follows a well-known idea for this data: the card number, the billing address and the account start
day (the transaction day minus D1) together point at one account holder much better than the card number alone.
"""
import numpy as np
import pandas as pd

SECONDS_PER_DAY = 86_400
ENGINEERED = [
    "amount_log", "amount_cents", "card_count_before", "card_seconds_since_last", "card_amount_mean_before",
    "card_amount_ratio", "client_count_before", "client_seconds_since_last", "client_amount_mean_before",
    "client_amount_ratio", "card_email_count_before", "client_account_day",
]
NEEDED = ("TransactionDT", "TransactionID", "TransactionAmt", "card1")


def _history(keys: pd.Series, dt: np.ndarray, amount: np.ndarray):
    """For rows already in time order: (count before, seconds since the previous row, mean amount before).

    Rows whose key is missing get NaN everywhere. A first row of a key has count 0 and NaN for the other two.
    """
    valid = keys.notna().to_numpy()
    k = keys.where(keys.notna(), None)
    frame = pd.DataFrame({"k": k, "dt": dt, "a": amount})
    group = frame.groupby("k", sort=False, dropna=True)
    count = np.array(group.cumcount(), dtype=np.float64)
    prev = np.array(group["dt"].shift(1), dtype=np.float64)
    seconds = dt - prev
    cum = np.array(group["a"].cumsum(), dtype=np.float64) - amount
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, cum / np.where(count > 0, count, 1), np.nan)
    count[~valid] = np.nan
    seconds[~valid] = np.nan
    mean[~valid] = np.nan
    return count, seconds, mean


def engineered_features(frame: pd.DataFrame) -> dict:
    """Return {name: float64 array in the frame's own row order} for every name in ENGINEERED.

    The frame needs TransactionDT, TransactionID, TransactionAmt and card1; addr1, D1 and P_emaildomain are used when
    present (otherwise the features that need them are NaN). Rows are put in time order internally and the results
    are mapped back, so the file order of the frame does not matter.
    """
    for col in NEEDED:
        if col not in frame.columns:
            raise ValueError(f"The feature builder needs the column {col}.")
    n = len(frame)
    dt_raw = frame["TransactionDT"].to_numpy(dtype=np.float64)
    ids = frame["TransactionID"].to_numpy()
    order = np.lexsort((ids, dt_raw))
    inverse = np.empty(n, dtype=np.int64)
    inverse[order] = np.arange(n)

    dt = dt_raw[order]
    amount = frame["TransactionAmt"].to_numpy(dtype=np.float64)[order]
    card = frame["card1"].iloc[order].reset_index(drop=True)
    addr = frame["addr1"].iloc[order].reset_index(drop=True) if "addr1" in frame.columns \
        else pd.Series([np.nan] * n)
    d1 = frame["D1"].to_numpy(dtype=np.float64)[order] if "D1" in frame.columns else np.full(n, np.nan)
    email = frame["P_emaildomain"].iloc[order].reset_index(drop=True) if "P_emaildomain" in frame.columns \
        else pd.Series([None] * n)

    account_day = np.floor(dt / SECONDS_PER_DAY) - d1                 # the day the account started (about)
    card_key = card.astype("string")
    client_key = (card.astype("string") + "|" + addr.astype("string") + "|"
                  + pd.Series(account_day).round().astype("Int64").astype("string"))
    card_email_key = card.astype("string") + "|" + email.astype("string")

    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        out["amount_log"] = np.log1p(np.maximum(amount, 0.0))
        out["amount_cents"] = np.round((amount - np.floor(amount)) * 100.0)
        for name, key in (("card", card_key), ("client", client_key)):
            count, seconds, mean = _history(key, dt, amount)
            out[f"{name}_count_before"] = count
            out[f"{name}_seconds_since_last"] = seconds
            out[f"{name}_amount_mean_before"] = mean
            out[f"{name}_amount_ratio"] = np.where(mean > 0, amount / mean, np.nan)
        out["card_email_count_before"] = _history(card_email_key, dt, amount)[0]
    out["client_account_day"] = account_day
    return {name: np.asarray(out[name], dtype=np.float64)[inverse] for name in ENGINEERED}
