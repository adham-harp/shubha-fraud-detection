"""Ways to rebalance the TRAIN data, and a generator of synthetic fraud rows.

Fraud is about 0.13% of PaySim. We compare how the training mix changes the result:

- "natural":     keep the data as it is (very few fraud rows)
- "undersample": keep all fraud and only `legit_per_fraud` legitimate rows per fraud row
- "balanced":    same as undersample with 1 legitimate row per fraud row (50% / 50%)
- "oversample":  keep everything and repeat random fraud rows until fraud is `fraud_share` of the data
- "synthetic":   like oversample, but the extra fraud rows are NEW rows made by `smote`

RULE: only ever call these on TRAIN data. The test set must keep its natural fraud rate,
and must be cut BEFORE balancing, otherwise the results look better than they are (leakage).
"""

import numpy as np
import pandas as pd

LABEL = "isFraud"
STRATEGIES = ("natural", "undersample", "balanced", "oversample", "synthetic")


def smote(X, n_new: int, k: int = 5, seed: int = 42, return_anchors: bool = False):
    """Make n_new new rows from the numeric fraud rows X (SMOTE, written from scratch).

    For a random row (the "anchor"), pick one of its k nearest neighbours and place a new row
    at a random point on the straight line between the two, so every new row lies between two
    real fraud rows. With return_anchors=True the index of each anchor row is returned too,
    so non-numeric columns can be copied from the same real row.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) < 2:
        raise ValueError("X needs at least 2 rows and 2 dimensions")
    if n_new < 0 or k < 1:
        raise ValueError("n_new must be >= 0 and k must be >= 1")
    rng = np.random.default_rng(seed)
    k = min(k, len(X) - 1)
    # scale every column to the same range so no column dominates the distance
    spread = X.max(axis=0) - X.min(axis=0)
    spread[spread == 0] = 1.0
    scaled = (X - X.min(axis=0)) / spread
    new_rows = np.empty((n_new, X.shape[1]))
    anchors = np.empty(n_new, dtype=int)
    for i in range(n_new):
        a = rng.integers(len(X))
        dist = ((scaled - scaled[a]) ** 2).sum(axis=1)
        dist[a] = np.inf                       # a row is not its own neighbour
        neighbours = np.argpartition(dist, k - 1)[:k]
        b = rng.choice(neighbours)
        new_rows[i] = X[a] + rng.random() * (X[b] - X[a])
        anchors[i] = a
    return (new_rows, anchors) if return_anchors else new_rows


def resample(df: pd.DataFrame, strategy: str, legit_per_fraud: float = 15.0,
             fraud_share: float = 0.5, numeric_columns=None, seed: int = 42) -> pd.DataFrame:
    """Return a re-balanced copy of the TRAIN data (see the module text for each strategy)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    if LABEL not in df.columns:
        raise ValueError(f"Column '{LABEL}' not found in the data")
    if not 0 < fraud_share < 1:
        raise ValueError("fraud_share must be between 0 and 1")
    fraud = df[df[LABEL] == 1]
    legit = df[df[LABEL] == 0]
    if fraud.empty or legit.empty:
        raise ValueError("both classes must be present")

    if strategy == "natural":
        return df.copy()
    if strategy in ("undersample", "balanced"):
        ratio = 1.0 if strategy == "balanced" else legit_per_fraud
        n_keep = min(len(legit), int(round(len(fraud) * ratio)))
        keep = legit.sample(n=n_keep, random_state=seed)
        return pd.concat([fraud, keep]).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # oversample / synthetic: grow the fraud side until it is `fraud_share` of the data
    n_target = int(round(len(legit) * fraud_share / (1 - fraud_share)))
    n_extra = max(0, n_target - len(fraud))
    if strategy == "oversample":
        extra = fraud.sample(n=n_extra, replace=True, random_state=seed)
    else:
        columns = list(numeric_columns or fraud.select_dtypes("number").columns.drop(LABEL, errors="ignore"))
        made, anchors = smote(fraud[columns].to_numpy(), n_extra, seed=seed, return_anchors=True)
        # start from copies of the anchor rows, so text columns (type, names) stay consistent
        extra = fraud.iloc[anchors].reset_index(drop=True).copy()
        for j, col in enumerate(columns):
            values = made[:, j]
            if pd.api.types.is_integer_dtype(fraud[col]):
                values = np.rint(values).astype(fraud[col].dtype)   # e.g. step stays a whole hour
            extra[col] = values
        extra[LABEL] = 1
    return pd.concat([df, extra]).sample(frac=1.0, random_state=seed).reset_index(drop=True)
