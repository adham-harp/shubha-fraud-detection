"""Offline training and evaluation on the IEEE-CIS Fraud Detection tables (real, anonymised e-commerce data).

One system, one model per dataset: this module trains a Naive Bayes model (readable features) and a gradient boosting
model (wide numeric features) on IEEE-CIS and compares them on a time-ordered split. It never touches the API, the
database or the console, and it never uses PaySim data.

Rules kept here:
  * The split is by time: sorted TransactionDT, first 70% train, next 15% validation, last 15% test (a tie group is
    never split). The origin of TransactionDT is unknown, so "hour" and "weekday" are only relative cycles.
  * Everything learned (category lists, amount bands, the V-column subset, bin edges, the threshold, early stopping) is
    learned from train and validation only. The test slice is scored once per run.
  * Only train and validation rows decide anything; the test labels are read only to count the final metrics.
"""
import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from shubha.ai import ranking_metrics as rm
from shubha.ai.gbm import GradientBoosting
from shubha.ai.naive_bayes import NaiveBayes
from shubha.ai.thresholds import best_f1_threshold
from shubha.tracking import log_run

REQUIRED = ("TransactionID", "TransactionDT", "isFraud")
RUN_PREFIX = "real-ieee-"
TOP_CATEGORIES = 30
OTHER = "other"
SPLIT_SHARES = (0.70, 0.15, 0.15)
V_MAX_MISSING = 0.90
V_MAX_CORR = 0.95
V_CORR_ROWS = 50_000

NUMERIC = (["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2"]
           + [f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in range(1, 16)]
           + [f"id_{i:02d}" for i in range(1, 12)])
CATEGORICAL = (["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType"]
               + [f"M{i}" for i in range(1, 10)]
               + ["id_12", "id_15", "id_16", "id_28", "id_29", "id_35", "id_36", "id_37", "id_38"])
V_COLUMNS = [f"V{i}" for i in range(1, 340)]
NB_CATEGORICAL = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType"] + \
    [f"M{i}" for i in range(1, 10)]
AMOUNT_BANDS = 5
MAX_CATEGORY_LENGTH = 64
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


class DataError(ValueError):
    """A problem with the input tables, with a fixed sentence that never repeats file content."""


# reading ---------------------------------------------------------------------------------------------------------
def _header(path) -> list:
    try:
        return list(pd.read_csv(path, nrows=0).columns)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError, pd.errors.EmptyDataError):
        raise DataError("A table could not be read as a CSV file.") from None


def read_tables(transaction_path, identity_path, chunksize: int = 100_000):
    """Read both tables in chunks (float32 numbers) and LEFT-join identity onto transactions.

    Returns (frame, skipped_columns, has_identity array). Transaction ids that exist only in identity are ignored.
    """
    t_cols = _header(transaction_path)
    i_cols = _header(identity_path)
    for col in REQUIRED:
        if col not in t_cols:
            raise DataError(f"The transaction table is missing the column {col}.")
    if "TransactionID" not in i_cols:
        raise DataError("The identity table is missing the column TransactionID.")
    wanted = set(NUMERIC) | set(CATEGORICAL) | set(V_COLUMNS) | {"TransactionAmt"}
    t_use = [c for c in t_cols if c in REQUIRED or c in wanted]
    i_use = [c for c in i_cols if c == "TransactionID" or (c in wanted and c not in t_cols)]
    skipped = sorted(c for c in wanted if c not in t_cols and c not in i_cols)

    def dtypes(cols):
        return {c: "float32" for c in cols if c in NUMERIC or c in V_COLUMNS}

    def read(path, cols):
        try:
            parts = pd.read_csv(path, usecols=cols, chunksize=chunksize, on_bad_lines="error", low_memory=False,
                                dtype={**dtypes(cols), "TransactionID": "int64"})
            return pd.concat(list(parts), ignore_index=True)
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError, OSError):
            raise DataError("A table has values that do not match the expected types.") from None

    trans = read(transaction_path, t_use)
    ident = read(identity_path, i_use)
    if trans["TransactionID"].duplicated().any():
        raise DataError("The transaction table has duplicate TransactionID values.")
    ident = ident.drop_duplicates("TransactionID", keep="first")
    dt = pd.to_numeric(trans["TransactionDT"], errors="coerce")
    if not np.isfinite(dt.to_numpy(dtype=np.float64, na_value=np.nan)).all():
        raise DataError("TransactionDT must be a finite number on every row.")
    labels = pd.to_numeric(trans["isFraud"], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise DataError("isFraud must be 0 or 1 on every row.")
    trans["TransactionDT"], trans["isFraud"] = dt.astype("float64"), labels.astype("int8")
    merged = trans.merge(ident.assign(_has_identity=1), on="TransactionID", how="left")
    has_identity = merged.pop("_has_identity").fillna(0).astype("int8").to_numpy()
    for col in [c for c in merged.columns if c in NUMERIC or c in V_COLUMNS]:
        values = merged[col].to_numpy()
        infinite = np.isinf(values)
        if infinite.any():
            if (infinite | np.isnan(values)).all():            # nothing usable: leave the column out and say so
                skipped.append(col)
                merged = merged.drop(columns=[col])
            else:                                               # a few infinite values count as missing
                merged[col] = np.where(infinite, np.nan, values).astype(values.dtype)
    return merged, sorted(skipped), has_identity


# split -----------------------------------------------------------------------------------------------------------
def time_split(dt, ids, shares=SPLIT_SHARES):
    """Row positions of (train, validation, test) by sorted (TransactionDT, TransactionID); ties are not split."""
    dt = np.asarray(dt, dtype=np.float64)
    n = len(dt)
    order = np.lexsort((np.asarray(ids), dt))
    sorted_dt = dt[order]
    cuts = []
    for share in (shares[0], round(shares[0] + shares[1], 9)):
        cut = int(round(n * share, 6))
        while 0 < cut < n and sorted_dt[cut] == sorted_dt[cut - 1]:
            cut += 1
        cuts.append(cut)
    parts = (order[: cuts[0]], order[cuts[0]: cuts[1]], order[cuts[1]:])
    if any(len(p) == 0 for p in parts):
        raise DataError("The time split left a slice empty; the table is too small or has too few distinct times.")
    return parts


# preprocessing fitted on train only ------------------------------------------------------------------------------
def fit_categories(series: pd.Series, top: int = TOP_CATEGORIES) -> list:
    """The `top` most frequent non-missing values of a train column (ties by value, so it is deterministic)."""
    counts = series.dropna().astype(str)
    counts = counts[(counts.str.len() <= MAX_CATEGORY_LENGTH) & ~counts.str.contains(_CONTROL, regex=True)]
    counts = counts.value_counts()
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [k for k, _ in ranked[:top]]


def encode_categorical(series: pd.Series, categories: list) -> np.ndarray:
    """Codes 0..len-1 for known values, len for any other value (including unseen), NaN for missing."""
    lookup = {c: float(i) for i, c in enumerate(categories)}
    other = float(len(categories))
    out = np.full(len(series), np.nan, dtype=np.float64)
    present = series.notna().to_numpy()
    values = series.astype(str).to_numpy()
    for i in np.flatnonzero(present):
        out[i] = lookup.get(values[i], other)
    return out


def select_v_columns(frame: pd.DataFrame, train_pos: np.ndarray) -> list:
    """V columns kept by a rule that looks at TRAIN rows only: under 90% missing, then drop |corr| above 0.95."""
    cols = [c for c in V_COLUMNS if c in frame.columns]
    train = frame.iloc[train_pos]
    cols = [c for c in cols if train[c].isna().mean() <= V_MAX_MISSING]
    if not cols:
        return []
    sample = train[cols].iloc[:V_CORR_ROWS].to_numpy(dtype=np.float64)
    means = np.nanmean(sample, axis=0)
    sample = np.where(np.isnan(sample), means, sample)
    std = sample.std(axis=0)
    usable = [i for i in range(len(cols)) if std[i] > 0]
    if not usable:
        return []
    corr = np.abs(np.corrcoef(sample[:, usable], rowvar=False))
    kept = []
    for j in range(len(usable)):
        if all(corr[j, k] <= V_MAX_CORR for k in kept):
            kept.append(j)
    return [cols[usable[j]] for j in kept]


def build_gbm_matrix(frame, has_identity, train_pos, categories, v_cols):
    """(matrix float32, names) for the gradient boosting model; learned pieces come from train only."""
    cols, names = [], []
    dt = frame["TransactionDT"].to_numpy()
    cols += [(dt // 3600) % 24, (dt // 86400) % 7, has_identity.astype(np.float64)]
    names += ["hour", "weekday", "has_identity"]
    for c in NUMERIC:
        if c in frame.columns:
            cols.append(frame[c].to_numpy(dtype=np.float64))
            names.append(c)
    for c in CATEGORICAL:
        if c in frame.columns:
            cols.append(encode_categorical(frame[c], categories[c]))
            names.append(c + "_code")
    for c in v_cols:
        cols.append(frame[c].to_numpy(dtype=np.float64))
        names.append(c)
    matrix = np.empty((len(frame), len(cols)), dtype=np.float32)
    for j, col in enumerate(cols):
        matrix[:, j] = col
    return matrix, names


def amount_edges(amounts: np.ndarray, bands: int = AMOUNT_BANDS) -> list:
    """Band edges from the TRAIN amounts (quantiles); NaN amounts are ignored."""
    valid = amounts[~np.isnan(amounts)]
    if len(valid) == 0:
        return []
    return sorted(set(float(e) for e in np.quantile(valid, np.linspace(0, 1, bands + 1)[1:-1])))


def build_nb_rows(frame, has_identity, categories, edges) -> list:
    """Readable text features for Naive Bayes: categories, an amount band, the hour and whether identity exists."""
    n = len(frame)
    columns = []
    for c in NB_CATEGORICAL:
        if c in frame.columns:
            raw = frame[c]
            known = set(categories[c])
            values = np.where(raw.isna().to_numpy(), "missing",
                              np.where(raw.astype(str).isin(known).to_numpy(), raw.astype(str).to_numpy(), OTHER))
            columns.append(values.tolist())
    if "TransactionAmt" in frame.columns:
        amt = frame["TransactionAmt"].to_numpy(dtype=np.float64)
        band = np.searchsorted(np.asarray(edges), amt, side="left")
        columns.append([("missing" if math.isnan(a) else f"band{b}") for a, b in zip(amt, band)])
    columns.append([f"h{int(h)}" for h in (frame["TransactionDT"].to_numpy() // 3600) % 24])
    columns.append(["id" if h else "no_id" for h in has_identity])
    return [[col[i] for col in columns] for i in range(n)]


# metrics ---------------------------------------------------------------------------------------------------------
def score_metrics(y, scores, threshold) -> dict:
    """The metrics logged for one slice; ranking metrics are None when a class is missing."""
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=np.float64)
    out = {"rows": int(len(y)), "fraud_rows": int(y.sum()), "fraud_rate": float(y.mean())}
    for name, fn in (("pr_auc", rm.average_precision), ("roc_auc", rm.roc_auc)):
        try:
            out[name] = fn(y, scores)
        except ValueError:
            out[name] = None
    alerts = rm.alert_metrics(y, scores >= threshold)
    out.update({k: alerts[k] for k in ("alerts", "precision", "recall", "f1", "tp", "fp", "fn", "tn")})
    top = rm.top_share_metrics(y, scores, 0.01)
    out["top1pct_precision"], out["top1pct_recall"] = top["precision"], top["recall"]
    out["threshold"] = float(threshold)
    out["intervals"] = rm.intervals(alerts["tp"], alerts["fp"], alerts["fn"])
    return out


def never_fraud_metrics(y) -> dict:
    """The do-nothing baseline: it raises no alert; PR-AUC equals the fraud rate and ROC-AUC is 0.5."""
    y = np.asarray(y)
    rate = float(y.mean())
    return {"rows": int(len(y)), "fraud_rows": int(y.sum()), "fraud_rate": rate, "pr_auc": rate if y.sum() else None,
            "roc_auc": 0.5 if 0 < y.sum() < len(y) else None, "alerts": 0, "precision": None, "recall": 0.0,
            "f1": 0.0, "top1pct_precision": None, "top1pct_recall": None}


# the whole run ---------------------------------------------------------------------------------------------------
def _lower_parts(path) -> list:
    return [part.lower() for part in Path(path).resolve().parts]


def _in_data_folder(path) -> bool:
    """True when any folder of the resolved path is named data (any letter case); independent of the cwd."""
    return "data" in _lower_parts(path)[:-1]


def _in_paysim_folder(path) -> bool:
    parts = _lower_parts(path)
    return any(a == "data" and b in ("raw", "processed") for a, b in zip(parts, parts[1:]))


def file_sha256(path, block: int = 1 << 20) -> str:
    """SHA-256 of a whole file, read in blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def version_key(version: str) -> str:
    """The name the one-look guard compares: stripped and lower-case."""
    return version.strip().lower()


def _read_log_lines(runs_path):
    """The usable JSON objects of the experiment log; a bad line is skipped, an unreadable file is a DataError."""
    path = Path(runs_path)
    if not path.exists():
        return []
    try:
        text = path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        raise DataError("The experiment log could not be read.") from None
    found = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):
            raise DataError("The experiment log has a line that is not valid JSON, so the one-look guard cannot "
                            "be checked. Repair the log or choose another --runs file.") from None
        if isinstance(record, dict):
            found.append(record)
    return found


def already_scored(runs_path, sha, version, resolved_path) -> bool:
    """True when the log holds a real-ieee run of this version name on this file (same content, or an old line with
    the same path). The guard only knows the log file it is given and the files it can hash: it is advisory."""
    vkey = version_key(version)
    old_names = {vkey, vkey + "-nb", vkey + "-never"}
    for run in _read_log_lines(runs_path):
        name, params = run.get("name"), run.get("params")
        if not isinstance(name, str) or not name.startswith(RUN_PREFIX) or not isinstance(params, dict):
            continue
        model_version = run.get("model_version")
        logged = version_key(model_version) if isinstance(model_version, str) else None
        if params.get("test_sha256") == sha and (params.get("version_key") == vkey or logged in old_names):
            return True
        if ("test_sha256" not in params and params.get("test_path") == resolved_path
                and logged in old_names):
            return True
    return False


def check_paths(transaction_path, identity_path, out, runs_path, version, allow_repeat):
    """Every refusal that can be decided before reading any table; raises DataError or FileExistsError.

    Returns (report path, sha256 of the transaction file).
    """
    out = Path(out)
    report = out.with_suffix(".report.json")
    if not isinstance(version, str) or not 1 <= len(version) <= 90 or not version.isprintable() \
            or not version.strip():
        raise DataError("The version must be 1 to 90 printable characters.")
    for p in (transaction_path, identity_path):
        p = Path(p)
        if not p.is_file():
            raise DataError("An input file does not exist.")
        if _in_paysim_folder(p):
            raise DataError("Files in data/raw and data/processed are PaySim files and cannot be used here; "
                            "this command is for the IEEE-CIS tables.")
    if _in_data_folder(out):
        raise DataError("Write the model outside the data folder (for example into models/).")
    if os.path.lexists(out) or os.path.lexists(report):
        raise FileExistsError("The model or report file already exists; a model is never overwritten.")
    sha = file_sha256(transaction_path)
    if runs_path is not None and not allow_repeat \
            and already_scored(runs_path, sha, version, str(Path(transaction_path).resolve())):
        raise DataError("This model version name was already scored on the test slice of this file (see the "
                        "experiment log); the test slice is for one look per model. Use a new --version, or "
                        "--allow-repeat on purpose.")
    return report, sha


def _reserve(path):
    """Create an empty output file now, exclusively, so a clash fails before any training."""
    with open(path, "x", encoding="utf-8"):
        pass


def _release(path):
    """Remove a reserved file that is still empty (a failed run leaves nothing behind)."""
    try:
        if os.path.getsize(path) == 0:
            os.remove(path)
    except OSError:
        pass


def _write_json_atomic(path, payload):
    """Write JSON to a temp file in the same folder, then move it over our own empty reservation."""
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, allow_nan=False)
    os.replace(tmp, path)


def run(transaction_path, identity_path, out, version, runs_path=None, allow_repeat=False, gbm_params=None,
        progress=print):
    """Train Naive Bayes and gradient boosting on IEEE-CIS, choose thresholds on validation, score test once.

    Returns the report dict. The two output files are reserved before any training (a clash fails early); the three
    log lines are written right after the test slice is scored, before the model and report are saved, so a run that
    fails later still counts as one look; a failed run leaves no empty output file behind.
    """
    gbm_params = {"n_trees": 400, "learning_rate": 0.08, "max_depth": 6, "l2": 5.0, "min_samples_leaf": 50,
                  "subsample": 0.7, "colsample_bytree": 0.5, "early_stopping_rounds": 30, **(gbm_params or {})}
    report_path, sha = check_paths(transaction_path, identity_path, out, runs_path, version, allow_repeat)
    _reserve(out)
    try:
        _reserve(report_path)
    except BaseException:
        _release(out)
        raise
    try:
        return _run(transaction_path, identity_path, out, report_path, sha, version, runs_path, gbm_params, progress)
    except BaseException:
        _release(out)
        _release(report_path)
        raise


def _run(transaction_path, identity_path, out, report_path, sha, version, runs_path, gbm_params, progress):
    progress("Reading the tables ...")
    frame, skipped, has_identity = read_tables(transaction_path, identity_path)
    train, val, test = time_split(frame["TransactionDT"].to_numpy(), frame["TransactionID"].to_numpy())
    y_all = frame["isFraud"].to_numpy()
    for name, pos in (("train", train), ("validation", val)):
        if y_all[pos].sum() == 0 or y_all[pos].sum() == len(pos):
            raise DataError(f"The {name} slice needs both classes.")
    progress(f"Split: train {len(train)}, validation {len(val)}, test {len(test)} rows.")
    train_frame = frame.iloc[train]
    categories = {c: fit_categories(train_frame[c]) for c in CATEGORICAL if c in frame.columns}
    v_cols = select_v_columns(frame, train)
    edges = amount_edges(train_frame["TransactionAmt"].to_numpy(dtype=np.float64)) \
        if "TransactionAmt" in frame.columns else []
    matrix, names = build_gbm_matrix(frame, has_identity, train, categories, v_cols)
    nb_rows = build_nb_rows(frame, has_identity, categories, edges)

    nb = NaiveBayes(model_version=version + "-nb").fit([nb_rows[i] for i in train], y_all[train].tolist())
    nb_val = np.array(nb.predict_proba([nb_rows[i] for i in val]))
    nb.threshold = float(best_f1_threshold(y_all[val].tolist(), nb_val.tolist()))
    progress("Training gradient boosting ...")
    model = GradientBoosting(model_version=version, feature_set="ieee-cis-v1", feature_names=names, **gbm_params)

    def show(line):
        progress(f"  tree {line['tree']}: train logloss {line['train_logloss']:.4f}, "
                 f"validation {line.get('val_logloss', 0):.4f}")

    model.fit(matrix[train], y_all[train], matrix[val], y_all[val], progress=show)
    gbm_val = model.predict_proba_array(matrix[val])
    model.threshold = float(best_f1_threshold(y_all[val].tolist(), gbm_val.tolist()))

    # the one look at the test slice
    progress("Scoring the test slice (once) ...")
    nb_test = np.array(nb.predict_proba([nb_rows[i] for i in test]))
    gbm_test = model.predict_proba_array(matrix[test])
    results = {
        "never": {"validation": never_fraud_metrics(y_all[val]), "test": never_fraud_metrics(y_all[test])},
        "nb": {"validation": score_metrics(y_all[val], nb_val, nb.threshold),
               "test": score_metrics(y_all[test], nb_test, nb.threshold)},
        "gbm": {"validation": score_metrics(y_all[val], gbm_val, model.threshold),
                "test": score_metrics(y_all[test], gbm_test, model.threshold)},
    }
    dt = frame["TransactionDT"].to_numpy()
    report = {
        "dataset": "ieee-cis", "model_version": version, "test_scored_once": True, "transaction_sha256": sha,
        "rows": {"train": int(len(train)), "validation": int(len(val)), "test": int(len(test))},
        "dt_ranges": {k: [float(dt[p].min()), float(dt[p].max())] for k, p in
                      (("train", train), ("validation", val), ("test", test))},
        "features": names, "skipped_columns": skipped, "v_columns_kept": len(v_cols),
        "best_iteration": model.best_iteration, "gbm_params": gbm_params,
        "preprocessing": {"categories": categories, "amount_band_edges": edges},
        "results": results,
        "notes": ["Train, validation and test are consecutive in time; the origin of TransactionDT is unknown.",
                  "Thresholds and early stopping use the validation slice only.",
                  "The test slice was scored once by this run.",
                  "The saved model file holds no categories or bin edges; they are in this report."],
    }
    if runs_path is not None:      # first: the look at the test slice is on record even if saving fails below
        log_results(runs_path, report, Path(transaction_path).name, sha, version, gbm_params)
    tmp = Path(str(out) + ".tmp")
    model.save(tmp)
    os.replace(tmp, out)
    _write_json_atomic(report_path, report)
    return report


def log_results(runs_path, report, file_name, sha, version, gbm_params):
    """Append the three runs (never-fraud baseline, Naive Bayes, gradient boosting) to the experiment log.

    The log holds the file's name and SHA-256, never its absolute path.
    """
    rows = report["rows"]
    for key, name, mv in (("never", "real-ieee-never", version + "-never"), ("nb", "real-ieee-nb", version + "-nb"),
                          ("gbm", "real-ieee-gbm", version)):
        test = {k: v for k, v in report["results"][key]["test"].items() if k != "intervals"}
        val = report["results"][key]["validation"]
        params = {"dataset": "ieee-cis", "test_file": file_name, "test_sha256": sha,
                  "version_key": version_key(version), "split": "time 70/15/15", "rows": rows,
                  "test_scored_once": True, "threshold": test.get("threshold"),
                  "validation_pr_auc": val.get("pr_auc"), "validation_roc_auc": val.get("roc_auc")}
        if key == "gbm":
            params["gbm_params"] = gbm_params
        log_run(name, params, test, path=runs_path, model_version=mv)
