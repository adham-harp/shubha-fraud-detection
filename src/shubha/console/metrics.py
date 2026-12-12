"""Label counts for the threshold page and the dashboard: alerts per threshold, fraud per transaction type.

This is the ONLY console file that reads the fraud labels. It uses its own read-only connection whose authorizer
allows just fraud_labels.transaction_id and fraud_labels.is_fraud, and it returns plain numbers, never a row.
The queue and the decision (queries.py, app.py) never read a label. An analyst who looks at the threshold page or
at the dashboard's fraud-rate chart has seen label counts, so from then on the analyst no longer decides blind.
"""
import sqlite3
from contextlib import closing
from pathlib import Path

from shubha.console.queries import CONSOLE_STEPS, SLICE_FILTER, TIMEOUT_SECONDS

PRESETS = (0.5, 0.7, 0.9, 0.95, 0.99)
# CONSOLE_STEPS (queries.py, data_split.md): only the console range is counted, never the held-out steps 251 to 743
MIN_STEPS_PER_DAY = 24       # a daily figure needs at least one full day of steps in the slice
# SQLite sorts text above every number: a damaged non-numeric cell must never count as an alert
NUMERIC = "typeof(p.fraud_probability) IN ('real', 'integer')"
ALLOWED_LABEL_COLUMNS = ("transaction_id", "is_fraud")
MAX_TYPES = 20               # the dashboard draws at most this many transaction types (PaySim has five)


def _label_authorizer(action, arg1, arg2, db_name, source):
    if action == sqlite3.SQLITE_READ and arg1 == "fraud_labels" and arg2 not in ALLOWED_LABEL_COLUMNS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _connect(db_path):
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=TIMEOUT_SECONDS)
    conn.set_authorizer(_label_authorizer)
    return conn


def _build_sql(count):
    """One query for count thresholds (each gives alerts and true alerts) plus the stored verdicts."""
    parts = ["COUNT(*)", "COALESCE(SUM(f.is_fraud = 1), 0)", "COUNT(DISTINCT t.step)",
             "COALESCE(SUM(p.verdict = 'FRAUD'), 0)", "COALESCE(SUM(p.verdict = 'FRAUD' AND f.is_fraud = 1), 0)"]
    for _ in range(count):
        parts.append("COALESCE(SUM(" + NUMERIC + " AND p.fraud_probability >= ?), 0)")
        parts.append("COALESCE(SUM(" + NUMERIC + " AND p.fraud_probability >= ? AND f.is_fraud = 1), 0)")
    return ("SELECT " + ", ".join(parts) + " FROM predictions_log p "
            "JOIN transactions t ON t.transaction_id = p.transaction_id "
            "JOIN fraud_labels f ON f.transaction_id = p.transaction_id "
            "WHERE t.step BETWEEN ? AND ? AND " + SLICE_FILTER)


def counts(db_path, version, thresholds):
    """Counts for one model version at each threshold (a float; an alert is probability >= threshold).

    Only transactions of the console range (steps 1 to 250) are counted, whatever the database holds.

    Returns {"rows", "fraud", "steps", "stored": (alerts, true_alerts), "at": [(alerts, true_alerts), ...]}.
    """
    thresholds = [float(t) for t in thresholds]
    params = [value for t in thresholds for value in (t, t)] + list(CONSOLE_STEPS) + [version, version]
    with closing(_connect(db_path)) as conn:
        row = conn.execute(_build_sql(len(thresholds)), params).fetchone()
    rows, fraud, steps, stored_alerts, stored_true = (int(v) for v in row[:5])
    at = [(int(row[5 + 2 * i]), int(row[6 + 2 * i])) for i in range(len(thresholds))]
    return {"rows": rows, "fraud": fraud, "steps": steps, "stored": (stored_alerts, stored_true), "at": at}


TYPE_SQL = ("SELECT CAST(tt.type_name AS TEXT), COUNT(*), COALESCE(SUM(f.is_fraud = 1), 0) FROM predictions_log p "
            "JOIN transactions t ON t.transaction_id = p.transaction_id "
            "JOIN transaction_types tt ON tt.type_id = t.type_id "
            "JOIN fraud_labels f ON f.transaction_id = p.transaction_id WHERE t.step BETWEEN ? AND ? AND "
            + SLICE_FILTER + " GROUP BY tt.type_id ORDER BY COUNT(*) DESC, tt.type_id LIMIT ?")


def type_counts(db_path, version):
    """Scored transactions and real fraud per transaction type, for one model version.

    Same slice as counts(): steps 1 to 250 only, a transaction scored twice counts once, a typed prediction
    (no transaction) is not counted. A type without a row in the slice is not listed.

    Returns {"types": [{"type": text, "rows": int, "fraud": int}, ...] (most rows first, at most MAX_TYPES),
    "more": True when further types were left out}.
    """
    params = list(CONSOLE_STEPS) + [version, version, MAX_TYPES + 1]
    with closing(_connect(db_path)) as conn:
        found = conn.execute(TYPE_SQL, params).fetchall()
    types = [{"type": str(name), "rows": int(rows), "fraud": min(int(fraud), int(rows))}
             for name, rows, fraud in found[:MAX_TYPES]]
    return {"types": types, "more": len(found) > MAX_TYPES}


def summarize(fraud, steps, alerts, true_alerts):
    """Numbers for one threshold. A ratio with an empty denominator is None (shown as 'n/a'), never 0."""
    false_alerts = alerts - true_alerts
    missed = fraud - true_alerts
    precision = true_alerts / alerts if alerts else None
    recall = true_alerts / fraud if fraud else None
    denominator = 2 * true_alerts + false_alerts + missed
    f1 = 2 * true_alerts / denominator if denominator else None
    per_day = alerts * 24 / steps if steps >= MIN_STEPS_PER_DAY else None
    return {"alerts": alerts, "true_alerts": true_alerts, "false_alerts": false_alerts, "missed": missed,
            "precision": precision, "recall": recall, "f1": f1, "alerts_per_day": per_day}
