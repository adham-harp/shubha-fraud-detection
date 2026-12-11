"""Read-only queries behind the console pages. Every value goes in through a ? placeholder.

Nothing here reads the answer key: the fraud labels are not part of any query, and the connection's
authorizer refuses a read of the fraud_labels table even if a query were changed by mistake. The queue and the
decision never see a label. Only the threshold page (metrics.py) counts labels, through its own connection.
"""
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

VERSION_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,100}", re.ASCII)   # the only model versions the pages accept
TIMEOUT_SECONDS = 2          # a busy writer (the API saving a row) must not hang a page
QUEUE_LIMIT = 50
FORBIDDEN_TABLES = ("fraud_labels",)

# the slice of one model version: one prediction per stored transaction (when a transaction was scored twice
# only its latest prediction counts). Typed predictions (no transaction_id) are not part of it.
SLICE_FILTER = (
    "p.model_version = ? "
    "AND p.prediction_id IN (SELECT MAX(prediction_id) FROM predictions_log "
    "WHERE model_version = ? AND transaction_id IS NOT NULL GROUP BY transaction_id)"
)
# the queue: the undecided FRAUD alerts of that slice
ALERT_FILTER = SLICE_FILTER + " AND p.verdict = 'FRAUD' AND p.analyst_decision IS NULL"
# the joins make sure that an alert is counted and decided only if the page can show it (its transaction exists)
ALERT_FROM = (
    "FROM predictions_log p "
    "JOIN transactions t ON t.transaction_id = p.transaction_id "
    "JOIN transaction_types tt ON tt.type_id = t.type_id "
    "JOIN accounts s ON s.account_id = t.sender_id "
    "JOIN accounts r ON r.account_id = t.receiver_id "
)
ALERT_SQL = (
    "SELECT p.prediction_id, p.model_version, p.fraud_probability, p.reasons, p.created_at, "
    "t.transaction_id, t.step, tt.type_name, t.amount, s.account_name, t.old_balance_orig, t.new_balance_orig, "
    "r.account_name, t.old_balance_dest, t.new_balance_dest "
    + ALERT_FROM + "WHERE " + ALERT_FILTER + " ORDER BY p.fraud_probability DESC, p.prediction_id LIMIT ?"
)
COUNT_SQL = "SELECT COUNT(*) " + ALERT_FROM + "WHERE " + ALERT_FILTER
OPEN_ALERT_SQL = "SELECT 1 " + ALERT_FROM + "WHERE p.prediction_id = ? AND " + ALERT_FILTER
LATEST_VERSION_SQL = ("SELECT model_version FROM predictions_log GROUP BY model_version "
                      "ORDER BY MAX(prediction_id) DESC LIMIT 200")
ALERT_FIELDS = ("prediction_id", "model_version", "probability", "reasons", "created_at", "transaction_id", "step",
                "type", "amount", "sender", "old_sender", "new_sender", "receiver", "old_receiver", "new_receiver")


def _deny_label_reads(action, arg1, arg2, db_name, source):
    if action == sqlite3.SQLITE_READ and arg1 in FORBIDDEN_TABLES:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def connect(db_path):
    """A read-only connection with a short wait for locks and no access to the fraud labels."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=TIMEOUT_SECONDS)
    conn.set_authorizer(_deny_label_reads)
    return conn


def parse_reasons(text):
    """The reasons column holds a JSON list of texts; anything else gives an empty list."""
    try:
        value = json.loads(text) if text else []
    except (ValueError, TypeError, RecursionError):
        return []
    return [r for r in value if isinstance(r, str)] if isinstance(value, list) else []


def latest_version(db_path):
    """The newest model version (by its highest prediction_id) whose name the pages accept, or None.

    A version with an unusual name (the API stores any text) is skipped, so it cannot hide the usable ones.
    """
    with closing(connect(db_path)) as conn:
        names = [row[0] for row in conn.execute(LATEST_VERSION_SQL)]
    return next((n for n in names if isinstance(n, str) and VERSION_PATTERN.fullmatch(n)), None)


def alerts(db_path, version, limit=QUEUE_LIMIT):
    """(list of alert dicts, total number of open alerts) for one model version, highest probability first."""
    with closing(connect(db_path)) as conn:
        rows = conn.execute(ALERT_SQL, (version, version, limit)).fetchall()
        total = conn.execute(COUNT_SQL, (version, version)).fetchone()[0]
    result = []
    for row in rows:
        alert = dict(zip(ALERT_FIELDS, row))
        alert["reasons"] = parse_reasons(alert["reasons"])
        result.append(alert)
    return result, total


def is_open_alert(db_path, prediction_id, version):
    """True when this prediction is an undecided FRAUD alert of this version that the queue would show."""
    with closing(connect(db_path)) as conn:
        return conn.execute(OPEN_ALERT_SQL, (prediction_id, version, version)).fetchone() is not None
