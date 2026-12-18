"""Read-only queries behind the console pages. Every value goes in through a ? placeholder.

Nothing here reads the answer key: the fraud labels are not part of any query, and the connection's
authorizer refuses a read of the fraud_labels table even if a query were changed by mistake. The queue and the
decision never see a label, and no console page counts labels (the Dashboard draws a saved file).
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

# data_split.md: only the console range is shown, never the held-out steps 241 to 720
CONSOLE_STEPS = (1, 240)

# the slice of one model version: one prediction per stored transaction (when a transaction was scored twice
# only its latest prediction counts). Typed predictions (no transaction_id) are not part of it.
SLICE_FILTER = (
    "p.model_version = ? "
    "AND p.prediction_id IN (SELECT MAX(prediction_id) FROM predictions_log "
    "WHERE model_version = ? AND transaction_id IS NOT NULL GROUP BY transaction_id)"
)
# the queue: the undecided FRAUD alerts of that slice
# (and only in the console range, like the case file and the Overview: its parameters are the first and last step)
ALERT_FILTER = (SLICE_FILTER + " AND p.verdict = 'FRAUD' AND p.analyst_decision IS NULL "
                "AND t.step BETWEEN ? AND ?")
# the joins make sure that an alert is counted and decided only if the page can show it (its transaction, its type
# and both accounts exist); every count of the slice (Overview, funnel, per-step table, histogram) uses the same joins
SLICE_JOINS = (
    "JOIN transactions t ON t.transaction_id = p.transaction_id "
    "JOIN transaction_types tt ON tt.type_id = t.type_id "
    "JOIN accounts s ON s.account_id = t.sender_id "
    "JOIN accounts r ON r.account_id = t.receiver_id "
)
ALERT_FROM = "FROM predictions_log p " + SLICE_JOINS
# the Shubha-Sim features of a transaction (docs/sim_spec.md); NULL for a row loaded from a file without them.
# No balance is read: balances are not features and the console does not show them.
FEATURE_NAMES = ("sender_account_age_days", "recipient_account_age_days", "new_device", "location_change",
                 "tx_count_1h", "amount_vs_avg", "new_recipient", "recipient_reports", "failed_logins_24h",
                 "channel", "kyc_level")
FEATURE_SELECT = ", ".join("t." + name for name in FEATURE_NAMES)
ALERT_SELECT = (
    "SELECT p.prediction_id, p.model_version, p.fraud_probability, p.reasons, p.created_at, "
    "t.transaction_id, t.step, tt.type_name, t.amount, s.account_name, r.account_name, "
    + FEATURE_SELECT + " "
    + ALERT_FROM + "WHERE " + ALERT_FILTER
)
ALERT_SQL = ALERT_SELECT + " ORDER BY p.fraud_probability DESC, p.prediction_id LIMIT ? OFFSET ?"
ALERT_SQL_NEWEST = ALERT_SELECT + " ORDER BY p.prediction_id DESC LIMIT ? OFFSET ?"   # ?sort=new: newest first
COUNT_SQL = "SELECT COUNT(*) " + ALERT_FROM + "WHERE " + ALERT_FILTER
OPEN_ALERT_SQL = "SELECT 1 " + ALERT_FROM + "WHERE p.prediction_id = ? AND " + ALERT_FILTER
LATEST_TYPED_SQL = ("SELECT model_version FROM predictions_log GROUP BY model_version "
                    "ORDER BY MAX(prediction_id) DESC LIMIT 200")
# the default version comes from scored transactions only: one typed "Try it" check of a newer model must not
# become the default of every page while the older version holds all the stored data
LATEST_VERSION_SQL = ("SELECT model_version FROM predictions_log WHERE transaction_id IS NOT NULL "
                      "GROUP BY model_version ORDER BY MAX(prediction_id) DESC LIMIT 200")
ALERT_FIELDS = ("prediction_id", "model_version", "probability", "reasons", "created_at", "transaction_id", "step",
                "type", "amount", "sender", "receiver") + FEATURE_NAMES


def _deny_label_reads(action, arg1, arg2, db_name, source):
    if action == sqlite3.SQLITE_READ and arg1 in FORBIDDEN_TABLES:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


VERSION_EXISTS_SQL = "SELECT EXISTS(SELECT 1 FROM predictions_log WHERE model_version = ? LIMIT 1)"


def version_known(conn, version):
    """True when at least one prediction of this model version exists (a cheap check before the heavy queries).

    A made-up ?version= then never costs a join over every prediction; the pages show the same fixed
    'no scored transactions' text for it as before."""
    return bool(conn.execute(VERSION_EXISTS_SQL, (version,)).fetchone()[0])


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


def _usable_name(names):
    return next((n for n in names if isinstance(n, str) and VERSION_PATTERN.fullmatch(n)), None)


def latest_version(db_path):
    """The newest model version (by its highest prediction_id) whose name the pages accept, or None.

    Only predictions of a stored transaction count (a typed "Try it" prediction never sets the default). A database
    with typed predictions only falls back to their newest version, so the pages can say "no scored transactions".
    A version with an unusual name (the API stores any text) is skipped, so it cannot hide the usable ones.
    """
    with closing(connect(db_path)) as conn:
        names = [row[0] for row in conn.execute(LATEST_VERSION_SQL)]
        if not names:
            names = [row[0] for row in conn.execute(LATEST_TYPED_SQL)]
    return _usable_name(names)


NEWEST_VERSIONS_SQL = ("SELECT model_version FROM predictions_log WHERE transaction_id IS NOT NULL "
                       "ORDER BY prediction_id DESC LIMIT ?")
NEWEST_TYPED_SQL = "SELECT model_version FROM predictions_log ORDER BY prediction_id DESC LIMIT ?"
NEWEST_WINDOW = 200


def newest_version(db_path):
    """The version of the newest scored prediction whose name the pages accept, looking at the newest rows only.

    Same answer as latest_version() unless the newest NEWEST_WINDOW rows all have unusable version names; then it
    falls back to latest_version(). Used by the Overview and the sidebar, which run on every page view.
    """
    with closing(connect(db_path)) as conn:
        names = [row[0] for row in conn.execute(NEWEST_VERSIONS_SQL, (NEWEST_WINDOW,))]
        if not names:                                    # nothing scored at all: typed predictions only
            names = [row[0] for row in conn.execute(NEWEST_TYPED_SQL, (NEWEST_WINDOW,))]
            return _usable_name(names)
    found = _usable_name(names)
    if found is None and len(names) == NEWEST_WINDOW:
        return latest_version(db_path)
    return found


def reason_kind(text):
    """'rule' for a reason that starts with "Rule:", 'model' for "Model:", else 'other'. The text is not changed."""
    if text.startswith("Rule:"):
        return "rule"
    return "model" if text.startswith("Model:") else "other"


def group_reasons(reasons):
    """Runs of neighbouring reasons of the same kind, in their original order: [(kind, [text, ...]), ...].

    The cards draw one list per run, so a Rule: reason and a Model: reason look different while every reason
    keeps its own list item and its full text.
    """
    groups = []
    for text in reasons:
        kind = reason_kind(text)
        if groups and groups[-1][0] == kind:
            groups[-1][1].append(text)
        else:
            groups.append((kind, [text]))
    return groups


LOCATION_TEXT = {"same_city": ("The usual city", False), "other_city": ("Another city than usual", True),
                 "foreign": ("Abroad", True)}
CHANNEL_TEXT = {"app": "Mobile app", "ussd": "USSD", "agent": "At an agent"}
KYC_TEXT = {"basic": "Basic identity check", "verified": "Verified identity"}
NOT_RECORDED = "Not recorded"


def _whole(value):
    """The value as an int when it is a whole number, else None (a NULL column or an odd value)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or abs(value) == float("inf"):
        return None
    return int(value)


def _plural(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def describe_features(row):
    """The Shubha-Sim features of one transaction in plain words: a list of (label, sentence, unusual).

    `row` is a dict with the FEATURE_NAMES keys. A missing value gives the fixed text "Not recorded". `unusual` is
    True for the signs that are typical of fraud in docs/sim_spec.md; it only marks a line, it is not a score."""
    signs = []

    def add(label, text, flag=False):
        signs.append((label, text, bool(flag)))

    device = _whole(row.get("new_device"))
    add("Device", NOT_RECORDED if device is None else ("New device, never used on this account" if device
                                                        else "A device this account used before"), device == 1)
    place, flag = LOCATION_TEXT.get(row.get("location_change"), (NOT_RECORDED, False))
    add("Location", place, flag)
    count = _whole(row.get("tx_count_1h"))
    add("Velocity", NOT_RECORDED if count is None else _plural(count, "transaction")
        + " by the sender in the last hour",
        count is not None and count >= 3)
    ratio = row.get("amount_vs_avg")
    ratio = float(ratio) if _whole(ratio) is not None else None
    add("Amount", NOT_RECORDED if ratio is None else f"{ratio:.1f} times the customer's usual amount for this type",
        ratio is not None and ratio >= 3)
    new = _whole(row.get("new_recipient"))
    add("Recipient", NOT_RECORDED if new is None else ("New recipient, never paid before" if new
                                                       else "A recipient this customer paid before"), new == 1)
    reports = _whole(row.get("recipient_reports"))
    add("Reports", NOT_RECORDED if reports is None else (
        "No earlier fraud report against the recipient" if reports == 0
        else _plural(reports, "earlier fraud report") + " against the recipient"), reports is not None and reports >= 1)
    age = _whole(row.get("recipient_account_age_days"))
    add("Recipient account", NOT_RECORDED if age is None else _plural(age, "day") + " old",
        age is not None and age < 30)
    failed = _whole(row.get("failed_logins_24h"))
    add("Failed sign-ins", NOT_RECORDED if failed is None else _plural(failed, "failed sign-in")
        + " in the last 24 hours",
        failed is not None and failed >= 1)
    age = _whole(row.get("sender_account_age_days"))
    add("Sender account", NOT_RECORDED if age is None else _plural(age, "day") + " old", age is not None and age < 30)
    add("Channel", CHANNEL_TEXT.get(row.get("channel"), NOT_RECORDED))
    add("Identity check", KYC_TEXT.get(row.get("kyc_level"), NOT_RECORDED))
    step = _whole(row.get("step"))
    if step is not None and step >= 1:
        hour = (step - 1) % 24
        add("Time", f"Hour {hour:02d}:00 (step {step})")
    return signs


def alerts(db_path, version, limit=QUEUE_LIMIT, newest=False, offset=0):
    """(list of alert dicts, total number of open alerts) for one model version.

    Highest probability first (then prediction_id), or the newest prediction first when newest is True.
    offset skips that many open alerts first (review mode reads one alert at a position); it is a plain integer.
    """
    with closing(connect(db_path)) as conn:
        result = alerts_on(conn, version, limit, newest, offset)
        total = conn.execute(COUNT_SQL, (version, version, *CONSOLE_STEPS)).fetchone()[0]
    return result, total


def alerts_on(conn, version, limit=QUEUE_LIMIT, newest=False, offset=0):
    """The alert dicts of alerts(), read on a connection the caller already holds."""
    rows = conn.execute(ALERT_SQL_NEWEST if newest else ALERT_SQL,
                        (version, version, *CONSOLE_STEPS, limit, offset)).fetchall()
    result = []
    for row in rows:
        alert = dict(zip(ALERT_FIELDS, row))
        alert["reasons"] = parse_reasons(alert["reasons"])
        alert["reason_groups"] = group_reasons(alert["reasons"])
        alert["signs"] = describe_features(alert)
        result.append(alert)
    return result


def is_open_alert(db_path, prediction_id, version):
    """True when this prediction is an undecided FRAUD alert of this version that the queue would show."""
    with closing(connect(db_path)) as conn:
        return conn.execute(OPEN_ALERT_SQL, (prediction_id, version, version, *CONSOLE_STEPS)).fetchone() is not None

