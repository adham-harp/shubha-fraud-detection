"""The case file of one alert (/alerts/<prediction_id>): the transaction in full and the history of its two accounts.

An analyst opens it from a card in the queue to decide with more than one transaction in front of them. It leads
with the receiver, because in PaySim most sending accounts appear once while receiving accounts repeat much more
often (the measurements are in docs/number_audit.md).

Each of the two accounts is shown in both of its roles: what it received elsewhere and what it sent elsewhere. The
sentence "This account has no other transactions in the data." is printed only when BOTH roles are empty; when only
one role is empty the page says which one ("No other transactions as sender.").

Rules kept here:
- Only an open alert of the model version in the address (default: the newest version) opens: a FRAUD verdict that
  is the latest prediction of its transaction in that version, not decided yet, with a stored transaction in the
  console range (queries.CONSOLE_STEPS). Anything else gets the same fixed 404 page as a decision on a stale alert.
- Every query runs on the read-only connection of queries.py, which refuses the answer key, and takes its values
  through ? placeholders. History is limited to the console range too, so a held-out step never appears.
- The history queries filter on one account column at a time (never an OR across sender and receiver) so that
  idx_tx_receiver and idx_tx_sender are used.
- Everything shown is escaped by the template; the page never echoes the address or an exception.
"""
import math
from contextlib import closing

from flask import abort, render_template, request

from shubha.console import queries

MAX_ID = 2**63 - 1
HISTORY_ROWS = 10
BAR_WIDTH = 100.0
EMPTY_SENTENCE = "This account has no other transactions in the data."
EMPTY_ROLE = "No other transactions as {role}."

CASE_SQL = (
    "SELECT p.prediction_id, p.fraud_probability, p.reasons, t.transaction_id, t.step, tt.type_name, t.amount, "
    "s.account_id, s.account_name, t.old_balance_orig, t.new_balance_orig, "
    "r.account_id, r.account_name, t.old_balance_dest, t.new_balance_dest "
    "FROM predictions_log p "
    "JOIN transactions t ON t.transaction_id = p.transaction_id "
    "JOIN transaction_types tt ON tt.type_id = t.type_id "
    "JOIN accounts s ON s.account_id = t.sender_id "
    "JOIN accounts r ON r.account_id = t.receiver_id "
    "WHERE p.prediction_id = ? AND p.model_version = ? AND p.verdict = 'FRAUD' AND p.analyst_decision IS NULL "
    "AND t.step BETWEEN ? AND ? "
    # the same rule as the queue's slice (only the latest prediction of a transaction counts), written so that the
    # idx_pred_tx index answers it instead of a scan over every prediction of the version
    "AND NOT EXISTS (SELECT 1 FROM predictions_log q WHERE q.transaction_id = p.transaction_id "
    "AND q.model_version = p.model_version AND q.prediction_id > p.prediction_id)"
)
# the two history directions: (column of the account, column of the other side). Fixed text, never user input.
RECEIVER = ("receiver_id", "sender_id")
SENDER = ("sender_id", "receiver_id")


def _stats_sql(column):
    return ("SELECT COUNT(*), COALESCE(SUM(amount), 0), MIN(step), MAX(step) FROM transactions "
            "WHERE " + column + " = ? AND transaction_id != ? AND step BETWEEN ? AND ?")


def _latest_sql(column, other):
    return (
        "SELECT t.transaction_id, t.step, tt.type_name, t.amount, o.account_name, p.verdict, p.fraud_probability "
        "FROM (SELECT transaction_id, step, type_id, amount, " + other + " AS other_id FROM transactions "
        "WHERE " + column + " = ? AND transaction_id != ? AND step BETWEEN ? AND ? "
        "ORDER BY step DESC, transaction_id DESC LIMIT ?) t "
        "JOIN transaction_types tt ON tt.type_id = t.type_id "
        "JOIN accounts o ON o.account_id = t.other_id "
        "LEFT JOIN predictions_log p ON p.prediction_id = (SELECT MAX(q.prediction_id) FROM predictions_log q "
        "WHERE q.transaction_id = t.transaction_id AND q.model_version = ?) "
        "ORDER BY t.step DESC, t.transaction_id DESC"
    )


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _money(value):
    return float(value) if _finite(value) else 0.0


def balance_bars(before, after):
    """Widths (text, finite, 0 to 100) of the before and after bars; both are drawn to the larger balance."""
    values = [max(_money(before), 0.0), max(_money(after), 0.0)]
    top = max(values)
    widths = [0.0, 0.0] if top <= 0 else [v / top * BAR_WIDTH for v in values]
    return {"before": f"{widths[0]:.2f}", "after": f"{widths[1]:.2f}"}


def _party(name, before, after):
    return {"name": name, "before": _money(before), "after": _money(after), "bars": balance_bars(before, after)}


def _verdict(verdict, probability):
    """(label, percent text) of a history row's own latest prediction; ('Not scored', '') when it has none."""
    if verdict is None:
        return "Not scored", ""
    percent = f"{probability * 100:.1f}%" if _finite(probability) and 0 <= probability <= 1 else ""
    return ("Alert" if verdict == "FRAUD" else "No alert"), percent


def history(conn, version, direction, account_id, transaction_id):
    """Count, total, first and last step, and the latest HISTORY_ROWS other transactions of one account.

    direction is RECEIVER or SENDER. Only console-range steps count and the transaction being looked at is left out.
    """
    first, last = queries.CONSOLE_STEPS
    column, other = direction
    count, total, first_step, last_step = conn.execute(
        _stats_sql(column), (account_id, transaction_id, first, last)).fetchone()
    rows = []
    if count:
        found = conn.execute(_latest_sql(column, other),
                             (account_id, transaction_id, first, last, HISTORY_ROWS, version)).fetchall()
        for tid, step, kind, amount, counterpart, verdict, probability in found:
            label, percent = _verdict(verdict, probability)
            rows.append({"transaction_id": tid, "step": step, "type": kind, "amount": _money(amount),
                         "other": counterpart, "verdict": label, "percent": percent,
                         "alert": verdict == "FRAUD"})
    return {"count": int(count), "total": _money(total), "first_step": first_step, "last_step": last_step,
            "rows": rows}


def account_history(conn, version, account_id, transaction_id, main):
    """Both roles of one account: {"roles": [{"role", "hist"}, ...] (the main role first), "empty": both are empty}.

    main is "receiver" or "sender". The transaction being looked at is left out of both roles.
    """
    as_receiver = history(conn, version, RECEIVER, account_id, transaction_id)
    as_sender = history(conn, version, SENDER, account_id, transaction_id)
    roles = [{"role": "receiver", "hist": as_receiver}, {"role": "sender", "hist": as_sender}]
    if main == "sender":
        roles.reverse()
    for entry in roles:
        entry["empty_text"] = EMPTY_ROLE.format(role=entry["role"])
    return {"roles": roles, "empty": as_receiver["count"] == 0 and as_sender["count"] == 0}


def case(db_path, prediction_id, version):
    """Everything the case file shows for one open alert of this version, or None when it is not one."""
    with closing(queries.connect(db_path)) as conn:
        return case_on(conn, prediction_id, version)


def case_on(conn, prediction_id, version):
    """case() on a connection the caller already holds (and closes)."""
    first, last = queries.CONSOLE_STEPS
    row = conn.execute(CASE_SQL, (prediction_id, version, first, last)).fetchone()
    if row is None:
        return None
    (pid, probability, reasons, tid, step, kind, amount, sender_id, sender, old_s, new_s,
     receiver_id, receiver, old_r, new_r) = row
    view = {
        "prediction_id": pid, "version": version, "transaction_id": tid, "step": step, "type": kind,
        "amount": _money(amount), "probability": min(max(_money(probability), 0.0), 1.0),
        "reasons": queries.parse_reasons(reasons),
        "sender": _party(sender, old_s, new_s), "receiver": _party(receiver, old_r, new_r),
        "receiver_history": account_history(conn, version, receiver_id, tid, "receiver"),
        "sender_history": account_history(conn, version, sender_id, tid, "sender"),
    }
    view["reason_groups"] = queries.group_reasons(view["reasons"])
    view["percent"] = f"{view['probability'] * 100:.1f}"
    view["probability_width"] = f"{view['probability'] * 100:.1f}"
    return view


def register(app, db_path, needs_login, error_page, not_found_text):
    """Add GET /alerts/<prediction_id> (login required). error_page(status, text) draws the fixed 404 page."""

    @app.route("/alerts/<ascii_int:prediction_id>")
    @needs_login
    def casefile(prediction_id):
        version = read_version(db_path)
        view = case(db_path, prediction_id, version) if version and 1 <= prediction_id <= MAX_ID else None
        if view is None:
            return error_page(404, not_found_text)
        return render_template("casefile.html", view=view, empty_sentence=EMPTY_SENTENCE,
                               first_step=queries.CONSOLE_STEPS[0], last_step=queries.CONSOLE_STEPS[1])


def read_version(db_path):
    """The model version of the request (default: the newest); aborts 400 for a malformed one. May return None."""
    version = request.args.get("version")
    if version is None:
        return queries.newest_version(db_path)
    if not queries.VERSION_PATTERN.fullmatch(version):
        abort(400)
    return version
