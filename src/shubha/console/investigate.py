"""A second look at one open alert (/alerts/<prediction_id>/investigation): numbered evidence and a few points.

No model, no network, no writes. The page reads the database through queries.connect (which refuses fraud_labels),
adds up a handful of fixed points on the Shubha-Sim features of the alert, and prints a suggestion. The suggestion
decides nothing: the analyst decides in the queue.

The points below are design choices written down before any look at data. They are a heuristic, not validated, and
were never tuned on data; no accuracy is claimed. Every alert shown here is already a model FRAUD flag and the
evidence reads the same columns the model reads (device, location, velocity, amount, recipient, sign-ins), so this is
a second look at the same signals, not independent proof. Stored "Rule:" reasons and the stored probability give no
points (they come from the same model flag, so counting them would be circular).

Every narrative sentence ends with a citation [E<n>] of an existing evidence item. Missing or non-finite evidence
gives zero points and the text "not available".
"""
import math
from contextlib import closing

from flask import render_template

from shubha.console import casefile, queries

BURST = 3                 # this many transactions in the last hour: +1
BIG_AMOUNT = 3.0          # amount at least this many times the customer's usual: +1
USUAL_AMOUNT = 1.5        # amount at most this many times the usual: -1
TAKEOVER_SIGNS = 2        # this many of the three takeover signs: +1 (none of them: -1)
NIGHT_LAST_HOUR = 5       # hours 0 to 5 are night; it is a weak sign and gives no points
POINTS_FRAUD = 2          # score >= this: suggestion "fraud"
POINTS_LEGIT = -2         # score <= this: suggestion "legitimate"
MAX_REASONS = 20          # at most this many stored reasons are printed
MIN_EVIDENCE = 3          # fewer usable evidence items force "needs a person"
CONF_HIGH = 3             # abs(score) >= this: high confidence
CONF_MEDIUM = 2           # abs(score) == this: medium confidence
MAX_TEXT = 200            # longest stored reason shown
NA = "not available"
MAX_ID = casefile.MAX_ID

RULE_TEXT = (
    f"+1 if at least {TAKEOVER_SIGNS} of the three takeover signs are present (new device, location change, failed "
    "sign-in), -1 if none; +1 if the recipient has an earlier fraud report, -1 if the customer paid this recipient "
    f"before and it has none; +1 for {BURST} or more transactions in the last hour; +1 if the amount is at least "
    f"{BIG_AMOUNT:g} times the usual, -1 if at most {USUAL_AMOUNT:g} times; no points for the hour of the day; +1 if "
    "the sender already has an earlier alert that was not cleared, -1 if the sender has history and no earlier alert. "
    f"Suggestion: fraud at {POINTS_FRAUD} or more, legitimate at {POINTS_LEGIT} or less, otherwise needs a person; "
    f"needs a person when fewer than {MIN_EVIDENCE} evidence items are usable."
)
DISCLAIMERS = (
    "Suggestion only; decide in the queue.",
    "Heuristic, not validated; no accuracy is claimed.",
    "Every alert on this page is already a model FRAUD flag and the evidence reads the same columns the model reads, "
    "so this repeats the model's signals and is not independent proof. Earlier alerts count only when the analyst "
    "did not clear them.",
)

_HISTORY = ("SELECT COUNT(*), COALESCE(SUM(amount), 0) FROM transactions "
            "WHERE {column} = ? AND transaction_id != ? AND step BETWEEN ? AND ?")
# earlier FRAUD-verdict alerts of this version on one account (only the latest prediction of a transaction counts)
_PRIOR_ALERTS = (
    "SELECT COUNT(*) FROM transactions t JOIN predictions_log p ON p.transaction_id = t.transaction_id "
    "WHERE t.{column} = ? AND p.model_version = ? AND p.verdict = 'FRAUD' AND t.step < ? "
    "AND t.step BETWEEN ? AND ? AND t.transaction_id != ? "
    "AND (p.analyst_decision IS NULL OR p.analyst_decision = 'fraud') "
    "AND NOT EXISTS (SELECT 1 FROM predictions_log q WHERE q.transaction_id = p.transaction_id "
    "AND q.model_version = p.model_version AND q.prediction_id > p.prediction_id)"
)
# the account column comes only from these two fixed names, never from the request
HISTORY_SQL = {name: _HISTORY.replace("{column}", name) for name in ("sender_id", "receiver_id")}
PRIOR_ALERTS_SQL = {name: _PRIOR_ALERTS.replace("{column}", name) for name in ("sender_id", "receiver_id")}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _clip(text):
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT - 3] + "..."


def _money(value):
    return f"{value:,.2f}" if _finite(value) else NA


def takeover_signs(f):
    """The names of the takeover signs present, or None when none of the three columns is recorded."""
    device, place, failed = f.get("new_device"), f.get("location_change"), f.get("failed_logins_24h")
    if device is None and place is None and failed is None:
        return None
    names = []
    if device == 1:
        names.append("a new device")
    if place in ("other_city", "foreign"):
        names.append("another city" if place == "other_city" else "abroad")
    if _finite(failed) and failed >= 1:
        names.append(f"{int(failed)} failed sign-in{'' if failed == 1 else 's'}")
    return names


def score_points(f, sender_count, sender_prior):
    """The points: a list of (evidence number, points, sentence). Missing evidence gives 0 points."""
    out = []
    signs = takeover_signs(f)
    if signs is None:
        out.append((1, 0, f"The takeover signs are {NA}, so they give no points. [E1]"))
    elif len(signs) >= TAKEOVER_SIGNS:
        out.append((1, 1, f"{len(signs)} takeover signs are present ({', '.join(signs)}): +1. [E1]"))
    elif not signs:
        out.append((1, -1, "None of the three takeover signs is present: -1. [E1]"))
    else:
        out.append((1, 0, f"One takeover sign is present ({signs[0]}): 0. [E1]"))
    reports, new = f.get("recipient_reports"), f.get("new_recipient")
    if not _finite(reports):
        out.append((2, 0, f"The reports on the recipient are {NA}, so they give no points. [E2]"))
    elif reports >= 1:
        out.append((2, 1, f"The recipient has {int(reports)} earlier fraud report"
            f"{'' if reports == 1 else 's'}: +1. [E2]"))
    elif new == 0:
        out.append((2, -1, "The customer paid this recipient before and it has no fraud report: -1. [E2]"))
    else:
        out.append((2, 0, "The recipient has no fraud report but is new to the customer: 0. [E2]"))
    count = f.get("tx_count_1h")
    if not _finite(count):
        out.append((3, 0, f"The number of transactions in the last hour is {NA}, so it gives no points. [E3]"))
    elif count >= BURST:
        out.append((3, 1, f"The sender made {int(count)} transactions in the last hour, at least {BURST}: +1. [E3]"))
    else:
        out.append((3, 0, f"The sender made {int(count)} transactions in the last hour, under {BURST}: 0. [E3]"))
    ratio = f.get("amount_vs_avg")
    if not _finite(ratio):
        out.append((4, 0, f"The amount against the usual amount is {NA}, so it gives no points. [E4]"))
    elif ratio >= BIG_AMOUNT:
        out.append((4, 1, f"The amount is {ratio:.1f} times the customer's usual, at least {BIG_AMOUNT:g}: +1. [E4]"))
    elif ratio <= USUAL_AMOUNT:
        out.append((4, -1, f"The amount is {ratio:.1f} times the customer's usual, at most {USUAL_AMOUNT:g}: -1. [E4]"))
    else:
        out.append((4, 0, f"The amount is {ratio:.1f} times the customer's usual, between the two limits: 0. [E4]"))
    out.append((5, 0, "The hour of the day is a weak sign and gives no points. [E5]"))
    if sender_count is None or sender_prior is None:
        out.append((6, 0, f"The sender history is {NA}, so it gives no points. [E6]"))
    elif sender_prior >= 1:
        out.append((6, 1, f"The sender already has {sender_prior} earlier alert{'' if sender_prior == 1 else 's'} "
                          "that were not cleared: +1. [E6]"))
    elif sender_count > 0:
        out.append((6, -1, f"The sender has {sender_count} other transactions and no earlier alert: -1. [E6]"))
    else:
        out.append((6, 0, "The sender has no other transaction in the data: 0. [E6]"))
    return out


def decide(score, usable):
    """(suggestion, confidence) from the total points and the number of usable evidence items."""
    if usable < MIN_EVIDENCE:
        suggestion = "needs a person"
    elif score >= POINTS_FRAUD:
        suggestion = "fraud"
    elif score <= POINTS_LEGIT:
        suggestion = "legitimate"
    else:
        suggestion = "needs a person"
    size = abs(score)
    confidence = "high" if size >= CONF_HIGH else "medium" if size == CONF_MEDIUM else "low"
    if usable < MIN_EVIDENCE:
        confidence = "low"
    return suggestion, confidence


def _count(conn, sql, params):
    return int(conn.execute(sql, params).fetchone()[0])


def _history(conn, column, account_id, tid):
    first, last = queries.CONSOLE_STEPS
    count, total = conn.execute(HISTORY_SQL[column], (account_id, tid, first, last)).fetchone()
    return int(count), total


def _prior(conn, column, account_id, version, step, tid):
    first, last = queries.CONSOLE_STEPS
    return _count(conn, PRIOR_ALERTS_SQL[column], (account_id, version, step, first, last, tid))


def investigation_on(conn, prediction_id, version):
    """The investigation view of one open alert on a connection the caller holds, or None when it is not one."""
    if not isinstance(prediction_id, int) or not 1 <= prediction_id <= MAX_ID:
        return None
    first, last = queries.CONSOLE_STEPS
    row = conn.execute(casefile.CASE_SQL, (prediction_id, version, first, last)).fetchone()   # the gate, first
    if row is None:
        return None
    pid, probability, reasons, tid, step, _kind, _amount, sender_id, _sender, _receiver_id, _receiver, *values = row
    # a number that is not finite (a damaged database) counts as not recorded
    f = {name: (None if isinstance(v, (int, float)) and not _finite(v) else v)
         for name, v in zip(queries.FEATURE_NAMES, values)}
    reason_list = queries.parse_reasons(reasons)[:MAX_REASONS]
    items, usable = [], 0

    def add(text, ok):
        nonlocal usable
        items.append({"n": len(items) + 1, "text": text})
        usable += 1 if ok else 0

    signs = takeover_signs(f)
    add("Takeover signs: " + (NA if signs is None else (", ".join(signs) if signs else "none")) + ".",
        signs is not None)
    reports, age, new = f["recipient_reports"], f["recipient_account_age_days"], f["new_recipient"]
    add("Recipient: " + (NA if reports is None else (
        f"{int(reports)} earlier fraud report(s), account {int(age) if age is not None else NA} days old, "
        + ("new to the customer." if new == 1 else "paid before by the customer." if new == 0 else f"{NA}."))),
        reports is not None)
    count = f["tx_count_1h"]
    add("Velocity: " + (NA if count is None else f"{int(count)} transaction(s) by the sender in the last hour."),
        count is not None)
    ratio = f["amount_vs_avg"]
    add("Amount: " + (f"{ratio:.1f} times the customer's usual amount for this type." if _finite(ratio) else f"{NA}."),
        _finite(ratio))
    hour = (step - 1) % 24 if isinstance(step, int) and step >= 1 else None
    add("Hour of the day: " + (NA if hour is None else f"{hour:02d}:00"
                                + (" (night)." if hour <= NIGHT_LAST_HOUR else ".")), hour is not None)
    s_count, s_total = _history(conn, "sender_id", sender_id, tid)
    s_received, _ = _history(conn, "receiver_id", sender_id, tid)
    s_prior = _prior(conn, "sender_id", sender_id, version, step, tid)
    add(f"Sender history: {s_count} other transactions as sender (total {_money(s_total)}), {s_received} as "
        f"receiver, and {s_prior} earlier alerts.", s_count + s_received > 0)
    if reason_list:
        add("Stored reasons: " + " | ".join(_clip(r) for r in reason_list)
            + " (they come from the same model flag and give no points).", False)
    else:
        add(f"Stored reasons: {NA}.", False)
    ok = _finite(probability) and 0 <= probability <= 1
    add("Stored model probability: " + (f"{probability * 100:.1f}%" if ok else NA)
        + ". It is only a ranking aid and gives no points.", False)

    points = score_points(f, s_count + s_received, s_prior)
    points.sort(key=lambda p: p[0])
    score = sum(p[1] for p in points)
    suggestion, confidence = decide(score, usable)
    narrative = [text for _, _, text in points]
    return {"prediction_id": pid, "version": version, "evidence": items, "points": points, "score": score,
            "suggestion": suggestion, "confidence": confidence, "usable": usable, "narrative": narrative}


def investigate(db_path, prediction_id, version):
    """investigation_on() on its own read-only connection, closed on every path."""
    with closing(queries.connect(db_path)) as conn:
        return investigation_on(conn, prediction_id, version)


def register(app, db_path, needs_login, error_page, not_found_text):
    """Add GET /alerts/<prediction_id>/investigation (login required); the same gate as the case file."""

    @app.route("/alerts/<ascii_int:prediction_id>/investigation")
    @needs_login
    def investigation(prediction_id):
        version = casefile.read_version(db_path)
        view = investigate(db_path, prediction_id, version) if version and 1 <= prediction_id <= MAX_ID else None
        if view is None:
            return error_page(404, not_found_text)
        return render_template("investigation.html", view=view, rule_text=RULE_TEXT, disclaimers=DISCLAIMERS)
