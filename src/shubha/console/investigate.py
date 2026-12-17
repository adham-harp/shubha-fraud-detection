"""A second look at one open alert (/alerts/<prediction_id>/investigation): numbered evidence and a few points.

No model, no network, no writes. The page reads the database through queries.connect (which refuses fraud_labels),
adds up a handful of fixed points, and prints a suggestion. The suggestion decides nothing: the analyst decides in
the queue.

The points below are design choices written down before any look at data. They are a heuristic, not validated, and
were never tuned on data; no accuracy is claimed. Every alert shown here is already a model FRAUD flag, so this is a
second look at the same alert, not independent proof. Stored "Rule:" reasons give no points (they come from the
same model flag, so counting them would be circular), and neither does the stored probability. Earlier alerts
and similar alerts (E3, E5) are also model verdicts, and the drain (E4) is close to the model's own features, so
the page is a convenience summary, not an independent check.

Every narrative sentence ends with a citation [E<n>] of an existing evidence item. Missing or non-finite evidence
gives zero points and the text "not available".
"""
import math
import re
from contextlib import closing

from flask import render_template

from shubha.console import casefile, queries

DRAIN_HIGH = 0.9          # the sender lost at least this share of the balance: +1
DRAIN_LOW = 0.1           # the sender lost less than this share: -1
RECEIVER_REPEAT = 2       # the receiver already got at least this many earlier alerts: +1
SIMILAR_BAND = 0.10       # similar = same type and amount within +-10%
SIMILAR_LIMIT = 10        # at most this many similar transactions are looked at
SIMILAR_MIN = 3           # +1 needs at least this many similar transactions ...
SIMILAR_SHARE = 0.5       # ... and at least this share of them were alerts
POINTS_FRAUD = 2          # score >= this: suggestion "fraud"
POINTS_LEGIT = -1         # score <= this: suggestion "legitimate"
MAX_REASONS = 20           # at most this many stored reasons are printed
MIN_EVIDENCE = 3          # fewer usable evidence items force "needs a person"
CONF_HIGH = 3             # abs(score) >= this: high confidence
CONF_MEDIUM = 2           # abs(score) == this: medium confidence
MAX_TEXT = 200            # longest stored reason shown
NA = "not available"
MAX_ID = casefile.MAX_ID

RULE_TEXT = (
    f"+1 if the sender lost at least {DRAIN_HIGH:.0%} of the balance; "
    f"+1 if the receiver already received at least {RECEIVER_REPEAT} earlier alerts; "
    f"+1 if at least {SIMILAR_MIN} similar transactions exist and at least {SIMILAR_SHARE:.0%} were alerts; "
    "-1 if the sender has history and no earlier alert; "
    f"-1 if the sender lost less than {DRAIN_LOW:.0%} of the balance. "
    f"Suggestion: fraud at {POINTS_FRAUD} or more, legitimate at {POINTS_LEGIT} or less, otherwise needs a person; "
    f"needs a person when fewer than {MIN_EVIDENCE} evidence items are usable."
)
DISCLAIMERS = (
    "Suggestion only; decide in the queue.",
    "Heuristic, not validated; no accuracy is claimed.",
    "Every alert on this page is already a model FRAUD flag, so this is a second look at the same alert, "
    "not independent proof. Earlier alerts count only when the analyst did not clear them.",
)
CITATION = re.compile(r"\[E(\d+)\]$")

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
SIMILAR_SQL = (
    "SELECT t.transaction_id, EXISTS(SELECT 1 FROM predictions_log p WHERE p.transaction_id = t.transaction_id "
    "AND p.model_version = ? AND p.verdict = 'FRAUD' AND NOT EXISTS (SELECT 1 FROM predictions_log q "
    "WHERE q.transaction_id = p.transaction_id AND q.model_version = p.model_version "
    "AND q.prediction_id > p.prediction_id)) FROM transactions t "
    "WHERE t.type_id = (SELECT type_id FROM transaction_types WHERE type_name = ?) "
    "AND t.amount BETWEEN ? AND ? AND t.step < ? AND t.step BETWEEN ? AND ? AND t.transaction_id != ? "
    "ORDER BY t.step DESC, t.transaction_id DESC LIMIT ?"
)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def drain_share(old, new):
    """(old - new) / old, clamped to 0..1; None unless both balances are finite numbers and old is above 0."""
    if not (_finite(old) and _finite(new)) or old <= 0:
        return None
    return min(max((old - new) / old, 0.0), 1.0)


def _clip(text):
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT - 3] + "..."


def _money(value):
    return f"{value:,.2f}" if _finite(value) else NA


def score_points(drain, receiver_prior, similar, similar_alerts, sender_count, sender_prior):
    """The points: a list of (evidence number, points, sentence). Missing evidence (None) gives 0 points."""
    out = []
    if drain is None:
        out.append((4, 0, f"The share of the sender's balance that left is {NA}, so it gives no points. [E4]"))
    elif drain >= DRAIN_HIGH:
        out.append((4, 1, f"The sender lost {drain:.2%} of the balance, at least {DRAIN_HIGH:.0%}: +1. [E4]"))
    elif drain < DRAIN_LOW:
        out.append((4, -1, f"The sender lost only {drain:.2%} of the balance, under {DRAIN_LOW:.0%}: -1. [E4]"))
    else:
        out.append((4, 0, f"The sender lost {drain:.2%} of the balance, between the two limits: 0. [E4]"))
    if receiver_prior is None:
        out.append((3, 0, f"The earlier alerts on the receiver are {NA}, so they give no points. [E3]"))
    elif receiver_prior >= RECEIVER_REPEAT:
        out.append((3, 1, f"The receiver already received {receiver_prior} earlier alerts, at least "
                          f"{RECEIVER_REPEAT}: +1. [E3]"))
    else:
        out.append((3, 0, f"The receiver received {receiver_prior} earlier alerts, under {RECEIVER_REPEAT}: 0. [E3]"))
    if similar is None:
        out.append((5, 0, f"Similar transactions are {NA}, so they give no points. [E5]"))
    elif similar >= SIMILAR_MIN and similar_alerts >= similar * SIMILAR_SHARE:
        out.append((5, 1, f"{similar_alerts} of {similar} similar transactions were alerts: +1. [E5]"))
    else:
        out.append((5, 0, f"{similar_alerts} of {similar} similar transactions were alerts, not enough for a "
                          "point: 0. [E5]"))
    if sender_count is None or sender_prior is None:
        out.append((2, 0, f"The sender history is {NA}, so it gives no points. [E2]"))
    elif sender_count > 0 and sender_prior == 0:
        out.append((2, -1, f"The sender has {sender_count} other transactions and no earlier alert: -1. [E2]"))
    else:
        out.append((2, 0, f"The sender history ({sender_count} other transactions, {sender_prior} earlier "
                          "alerts) gives 0. [E2]"))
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


def _similar(conn, version, kind, amount, step, tid):
    """(how many similar transactions, how many of them were alerts), or (None, None) without a usable amount."""
    if not _finite(amount) or amount <= 0:
        return None, None
    first, last = queries.CONSOLE_STEPS
    rows = conn.execute(SIMILAR_SQL, (version, kind, amount * (1 - SIMILAR_BAND), amount * (1 + SIMILAR_BAND),
                                      step, first, last, tid, SIMILAR_LIMIT)).fetchall()
    return len(rows), sum(1 for _, alert in rows if alert)


def investigation_on(conn, prediction_id, version):
    """The investigation view of one open alert on a connection the caller holds, or None when it is not one."""
    if not isinstance(prediction_id, int) or not 1 <= prediction_id <= MAX_ID:
        return None
    first, last = queries.CONSOLE_STEPS
    row = conn.execute(casefile.CASE_SQL, (prediction_id, version, first, last)).fetchone()   # the gate, first
    if row is None:
        return None
    (pid, probability, reasons, tid, step, kind, amount, sender_id, _sender, old_s, new_s,
     receiver_id, _receiver, _old_r, _new_r) = row
    reason_list = queries.parse_reasons(reasons)[:MAX_REASONS]
    items, usable = [], 0

    def add(text, ok):
        nonlocal usable
        items.append({"n": len(items) + 1, "text": text})
        usable += 1 if ok else 0

    if reason_list:
        add("Stored reasons: " + " | ".join(_clip(r) for r in reason_list)
            + " (they come from the same model flag and give no points).", False)
    else:
        add(f"Stored reasons: {NA}.", False)
    s_count, s_total = _history(conn, "sender_id", sender_id, tid)
    s_received, _ = _history(conn, "receiver_id", sender_id, tid)
    s_prior = _prior(conn, "sender_id", sender_id, version, step, tid)
    add(f"The sender has {s_count} other transactions as sender (total {_money(s_total)}), {s_received} as "
        f"receiver, and {s_prior} earlier alerts.", s_count + s_received > 0)
    r_count, r_total = _history(conn, "receiver_id", receiver_id, tid)
    r_prior = _prior(conn, "receiver_id", receiver_id, version, step, tid)
    add(f"The receiver has {r_count} other transactions as receiver (total {_money(r_total)}) and {r_prior} earlier "
        "alerts.", r_count > 0)
    drain = drain_share(old_s, new_s)
    add("Share of the sender's balance that left: " + (f"{drain:.2%}." if drain is not None else f"{NA}."),
        drain is not None)
    similar, similar_alerts = _similar(conn, version, kind, amount, step, tid)
    if similar is None:
        add(f"Similar transactions (same type, amount within +-{SIMILAR_BAND:.0%}): {NA}.", False)
    else:
        add(f"{similar} similar earlier transactions (same type, amount within +-{SIMILAR_BAND:.0%}, at most "
            f"{SIMILAR_LIMIT} looked at); {similar_alerts} were alerts.", similar > 0)
    ok = _finite(probability) and 0 <= probability <= 1
    add("Stored model probability: " + (f"{probability * 100:.1f}%" if ok else NA)
        + ". It is inflated because training used 6.2% fraud, and it gives no points.", False)

    points = score_points(drain, r_prior, similar, similar_alerts or 0, s_count + s_received, s_prior)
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
