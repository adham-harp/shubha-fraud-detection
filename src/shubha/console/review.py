"""Review mode (/review): one open alert at a time, with key shortcuts, in the order of the queue.

The position is stateless: GET /review?version=<v>&i=<n> shows the n-th open alert (0-based, highest probability
first, like the queue). Nothing is kept on the server, so two tabs cannot disagree. A decision is saved by the same
helper as the queue's (app.py save_decision: CSRF check, validation, the API's POST /decisions, fixed messages) and
the browser is sent back to /review with a validated position; no address is ever taken from the request.
Reads go through queries.py (read-only, no fraud labels, console range only) and overview.totals (counts of the
predictions log only).
"""
import math
import re
from contextlib import closing

from flask import get_flashed_messages, redirect, render_template, request, url_for

from shubha.console import overview, queries

MAX_POSITION_DIGITS = 6
POSITION_PATTERN = re.compile(r"[0-9]{1,%d}" % MAX_POSITION_DIGITS, re.ASCII)


def parse_position(text):
    """The i value: ASCII digits only, at most MAX_POSITION_DIGITS of them; anything else counts as 0."""
    return int(text) if isinstance(text, str) and POSITION_PATTERN.fullmatch(text) else 0


def drain_view(old, new):
    """The share of the sender's balance that left, as a text from 0.0 to 100.0, or None when old is not above 0."""
    try:
        old, new = float(old), float(new)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(old) and math.isfinite(new)) or old <= 0:
        return None
    return f"{min(max((old - new) / old * 100, 0.0), 100.0):.1f}"


def alert_at(db_path, version, position):
    """(alert dict or None, resolved position, counts). A position past the end wraps to 0.

    The counts and the alert row are read inside one read transaction, so they agree with each other."""
    with closing(queries.connect(db_path)) as conn:
        conn.execute("BEGIN")
        total = overview.totals(db_path, version, conn=conn)
        open_count = max(total["alerts"] - total["decided"], 0)
        if position >= 1 and position >= open_count:
            position = 0
        found = queries.alerts_on(conn, version, limit=1, offset=position)
    return (found[0] if found else None), position, total


def register(app, db_path, needs_login, read_version, error_page, save_decision):
    """Add GET /review and POST /review/<prediction_id>/decision (login required)."""

    @app.route("/review")
    @needs_login
    def review():
        version = read_version()
        position = parse_position(request.args.get("i")) if len(request.args.getlist("i")) == 1 else 0
        alert, counts = None, None
        if version:
            alert, position, counts = alert_at(db_path, version, position)
        messages = get_flashed_messages(with_categories=True)
        if alert is None:
            return render_template("review.html", version=version, alert=None, messages=messages)
        left = drain_view(alert["old_sender"], alert["new_sender"])
        receiver_empty = alert["old_receiver"] == 0 and alert["new_receiver"] == 0
        return render_template(
            "review.html", version=version, alert=alert, messages=messages, counts=counts, position=position,
            next_position=position + 1, drained=left, receiver_empty=receiver_empty,
            open_count=max(counts["alerts"] - counts["decided"], 0))

    @app.route("/review/<ascii_int:prediction_id>/decision", methods=["POST"])
    @needs_login
    def review_decision(prediction_id):
        saved_version, refused = save_decision(prediction_id)
        if refused is not None:
            return refused
        position = parse_position(request.form.get("i")) if len(request.form.getlist("i")) == 1 else 0
        return redirect(url_for("review", version=saved_version, i=position))
