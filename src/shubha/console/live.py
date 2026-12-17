"""GET /live.json: the small fixed answer that static/live.js polls so the Overview and the Alerts page move.

The answer has one fixed shape and nothing else:
    {"latest_id": int, "scored": int, "alerts": int, "decided": int,
     "recent": [{"id": int, "tx": int, "step": int, "p": float (3 digits), "alert": bool}, ...]}
- Login is required, the answer is never cached (the app adds Cache-Control: no-store).
- The counts and the list come from overview.live_view(): the same slice rules, the same console-range join
  (queries.CONSOLE_STEPS) and the same 3 second cache as the Overview, so a held-out step or a typed prediction can
  never appear, no label is read, and no id is shown that the pages did not show before.
- recent holds at most overview.PULSE_BARS items, oldest first, the latest prediction of each transaction; with
  ?after=<id> only the items newer than that id.
- Every problem is a fixed JSON sentence: the parameters are never echoed and no exception text is returned.
"""
import re
import sqlite3

from flask import jsonify, request

from shubha.console import overview, queries

MAX_AFTER_DIGITS = 12
AFTER_PATTERN = re.compile(r"[0-9]{1,%d}" % MAX_AFTER_DIGITS, re.ASCII)
BAD_AFTER = "The after value must be 1 to 12 digits."
BAD_VERSION = "The model version is not valid."
BUSY = "The database is busy. Try again in a moment."
EMPTY = {"latest_id": 0, "scored": 0, "alerts": 0, "decided": 0, "recent": []}


def _error(text, status):
    return jsonify({"error": text}), status


def live_answer(db_path, version, after=0):
    """The dict that /live.json returns for one version (see the module text)."""
    if not version:
        return dict(EMPTY, recent=[])
    counts, items = overview.live_view(db_path, version)
    recent = [{"id": prediction_id, "tx": transaction_id, "step": step, "p": overview.shown_probability(probability),
               "alert": bool(is_alert)}
              for prediction_id, step, probability, is_alert, transaction_id in items if prediction_id > after]
    return {"latest_id": max((item[0] for item in items), default=0), "scored": counts["scored"],
            "alerts": counts["alerts"], "decided": counts["decided"], "recent": recent}


def register(app, db_path, needs_login):
    """Add GET /live.json (login required)."""

    @app.route("/live.json")
    @needs_login
    def live():
        version = request.args.get("version")
        if version is not None and not queries.VERSION_PATTERN.fullmatch(version):
            return _error(BAD_VERSION, 400)
        after = request.args.get("after", "0")
        if AFTER_PATTERN.fullmatch(after) is None:
            return _error(BAD_AFTER, 400)
        try:
            if version is None:
                version = queries.newest_version(db_path)      # inside the try: a busy database gives the fixed JSON
            answer = live_answer(db_path, version, int(after))
        except sqlite3.Error:
            return _error(BUSY, 503)
        return jsonify(answer)
