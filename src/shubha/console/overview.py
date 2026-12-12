"""The Overview page and the sidebar sparkline: the pulse strip of the latest scored transactions plus four counts.

Everything here reads predictions_log through the read-only connection that cannot see the fraud labels, and joins
transactions so that only steps of the console range (metrics.CONSOLE_STEPS) are ever shown: a prediction of a
held-out step never reaches the page. The counts use the same slice as the queue (one prediction per stored
transaction, the latest one). The strip and the sparkline follow the same rule: they read the newest FETCH_ROWS
predictions of one version, keep the latest one per transaction and draw the last PULSE_BARS or SPARK_BARS of them, so
the strip and the counts agree after a re-score and no query scans the whole table.
Answers are cached for a few seconds per database and version: one build per key at a time (single flight), a build
that started before clear_cache() is never stored, and the cache holds a bounded number of entries (oldest out first),
so many open tabs, a decision, or a stream of made-up ?version= values cannot cause unbounded work.
"""
import math
import sqlite3
import threading
import time
from collections import OrderedDict
from contextlib import closing
from decimal import ROUND_HALF_UP, Decimal

from flask import abort, render_template, request

from shubha.console import metrics, queries

CACHE_SECONDS = 3.0
MAX_CACHE_ENTRIES = 64
PULSE_BARS = 150
SPARK_BARS = 60
FETCH_ROWS = 600            # newest predictions read for the strip: room for re-scored transactions
EMPTY_COMMAND = ("python -m shubha.replay_score --db data/console.db --api-url http://127.0.0.1:5000 "
                 "--model-version nb-v3 --steps 1-24")
# geometry of the strips (viewBox units); bars sit on a baseline, an alert gets a cap above its bar
PULSE_WIDTH, PULSE_HEIGHT, PULSE_BASE, PULSE_PLOT, PULSE_MIN, PULSE_CAP = 900, 180, 170, 148, 3.0, 6.0
SPARK_WIDTH, SPARK_HEIGHT, SPARK_BASE, SPARK_PLOT, SPARK_MIN = 120, 32, 30, 28, 1.5
EXPORT_COMMAND = ("python -m shubha.export_decisions --db data/console.db --model-version {version} "
                  "--out decisions-{version}.csv")
EXPORT_NOTE = (
    "These decisions are made on rows of the test split (the console range). "
    "If they are used for training, those rows are no longer unseen: use a fresh split, "
    "or keep them out of any later final evaluation.")
LOW, MID = 0.25, 0.6        # probability bands of the colour ramp for predictions that raised no alert


class _Cache:
    """Time-limited answers with one builder per key, a generation counter and a bounded size."""

    def __init__(self):
        self.lock = threading.Lock()
        self.entries = OrderedDict()
        self.flights = {}
        self.generation = 0

    def clear(self):
        with self.lock:
            self.entries.clear()
            self.generation += 1

    def _fresh(self, key):
        hit = self.entries.get(key)
        if hit is not None and time.monotonic() - hit[0] < CACHE_SECONDS:
            return hit
        return None

    def get(self, key, build, keep=None):
        """The cached value for key, or the result of build() (only one thread builds a key at a time).

        keep(value) -> bool decides whether a built value is stored; None stores everything. A value that is not stored
        is still returned, so made-up keys (for example a ?version= that has no rows) never push real entries out.
        """
        with self.lock:
            hit = self._fresh(key)
            if hit is not None:
                return hit[1]
            flight = self.flights.setdefault(key, threading.Lock())
        with flight:
            with self.lock:
                hit = self._fresh(key)
                if hit is not None:
                    return hit[1]
                generation = self.generation
            value = build()
            stamp = time.monotonic()                     # taken after the build: the answer is as old as its end
            with self.lock:
                if generation == self.generation and (keep is None or keep(value)):   # not after clear_cache()
                    self.entries[key] = (stamp, value)
                    self.entries.move_to_end(key)
                    while len(self.entries) > MAX_CACHE_ENTRIES:
                        self.entries.popitem(last=False)
                if self.flights.get(key) is flight:
                    del self.flights[key]
            return value


_cache = _Cache()

# CROSS JOIN fixes the order of the loops: SQLite walks the newest predictions (primary key, newest first) and looks
# each transaction up by its primary key; planned from the transactions side it would read every transaction.
RECENT_SQL = (
    "SELECT p.prediction_id, p.transaction_id, t.step, p.fraud_probability, p.verdict FROM predictions_log p "
    "CROSS JOIN transactions t ON t.transaction_id = p.transaction_id "
    "JOIN transaction_types tt ON tt.type_id = t.type_id "
    "JOIN accounts s ON s.account_id = t.sender_id "
    "JOIN accounts r ON r.account_id = t.receiver_id "
    "WHERE p.model_version = ? AND t.step BETWEEN ? AND ? "
    "ORDER BY p.prediction_id DESC LIMIT ?"
)
TOTALS_SQL = (
    "SELECT COUNT(*), COALESCE(SUM(p.verdict = 'FRAUD'), 0), "
    "COALESCE(SUM(p.verdict = 'FRAUD' AND p.analyst_decision IS NOT NULL), 0), "
    "COALESCE(SUM(p.verdict = 'FRAUD' AND p.analyst_decision = 'fraud'), 0), "
    "COALESCE(SUM(p.verdict = 'FRAUD' AND p.analyst_decision = 'legitimate'), 0) "
    "FROM predictions_log p " + queries.SLICE_JOINS +
    "WHERE t.step BETWEEN ? AND ? AND " + queries.SLICE_FILTER
)


def clear_cache():
    """Forget every cached answer and stop builds that are running from storing theirs (after a decision, in tests)."""
    _cache.clear()


def cached(key, build, keep=None):
    """The cached answer for key (same 3 s cache, single flight and bound as the Overview), for other pages."""
    return _cache.get(key, build, keep=keep)


def _usable(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1


def recent(db_path, version, limit):
    """The newest `limit` scored transactions of one version in console-range steps, oldest first.

    One item per transaction (its latest prediction of this version, like the counts), as
    (prediction_id, step, probability, is_alert, transaction_id). A latest prediction whose probability is not a number
    from 0 to 1 is left out. Only the newest FETCH_ROWS predictions are read.
    """
    first, last = metrics.CONSOLE_STEPS
    with closing(queries.connect(db_path)) as conn:
        if not queries.version_known(conn, version):
            return []
        found = conn.execute(RECENT_SQL, (version, first, last, FETCH_ROWS)).fetchall()
    seen, items = set(), []
    for prediction_id, transaction_id, step, probability, verdict in found:      # newest first
        if transaction_id in seen:
            continue
        seen.add(transaction_id)
        if _usable(probability):
            items.append((int(prediction_id), int(step), float(probability), verdict == "FRAUD", int(transaction_id)))
        if len(items) == limit:
            break
    items.reverse()
    return items


def totals(db_path, version, conn=None):
    """Counts of the slice of one version in console-range steps: scored, alerts, decided, fraud, legitimate.

    Pass conn (a queries.connect connection) to read inside the caller's snapshot; otherwise one is opened.
    A version without any prediction is answered with zeros after a cheap check, without the join."""
    if conn is None:
        with closing(queries.connect(db_path)) as own:
            return _totals_on(own, version)
    return _totals_on(conn, version)


def _totals_on(conn, version):
    first, last = metrics.CONSOLE_STEPS
    if not queries.version_known(conn, version):
        return {"scored": 0, "alerts": 0, "decided": 0, "fraud": 0, "legitimate": 0}
    row = conn.execute(TOTALS_SQL, (first, last, version, version)).fetchone()
    scored, alerts, decided, fraud, legitimate = (int(v) for v in row)
    return {"scored": scored, "alerts": alerts, "decided": decided, "fraud": fraud, "legitimate": legitimate}


def live_view(db_path, version):
    """(counts, recent items) for GET /live.json, one build per CACHE_SECONDS like the Overview figures.

    counts is totals(); items are recent() of PULSE_BARS: (prediction_id, step, probability, is_alert, transaction_id),
    oldest first. An answer that found no scored row at all is not kept (see _Cache.get(keep=...)).
    """
    return _cache.get((str(db_path), "live", version),
                      lambda: (totals(db_path, version), recent(db_path, version, PULSE_BARS)),
                      keep=lambda value: value[0]["scored"] > 0 or bool(value[1]))


def shown_probability(probability):
    """The probability as the page and /live.json show it: three digits. live.js gets this very value, so the bar
    height, the colour band and the table percentage are worked out from the same number in both places."""
    return round(float(probability), 3)


def one_decimal(value):
    """A non-negative number with one decimal, rounding a tie up like JavaScript's toFixed(1) (Python's own format
    rounds an exact tie to even: 6.25 would give 6.2 here and 6.3 in live.js)."""
    return str(Decimal(value).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _ramp(probability, is_alert):
    if is_alert:
        return "hit"
    return "r0" if probability < LOW else "r1" if probability < MID else "r2"


def _number(value):
    return f"{value:.2f}" if math.isfinite(value) else "0.00"


def strip_bars(items, count, width, base, plot, minimum, cap=0.0):
    """Bars of a right-aligned strip: newest on the right. Every number is finite and formatted for an SVG attribute."""
    items = items[-count:]
    pitch = width / count
    bar_width = pitch * 0.72
    bars = []
    for index, (_, _, probability, is_alert, _tx) in enumerate(items):
        probability = shown_probability(probability)
        height = max(minimum, probability * plot)
        x = width - (len(items) - index) * pitch + (pitch - bar_width) / 2
        bar = {"x": _number(x), "y": _number(base - height), "width": _number(bar_width), "height": _number(height),
               "cls": _ramp(probability, is_alert), "cap": None}
        if is_alert and cap:
            bar["cap"] = {"y": _number(base - height - cap - 1), "height": _number(cap)}
        bars.append(bar)
    return bars


def _build_overview(db_path, version):
    found = totals(db_path, version)
    shown = recent(db_path, version, PULSE_BARS)
    view = {"version": version, **found, "items": shown}
    view["bars"] = strip_bars(shown, PULSE_BARS, PULSE_WIDTH, PULSE_BASE, PULSE_PLOT, PULSE_MIN, PULSE_CAP)
    view["box"] = {"width": PULSE_WIDTH, "height": PULSE_HEIGHT, "base": PULSE_BASE,
                   "top": PULSE_BASE - PULSE_PLOT, "middle": PULSE_BASE - PULSE_PLOT // 2}
    view["shown"] = len(shown)
    view["shown_alerts"] = sum(1 for item in shown if item[3])
    view["first_step"] = min((item[1] for item in shown), default=None)
    view["last_step"] = max((item[1] for item in shown), default=None)
    view["export_note"] = EXPORT_NOTE
    view["export_command"] = EXPORT_COMMAND.format(version=version)      # the version matched VERSION_PATTERN
    view["share"] = one_decimal(found["alerts"] / found["scored"] * 100) + "%" if found["scored"] else "n/a"
    view["table"] = [{"position": len(shown) - index, "step": step,
                      "percent": one_decimal(shown_probability(p) * 100) + "%", "alert": is_alert}
                     for index, (_, step, p, is_alert, _tx) in enumerate(reversed(shown))]
    return view


def overview_view(db_path, version):
    """Everything the Overview page shows for one version (cached for CACHE_SECONDS)."""
    return _cache.get((str(db_path), "overview", version), lambda: _build_overview(db_path, version),
                      keep=lambda value: value["scored"] > 0 or bool(value["items"]))


def _build_spark(db_path, version):
    items = recent(db_path, version, SPARK_BARS)
    if not items:
        return None
    bars = strip_bars(items, SPARK_BARS, SPARK_WIDTH, SPARK_BASE, SPARK_PLOT, SPARK_MIN)
    return {"bars": bars, "count": len(items), "alerts": sum(1 for item in items if item[3]),
            "box": {"width": SPARK_WIDTH, "height": SPARK_HEIGHT, "base": SPARK_BASE + 0.5}}


def sparkline(db_path, version=None):
    """The data of the sidebar sparkline for a version (default: the newest), or None when nothing can be drawn.

    None also when the database cannot be read, or when the version has only held-out or typed predictions.
    """
    try:
        version = version or queries.newest_version(db_path)
        if not version:
            return None
        return _cache.get((str(db_path), "spark", version), lambda: _build_spark(db_path, version),
                          keep=lambda value: value is not None)
    except (sqlite3.Error, OSError, ValueError):
        return None


def _page_version():
    """The version of the page being drawn: a valid ?version=, else None (the default is chosen by the callers)."""
    value = request.args.get("version")
    return value if value is not None and queries.VERSION_PATTERN.fullmatch(value) else None


def register(app, db_path, needs_login):
    """Add the /overview route (login required) and the sidebar sparkline function for the templates."""
    app.jinja_env.globals["sparkline"] = lambda: sparkline(db_path, _page_version())

    @app.route("/overview")
    @needs_login
    def overview():
        version = request.args.get("version")
        if version is None:
            version = queries.newest_version(db_path)
        elif not queries.VERSION_PATTERN.fullmatch(version):
            abort(400)
        if not version:
            return render_template("overview.html", state="none", command=EMPTY_COMMAND, version=None)
        view = overview_view(db_path, version)
        first, last = metrics.CONSOLE_STEPS
        if view["scored"] == 0 and not view["items"]:
            return render_template("overview.html", state="nothing", version=version, first_step=first,
                                   last_step=last, command=EMPTY_COMMAND)
        return render_template("overview.html", state="ok", version=version, view=view, first_step=first,
                               last_step=last)
