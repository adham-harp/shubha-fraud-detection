"""The Overview page and the sidebar sparkline: the pulse strip of the latest scored transactions plus four counts.

Everything here reads predictions_log through the read-only connection that cannot see the fraud labels, and joins
transactions so that only steps of the console range (metrics.CONSOLE_STEPS) are ever shown: a prediction of a
held-out step never reaches the page. The strip and the sparkline take the newest predictions of one model version;
the counts use the same slice as the queue (one prediction per stored transaction). Results are cached for a few
seconds per database and version behind a lock, so many open tabs do not hammer the database.
"""
import math
import sqlite3
import threading
import time
from contextlib import closing

from flask import render_template

from shubha.console import metrics, queries

CACHE_SECONDS = 3.0
PULSE_BARS = 150
SPARK_BARS = 60
EMPTY_COMMAND = ("python -m shubha.replay_score --db data/console.db --api-url http://127.0.0.1:5000 "
                 "--model-version nb-v3 --steps 1-24")
# geometry of the strip (viewBox units); bars sit on a baseline, an alert gets a cap above its bar
PULSE_WIDTH, PULSE_HEIGHT, PULSE_BASE, PULSE_PLOT, PULSE_MIN, PULSE_CAP = 900.0, 180.0, 170.0, 148.0, 3.0, 6.0
SPARK_WIDTH, SPARK_HEIGHT, SPARK_BASE, SPARK_PLOT, SPARK_MIN = 120.0, 32.0, 30.0, 28.0, 1.5
LOW, MID = 0.25, 0.6        # probability bands of the colour ramp for predictions that raised no alert

_lock = threading.Lock()
_cache = {}

RECENT_SQL = (
    "SELECT p.prediction_id, t.step, p.fraud_probability, p.verdict FROM predictions_log p "
    "JOIN transactions t ON t.transaction_id = p.transaction_id "
    "WHERE p.model_version = ? AND t.step BETWEEN ? AND ? "
    "AND typeof(p.fraud_probability) IN ('real', 'integer') AND p.fraud_probability BETWEEN 0 AND 1 "
    "ORDER BY p.prediction_id DESC LIMIT ?"
)
TOTALS_SQL = (
    "SELECT COUNT(*), COALESCE(SUM(p.verdict = 'FRAUD'), 0), "
    "COALESCE(SUM(p.verdict = 'FRAUD' AND p.analyst_decision IS NOT NULL), 0), "
    "COALESCE(SUM(p.verdict = 'FRAUD' AND p.analyst_decision = 'fraud'), 0), "
    "COALESCE(SUM(p.verdict = 'FRAUD' AND p.analyst_decision = 'legitimate'), 0) "
    "FROM predictions_log p JOIN transactions t ON t.transaction_id = p.transaction_id "
    "WHERE t.step BETWEEN ? AND ? AND " + queries.SLICE_FILTER
)


def clear_cache():
    """Forget every cached answer (called after a decision is saved, and by tests)."""
    with _lock:
        _cache.clear()


def _cached(key, build):
    now = time.monotonic()
    with _lock:
        hit = _cache.get(key)
        if hit is not None and now - hit[0] < CACHE_SECONDS:
            return hit[1]
    value = build()
    with _lock:
        if len(_cache) > 64:
            _cache.clear()
        _cache[key] = (now, value)
    return value


def recent(db_path, version, limit):
    """The newest `limit` predictions of one version in console-range steps, oldest first.

    Each item is (prediction_id, step, probability, is_alert). Only a real number from 0 to 1 is returned.
    """
    first, last = metrics.CONSOLE_STEPS
    with closing(queries.connect(db_path)) as conn:
        found = conn.execute(RECENT_SQL, (version, first, last, limit)).fetchall()
    items = [(int(i), int(step), float(p), verdict == "FRAUD") for i, step, p, verdict in found
             if math.isfinite(float(p))]
    items.reverse()
    return items


def totals(db_path, version):
    """Counts of the slice of one version in console-range steps: scored, alerts, decided, fraud, legitimate."""
    first, last = metrics.CONSOLE_STEPS
    with closing(queries.connect(db_path)) as conn:
        row = conn.execute(TOTALS_SQL, (first, last, version, version)).fetchone()
    scored, alerts, decided, fraud, legitimate = (int(v) for v in row)
    return {"scored": scored, "alerts": alerts, "decided": decided, "fraud": fraud, "legitimate": legitimate}


def _ramp(probability, is_alert):
    if is_alert:
        return "hit"
    return "r0" if probability < LOW else "r1" if probability < MID else "r2"


def _number(value):
    return f"{value:.2f}" if math.isfinite(value) else "0.00"


def strip_bars(items, count, width, base, plot, minimum, cap=0.0):
    """Bars of a right-aligned strip: newest on the right. Every number is finite and formatted for an SVG attribute."""
    pitch = width / count
    bar_width = pitch * 0.72
    bars = []
    for index, (_, _, probability, is_alert) in enumerate(items[-count:]):
        height = max(minimum, probability * plot)
        x = width - (len(items[-count:]) - index) * pitch + (pitch - bar_width) / 2
        bar = {"x": _number(x), "y": _number(base - height), "width": _number(bar_width), "height": _number(height),
               "cls": _ramp(probability, is_alert), "cap": None}
        if is_alert and cap:
            bar["cap"] = {"y": _number(base - height - cap - 1), "height": _number(cap)}
        bars.append(bar)
    return bars


def _build_overview(db_path, version):
    found = totals(db_path, version)
    items = recent(db_path, version, PULSE_BARS)
    shown = items[-PULSE_BARS:]
    view = {"version": version, **found, "items": shown}
    view["bars"] = strip_bars(shown, PULSE_BARS, PULSE_WIDTH, PULSE_BASE, PULSE_PLOT, PULSE_MIN, PULSE_CAP)
    view["shown"] = len(shown)
    view["shown_alerts"] = sum(1 for item in shown if item[3])
    view["first_step"] = min((item[1] for item in shown), default=None)
    view["last_step"] = max((item[1] for item in shown), default=None)
    view["share"] = f"{found['alerts'] / found['scored'] * 100:.1f}%" if found["scored"] else "n/a"
    view["table"] = [{"id": i, "step": step, "percent": f"{p * 100:.1f}%", "alert": is_alert}
                     for i, step, p, is_alert in reversed(shown)]
    return view


def overview_view(db_path, version):
    """Everything the Overview page shows for one version (cached for CACHE_SECONDS)."""
    return _cached((str(db_path), "overview", version), lambda: _build_overview(db_path, version))


def _build_spark(db_path):
    version = queries.latest_version(db_path)
    if not version:
        return None
    items = recent(db_path, version, SPARK_BARS)
    if not items:
        return None
    bars = strip_bars(items, SPARK_BARS, SPARK_WIDTH, SPARK_BASE, SPARK_PLOT, SPARK_MIN)
    return {"bars": bars, "count": len(items), "alerts": sum(1 for item in items if item[3]), "version": version}


def sparkline(db_path):
    """The data of the sidebar sparkline, or None when nothing was scored (or the database cannot be read)."""
    try:
        return _cached((str(db_path), "spark"), lambda: _build_spark(db_path))
    except (sqlite3.Error, OSError, ValueError):
        return None


def register(app, db_path, needs_login, read_version):
    """Add the /overview route (login required) and the sidebar sparkline function for the templates."""
    app.jinja_env.globals["sparkline"] = lambda: sparkline(db_path)

    @app.route("/overview")
    @needs_login
    def overview():
        version = read_version()
        if not version:
            return render_template("overview.html", state="none", command=EMPTY_COMMAND, version=None)
        view = overview_view(db_path, version)
        first, last = metrics.CONSOLE_STEPS
        if view["scored"] == 0 and not view["items"]:
            return render_template("overview.html", state="nothing", version=version, first_step=first,
                                   last_step=last, command=EMPTY_COMMAND)
        return render_template("overview.html", state="ok", version=version, view=view, first_step=first,
                               last_step=last, spark_count=SPARK_BARS)
