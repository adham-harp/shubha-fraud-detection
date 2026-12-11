"""The dashboard page (FR6): three charts drawn on the server as inline SVG, each with a table of the same numbers.

1. Fraud rate by transaction type, with 95% Wilson intervals (label counts from metrics.py: the only code that
   reads labels).
2. A histogram of the logged fraud probabilities of one model version (queries.py: a connection that cannot read
   the labels; the bins are counted in SQL).
3. Precision, recall and F1 of "never fraud", "rules only" and the nb-v3 model, read from the experiment log
   (results.py). Nothing is recomputed here.

Both database charts count only the console range (steps 1 to 250). There is no script on the page and no style
attribute: the shapes are plain SVG elements whose numbers are worked out here and are always finite.
"""
import math

from flask import abort, render_template, request

from shubha.console import metrics, queries, results

_Z95 = 1.959963984540054  # the 97.5th percentile of the normal curve; the console does not import scipy


def wilson_interval(successes, rows):
    """The 95% Wilson interval of a proportion. It matches shubha.stats.wilson_interval (a test compares the two)."""
    p = successes / rows
    den = 1 + _Z95 * _Z95 / rows
    centre = (p + _Z95 * _Z95 / (2 * rows)) / den
    spread = _Z95 / den * math.sqrt(p * (1 - p) / rows + _Z95 * _Z95 / (4 * rows * rows))
    return max(0.0, centre - spread), min(1.0, centre + spread)


MAX_LABEL_CHARS = 24
NICE_RATES = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)

# chart 1 (horizontal bars with an interval)
RATE_LEFT, RATE_WIDTH, RATE_ROW, RATE_TOP, RATE_VIEW_W = 140, 380, 40, 12, 700
# chart 2 (histogram) and chart 3 (grouped bars)
HIST_LEFT, HIST_WIDTH, HIST_TOP, HIST_HEIGHT, HIST_VIEW_W = 56, 560, 34, 200, 640
GROUP_BAR, GROUP_STEP, GROUP_PAD = 50, 56, 14
SYSTEM_CLASSES = {"never": "s3", "rules": "s2", "nb": "s1"}
METRIC_NAMES = (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"))


def _n(value):
    """A number for an SVG attribute: finite, one decimal."""
    return f"{value:.1f}" if isinstance(value, (int, float)) and math.isfinite(value) else "0.0"


def _percent(ratio, digits=2):
    return "n/a" if ratio is None else f"{ratio * 100:.{digits}f}%"


def _tick(ratio):
    return f"{ratio * 100:.3g}%"


def _unit(value):
    """A rate that is drawn: clamped to 0..1, never NaN."""
    return min(1.0, max(0.0, value)) if isinstance(value, (int, float)) and math.isfinite(value) else 0.0


def _short(text):
    return text if len(text) <= MAX_LABEL_CHARS else text[:MAX_LABEL_CHARS - 3] + "..."


def _nice_rate_max(top):
    return next((v for v in NICE_RATES if v >= top), 1.0)


def _nice_count_max(top):
    """The smallest 1, 2, 5 times a power of ten that is at least top (and at least 1)."""
    top = max(1, top)
    base = 10 ** (len(str(top)) - 1)
    return next(m * base for m in (1, 2, 5, 10) if m * base >= top)


def rate_chart(found):
    """The numbers and shapes of chart 1 from metrics.type_counts. Types with no row are not in the input."""
    types = [t for t in found["types"] if t["rows"] > 0]
    stats = []
    for t in types:
        low, high = wilson_interval(t["fraud"], t["rows"])
        stats.append({"type": t["type"], "rows": t["rows"], "fraud": t["fraud"], "rate": _unit(t["fraud"] / t["rows"]),
                      "low": _unit(low), "high": _unit(high)})
    axis_max = _nice_rate_max(max((s["high"] for s in stats), default=0.0))

    def x(value):
        return RATE_LEFT + _unit(value / axis_max) * RATE_WIDTH

    bars = []
    for i, s in enumerate(stats):
        y = RATE_TOP + i * RATE_ROW
        bars.append({
            "label": _short(s["type"]), "name": s["type"], "label_y": _n(y + 24), "y": _n(y + 10),
            "width": _n(x(s["rate"]) - RATE_LEFT), "mid": _n(y + 19), "lo": _n(x(s["low"])), "hi": _n(x(s["high"])),
            "cap_top": _n(y + 13), "cap_bottom": _n(y + 25),
            "value": f"{_percent(s['rate'])} ({s['fraud']} of {s['rows']})",
            "rate": _percent(s["rate"]), "interval": f"{_percent(s['low'])} to {_percent(s['high'])}",
            "rows": s["rows"], "fraud": s["fraud"]})
    axis_y = RATE_TOP + len(stats) * RATE_ROW
    ticks = [{"x": _n(RATE_LEFT + i * RATE_WIDTH / 4), "text": _tick(axis_max * i / 4)} for i in range(5)]
    return {"bars": bars, "ticks": ticks, "axis_y": _n(axis_y), "label_y": _n(axis_y + 18), "title_y": _n(axis_y + 38),
            "height": _n(axis_y + 46), "width": RATE_VIEW_W, "plot_right": _n(RATE_LEFT + RATE_WIDTH),
            "value_x": _n(RATE_LEFT + RATE_WIDTH + 12), "left": RATE_LEFT, "more": found["more"],
            "empty": not stats, "rows": sum(s["rows"] for s in stats), "fraud": sum(s["fraud"] for s in stats)}


def histogram_chart(counts):
    """The numbers and shapes of chart 2 from queries.probability_histogram (a list of counts per bin)."""
    bins = len(counts)
    bottom = HIST_TOP + HIST_HEIGHT
    width = HIST_WIDTH / bins
    top_count = max(counts, default=0)
    axis_max = _nice_count_max(top_count)
    bars, rows = [], []
    for i, count in enumerate(counts):
        height = count / axis_max * HIST_HEIGHT
        if count > 0:
            height = max(height, 2.0)               # a thin bar must stay visible; the table has the exact number
        left, right = i / bins, (i + 1) / bins
        bars.append({"x": _n(HIST_LEFT + i * width + 1), "y": _n(bottom - height), "width": _n(width - 2),
                     "height": _n(height), "count": count})
        rows.append({"range": f"{left:.2f} to {right:.2f}" + (" (including 1.00)" if i == bins - 1 else ""),
                     "count": count})
    peak = counts.index(top_count) if top_count else None
    peak_label = None
    if peak is not None:
        peak_label = {"x": _n(HIST_LEFT + (peak + 0.5) * width), "y": _n(float(bars[peak]["y"]) - 5),
                      "text": f"{top_count}"}
    x_ticks = [{"x": _n(HIST_LEFT + j * HIST_WIDTH / 10), "text": f"{j / 10:.1f}"} for j in range(11)]
    y_ticks = [{"y": _n(bottom - frac * HIST_HEIGHT), "text": f"{axis_max * frac:g}"}
               for frac in (0, 0.5, 1) if frac != 0.5 or axis_max % 2 == 0]
    return {"bars": bars, "rows": rows, "total": sum(counts), "x_ticks": x_ticks, "y_ticks": y_ticks,
            "peak": peak_label,
            "bottom": _n(bottom), "label_y": _n(bottom + 18), "title_y": _n(bottom + 38), "height": _n(bottom + 46),
            "width": HIST_VIEW_W, "left": HIST_LEFT, "right": _n(HIST_LEFT + HIST_WIDTH),
            "mid_x": _n(HIST_LEFT + HIST_WIDTH / 2),
            "empty": sum(counts) == 0}


def systems_chart(view):
    """Shapes and table rows of chart 3 from one results.load_final_results view."""
    bottom = HIST_TOP + HIST_HEIGHT
    group_width = HIST_WIDTH / len(METRIC_NAMES)
    groups, table = [], []
    for g, (key, label) in enumerate(METRIC_NAMES):
        bars = []
        for k, system in enumerate(view["systems"]):
            value = system[key]
            x = HIST_LEFT + g * group_width + GROUP_PAD + k * GROUP_STEP
            height = _unit(value) * HIST_HEIGHT if value is not None else 0.0
            bars.append({"cls": SYSTEM_CLASSES[system["key"]], "x": _n(x), "y": _n(bottom - height), "width": GROUP_BAR,
                         "height": _n(height), "text_x": _n(x + GROUP_BAR / 2), "text_y": _n(bottom - height - 5),
                         "text": _percent(value, 1), "draw": value is not None and height > 0, "name": system["name"]})
        groups.append({"label": label, "x": _n(HIST_LEFT + (g + 0.5) * group_width), "bars": bars})
    for system in view["systems"]:
        table.append({"name": system["name"], "cls": SYSTEM_CLASSES[system["key"]],
                      "cells": [_percent(system[key], 1) for key, _ in METRIC_NAMES]})
    ticks = [{"y": _n(bottom - f * HIST_HEIGHT), "text": f"{int(f * 100)}%"} for f in (0, 0.25, 0.5, 0.75, 1)]
    return {"groups": groups, "table": table, "ticks": ticks, "bottom": _n(bottom), "label_y": _n(bottom + 20),
            "height": _n(bottom + 32), "width": HIST_VIEW_W, "left": HIST_LEFT, "right": _n(HIST_LEFT + HIST_WIDTH),
            "range": view["range"], "positives": view["positives"], "legend": view["systems"],
            "names": [s["name"] for s in view["systems"]]}


def register(app, db_path, needs_login, read_version, runs_log):
    """Add GET /dashboard. runs_log is the experiment log file (it may be missing)."""
    @app.route("/dashboard")
    @needs_login
    def dashboard():
        if len(request.args.getlist("version")) > 1:
            abort(400)
        version = read_version()
        rates = hist = None
        if version:
            rates = rate_chart(metrics.type_counts(db_path, version))
            hist = histogram_chart(queries.probability_histogram(db_path, version, *metrics.CONSOLE_STEPS))
        found = results.load_final_results(runs_log)
        final = systems_chart(found["main"]) if found else None
        other = systems_chart(found["all"]) if found and found["all"] else None
        return render_template(
            "dashboard.html", version=version, rates=rates, hist=hist, final=final, other=other,
            date=found["date"] if found else None, model_label=results.MODEL_LABEL,
            first_step=metrics.CONSOLE_STEPS[0], last_step=metrics.CONSOLE_STEPS[1])
