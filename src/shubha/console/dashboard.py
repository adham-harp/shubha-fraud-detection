"""The Performance page (FR6, route /dashboard): an analysis page of five charts drawn on the server as inline SVG,
each with a table of the same numbers. In page order:

a. The workload funnel: scored, alerts, decided, confirmed fraud (analyst decisions; performance.py).
b. Precision, recall and F1 of "never fraud", "rules only" and the nb-v3 model as grouped horizontal bars, read from
   the experiment log (results.py). Nothing is recomputed here.
c. Scored transactions and alerts per step, two aligned small multiples (performance.py).
d. Fraud rate by transaction type with 95% Wilson intervals, a dot-and-whisker chart (label counts from metrics.py:
   the only code that reads labels).
e. A histogram of the logged fraud probabilities of one model version (queries.py: a connection that cannot read the
   labels; the bins are counted in SQL).

The database charts count only the console range (steps 1 to 250). There is no script on the page and no style
attribute: the shapes are plain SVG elements whose numbers are worked out here and are always finite.
"""
import math
from contextlib import closing

from flask import abort, current_app, render_template, request

from shubha.console import metrics, performance, queries, real_results, results
from shubha.console.charts import nice_count_max, nice_rate_max, num, percent, short, unit

_Z95 = 1.959963984540054  # the 97.5th percentile of the normal curve; the console does not import scipy


def wilson_interval(successes, rows):
    """The 95% Wilson interval of a proportion. It matches shubha.stats.wilson_interval (a test compares the two)."""
    p = successes / rows
    den = 1 + _Z95 * _Z95 / rows
    centre = (p + _Z95 * _Z95 / (2 * rows)) / den
    spread = _Z95 / den * math.sqrt(p * (1 - p) / rows + _Z95 * _Z95 / (4 * rows * rows))
    return max(0.0, centre - spread), min(1.0, centre + spread)


# chart d (dot and whisker)
RATE_LEFT, RATE_WIDTH, RATE_ROW, RATE_TOP, RATE_VIEW_W = 140, 320, 40, 12, 640
# chart e (histogram)
HIST_LEFT, HIST_WIDTH, HIST_TOP, HIST_HEIGHT, HIST_VIEW_W = 56, 560, 34, 200, 640
OUTER_LOW_BINS = 6        # bins 0 to 5: a probability below 0.30; with the top bin (0.95 and above) they are "the ends"
# chart b (grouped horizontal bars)
SYS_LEFT, SYS_WIDTH, SYS_ROW, SYS_BAR, SYS_HEAD, SYS_TOP, SYS_VIEW_W = 150, 380, 26, 16, 26, 6, 640
SYSTEM_CLASSES = {"never": "s3", "rules": "s2", "nb": "s1"}
METRIC_NAMES = (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"))
_n, _unit, _percent, _short = num, unit, percent, short
_nice_rate_max, _nice_count_max = nice_rate_max, nice_count_max


def _tick(ratio):
    return f"{ratio * 100:.3g}%"


def rate_chart(found):
    """The numbers and shapes of chart d from metrics.type_counts. Types with no row are not in the input."""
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
            "cx": _n(x(s["rate"])), "cy": _n(y + 19), "width": _n(x(s["rate"]) - RATE_LEFT), "mid": _n(y + 19),
            "lo": _n(x(s["low"])), "hi": _n(x(s["high"])), "cap_top": _n(y + 13), "cap_bottom": _n(y + 25),
            "value": f"{_percent(s['rate'])} ({s['fraud']} of {s['rows']})",
            "rate": _percent(s["rate"]), "interval": f"{_percent(s['low'])} to {_percent(s['high'])}",
            "rate_value": s["rate"], "rows": s["rows"], "fraud": s["fraud"]})
    axis_y = RATE_TOP + len(stats) * RATE_ROW
    ticks = [{"x": _n(RATE_LEFT + i * RATE_WIDTH / 4), "text": _tick(axis_max * i / 4)} for i in range(5)]
    return {"bars": bars, "ticks": ticks, "axis_y": _n(axis_y), "label_y": _n(axis_y + 18), "title_y": _n(axis_y + 38),
            "height": _n(axis_y + 46), "width": RATE_VIEW_W, "plot_right": _n(RATE_LEFT + RATE_WIDTH),
            "value_x": _n(RATE_LEFT + RATE_WIDTH + 12), "left": RATE_LEFT, "more": found["more"],
            "empty": not stats, "rows": sum(s["rows"] for s in stats), "fraud": sum(s["fraud"] for s in stats)}


def rate_finding(chart):
    """One sentence about the highest fraud rate, from the chart's own numbers (None when there is nothing)."""
    if chart is None or chart["empty"]:
        return None
    top = max(chart["bars"], key=lambda b: b["rate_value"])
    none = sum(1 for b in chart["bars"] if b["fraud"] == 0)
    return (f"{top['name']} has the highest fraud rate, {top['rate']} (95% interval {top['interval']}); "
            f"{none} of the {len(chart['bars'])} types scored have no fraud case at all.")


def histogram_chart(counts):
    """The numbers and shapes of chart e from queries.probability_histogram (a list of counts per bin)."""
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
    total = sum(counts)
    ends = sum(counts[:OUTER_LOW_BINS]) + (counts[-1] if bins else 0)
    return {"bars": bars, "rows": rows, "total": total, "x_ticks": x_ticks, "y_ticks": y_ticks,
            "peak": peak_label,
            "bottom": _n(bottom), "label_y": _n(bottom + 18), "title_y": _n(bottom + 38), "height": _n(bottom + 46),
            "width": HIST_VIEW_W, "left": HIST_LEFT, "right": _n(HIST_LEFT + HIST_WIDTH),
            "mid_x": _n(HIST_LEFT + HIST_WIDTH / 2),
            "ends": ends, "ends_share": _percent(ends / total, 1) if total else "n/a", "between": total - ends,
            "binary": total > 0 and (total - ends) * 10 <= total,
            "between_share": _percent((total - ends) / total, 1) if total else "n/a",
            "empty": total == 0}


def systems_chart(view):
    """Shapes and table rows of chart b from one results.load_final_results view (grouped horizontal bars)."""
    systems = view["systems"]
    group_height = SYS_HEAD + len(systems) * SYS_ROW + 10
    groups, table = [], []
    axis_y = SYS_TOP + len(METRIC_NAMES) * group_height
    for g, (key, label) in enumerate(METRIC_NAMES):
        top = SYS_TOP + g * group_height
        bars = []
        for k, system in enumerate(systems):
            value = system[key]
            y = top + SYS_HEAD + k * SYS_ROW
            width = _unit(value) * SYS_WIDTH if value is not None else 0.0
            bars.append({"cls": SYSTEM_CLASSES[system["key"]], "y": _n(y), "width": _n(width), "height": SYS_BAR,
                         "name": system["name"], "name_y": _n(y + SYS_BAR - 3), "text_x": _n(SYS_LEFT + width + 6),
                         "text": _percent(value, 1), "draw": value is not None and width > 0})
        groups.append({"label": label, "y": _n(top + 14), "bars": bars})
    for system in systems:
        table.append({"name": system["name"], "cls": SYSTEM_CLASSES[system["key"]],
                      "cells": [_percent(system[key], 1) for key, _ in METRIC_NAMES]})
    ticks = [{"x": _n(SYS_LEFT + f * SYS_WIDTH), "text": f"{int(f * 100)}%"} for f in (0, 0.25, 0.5, 0.75, 1)]
    return {"groups": groups, "table": table, "ticks": ticks, "axis_y": _n(axis_y), "label_y": _n(axis_y + 18),
            "height": _n(axis_y + 28), "width": SYS_VIEW_W, "left": SYS_LEFT, "plot_right": _n(SYS_LEFT + SYS_WIDTH),
            "label_x": SYS_LEFT - 8, "range": view["range"], "positives": view["positives"],
            "legend": systems, "names": [s["name"] for s in systems]}


def systems_finding(chart):
    """One sentence with the logged precision and recall of the rules and the model (numbers only from the log)."""
    if chart is None:
        return None
    rules, nb = chart["table"][1]["cells"], chart["table"][2]["cells"]
    return (f"Rules only: precision {rules[0]}, recall {rules[1]}. {results.MODEL_LABEL}: precision {nb[0]}, "
            f"recall {nb[1]}. A system that never raises an alert finds none of the {chart['positives']} fraud cases.")


def _version_is_known(db_path, version):
    """True when the model version has at least one prediction (one cheap query, no join)."""
    with closing(queries.connect(db_path)) as conn:
        return queries.version_known(conn, version)


def register(app, db_path, needs_login, read_version, runs_log):
    """Add GET /dashboard. runs_log is the experiment log file (it may be missing)."""
    @app.route("/dashboard")
    @needs_login
    def dashboard():
        if len(request.args.getlist("version")) > 1:
            abort(400)
        version = read_version()
        rates = hist = funnel = timeline = totals = None
        if version:
            if _version_is_known(db_path, version):
                rates = rate_chart(metrics.type_counts(db_path, version))
                hist = histogram_chart(queries.probability_histogram(db_path, version, *metrics.CONSOLE_STEPS))
            else:                      # a made-up ?version=: the same empty answers, without the heavy queries
                rates = rate_chart({"types": [], "more": False})
                hist = histogram_chart([0] * queries.HISTOGRAM_BINS)
            view = performance.performance_view(db_path, version)
            totals = view["totals"]
            funnel = performance.funnel_chart(totals) if totals["scored"] else None
            timeline = performance.timeline_chart(view["steps"])
        found = results.load_final_results(runs_log)
        final = systems_chart(found["main"]) if found else None
        other = systems_chart(found["all"]) if found and found["all"] else None
        return render_template(
            "dashboard.html", version=version, rates=rates, hist=hist, final=final, other=other, funnel=funnel,
            timeline=timeline, lead=performance.lead_sentence(version, totals, found["main"] if found else None,
                                           demo=bool(current_app.jinja_env.globals.get("demo_mode"))),
            time_finding=performance.timeline_finding(timeline) if timeline else None,
            rate_finding=rate_finding(rates), final_finding=systems_finding(final),
            date=found["date"] if found else None, model_label=results.MODEL_LABEL,
            real=real_results.load_real_results(runs_log), real_not_run=real_results.NOT_RUN,
            real_several=real_results.SEVERAL,
            first_step=metrics.CONSOLE_STEPS[0], last_step=metrics.CONSOLE_STEPS[1])
