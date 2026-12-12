"""The Performance page's workload funnel and its alerts-over-time chart (FR6), plus the lead sentence.

Both read predictions_log through the connection that cannot see the fraud labels (queries.py) and join transactions,
so only steps of the console range (metrics.CONSOLE_STEPS) are ever counted: a prediction of a held-out step never
reaches a chart or a table. The funnel counts ANALYST DECISIONS (predictions_log.analyst_decision), never labels.
The answers are cached for a few seconds per database and version, like the Overview (overview.cached).
Every number put into an SVG attribute is finite; the ratios are worked out here from the counts and shown with
their digits.
"""
from contextlib import closing

from shubha.console import metrics, overview, queries, results
from shubha.console.charts import count_text, nice_count_max, num, percent, unit

STEP_SQL = (
    "SELECT t.step, COUNT(*), COALESCE(SUM(p.verdict = 'FRAUD'), 0) FROM predictions_log p "
    "JOIN transactions t ON t.transaction_id = p.transaction_id "
    "WHERE t.step BETWEEN ? AND ? AND " + queries.SLICE_FILTER + " GROUP BY t.step ORDER BY t.step LIMIT ?"
)
MAX_STEP_ROWS = metrics.CONSOLE_STEPS[1] - metrics.CONSOLE_STEPS[0] + 1

# the funnel (viewBox units): label column, bar area, count and ratio column
FUN_VIEW_W, FUN_LABEL_X, FUN_LEFT, FUN_WIDTH = 640, 130, 140, 320
FUN_ROW, FUN_BAR, FUN_TOP, FUN_VALUE_X = 48, 24, 8, 476
FUNNEL = (
    # key, short label, long label, previous step, class of the bar (one colour per meaning)
    ("scored", "Scored", "Transactions scored", None, "neutral"),
    ("alerts", "Alerts", "Alerts raised", "scored", "alerty"),
    ("decided", "Decided", "Alerts decided by an analyst", "alerts", "human"),
    ("fraud", "Confirmed fraud", "Decisions that confirmed fraud", "decided", "alerty"),
)

# alerts over time: two aligned panels that share the step axis
TL_VIEW_W, TL_LEFT, TL_PLOT, TL_MAX_PITCH, TL_PANEL_H = 640, 56, 560, 28.0, 80
TL_PANELS = (("scored", "Scored transactions per step", "neutral", 30), ("alerts", "Alerts per step", "alerty", 164))
TL_TICKS = 5
TL_NOTE_MIN_X = TL_LEFT + 460      # a panel's right-aligned note never starts under its title, however few steps


def step_counts(db_path, version, conn=None):
    """[(step, scored, alerts)] of one version in console-range steps, oldest step first.

    One prediction per transaction (its latest), like the counts of the Overview. Pass conn to read inside the
    caller's snapshot. A version without any prediction gives [] after a cheap check, without the join."""
    if conn is None:
        with closing(queries.connect(db_path)) as own:
            return step_counts(db_path, version, own)
    first, last = metrics.CONSOLE_STEPS
    if not queries.version_known(conn, version):
        return []
    found = conn.execute(STEP_SQL, (first, last, version, version, MAX_STEP_ROWS + 1)).fetchall()
    rows = {}
    for step, scored, alerts in found:
        try:
            key = int(step)
        except (TypeError, ValueError, OverflowError):
            continue
        old = rows.get(key, (0, 0))
        rows[key] = (old[0] + int(scored), old[1] + int(alerts))
    return [(step, scored, min(alerts, scored)) for step, (scored, alerts) in sorted(rows.items())]


def performance_view(db_path, version):
    """{"totals": overview.totals(), "steps": step_counts()} for one version, cached for a few seconds."""
    def build():
        with closing(queries.connect(db_path)) as conn:
            conn.execute("BEGIN")                      # one snapshot: the funnel and the per-step table always agree
            return {"totals": overview.totals(db_path, version, conn), "steps": step_counts(db_path, version, conn)}
    return overview.cached((str(db_path), "performance", version), build, keep=lambda v: v["totals"]["scored"] > 0)


def _whole(value):
    """A count that can be drawn: a whole number of zero or more; anything else counts as zero."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def funnel_chart(totals):
    """Rows, shapes and ratios of the workload funnel from overview.totals(). Ratios come from the counts."""
    totals = {key: _whole(totals.get(key)) for key, *_ in FUNNEL}
    scored = totals["scored"]
    rows = []
    for index, (key, label, long_label, previous, cls) in enumerate(FUNNEL):
        count = totals[key]
        of_previous = count / totals[previous] if previous and totals[previous] else None
        of_scored = count / scored if scored else None
        width = unit(of_scored) * FUN_WIDTH
        if count > 0:
            width = max(width, 2.0)                  # a thin bar stays visible; the number is written next to it
        top = FUN_TOP + index * FUN_ROW
        if previous is None:
            ratio = "the whole slice"
        elif of_previous is None:
            ratio = f"n/a (no {previous})"
        else:
            ratio = f"{percent(of_previous, 1)} of {previous}"
        rows.append({
            "key": key, "label": label, "long": long_label, "cls": cls, "count": count, "count_text": count_text(count),
            "of_previous": percent(of_previous, 1) if previous else "n/a", "of_scored": percent(of_scored, 1),
            "ratio": ratio, "y": num(top + (FUN_ROW - FUN_BAR) / 2 - 4), "width": num(width), "height": FUN_BAR,
            "label_y": num(top + FUN_ROW / 2), "count_y": num(top + FUN_ROW / 2 - 2),
            "ratio_y": num(top + FUN_ROW / 2 + 14)})
    height = FUN_TOP + len(rows) * FUN_ROW + 4
    return {"rows": rows, "width": FUN_VIEW_W, "height": height, "label_x": FUN_LABEL_X, "left": FUN_LEFT,
            "value_x": FUN_VALUE_X, "base_y": height - 4,
            "summary": "; ".join(f"{r['long']} {r['count_text']} ({r['ratio']})" for r in rows)}


def _x_ticks(first, last, pitch, count):
    """Up to TL_TICKS step numbers, evenly spread over first..last, with their x positions."""
    spread = (last - first) / (TL_TICKS - 1)
    steps = sorted({round(first + spread * i) for i in range(TL_TICKS)}) if last > first else [first]
    return [{"x": num(TL_LEFT + (s - first + 0.5) * pitch), "text": str(s)} for s in steps if first <= s <= last]


def _clean_rows(rows):
    """The usable (step, scored, alerts) rows, oldest step first: whole numbers, at least one scored, alerts not above
    scored, and only steps of the console range (a step of the held-out range is never drawn, whatever is passed)."""
    first, last = metrics.CONSOLE_STEPS
    merged = {}
    for row in rows:
        try:
            step, scored, alerts = row
        except (TypeError, ValueError):
            continue
        if all(isinstance(v, int) and not isinstance(v, bool) for v in (step, scored, alerts)) \
                and first <= step <= last and scored > 0 and 0 <= alerts <= scored:
            old = merged.get(step, (0, 0))
            merged[step] = (old[0] + scored, old[1] + alerts)
    return [(step, scored, min(alerts, scored)) for step, (scored, alerts) in sorted(merged.items())]


def timeline_chart(rows):
    """Two aligned small multiples (scored and alerts per step) from step_counts(), or {"empty": True}."""
    rows = _clean_rows(rows)
    if not rows:
        return {"empty": True}
    first, last = rows[0][0], rows[-1][0]
    count = last - first + 1
    pitch = min(TL_PLOT / count, TL_MAX_PITCH)
    panels = []
    for key, title, cls, top in TL_PANELS:
        column = 1 if key == "scored" else 2
        values = {r[0]: r[column] for r in rows}
        peak = max(values.values())
        axis_max = nice_count_max(peak)
        bottom = top + TL_PANEL_H
        bars = []
        for step in sorted(values):
            value = values[step]
            if value <= 0:
                continue
            height = max(value / axis_max * TL_PANEL_H, 2.0)
            bars.append({"x": num(TL_LEFT + (step - first) * pitch + pitch * 0.1), "y": num(bottom - height),
                         "width": num(max(pitch * 0.8, 1.0)), "height": num(height)})
        busiest = min(s for s, v in values.items() if v == peak)
        panels.append({
            "key": key, "title": title, "cls": cls, "title_y": num(top - 12), "top": num(top), "bottom": num(bottom),
            "bars": bars, "peak": peak, "peak_step": busiest, "axis_max": axis_max,
            "note": f"most: {count_text(peak)} (step {busiest})" if peak else "none",
            "max_y": num(top + 4), "max_text": count_text(axis_max)})
    plot_right = TL_LEFT + pitch * count
    height = TL_PANELS[-1][3] + TL_PANEL_H + 56
    scored_total = sum(r[1] for r in rows)
    alert_total = sum(r[2] for r in rows)
    alert_steps = sum(1 for r in rows if r[2] > 0)
    return {
        "empty": False, "panels": panels, "width": TL_VIEW_W, "height": height, "left": TL_LEFT,
        "right": num(plot_right), "note_x": num(max(plot_right, TL_NOTE_MIN_X)),
        "ticks": _x_ticks(first, last, pitch, count),
        "tick_y": num(TL_PANELS[-1][3] + TL_PANEL_H + 18), "title_y": num(TL_PANELS[-1][3] + TL_PANEL_H + 40),
        "label_x": TL_LEFT - 6,
        "table": [{"step": s, "scored": n, "alerts": a} for s, n, a in rows],
        "first": first, "last": last, "steps": len(rows), "scored": scored_total, "alerts": alert_total,
        "alert_steps": alert_steps,
        "summary": f"{count_text(scored_total)} scored transactions and {count_text(alert_total)} alerts in "
                   f"{len(rows)} steps from {first} to {last}"}


def timeline_finding(chart):
    """One plain sentence about the busiest step, from the chart's own numbers (or None without data)."""
    if chart.get("empty"):
        return None
    alerts = chart["panels"][1]
    if chart["alerts"] == 0:
        return f"No alert was raised in any of the {chart['steps']} steps with scored transactions."
    return (f"Alerts came in {chart['alert_steps']} of {chart['steps']} steps with scored transactions; the busiest "
            f"step ({alerts['peak_step']}) had {count_text(alerts['peak'])} of the "
            f"{count_text(chart['alerts'])} alerts.")


def lead_sentence(version, totals, final, demo=False):
    """The finding that opens the page, from the counts of one version and the logged final results (or None).

    The held-out result is added only for the version it belongs to (results.FINAL_VERSION) and never in demo mode,
    where the counts are invented and the logged numbers come from the real data."""
    if not version:
        return "Nothing has been scored yet, so there is nothing to analyse."
    if not totals or totals["scored"] == 0:
        return (f"Model version {version} has no scored transactions in the console range yet, "
                "so there is nothing to analyse.")
    first, last = metrics.CONSOLE_STEPS
    share = percent(totals["alerts"] / totals["scored"], 1)
    parts = [f"Model version {version} scored {count_text(totals['scored'])} transactions in steps {first} to "
             f"{last} and raised {count_text(totals['alerts'])} alerts ({share} of them) for a person to read."]
    if totals["decided"]:
        parts.append(f"Analysts have decided {count_text(totals['decided'])} alerts and confirmed "
                     f"{count_text(totals['fraud'])} of them as fraud.")
    else:
        parts.append("No analyst has decided an alert yet.")
    if final and version == results.FINAL_VERSION and not demo:
        nb = final["systems"][2]
        parts.append(f"On the held-out test range {results.MODEL_LABEL} reached {percent(nb['precision'], 1)} "
                     f"precision and {percent(nb['recall'], 1)} recall, on synthetic data.")
    return " ".join(parts)
