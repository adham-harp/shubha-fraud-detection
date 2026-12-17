"""The "Real data" page: what the IEEE-CIS tables look like, drawn from the summary that real_analysis.py writes.

The page reads one JSON file (data/processed/real_analysis.json, or app.config["REAL_ANALYSIS_PATH"] in tests) and
recomputes nothing: every number was produced by `python -m shubha.ai.real_analysis`. The file is read defensively
(missing, huge, not JSON, NaN or Infinity, wrong types are all refused with a fixed sentence) and the page shows only
numbers formatted here, labels cut and cleaned here, and fixed text. The charts are plain SVG built on the server,
because the console's security policy allows no other script.
"""
import json
import math
import re
from pathlib import Path

from flask import render_template

from shubha.console import charts

DEFAULT_PATH = Path("data/processed/real_analysis.json")
MAX_BYTES = 2_000_000
COMMAND = ("python -m shubha.ai.real_analysis --transactions data/raw/train_transaction.csv "
           "--identity data/raw/train_identity.csv --out data/processed/real_analysis.json")
EMPTY_TEXT = {
    "missing": "The analysis file has not been generated yet.",
    "unreadable": "The analysis file could not be read or does not have the expected shape.",
}
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
GROUP_TITLES = (("ProductCD", "Product type"), ("card6", "Card type"), ("card4", "Card network"),
                ("DeviceType", "Device"), ("P_emaildomain", "Buyer e-mail domain"))
CHART_WIDTH = 640
LEFT = 170
RIGHT_PAD = 70
ROW = 26


class _Bad(ValueError):
    """The file does not have the expected shape."""


def _reject(name):
    raise ValueError("not a JSON number: " + name)


def _num(value, low=0.0, high=float("inf")):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not low <= value <= high:
        raise _Bad
    return float(value)


def _opt(value, low=0.0, high=float("inf")):
    return None if value is None else _num(value, low, high)


def _count(value):
    return int(_num(value, 0, 10**12))


def _label(text):
    if not isinstance(text, str):
        raise _Bad
    return charts.short(_CONTROL.sub("", text))


def _clean(raw):
    """Return the validated view of the summary; raise _Bad for anything unexpected."""
    if not isinstance(raw, dict):
        raise _Bad
    view = {
        "rows": _count(raw["rows"]), "fraud": _count(raw["fraud"]), "fraud_rate": _num(raw["fraud_rate"], 0, 1),
        "columns": _count(raw["columns"]), "over_50": _count(raw["columns_over_50_missing"]),
        "no_missing": _count(raw["columns_with_no_missing"]), "share": _num(raw["analysed_share"], 0, 1),
    }
    view["missing"] = [(_label(m["column"]), _num(m["missing_share"], 0, 1)) for m in raw["most_missing"]][:15]
    view["days"] = [(_count(d["day"]), _opt(d["fraud_rate"], 0, 1)) for d in raw["days"]][:400]
    view["hours"] = [(_count(h["hour"]), _opt(h["fraud_rate"], 0, 1)) for h in raw["hours"]][:24]
    view["groups"] = {}
    for key, _title in GROUP_TITLES:
        view["groups"][key] = [(_label(g["value"]), _count(g["rows"]), _opt(g["fraud_rate"], 0, 1))
                               for g in raw["groups"].get(key, [])][:10]
    view["identity"] = {k: (_count(raw["identity"][k]["rows"]), _opt(raw["identity"][k]["fraud_rate"], 0, 1))
                        for k in ("with", "without")}
    amount = raw["amount"]
    view["amount"] = {k: _opt(amount[k]) for k in ("legit_mean", "fraud_mean", "legit_median", "fraud_median")}
    view["quantiles"] = [(_num(q["q"], 0, 1), _opt(q["legit"]), _opt(q["fraud"])) for q in amount["quantiles"]][:10]
    view["bands"] = [(_opt(b["from"]), _opt(b["to"]), _count(b["rows"]), _opt(b["fraud_rate"], 0, 1))
                     for b in raw["amount_bands"]][:10]
    return view


def load_summary(path):
    """Return (view, None) for a usable file or (None, reason) with reason a key of EMPTY_TEXT. Never raises."""
    path = Path(path)
    try:
        info = path.stat()
    except OSError:
        return None, "missing"
    if not path.is_file():
        return None, "missing"
    if info.st_size > MAX_BYTES:
        return None, "unreadable"
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh, parse_constant=_reject)
        return _clean(raw), None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None, "unreadable"


def _band_label(low, high):
    if low is None:
        return "n/a"
    return f"{low:,.0f}+" if high is None else f"{low:,.0f} to {high:,.0f}"


def hbar_chart(rows, top=None):
    """Horizontal bars on one linear scale from zero. rows: (label, ratio or None, extra text)."""
    values = [r[1] for r in rows if r[1] is not None]
    top = charts.nice_rate_max(max(values)) if (top is None and values) else (top or 1.0)
    span = CHART_WIDTH - LEFT - RIGHT_PAD
    out = []
    for i, (label, ratio, extra) in enumerate(rows):
        y = i * ROW + 4
        width = charts.unit((ratio or 0) / top) * span
        out.append({"label": label, "y": charts.num(y), "text_y": charts.num(y + 14), "width": charts.num(width),
                    "value_x": charts.num(LEFT + width + 6), "text": charts.percent(ratio), "extra": extra})
    ticks = [{"x": charts.num(LEFT + f * span), "text": charts.percent(top * f, 1 if top < 0.1 else 0)}
             for f in (0, 0.5, 1)]
    height = len(rows) * ROW + 24
    return {"width": CHART_WIDTH, "height": height, "left": LEFT, "label_x": LEFT - 8, "rows": out,
            "ticks": ticks, "axis_y": charts.num(len(rows) * ROW + 2), "tick_y": charts.num(len(rows) * ROW + 16),
            "top_text": charts.percent(top, 0), "bar_h": ROW - 10}


def vbar_chart(points, top=None):
    """Vertical bars on one linear scale from zero. points: (label, ratio or None)."""
    values = [p[1] for p in points if p[1] is not None]
    top = charts.nice_rate_max(max(values)) if (top is None and values) else (top or 1.0)
    height, left, bottom, plot_w = 150, 46, 150, CHART_WIDTH - 46 - 10
    slot = plot_w / max(len(points), 1)
    bars = []
    for i, (label, ratio) in enumerate(points):
        h = charts.unit((ratio or 0) / top) * (height - 10)
        bars.append({"x": charts.num(left + i * slot + slot * 0.12), "y": charts.num(bottom - h),
                     "width": charts.num(max(slot * 0.76, 1.0)), "height": charts.num(h), "label": label,
                     "text": charts.percent(ratio)})
    return {"width": CHART_WIDTH, "height": bottom + 24, "left": left, "right": CHART_WIDTH - 10,
            "bottom": bottom, "top_text": charts.percent(top, 0), "bars": bars,
            "first": points[0][0] if points else "", "last": points[-1][0] if points else ""}


def _findings(view):
    """Plain sentences built from the numbers; each one states a fact the charts below show."""
    items = []
    base = view["fraud_rate"]
    best = {}
    for key, title in GROUP_TITLES:
        usable = [g for g in view["groups"][key] if g[2] is not None and g[0] != "missing"]
        if len(usable) >= 2:
            best[key] = (title, max(usable, key=lambda g: g[2]), min(usable, key=lambda g: g[2]))
    if "ProductCD" in best:
        t, hi, lo = best["ProductCD"]
        items.append(f"{t}: type {hi[0]} has a fraud rate of {charts.percent(hi[2])}, type {lo[0]} only "
                     f"{charts.percent(lo[2])}, against {charts.percent(base)} overall.")
    if "DeviceType" in best:
        t, hi, lo = best["DeviceType"]
        items.append(f"Device: {hi[0]} transactions are fraud {charts.percent(hi[2])} of the time, "
                     f"against {charts.percent(base)} overall.")
    w, wo = view["identity"]["with"], view["identity"]["without"]
    if w[1] is not None and wo[1] is not None:
        items.append(f"Transactions that have identity data are fraud {charts.percent(w[1])} of the time; "
                     f"those without it {charts.percent(wo[1])}.")
    a = view["amount"]
    if a["fraud_mean"] and a["legit_mean"]:
        ratio = a["fraud_mean"] / a["legit_mean"]
        verdict = "Amounts barely separate the classes" if ratio < 1.5 else "Fraud amounts are larger"
        items.append(f"{verdict}: the average fraud is {a['fraud_mean']:,.2f} and the average legitimate "
                     f"transaction {a['legit_mean']:,.2f} ({ratio:.2f} times). In the synthetic PaySim data "
                     f"fraud amounts were about 8 times larger (docs/statistics.md).")
    items.append(f"{view['over_50']} of {view['columns']} columns are more than half empty and only "
                 f"{view['no_missing']} are complete, so a missing value is part of the signal, not only a gap.")
    return items


def derive(view):
    """Everything the template draws, from the validated view."""
    pct, cnt = charts.percent, charts.count_text
    a = view["amount"]
    money = lambda v: "n/a" if v is None else f"{v:,.2f}"  # noqa: E731
    rated = [h for h in view["hours"] if h[1] is not None]
    hour_note = ""
    if rated:
        hi, lo = max(rated, key=lambda h: h[1]), min(rated, key=lambda h: h[1])
        hour_note = (f"The highest fraud rate is in hour {hi[0]:02d} ({pct(hi[1])}), the lowest in hour {lo[0]:02d} "
                     f"({pct(lo[1])}).")
    amount_note = ""
    if a["fraud_mean"] and a["legit_mean"]:
        amount_note = ("The average fraud amount is "
                       f"{a['fraud_mean'] / a['legit_mean']:.2f} times the average legitimate amount.")
    return {
        "hour_note": hour_note, "amount_note": amount_note,
        "overall": pct(view["fraud_rate"]),
        "tiles": [("Transactions analysed", cnt(view["rows"]), f"first {view['share'] * 100:.0f}% of the time line"),
                  ("Fraud cases", cnt(view["fraud"]), f"{pct(view['fraud_rate'])} of all transactions"),
                  ("Columns", cnt(view["columns"]), f"{cnt(view['over_50'])} are more than half empty"),
                  ("Average fraud amount", money(a["fraud_mean"]), f"legitimate: {money(a['legit_mean'])}")],
        "quantile_rows": [(f"{q * 100:.0f}%", money(lg), money(fr)) for q, lg, fr in view["quantiles"]],
        "group_tables": {k: [(g[0], cnt(g[1]), pct(g[2])) for g in view["groups"][k]] for k, _ in GROUP_TITLES},
        "band_table": [(b[0], cnt(b[1]), pct(b[2])) for b in
                       [(_band_label(x[0], x[1]), x[2], x[3]) for x in view["bands"]]],
        "missing_table": [(c, pct(sh)) for c, sh in view["missing"]],
        "findings": _findings(view),
        "group_charts": [
            {"key": k, "title": t, "chart": hbar_chart([(g[0], g[2], f"{g[1]:,} rows") for g in view["groups"][k]])}
            for k, t in GROUP_TITLES if view["groups"][k]],
        "hours": vbar_chart([(f"{h:02d}", r) for h, r in view["hours"]]),
        "days": vbar_chart([(f"day {d}", r) for d, r in view["days"]]),
        "missing": hbar_chart([(c, s, "") for c, s in view["missing"]], top=1.0),
        "bands": hbar_chart([(_band_label(b[0], b[1]), b[3], f"{b[2]:,} rows") for b in view["bands"]]),
    }


def register(app, needs_login):
    """Add the /real-data route."""
    @app.route("/real-data")
    @needs_login
    def real_data():
        view, reason = load_summary(app.config.get("REAL_ANALYSIS_PATH") or DEFAULT_PATH)
        if view is None:
            return render_template("real_data.html", view=None, empty_text=EMPTY_TEXT[reason], command=COMMAND)
        return render_template("real_data.html", view=view, d=derive(view), command=COMMAND)
