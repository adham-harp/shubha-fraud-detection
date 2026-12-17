"""The Dashboard page: the real IEEE-CIS data and the models trained on it, drawn from one saved file.

The page reads data/processed/real_dashboard.json (or app.config["REAL_DASHBOARD_PATH"] in tests), written by
`python -m shubha.ai.real_dashboard`, and recomputes nothing: it formats numbers, picks one row of the saved
threshold curve for the what-if card and draws plain server-side SVG (the console's security policy allows no other
script). The file is read defensively: missing, not a file, huge, not JSON, NaN or Infinity, wrong types and values
out of range are all refused with a fixed sentence and the command that creates the file. Labels from the file are
stripped of control characters, cut and autoescaped by the template. The what-if form is a plain GET form that works
without JavaScript; every query value is checked strictly and anything else falls back to the default.
"""
import json
import math
import re
from pathlib import Path

from flask import render_template, request

from shubha.console import charts

DEFAULT_PATH = Path("data/processed/real_dashboard.json")
MAX_BYTES = 20_000_000
COMMAND = ("python -m shubha.ai.real_dashboard --report models\\gbm_ieee_v3_final.report.json "
           "--analysis data\\processed\\real_analysis.json --out data\\processed\\real_dashboard.json")
EMPTY_TEXT = {
    "missing": "The dashboard file has not been generated yet.",
    "unreadable": "The dashboard file could not be read or does not have the expected shape.",
}
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_ASCII_INT = re.compile(r"[0-9]{1,6}")
GROUP_TITLES = (("ProductCD", "Product type"), ("card6", "Card type"), ("card4", "Card network"),
                ("DeviceType", "Device"), ("P_emaildomain", "Buyer e-mail domain"))
SLICES = ("validation", "test")
RATIO_KEYS = ("pr_auc", "roc_auc", "precision", "recall", "f1", "top1pct_precision", "top1pct_recall")
MAX_MODELS = 6
MAX_CURVE = 1000
CHART_WIDTH = 640
LEFT = 170
RIGHT_PAD = 70
ROW = 26
TOP = 18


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


def _clean_analysis(raw):
    """Return the validated view of the analysis; raise _Bad for anything unexpected."""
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


def _ratios(raw):
    """One slice of one model: the saved ratios (None when missing) and the number of alerts."""
    if not isinstance(raw, dict):
        raise _Bad
    out = {k: _opt(raw.get(k), 0, 1) for k in RATIO_KEYS}
    out["alerts"] = None if raw.get("alerts") is None else _count(raw["alerts"])
    return out


def _curve_rows(raw):
    if not isinstance(raw, list) or len(raw) > MAX_CURVE:
        raise _Bad
    return [{"threshold": _num(r["threshold"], 0, 1), "alerts": _count(r["alerts"]), "tp": _count(r["tp"]),
             "fp": _count(r["fp"]), "fn": _count(r["fn"]), "precision": _opt(r["precision"], 0, 1),
             "recall": _opt(r["recall"], 0, 1), "f1": _opt(r["f1"], 0, 1)} for r in raw]


def _clean(raw):
    """Return the validated view of the whole file; raise _Bad for anything unexpected."""
    if not isinstance(raw, dict) or raw.get("version") != 1 or isinstance(raw.get("version"), bool):
        raise _Bad
    main = raw["main_model"]
    if not isinstance(main, dict) or not isinstance(main["test_scored"], bool):
        raise _Bad
    rows = main["rows"]
    view = {
        "analysis": _clean_analysis(raw["analysis"]),
        "main": {"version": _label(main["version"]), "feature_set": _label(main["feature_set"]),
                 "threshold": _num(main["threshold"], 0, 1),
                 "best_iteration": _opt(main.get("best_iteration"), 0, 10**9),
                 "rows": {k: _count(rows[k]) for k in ("train", "validation", "test")},
                 "features": _count(main["features"]), "test_fraud": None if main.get("test_fraud") is None
                 else _count(main["test_fraud"]), "test_fraud_rate": _opt(main.get("test_fraud_rate"), 0, 1),
                 "test_scored": main["test_scored"]},
    }
    if not isinstance(raw["models"], list) or not 1 <= len(raw["models"]) <= MAX_MODELS:
        raise _Bad
    view["models"] = [{"name": _label(m["name"]), "validation": _ratios(m["validation"]),
                       "test": None if m.get("test") is None else _ratios(m["test"])} for m in raw["models"]]
    curve = raw["curve"]
    if not isinstance(curve, dict):
        raise _Bad
    grid = curve["grid"]
    if not isinstance(grid, list) or len(grid) > MAX_CURVE:
        raise _Bad
    [_num(g, 0, 1) for g in grid]
    view["curve"] = {"validation": _curve_rows(curve["validation"]),
                     "test": None if curve.get("test") is None else _curve_rows(curve["test"])}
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


def hbar_chart(rows, top=None, ref=None, ticks=None):
    """Horizontal bars on one linear scale from zero. rows: (label, ratio or None, extra text[, css class]).

    ref is an optional ratio drawn as a reference line (the overall rate). Bars carry a hover title."""
    values = [r[1] for r in rows if r[1] is not None]
    top = charts.nice_rate_max(max(values + [ref or 0])) if (top is None and (values or ref)) else (top or 1.0)
    span = CHART_WIDTH - LEFT - RIGHT_PAD
    out = []
    for i, row in enumerate(rows):
        label, ratio, extra = row[:3]
        y = i * ROW + TOP
        width = charts.unit((ratio or 0) / top) * span
        text = charts.percent(ratio) if ticks is None else (f"{ratio:.3f}" if ratio is not None else "n/a")
        out.append({"label": label, "y": charts.num(y), "text_y": charts.num(y + 14), "width": charts.num(width),
                    "value_x": charts.num(LEFT + width + 6), "text": text, "extra": extra,
                    "cls": row[3] if len(row) > 3 else "s1"})
    if ticks is None:
        ticks = [(f, charts.percent(top * f, 1 if top < 0.1 else 0)) for f in (0, 0.5, 1)]
    body_end = len(rows) * ROW + TOP
    chart = {"width": CHART_WIDTH, "height": body_end + 26, "left": LEFT, "label_x": LEFT - 8, "rows": out,
             "ticks": [{"x": charts.num(LEFT + f * span), "text": t} for f, t in ticks], "top_y": TOP - 4,
             "axis_y": charts.num(body_end), "tick_y": charts.num(body_end + 16),
             "top_text": charts.percent(top, 0), "bar_h": ROW - 10, "ref": None}
    if ref is not None:
        ref_x = LEFT + charts.unit(ref / top) * span
        chart["ref"] = {"x": charts.num(ref_x), "text": f"overall {charts.percent(ref)}",
                        "anchor": "end" if ref_x > LEFT + span * 0.7 else "start",
                        "text_x": charts.num(ref_x - 4 if ref_x > LEFT + span * 0.7 else ref_x + 4)}
    return chart


def vbar_chart(points, top=None, ref=None):
    """Vertical bars on one linear scale from zero. points: (label, ratio or None). ref: overall-rate line."""
    values = [p[1] for p in points if p[1] is not None]
    top = charts.nice_rate_max(max(values + [ref or 0])) if (top is None and (values or ref)) else (top or 1.0)
    height, left, bottom, plot_w = 150, 46, 150, CHART_WIDTH - 46 - 10
    slot = plot_w / max(len(points), 1)
    bars = []
    for i, (label, ratio) in enumerate(points):
        h = charts.unit((ratio or 0) / top) * (height - 10)
        bars.append({"x": charts.num(left + i * slot + slot * 0.12), "y": charts.num(bottom - h),
                     "width": charts.num(max(slot * 0.76, 1.0)), "height": charts.num(h), "label": label,
                     "text": charts.percent(ratio)})
    chart = {"width": CHART_WIDTH, "height": bottom + 24, "left": left, "right": CHART_WIDTH - 10,
             "bottom": bottom, "top_text": charts.percent(top, 0), "bars": bars,
             "first": points[0][0] if points else "", "last": points[-1][0] if points else "", "ref": None}
    if ref is not None:
        ref_y = bottom - charts.unit(ref / top) * (height - 10)
        chart["ref"] = {"y": charts.num(ref_y), "text": f"overall {charts.percent(ref)}"}
    return chart


def pr_chart(rows, index):
    """Precision (y) against recall (x), both 0 to 1, one line through the saved curve rows and the chosen point."""
    width, height, left, right, top, bottom = 640, 360, 56, 24, 16, 46
    plot_w, plot_h = width - left - right, height - top - bottom

    def at(recall, precision):
        return left + charts.unit(recall) * plot_w, top + (1 - charts.unit(precision)) * plot_h

    usable = [(i, r) for i, r in enumerate(rows) if r["precision"] is not None and r["recall"] is not None]
    points = []
    for i, r in usable:
        x, y = at(r["recall"], r["precision"])
        points.append({"x": charts.num(x), "y": charts.num(y), "title": f"Threshold {r['threshold']:.3f}: precision "
                       f"{charts.percent(r['precision'], 1)}, recall {charts.percent(r['recall'], 1)}"})
    chart = {"width": width, "height": height, "left": left, "right": width - right, "top": top,
             "bottom": top + plot_h, "line": " ".join(f"{p['x']},{p['y']}" for p in points),
             "points": points if len(points) <= 150 else [],
             "ticks": [{"v": charts.percent(f, 0), "x": charts.num(left + f * plot_w),
                        "y": charts.num(top + (1 - f) * plot_h)} for f in (0, 0.25, 0.5, 0.75, 1)],
             "x_title_x": charts.num(left + plot_w / 2), "x_title_y": height - 8,
             "y_title_y": charts.num(top + plot_h / 2), "mark": None}
    row = rows[index] if 0 <= index < len(rows) else None
    if row and row["precision"] is not None and row["recall"] is not None:
        x, y = at(row["recall"], row["precision"])
        chart["mark"] = {"x": charts.num(x), "y": charts.num(y), "text": f"threshold {row['threshold']:.3f}",
                         "text_x": charts.num(x - 10 if x > width * 0.6 else x + 10),
                         "text_y": charts.num(y - 10 if y > top + 24 else y + 20),
                         "anchor": "end" if x > width * 0.6 else "start",
                         "title": f"Chosen threshold {row['threshold']:.3f}: precision "
                                  f"{charts.percent(row['precision'], 1)}, recall {charts.percent(row['recall'], 1)}"}
    return chart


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


def derive_data(view):
    """Everything the data section draws, from the validated analysis view."""
    pct, cnt = charts.percent, charts.count_text
    a = view["amount"]
    money = lambda v: "n/a" if v is None else f"{v:,.2f}"  # noqa: E731
    base = view["fraud_rate"]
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
        "hour_note": hour_note, "amount_note": amount_note, "overall": pct(base),
        "quantile_rows": [(f"{q * 100:.0f}%", money(lg), money(fr)) for q, lg, fr in view["quantiles"]],
        "group_tables": {k: [(g[0], cnt(g[1]), pct(g[2])) for g in view["groups"][k]] for k, _ in GROUP_TITLES},
        "band_table": [(_band_label(x[0], x[1]), cnt(x[2]), pct(x[3])) for x in view["bands"]],
        "missing_table": [(c, pct(sh)) for c, sh in view["missing"]],
        "hour_table": [(f"{h:02d}", pct(r)) for h, r in view["hours"]],
        "day_table": [(f"day {dd}", pct(r)) for dd, r in view["days"]],
        "findings": _findings(view),
        "group_charts": [
            {"key": k, "title": t,
             "chart": hbar_chart([(g[0], g[2], f"{g[1]:,} rows") for g in view["groups"][k]], ref=base)}
            for k, t in GROUP_TITLES if view["groups"][k]],
        "hours": vbar_chart([(f"{h:02d}", r) for h, r in view["hours"]], ref=base),
        "days": vbar_chart([(f"day {dd}", r) for dd, r in view["days"]], ref=base),
        "missing": hbar_chart([(c, s, "") for c, s in view["missing"]], top=1.0),
        "bands": hbar_chart([(_band_label(b[0], b[1]), b[3], f"{b[2]:,} rows") for b in view["bands"]], ref=base),
    }


def _nearest(rows, threshold):
    """The index of the curve row whose threshold is closest to the given one (0 for an empty curve)."""
    return min(range(len(rows)), key=lambda i: abs(rows[i]["threshold"] - threshold)) if rows else 0


def read_choice(args, view):
    """The slice and row index from the query string. Strict: one value each, ascii digits, inside the range.
    Anything else gives the default (validation slice, the row nearest to the model's saved threshold)."""
    curve = view["curve"]
    chosen = args.getlist("slice")
    name = chosen[0] if len(chosen) == 1 and chosen[0] in SLICES and curve.get(chosen[0]) is not None else "validation"
    rows = curve[name]
    index = _nearest(rows, view["main"]["threshold"])
    sent = args.getlist("i")
    if len(sent) == 1 and _ASCII_INT.fullmatch(sent[0]) and int(sent[0]) < len(rows):
        index = int(sent[0])
    return name, index


def _row_view(row):
    pct = charts.percent
    return {"threshold": f"{row['threshold']:.3f}", "alerts": f"{row['alerts']:,}", "tp": f"{row['tp']:,}",
            "fp": f"{row['fp']:,}", "fn": f"{row['fn']:,}", "precision": pct(row["precision"], 1),
            "recall": pct(row["recall"], 1), "f1": pct(row["f1"], 1)}


def derive(view, args):
    """Everything the page draws, from the validated view and the query string."""
    pct, cnt = charts.percent, charts.count_text
    analysis, main, models, curve = view["analysis"], view["main"], view["models"], view["curve"]
    shown = "test" if all(m["test"] is not None for m in models) else "validation"
    scored = [(m["name"], m[shown]["pr_auc"]) for m in models if m[shown]["pr_auc"] is not None]
    best = max(scored, key=lambda s: s[1]) if scored else None
    never = next((m[shown]["pr_auc"] for m in models if m["name"] == "Never fraud"), None)
    kpi_slice = shown if curve.get(shown) else "validation"
    kpi_rows = curve[kpi_slice]
    kpi_row = kpi_rows[_nearest(kpi_rows, main["threshold"])] if kpi_rows else None
    if best:
        head = (f"On {cnt(analysis['rows'])} real card payments ({pct(analysis['fraud_rate'])} fraud) the best model, "
                f"{best[0]}, reaches a PR-AUC of {best[1]:.3f} on the {shown} slice")
        head += f", against {never:.3f} for a system that never flags fraud." if never is not None else "."
    else:
        head = f"{cnt(analysis['rows'])} real card payments are analysed; no model score is saved yet."
    name, index = read_choice(args, view)
    rows = curve[name]
    bars = hbar_chart([(m["name"], m[shown]["pr_auc"], "", "s1" if best and m["name"] == best[0] else "s3")
                       for m in models], top=1.0, ticks=[(0, "0"), (0.5, "0.5"), (1, "1")])
    page = {
        "headline": head, "shown": shown, "scored": main["test_scored"],
        "tiles": [("Transactions analysed", cnt(analysis["rows"]),
                   f"first {analysis['share'] * 100:.0f}% of the time line"),
                  ("Fraud rate", pct(analysis["fraud_rate"]), f"{cnt(analysis['fraud'])} fraud cases"),
                  ("Best PR-AUC", f"{best[1]:.3f}" if best else "n/a",
                   f"{best[0]}, {shown} slice" if best else "no score saved"),
                  ("Precision / recall", f"{pct(kpi_row['precision'], 0)} / {pct(kpi_row['recall'], 0)}"
                   if kpi_row else "n/a", f"at threshold {main['threshold']:.2f}, {kpi_slice} slice")],
        "pr_bars": bars,
        "model_rows": [(m["name"], f"{m[shown]['pr_auc']:.3f}" if m[shown]["pr_auc"] is not None else "n/a",
                        f"{m[shown]['roc_auc']:.3f}" if m[shown]["roc_auc"] is not None else "n/a",
                        pct(m[shown]["precision"], 1), pct(m[shown]["recall"], 1), pct(m[shown]["f1"], 1),
                        "n/a" if m[shown]["alerts"] is None else cnt(m[shown]["alerts"])) for m in models],
        "main": main, "rows_text": {k: cnt(v) for k, v in main["rows"].items()},
        "slice_name": name, "index": index, "last_index": max(len(rows) - 1, 0), "has_test": curve["test"] is not None,
        "curve_table": [tuple(_row_view(r).values()) for r in rows], "chosen": _row_view(rows[index]) if rows else None,
        "pr": pr_chart(rows, index) if rows else None,
        "test_fraud_text": None if main["test_fraud"] is None else cnt(main["test_fraud"]),
    }
    page["data"] = derive_data(analysis)
    return page


def register(app, needs_login):
    """Add the /dashboard route (endpoint name: dashboard)."""
    @app.route("/dashboard")
    @needs_login
    def dashboard():
        view, reason = load_summary(app.config.get("REAL_DASHBOARD_PATH") or DEFAULT_PATH)
        if view is None:
            return render_template("dashboard.html", view=None, empty_text=EMPTY_TEXT[reason], command=COMMAND)
        return render_template("dashboard.html", view=view, d=derive(view, request.args), command=COMMAND)
