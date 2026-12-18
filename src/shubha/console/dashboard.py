"""The Dashboard page: Shubha-Sim in one view, drawn from two saved files and never recomputed.

- Fraud rate by group (type, location change, new device, hour of day): the `rates` block of statistics.json, written
  by `python -m shubha.stats_report` from the TRAINING sample (statistics_page.load_statistics reads it).
- Models compared: the final-test runs of experiments/runs.jsonl on the held-out range (steps 241 to 720). While the
  log has none the page shows one fixed sentence.
- What-if threshold: the validation threshold table that training logs (run `validation-<version>`, key `table`).
  It is a plain GET form, no script. The validation split is part of the training data, so its fraud share is about
  39% and precision is higher than a real operator would see.
The files are read defensively: missing, huge, malformed or out-of-range values give a fixed sentence, never an error
page. Labels and numbers are formatted here; the template escapes everything.
"""
import json
import math
import re
import stat
from pathlib import Path

from flask import render_template, request

from shubha.console import charts
from shubha.console.statistics_page import DEFAULT_PATH as STATISTICS_PATH
from shubha.console.statistics_page import load_statistics

DEFAULT_RUNS = Path("experiments/runs.jsonl")
MAX_RUNS_BYTES = 5_000_000
MAX_THRESHOLDS = 20
_ASCII_INT = re.compile(r"[0-9]{1,3}")
HELD_OUT_PREFIX = "held-out"
LOCATION_LABELS = {"same_city": "Same city", "other_city": "Other city", "foreign": "Abroad"}
GROUPS = (("type", "transaction type"), ("location_change", "location"), ("new_device", "device"),
          ("hour_band", "hour of the day"))
COMMAND = ("python -m shubha.stats_report --input data/processed/sim/train_sample.csv "
           "--out src/shubha/console/data/statistics.json")
NO_FINAL = ("The held-out check of the model has not been run yet, so there are no model results to show. "
            "It is run once per model version and logged in experiments/runs.jsonl.")
NO_TABLE = "The validation threshold table is not in the experiment log yet, so the what-if card has nothing to show."
CHART_WIDTH, LEFT, RIGHT_PAD, ROW, TOP = 640, 170, 70, 26, 18


def _number(value, low=0.0, high=math.inf):
    """The value as a float when it is a finite number inside the range, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value) if low <= value <= high else None


def _count(value):
    number = _number(value, 0, 10**12)
    return None if number is None else int(number)


def read_runs(path):
    """The runs of the experiment log as a list of dicts. A missing, huge or unreadable file gives []; a line that is
    not a JSON object is skipped."""
    path = Path(path)
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_RUNS_BYTES:
            return []
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    runs = []
    for line in text.splitlines():
        try:
            run = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(run, dict) and isinstance(run.get("name"), str) and isinstance(run.get("metrics"), dict):
            runs.append(run)
    return runs


def _ratios(raw):
    """precision, recall and f1 of one system as numbers 0 to 1 (None when missing)."""
    raw = raw if isinstance(raw, dict) else {}
    return {key: _number(raw.get(key), 0, 1) for key in ("precision", "recall", "f1")}


def held_out_models(runs):
    """(version, rows) of the newest held-out final-test run: rows are (system, precision, recall, f1).
    Returns (None, []) while the log has no such run."""
    for run in reversed(runs):
        params = run.get("params") if isinstance(run.get("params"), dict) else {}
        if run["name"].startswith("final-test-") and str(params.get("range", "")).startswith(HELD_OUT_PREFIX):
            version = run.get("model_version")
            version = version if isinstance(version, str) and re.fullmatch(r"[A-Za-z0-9._-]{1,100}", version) else None
            rows = [("Never fraud", None, 0.0, 0.0),
                    ("Rules only", *_ratios(run["metrics"].get("rules_only")).values()),
                    (f"Naive Bayes {version or ''}".strip(), *_ratios(run["metrics"]).values())]
            return version, rows
    return None, []


def validation_table(runs, version=None):
    """(rows, chosen threshold) of the newest validation threshold table (of this version when it has one), or
    ([], None)."""
    wanted = [r for r in runs if r["name"].startswith("validation-") and isinstance(r["metrics"].get("table"), list)]
    chosen = next((r for r in reversed(wanted) if version and r.get("model_version") == version), None)
    chosen = chosen or (wanted[-1] if wanted else None)
    if chosen is None:
        return [], None
    rows = []
    for raw in chosen["metrics"]["table"][:MAX_THRESHOLDS]:
        if not isinstance(raw, dict):
            return [], None
        row = {"threshold": _number(raw.get("threshold"), 0, 1), **_ratios(raw),
               **{k: _count(raw.get(k)) for k in ("tp", "fp", "fn", "tn")}}
        if row["threshold"] is None or None in (row["tp"], row["fp"], row["fn"], row["tn"]):
            return [], None
        rows.append(row)
    return rows, _number(chosen["metrics"].get("threshold"), 0, 1)


def hbar_chart(rows, ref=None):
    """Horizontal bars on one linear scale from zero. rows: (label, ratio or None, extra text). ref: overall rate."""
    values = [r[1] for r in rows if r[1] is not None]
    top = charts.nice_rate_max(max(values + [ref or 0])) if (values or ref) else 1.0
    span = CHART_WIDTH - LEFT - RIGHT_PAD
    out = []
    for i, (label, ratio, extra) in enumerate(rows):
        y = i * ROW + TOP
        width = charts.unit((ratio or 0) / top) * span
        out.append({"label": label, "y": charts.num(y), "text_y": charts.num(y + 14), "width": charts.num(width),
                    "value_x": charts.num(LEFT + width + 6), "text": charts.percent(ratio), "extra": extra,
                    "cls": "s1"})
    body_end = len(rows) * ROW + TOP
    chart = {"width": CHART_WIDTH, "height": body_end + 26, "left": LEFT, "label_x": LEFT - 8, "rows": out,
             "ticks": [{"x": charts.num(LEFT + f * span), "text": charts.percent(top * f, 0)} for f in (0, 0.5, 1)],
             "top_y": TOP - 4, "axis_y": charts.num(body_end), "tick_y": charts.num(body_end + 16),
             "bar_h": ROW - 10, "ref": None}
    if ref is not None:
        ref_x = LEFT + charts.unit(ref / top) * span
        near_end = ref_x > LEFT + span * 0.7
        chart["ref"] = {"x": charts.num(ref_x), "text": f"overall {charts.percent(ref)}",
                        "anchor": "end" if near_end else "start",
                        "text_x": charts.num(ref_x - 4 if near_end else ref_x + 4)}
    return chart


def _label(variable, value):
    return LOCATION_LABELS.get(value, value) if variable == "location_change" else value.replace("_", " ")


def group_charts(view):
    """One chart and one table per group of the rates block."""
    base = view["groups"]["fraud_rate"]
    result = []
    for variable, title in GROUPS:
        rows = [r for r in view["rates"] if r["variable"] == variable and r["rate"] is not None]
        if not rows:
            continue
        rows.sort(key=lambda r: r["value"])
        result.append({
            "key": variable, "title": title,
            "chart": hbar_chart([(_label(variable, r["value"]), r["rate"], f"{r['n']:,} rows") for r in rows], base),
            "table": [(_label(variable, r["value"]), f"{r['n']:,}", f"{r['fraud']:,}", charts.percent(r["rate"], 1))
                      for r in rows]})
    return result


def _find(view, variable, value):
    return next((r["rate"] for r in view["rates"] if r["variable"] == variable and r["value"] == value), None)


def headline(view):
    """One finding sentence from the saved rates."""
    pct = charts.percent
    new, known = _find(view, "new_device", "new device"), _find(view, "new_device", "known device")
    foreign, same = _find(view, "location_change", "foreign"), _find(view, "location_change", "same_city")
    if None in (new, known, foreign, same):
        return "The saved file has no fraud rates by group."
    return (f"In the training sample ({view['groups']['rows']:,} payments, "
        f"{pct(view['groups']['fraud_rate'], 0)} fraud "
            f"by design) fraud is {pct(new, 0)} of the payments from a new device against {pct(known, 0)} from a known "
            f"one, and {pct(foreign, 0)} of the payments made abroad against {pct(same, 0)} in the usual city.")


def what_if(rows, args, default_index):
    """(chosen row as text, index, all rows as text). The index comes from ?i= (ASCII digits, inside the table)."""
    index = default_index
    sent = args.getlist("i")
    if len(sent) == 1 and _ASCII_INT.fullmatch(sent[0]) and int(sent[0]) < len(rows):
        index = int(sent[0])
    pct = charts.percent

    def text(row):
        total = row["tp"] + row["fp"] + row["fn"] + row["tn"]
        return {"threshold": f"{row['threshold']:.1f}", "alerts": f"{row['tp'] + row['fp']:,}", "tp": f"{row['tp']:,}",
                "fp": f"{row['fp']:,}", "fn": f"{row['fn']:,}", "precision": pct(row["precision"], 1),
                "recall": pct(row["recall"], 1), "f1": pct(row["f1"], 1), "total": f"{total:,}"}
    return text(rows[index]), index, [text(r) for r in rows]


def derive(view, runs, args):
    """Everything the page draws, from the validated statistics view, the runs and the query string."""
    version, models = held_out_models(runs)
    table, saved = validation_table(runs, version)
    pct = charts.percent
    d = {"headline": headline(view), "charts": group_charts(view), "version": version, "models": [
        (name, pct(p, 1) if p is not None else "n/a", pct(r, 1) if r is not None else "n/a",
         pct(f, 1) if f is not None else "n/a") for name, p, r, f in models], "table": None}
    held = models[-1] if models else None
    d["tiles"] = [("Training payments", f"{view['groups']['rows']:,}", "Shubha-Sim, made by the team"),
                  ("Fraud share", pct(view["groups"]["fraud_rate"], 1), "balanced on purpose"),
                  ("Held-out F1", pct(held[3], 1) if held and held[3] is not None else "not run yet",
                   f"Naive Bayes {version}" if version else "no final test logged"),
                  ("Held-out recall", pct(held[2], 1) if held and held[2] is not None else "not run yet",
                   "steps 241 to 720")]
    if table:
        default = min(range(len(table)), key=lambda i: abs(table[i]["threshold"] - saved)) if saved is not None else 0
        chosen, index, rows = what_if(table, args, default)
        d["table"] = {"chosen": chosen, "index": index, "rows": rows, "saved": saved,
                      "cells": [(r["threshold"], r["alerts"], r["tp"], r["fp"], r["fn"], r["precision"], r["recall"],
                                 r["f1"]) for r in rows]}
    return d


def register(app, needs_login):
    """Add the /dashboard route (endpoint name: dashboard). app.config["STATISTICS_PATH"] and ["RUNS_LOG_PATH"]
    override the default file locations (tests, settings)."""
    @app.route("/dashboard")
    @needs_login
    def dashboard():
        view, reason = load_statistics(app.config.get("STATISTICS_PATH") or STATISTICS_PATH)
        runs = read_runs(app.config.get("RUNS_LOG_PATH") or DEFAULT_RUNS)
        if view is None or not view["rates"]:
            return render_template("dashboard.html", d=None, command=COMMAND)
        return render_template("dashboard.html", d=derive(view, runs, request.args), command=COMMAND,
                               no_final=NO_FINAL, no_table=NO_TABLE)
