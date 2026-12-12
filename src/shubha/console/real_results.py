"""The IEEE-CIS "Real data check" numbers for the dashboard, read from experiments/runs.jsonl.

Written like results.py: the file is read defensively (missing, huge, not JSON, NaN or Infinity, values out of range,
other names, damaged counts are all ignored) and nothing from the file reaches the page except numbers formatted here
and fixed names. The page never recomputes anything. Until the user has run `python -m shubha.ai.train_real` on the
real tables there is no run, and the page shows the fixed sentence NOT_RUN.
"""
import json
import math
from pathlib import Path

PREFIX = "real-ieee-"
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_COUNT = 10**12
NOT_RUN = ("The real-data check has not been run yet. It needs the IEEE-CIS tables on your own computer; "
           "see docs/real_data.md, section How to run.")
SYSTEMS = (("real-ieee-never", "Never fraud"), ("real-ieee-nb", "Naive Bayes"), ("real-ieee-gbm", "Gradient boosting"))
RATIOS = ("pr_auc", "roc_auc", "precision", "recall", "f1", "top1pct_precision", "top1pct_recall", "fraud_rate")
COUNTS = ("alerts", "rows", "fraud_rows")
NOT_AVAILABLE = "not available"


class _Damaged(ValueError):
    """A logged run that cannot be used."""


def _refuse_constant(name):
    raise ValueError("not a JSON number: " + name)


def _ratio(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not 0 <= value <= 1:
        raise _Damaged
    return float(value)


def _count(value):
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_COUNT:
        raise _Damaged
    return value


def _text(value):
    return NOT_AVAILABLE if value is None else f"{value * 100:.1f}%"


def _row(label, metrics):
    parsed = {k: _ratio(metrics.get(k)) for k in RATIOS}
    counts = {k: _count(metrics.get(k)) for k in COUNTS}
    return {"name": label, "rows": counts["rows"], "fraud_rows": counts["fraud_rows"], "alerts": counts["alerts"],
            "cells": [_text(parsed[k]) for k in ("pr_auc", "roc_auc", "precision", "recall", "f1",
                                                 "top1pct_precision", "top1pct_recall")],
            "fraud_rate": _text(parsed["fraud_rate"])}


def load_real_results(path):
    """{"rows": [one dict per system that has a usable run], "test_rows", "test_fraud"} or None when none is usable.

    The newest usable run of each system wins (by file order, as the log only grows).
    """
    try:
        file = Path(path)
        if not file.is_file() or file.stat().st_size > MAX_FILE_BYTES:
            return None
        text = file.read_bytes().decode("utf-8", errors="replace")
    except (OSError, ValueError, TypeError):
        return None
    labels = dict(SYSTEMS)
    newest = {}
    for line in text.splitlines():
        try:
            record = json.loads(line, parse_constant=_refuse_constant)
            if not isinstance(record, dict) or record.get("name") not in labels:
                continue
            metrics = record.get("metrics")
            if not isinstance(metrics, dict):
                continue
            newest[record["name"]] = _row(labels[record["name"]], metrics)
        except (ValueError, RecursionError, _Damaged):
            continue
    rows = [newest[name] for name, _ in SYSTEMS if name in newest]
    if not rows:
        return None
    return {"rows": rows, "test_rows": rows[-1]["rows"], "test_fraud": rows[-1]["fraud_rows"]}
