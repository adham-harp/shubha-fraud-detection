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
SEVERAL = ("More than one set of runs is logged, or a run was repeated. Check the test file and the version of each "
           "set; only the newest complete set is shown.")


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


def _group_key(record):
    """Which run set a line belongs to: the test file (hash, or an old line's path) and the version name."""
    params = record.get("params")
    if not isinstance(params, dict):
        return (None, None)
    where = params.get("test_sha256", params.get("test_path"))
    version = params.get("version_key")
    return (where if isinstance(where, str) else None, version if isinstance(version, str) else None)


def load_real_results(path):
    """{"rows", "test_rows", "test_fraud", "several"} for ONE run set, or None when no line is usable.

    Lines are grouped by (test file, version name). The newest complete group (all three systems) is shown; when no
    group is complete, the newest group is shown with the systems it has. Rows never mix two groups. "several" is
    True when more than one group is logged, a system appears twice in a group, or a line is marked as a repeat.
    """
    try:
        file = Path(path)
        if not file.is_file() or file.stat().st_size > MAX_FILE_BYTES:
            return None
        text = file.read_bytes().decode("utf-8", errors="replace")
    except (OSError, ValueError, TypeError):
        return None
    labels = dict(SYSTEMS)
    repeated = False
    groups = {}                                   # key -> {"last": line number, "rows": {name: row}}
    for number, line in enumerate(text.splitlines()):
        try:
            record = json.loads(line, parse_constant=_refuse_constant)
            if not isinstance(record, dict) or not isinstance(record.get("name"), str) \
                    or record["name"] not in labels:
                continue
            metrics = record.get("metrics")
            if not isinstance(metrics, dict):
                continue
            row = _row(labels[record["name"]], metrics)
        except (ValueError, RecursionError, _Damaged):
            continue
        group = groups.setdefault(_group_key(record), {"last": number, "rows": {}})
        group["last"] = number
        params = record.get("params")
        if record["name"] in group["rows"] or (isinstance(params, dict) and params.get("repeat") is True):
            repeated = True
        group["rows"][record["name"]] = row
    if not groups:
        return None
    complete = [g for g in groups.values() if len(g["rows"]) == len(SYSTEMS)]
    chosen = max(complete or groups.values(), key=lambda g: g["last"])
    rows = [chosen["rows"][name] for name, _ in SYSTEMS if name in chosen["rows"]]
    return {"rows": rows, "test_rows": rows[-1]["rows"], "test_fraud": rows[-1]["fraud_rows"],
            "several": len(groups) > 1 or repeated}
