"""The logged final test results for the dashboard, read from experiments/runs.jsonl.

The page does not recompute anything: it shows what `python -m shubha.ai.final_eval` logged. The file is read
defensively. A missing or empty file, a line that is not JSON, a line with NaN or Infinity, a value outside 0 to 1,
a run with another name or range and a run with damaged counts are all ignored; when no usable held-out run is left
the function returns None and the page shows an explanation. When a run was logged twice, the newest `time` wins.
No other file is read, and nothing from the file is put into a page except numbers and fixed names.
"""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_RUNS_LOG = "experiments/runs.jsonl"
RUN_NAME = "final-test-nb-v3"
MODEL_LABEL = "Naive Bayes nb-v3"
FINAL_VERSION = "nb-v3"          # the only model version the logged held-out run belongs to
RANGE_MAIN = "held-out (251-743)"
RANGE_ALL = "all steps (1-743)"
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_COUNT = 10**12
METRICS = ("precision", "recall", "f1")


class _Damaged(ValueError):
    """A logged run that cannot be used."""


def _refuse_constant(name):
    raise ValueError("not a JSON number: " + name)    # json.loads would otherwise accept NaN and Infinity


def _unit(value):
    """A logged ratio: None (undefined) or a finite number from 0 to 1."""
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


def _ratios(block):
    if not isinstance(block, dict) or any(name not in block for name in METRICS):
        raise _Damaged
    return {name: _unit(block[name]) for name in METRICS}


def _when(text):
    """The run's time as an aware datetime, or _Damaged."""
    if not isinstance(text, str):
        raise _Damaged
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        raise _Damaged from None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _systems(positives, nb, rules):
    """The three systems of the chart. 'Never fraud' is not logged: it is derived from the number of fraud cases."""
    never = {"precision": None,                                  # it raises no alert: precision is undefined
             "recall": 0.0 if positives else None, "f1": 0.0 if positives else None}
    return [{"key": "never", "name": "Never fraud", **never},
            {"key": "rules", "name": "Rules only", **rules},
            {"key": "nb", "name": MODEL_LABEL, **nb}]


def _parse_run(record):
    """(range, time, view) of one usable logged run, or _Damaged."""
    params, metrics = record.get("params"), record.get("metrics")
    if not isinstance(params, dict) or not isinstance(metrics, dict) or params.get("range") not in (RANGE_MAIN,
        RANGE_ALL):
        raise _Damaged
    moment = _when(record.get("time"))
    tp, fn = _count(metrics.get("tp")), _count(metrics.get("fn"))
    for name in ("tn", "fp"):
        _count(metrics.get(name))
    nb, rules = _ratios(metrics), _ratios(metrics.get("rules_only"))
    view = {"range": params["range"], "positives": tp + fn, "systems": _systems(tp + fn, nb, rules)}
    return params["range"], moment, view


def load_final_results(path):
    """The newest usable nb-v3 final-test run of each range, or None when there is no usable held-out run.

    Returns {"date": 'YYYY-MM-DD' of the held-out run, "main": view, "all": view or None}; a view is
    {"range", "positives", "systems": [{"key", "name", "precision", "recall", "f1"} x 3]}. A ratio that is
    undefined is None.
    """
    try:
        file = Path(path)
        if not file.is_file() or file.stat().st_size > MAX_FILE_BYTES:
            return None
        text = file.read_bytes().decode("utf-8", errors="replace")
    except (OSError, ValueError, TypeError):
        return None
    newest = {}
    for line in text.splitlines():
        try:
            record = json.loads(line, parse_constant=_refuse_constant)
            if not isinstance(record, dict) or record.get("name") != RUN_NAME:
                continue
            which, moment, view = _parse_run(record)
        except (ValueError, RecursionError):
            continue
        if which not in newest or moment >= newest[which][0]:
            newest[which] = (moment, view)
    if RANGE_MAIN not in newest:
        return None
    moment, main = newest[RANGE_MAIN]
    other = newest.get(RANGE_ALL)
    return {"date": moment.date().isoformat(), "main": main, "all": other[1] if other else None}
