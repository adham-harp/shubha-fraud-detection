"""Bundle the real-data model report and the analysis summary into one dashboard JSON (and optional Power BI CSVs).

It only reads two JSON files written by this project's code and rewrites their numbers; it computes nothing new.
The threshold curves are descriptive: the test curve is never used to choose anything.
"""
import csv
import json
import math
import os
from pathlib import Path

from shubha.ai.real_data import DataError

MAX_BYTES = 20 * 1024 * 1024
MODELS = (("never", "Never fraud"), ("nb", "Naive Bayes"), ("gbm", "Gradient boosting"))
ROW_KEYS = ("threshold", "alerts", "tp", "fp", "fn", "precision", "recall", "f1")


def _clean(value):
    """NaN and infinity become None, recursively."""
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def _no_constant(_):
    raise ValueError("not finite")


def _load(path, what):
    path = Path(path)
    try:
        if path.stat().st_size > MAX_BYTES:
            raise DataError(f"The {what} file is larger than 20 MB.")
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh, parse_constant=_no_constant)
    except DataError:
        raise
    except (OSError, ValueError, UnicodeError, RecursionError):
        raise DataError(f"The {what} file could not be read as valid JSON.") from None
    if not isinstance(data, dict):
        raise DataError(f"The {what} file must hold a JSON object.")
    return data


def _need(data, keys, what):
    for key in keys:
        if key not in data:
            raise DataError(f"The {what} file is missing a required part.")


def _slice(report, key, part):
    block = report["results"].get(key)
    if not isinstance(block, dict) or "validation" not in block:
        raise DataError("The report file is missing a required part.")
    value = block.get(part)
    if value is not None and not isinstance(value, dict):
        raise DataError("The report file is missing a required part.")
    if part == "validation" and value is None:
        raise DataError("The report file is missing a required part.")
    return _clean(value) if value is not None else None


def build(report: dict, analysis: dict) -> dict:
    """Return the dashboard dictionary (inputs are not changed)."""
    _need(report, ("model_version", "rows", "results", "features"), "report")
    _need(analysis, ("rows", "fraud", "days", "hours", "groups", "amount", "amount_bands", "most_missing"),
          "analysis")
    if not isinstance(report["results"], dict) or not isinstance(report["rows"], dict) \
            or not isinstance(report["features"], list):
        raise DataError("The report file is missing a required part.")
    for key in ("train", "validation", "test"):
        if key not in report["rows"]:
            raise DataError("The report file is missing a required part.")
    gbm_test = _slice(report, "gbm", "test")
    curves = report.get("curves")
    if not isinstance(curves, dict) or not isinstance(curves.get("grid"), list) \
            or not isinstance(curves.get("validation"), list):
        raise DataError("The report has no threshold curves; train it again with the current code.")
    gbm_val = _slice(report, "gbm", "validation")
    test_scored = gbm_test is not None
    curve_test = _clean(curves["test"]) if test_scored and isinstance(curves.get("test"), list) else None
    return {
        "version": 1,
        "analysis": analysis,
        "main_model": {
            "version": str(report["model_version"]),
            "feature_set": str(report.get("feature_set", "unknown")),
            "threshold": gbm_val.get("threshold"),
            "best_iteration": report.get("best_iteration"),
            "rows": {k: report["rows"][k] for k in ("train", "validation", "test")},
            "features": len(report["features"]),
            "test_fraud": gbm_test.get("fraud_rows") if test_scored else None,
            "test_fraud_rate": gbm_test.get("fraud_rate") if test_scored else None,
            "test_scored": test_scored,
        },
        "models": [{"name": name, "validation": _slice(report, key, "validation"), "test": _slice(report, key, "test")}
                   for key, name in MODELS],
        "curve": {"grid": _clean(curves["grid"]), "validation": _clean(curves["validation"]), "test": curve_test},
        "top_features": [],
    }


def write_json(payload: dict, out) -> None:
    """Write the dashboard JSON to a new file (never overwrites)."""
    out = Path(out)
    tmp = out.with_suffix(out.suffix + ".tmp")
    made = False
    try:
        with open(tmp, "x", encoding="utf-8") as fh:
            made = True
            json.dump(payload, fh, indent=1, allow_nan=False)
        try:
            os.link(tmp, out)
        except FileExistsError:
            raise DataError("The output file already exists; choose a new name.") from None
    except FileExistsError:
        raise DataError("A temporary file from an earlier run is in the way; delete it and try again.") from None
    finally:
        if made:
            tmp.unlink(missing_ok=True)


# Power BI tables -------------------------------------------------------------------------------------------------
def _cell(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return format(value, ".12g") if abs(value) >= 1e-4 or value == 0 else format(value, ".10f").rstrip("0")
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def tables(payload: dict) -> dict:
    """The six-plus tables as {file name: (header, rows)}."""
    a, m = payload["analysis"], payload["main_model"]
    kpis = [("rows_analysed", a["rows"]), ("fraud_rows", a["fraud"]), ("fraud_rate", a.get("fraud_rate")),
            ("columns", a.get("columns")), ("columns_over_50_missing", a.get("columns_over_50_missing")),
            ("columns_with_no_missing", a.get("columns_with_no_missing")),
            ("model_version", m["version"]), ("feature_set", m["feature_set"]), ("threshold", m["threshold"]),
            ("best_iteration", m["best_iteration"]), ("features", m["features"]),
            ("train_rows", m["rows"]["train"]), ("validation_rows", m["rows"]["validation"]),
            ("test_rows", m["rows"]["test"]), ("test_fraud", m["test_fraud"]),
            ("test_fraud_rate", m["test_fraud_rate"])]
    models = []
    for entry in payload["models"]:
        for part in ("validation", "test"):
            met = entry[part]
            if met is not None:
                models.append([entry["name"], part] + [met.get(k) for k in
                                                       ("pr_auc", "roc_auc", "precision", "recall", "f1", "alerts")])
    curve = [[part, *[r.get(k) for k in ROW_KEYS]] for part in ("validation", "test")
             for r in (payload["curve"][part] or [])]
    groups = [[col, g["value"], g["rows"], g["fraud"], g["fraud_rate"]]
              for col, items in a["groups"].items() for g in items]
    return {
        "kpis.csv": (["metric", "value"], kpis),
        "models.csv": (["model", "slice", "pr_auc", "roc_auc", "precision", "recall", "f1", "alerts"], models),
        "threshold_curve.csv": (["slice", *ROW_KEYS], curve),
        "fraud_by_group.csv": (["group", "value", "rows", "fraud", "fraud_rate"], groups),
        "fraud_by_hour.csv": (["hour", "rows", "fraud_rate"],
                              [[h["hour"], h["rows"], h["fraud_rate"]] for h in a["hours"]]),
        "fraud_by_day.csv": (["day", "rows", "fraud", "fraud_rate"],
                             [[d["day"], d["rows"], d["fraud"], d["fraud_rate"]] for d in a["days"]]),
        "amount_bands.csv": (["from", "to", "rows", "fraud_rate"],
                             [[b["from"], b["to"], b["rows"], b["fraud_rate"]] for b in a["amount_bands"]]),
        "missing_columns.csv": (["column", "missing_share"],
                                [[c["column"], c["missing_share"]] for c in a["most_missing"]]),
        "amount_quantiles.csv": (["q", "legit", "fraud"],
                                 [[q["q"], q["legit"], q["fraud"]] for q in a["amount"]["quantiles"]]),
    }


def write_csvs(payload: dict, folder) -> list:
    """Write the tables into a folder; refuses before writing anything if one file already exists."""
    folder = Path(folder)
    try:
        built = tables(payload)
    except (KeyError, TypeError, AttributeError):
        raise DataError("The analysis file is missing a required part.") from None
    folder.mkdir(parents=True, exist_ok=True)
    if any((folder / name).exists() for name in built):
        raise DataError("A CSV file already exists in that folder; choose a new folder.")
    done = []
    try:
        for name, (header, rows) in built.items():
            with open(folder / name, "x", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(header)
                for row in rows:
                    writer.writerow([_cell(v) for v in row])
            done.append(folder / name)
    except FileExistsError:
        for f in done:
            f.unlink(missing_ok=True)
        raise DataError("A CSV file already exists in that folder; choose a new folder.") from None
    return done


def main(argv=None) -> int:
    """Command line entry point."""
    import argparse
    parser = argparse.ArgumentParser(description="Bundle the real-data report and analysis for the dashboard.")
    parser.add_argument("--report", required=True)
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--csv-dir", default=None)
    args = parser.parse_args(argv)
    try:
        payload = build(_load(args.report, "report"), _load(args.analysis, "analysis"))
        if Path(args.out).exists():
            raise DataError("The output file already exists; choose a new name.")
        if args.csv_dir:
            if any((Path(args.csv_dir) / name).exists() for name in tables(payload)):
                raise DataError("A CSV file already exists in that folder; choose a new folder.")
        write_json(payload, args.out)
        if args.csv_dir:
            write_csvs(payload, args.csv_dir)
    except DataError as err:
        print(f"Cannot build the dashboard file: {err}")
        return 2
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        print("Cannot build the dashboard file: an input or output file could not be used.")
        return 2
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
