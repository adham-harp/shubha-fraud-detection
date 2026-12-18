"""Compute every number of the Statistics page (FR11) and of the Dashboard charts from the TRAINING sample of
Shubha-Sim and save them as statistics.json.

    python -m shubha.stats_report --input data/processed/sim/train_sample.csv
        --out src/shubha/console/data/statistics.json
    python -m shubha.stats_report --input data/processed/sim/train_sample.csv
    --out src/shubha/console/data/statistics.json --check

The file holds only aggregates (counts, estimates, intervals, p-values, fraud rates by group) and a `meta` block (input
file name, row count, sha256 of the input, date, git commit, versions). The console pages read this file and nothing
else; they never import this module. `--markdown PATH` also writes the same numbers as tables for
docs/statistics_tables.md. `--check` recomputes everything and fails (exit 1) when a stored number differs.

The input must be the training sample (train_sample.csv), never the test set, the console range or the held-out range
(data_split.md): they are refused by name. Writing to the shipped file needs at least 400,000 rows (--allow-small
lifts this, for test runs only), so numbers from a small or invented CSV can never end up in the shipped file.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from shubha import stats as shubha_stats
from shubha.stats_schema import (
    SCHEMA_VERSION,
    format_count,
    format_number,
    format_p,
    format_percent,
    format_ratio,
    unexpected_keys,
)

CONFIDENCE = 0.95
MIN_ROWS_FOR_SHIPPED_FILE = 400_000
SHIPPED_JSON = Path(__file__).resolve().parent / "console" / "data" / "statistics.json"
COLUMNS = ["step", "type", "isFraud", "amount_vs_avg", "new_device", "location_change", "new_recipient",
           "recipient_reports", "failed_logins_24h", "tx_count_1h"]
DTYPES = {"step": "int32", "type": "category", "isFraud": "int8", "amount_vs_avg": "float64", "new_device": "int8",
          "location_change": "category", "new_recipient": "int8", "recipient_reports": "int32",
          "failed_logins_24h": "int32", "tx_count_1h": "int32"}
REFUSED_INPUT_NAMES = ("test_natural.csv", "held_out.csv", "console_range.csv", "clean.csv")
VOLATILE_META = ("date", "git_commit", "python", "packages")  # not compared by --check
DEFAULT_TOLERANCE = 1e-6
HOUR_BANDS = (("night (00-05)", 0, 5), ("morning (06-11)", 6, 11), ("afternoon (12-17)", 12, 17),
              ("evening (18-23)", 18, 23))
# the regression terms: name -> how it is built from the table
TERMS = ("new_device", "new_recipient", "recipient_reports_1plus", "failed_logins_1plus",
         "log2_amount_vs_avg", "tx_count_1h_2plus")


class ReportError(Exception):
    """The input or an option is not usable; the message is a fixed sentence safe to print."""


def read_input(path) -> pd.DataFrame:
    """Read the needed columns of the Shubha-Sim training CSV with compact types."""
    path = Path(path)
    if path.name.lower() in REFUSED_INPUT_NAMES:
        raise ReportError(f"{path.name} is part of the test data or the cleaned full file; "
                          "use the training sample (train_sample.csv)")
    if not path.is_file():
        raise ReportError("The input file does not exist")
    try:
        return pd.read_csv(path, usecols=COLUMNS, dtype=DTYPES)
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError):
        raise ReportError("The input file is not a Shubha-Sim CSV with the columns "
                          + ", ".join(COLUMNS)) from None


def file_sha256(path) -> str:
    """The sha256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit() -> str | None:
    """The current git commit of the project (with '+dirty' when files changed), or None when git is not usable."""
    root = Path(__file__).resolve().parents[2]
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10)
        if head.returncode != 0 or len(head.stdout.strip()) != 40:
            return None
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                               capture_output=True, text=True, timeout=10)
        return head.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


def build_meta(path, rows: int) -> dict:
    """The meta block: file name (no folder), row count, sha256, UTC date, git commit, python and package versions."""
    packages = {}
    for name in ("numpy", "pandas", "scipy", "statsmodels"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {"input_file": Path(path).name, "rows": int(rows), "sha256": file_sha256(path),
            "date": datetime.now(timezone.utc).date().isoformat(), "git_commit": _git_commit(),
            "python": platform.python_version(), "packages": packages}


def _check_frame(df: pd.DataFrame) -> None:
    """Raise ReportError unless the table has the columns, finite numbers and 0/1 labels."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ReportError("The table is missing columns: " + ", ".join(missing))
    if len(df) == 0:
        raise ReportError("The input has no rows")
    if not np.all(np.isfinite(df["amount_vs_avg"].to_numpy(dtype=float))):
        raise ReportError("Column amount_vs_avg has NaN or infinity")
    for column in ("isFraud", "new_device", "new_recipient"):
        if not df[column].isin([0, 1]).all():
            raise ReportError(f"{column} must contain only 0 and 1")


def _group_block(log_values: np.ndarray, ratios: np.ndarray) -> dict:
    """Mean, sample sd and median of log10(amount_vs_avg) of one class, and the median amount_vs_avg."""
    return {"mean": float(np.mean(log_values)), "sd": float(np.std(log_values, ddof=1)),
            "median": float(np.median(log_values)), "median_ratio": float(np.median(ratios))}


def _rate_rows(df: pd.DataFrame, variable: str, values) -> list:
    """Fraud count and rate per value of one grouping column (or of an array of group names)."""
    frame = pd.DataFrame({"value": np.asarray(values).astype(str), "isFraud": df["isFraud"].to_numpy()})
    counts = frame.groupby("value").agg(n=("isFraud", "size"), fraud=("isFraud", "sum"))
    return [{"variable": variable, "value": str(name), "n": int(row.n), "fraud": int(row.fraud),
             "rate": float(row.fraud) / float(row.n)} for name, row in counts.iterrows()]


def _hour_band(step: np.ndarray) -> np.ndarray:
    hour = (step.astype(int) - 1) % 24
    names = np.empty(len(hour), dtype=object)
    for name, low, high in HOUR_BANDS:
        names[(hour >= low) & (hour <= high)] = name
    return names


def _chi_row(name: str, table: np.ndarray) -> dict:
    chi2, p_value, dof, _ = stats.chi2_contingency(table)
    return {"name": name, "statistic": float(chi2), "df": int(dof), "p_value": float(p_value),
            "cramers_v": shubha_stats.cramers_v(float(chi2), int(table.sum()), table.shape), "n": int(table.sum())}


def _regression_block(df: pd.DataFrame, confidence: float) -> dict:
    """Logistic regression of fraud on the six chosen predictors (odds ratios), plus the VIF of the predictors."""
    ratio = df["amount_vs_avg"].to_numpy(dtype=float)
    keep = ratio > 0
    sub = df.loc[keep]
    columns = {"new_device": sub["new_device"].to_numpy(dtype=float),
               "new_recipient": sub["new_recipient"].to_numpy(dtype=float),
               "recipient_reports_1plus": (sub["recipient_reports"].to_numpy() >= 1).astype(float),
               "failed_logins_1plus": (sub["failed_logins_24h"].to_numpy() >= 1).astype(float),
               "log2_amount_vs_avg": np.log2(sub["amount_vs_avg"].to_numpy(dtype=float)),
               "tx_count_1h_2plus": (sub["tx_count_1h"].to_numpy() >= 2).astype(float)}
    x = np.column_stack([columns[name] for name in TERMS])
    y = sub["isFraud"].to_numpy(dtype=float)
    fit = shubha_stats.logistic_fit(x, y, list(TERMS), confidence)
    notes = ["rows_not_independent", "synthetic_patterns"]
    if fit["status"] in ("quasi_separation", "perfect_separation", "not_converged"):
        fit = shubha_stats.firth_fit(x, y, list(TERMS), confidence)
        notes.append("ml_not_reliable")
    try:
        vif = [{"name": k, "vif": v} for k, v in shubha_stats.variance_inflation(x, list(TERMS)).items()]
    except ValueError:
        vif, notes = [], notes + ["vif_undefined"]
    keys = ("status", "n", "events", "converged", "iterations", "terms", "log_likelihood", "null_log_likelihood",
            "mcfadden_r2", "aic", "warnings")
    return {"confidence": confidence, "fit": {key: fit[key] for key in keys}, "vif": vif, "notes": notes}


def compute_statistics(df: pd.DataFrame, confidence: float = CONFIDENCE) -> dict:
    """Every number of the page, as a dict that follows stats_schema.SCHEMA (without the meta block).

    The input is the training table (see COLUMNS). The amount tests use log10(amount_vs_avg) of the rows with
    amount_vs_avg above zero; the type table, the Wilson intervals and the rates use every row.
    Raises ReportError when a class is missing or the data are not clean.
    """
    _check_frame(df)
    ratio = df["amount_vs_avg"].to_numpy(dtype=float)
    flag = df["isFraud"].to_numpy(dtype=np.int8)
    valid = ratio > 0
    fraud_mask, legit_mask = valid & (flag == 1), valid & (flag == 0)
    n_fraud, n_legit = int(fraud_mask.sum()), int(legit_mask.sum())
    if n_fraud < 2 or n_legit < 2:
        raise ReportError("At least two fraud and two legitimate rows with a positive amount_vs_avg are needed")
    log_fraud, log_legit = np.log10(ratio[fraud_mask]), np.log10(ratio[legit_mask])
    groups = {"rows": int(len(df)), "analysed_rows": n_fraud + n_legit, "fraud_n": n_fraud, "legit_n": n_legit,
              "fraud_rate": float(flag.mean()),
              "fraud": _group_block(log_fraud, ratio[fraud_mask]), "legit": _group_block(log_legit, ratio[legit_mask])}

    table = (df.groupby(["type", "isFraud"], observed=True).size().unstack(fill_value=0)
             .reindex(columns=[0, 1], fill_value=0).sort_index())
    table = table[table.sum(axis=1) > 0]
    wilson_rows = []
    for name, row in table.iterrows():
        n, k = int(row[0] + row[1]), int(row[1])
        low, high = shubha_stats.wilson_interval(k, n, confidence)
        wilson_rows.append({"type": str(name), "n": n, "fraud": k, "rate": k / n, "lower": low, "upper": high})
    n_all, k_all = int(len(df)), int(flag.sum())
    low, high = shubha_stats.wilson_interval(k_all, n_all, confidence)
    wilson_rows.append({"type": "OVERALL", "n": n_all, "fraud": k_all, "rate": k_all / n_all, "lower": low,
                        "upper": high})

    welch = stats.ttest_ind(log_fraud, log_legit, equal_var=False)
    interval = shubha_stats.welch_mean_diff_ci(log_fraud, log_legit, confidence)
    mann = stats.mannwhitneyu(log_fraud, log_legit, alternative="two-sided")
    difference = {
        "confidence": confidence,
        "welch": {"t": float(welch.statistic), "df": interval["df"], "p_value": float(welch.pvalue),
                  "diff": interval["diff"], "se": interval["se"], "lower": interval["lower"],
                  "upper": interval["upper"], "ratio": 10 ** interval["diff"], "ratio_lower": 10 ** interval["lower"],
                  "ratio_upper": 10 ** interval["upper"]},
        "sd_ratio": groups["fraud"]["sd"] / groups["legit"]["sd"],
        "mann_whitney": {"u": float(mann.statistic), "p_value": float(mann.pvalue)},
        "effect_sizes": {"cohens_d": shubha_stats.cohens_d(log_fraud, log_legit),
                         "cles": shubha_stats.common_language_effect_size(mann.statistic, n_fraud, n_legit),
                         "rank_biserial": shubha_stats.rank_biserial(mann.statistic, n_fraud, n_legit)}}

    chi = _chi_row("type", table.to_numpy())
    expected = stats.chi2_contingency(table.to_numpy())[3]
    others = []
    for column in ("new_device", "location_change"):
        pair = pd.crosstab(df[column].astype(str), df["isFraud"]).reindex(columns=[0, 1], fill_value=0)
        others.append(_chi_row(column, pair.to_numpy()))
    association = {
        "chi_square": {"statistic": chi["statistic"], "df": chi["df"], "p_value": chi["p_value"], "n": n_all,
                       "min_expected": float(expected.min()), "cells_below_five": int((expected < 5).sum())},
        "cramers_v": chi["cramers_v"],
        "table": [{"type": str(name), "legit": int(row[0]), "fraud": int(row[1])} for name, row in table.iterrows()],
        "others": others}

    ratio_valid, flag_valid = ratio[valid], flag[valid].astype(float)
    correlation = {"rows": n_fraud + n_legit, "fraud": n_fraud,
                   "point_biserial": shubha_stats.point_biserial(ratio_valid, flag_valid, confidence),
                   "spearman": shubha_stats.correlation_with_ci(ratio_valid, flag_valid, "spearman", confidence)}

    rates = _rate_rows(df, "type", df["type"].astype(str))
    rates += _rate_rows(df, "location_change", df["location_change"].astype(str))
    rates += _rate_rows(df, "new_device", np.where(df["new_device"].to_numpy() == 1, "new device", "known device"))
    rates += _rate_rows(df, "hour_band", _hour_band(df["step"].to_numpy()))
    return {"schema_version": SCHEMA_VERSION, "groups": groups,
            "intervals": {"confidence": confidence, "wilson": wilson_rows}, "difference": difference,
            "association": association, "correlation": correlation,
            "regression": _regression_block(df, confidence), "rates": rates}


def to_jsonable(value):
    """Convert numpy values to plain Python and every NaN or infinity to None (JSON has no NaN)."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def build_report(path, confidence: float = CONFIDENCE) -> dict:
    """Read the CSV, compute everything and return the full document (meta first). Raises ReportError."""
    df = read_input(path)
    body = compute_statistics(df, confidence)
    rows = len(df)
    del df
    document = {"schema_version": body.pop("schema_version"), "meta": build_meta(path, rows)}
    document.update(body)
    document = to_jsonable(document)
    stray = unexpected_keys(document)
    if stray:   # a bug here would put an unreviewed key (maybe data) into a shipped file
        raise ReportError("The report has keys that are not in the whitelist: " + ", ".join(stray[:5]))
    return document


def dumps(document: dict) -> str:
    """The JSON text of a document: indented, keys in insertion order, no NaN allowed."""
    return json.dumps(document, indent=2, allow_nan=False) + "\n"


def _without_date(text: str) -> str:
    """The markdown text with the generation date blanked, so --check does not fail the day after generation."""
    return re.sub(r"date \d{4}-\d{2}-\d{2}\.", "date DATE.", text)


def write_text_atomically(path, text: str) -> None:
    """Write a file through a temporary file in the same folder, so a stopped run never leaves a half file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)   # new file, never a link
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as out:
            out.write(text)
        os.replace(name, path)
    except BaseException:
        if os.path.exists(name):
            os.unlink(name)
        raise


def flatten(value, prefix: str = "") -> dict:
    """Turn nested dicts and lists into {'a.b[0].c': leaf} so two documents can be compared leaf by leaf."""
    flat = {}
    if isinstance(value, dict):
        for key, item in value.items():
            flat.update(flatten(item, f"{prefix}{key}."))
    elif isinstance(value, list):
        if not value:
            flat[prefix.rstrip(".") + "[]"] = 0
        for number, item in enumerate(value):
            flat.update(flatten(item, f"{prefix.rstrip('.')}[{number}]."))
    else:
        flat[prefix.rstrip(".")] = value
    return flat


def differences(stored: dict, fresh: dict, tolerance: float = DEFAULT_TOLERANCE) -> list:
    """List what differs between two documents ('path: stored X, recomputed Y'); numbers use a relative tolerance.

    The meta fields that change on every run (date, git commit, python and package versions) are not compared.
    """
    def strip(document):
        meta = {k: v for k, v in (document.get("meta") or {}).items() if k not in VOLATILE_META}
        return {**document, "meta": meta}

    old, new = flatten(strip(stored)), flatten(strip(fresh))
    problems = []
    for path in sorted(set(old) | set(new)):
        if path not in old:
            problems.append(f"{path}: not stored, recomputed {new[path]!r}")
        elif path not in new:
            problems.append(f"{path}: stored {old[path]!r}, not recomputed")
        else:
            a, b = old[path], new[path]
            both_numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b))
            if both_numbers and math.isclose(a, b, rel_tol=tolerance, abs_tol=1e-12):
                continue
            if a != b or isinstance(a, bool) != isinstance(b, bool):
                problems.append(f"{path}: stored {a!r}, recomputed {b!r}")
    return problems


def _row(cells) -> str:
    """One markdown table row."""
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _table(header, rows) -> list:
    """A markdown table as a list of lines."""
    return [_row(header), _row(["---"] * len(header))] + [_row(r) for r in rows] + [""]


def render_markdown(document: dict) -> str:
    """The numbers of a document as markdown tables (for docs/statistics_tables.md). Every cell comes from the JSON."""
    meta, groups = document["meta"], document["groups"]
    lines = ["# Statistics tables", "",
             "Generated by `python -m shubha.stats_report`; do not edit by hand. Shubha-Sim is synthetic data.", "",
             f"Source: `{meta['input_file']}` (training sample), {format_count(meta['rows'])} rows, "
             f"sha256 `{meta['sha256']}`, date {meta['date']}.", ""]
    lines += ["## Amount compared with the customer's usual amount (log10 of amount_vs_avg)", ""]
    lines += _table(["Class", "n", "mean", "sd", "median", "median amount_vs_avg"], [
        [label, format_count(groups[key + "_n"]), format_number(groups[key]["mean"]), format_number(groups[key]["sd"]),
         format_number(groups[key]["median"]), format_number(groups[key]["median_ratio"], 2)]
        for label, key in (("Fraud", "fraud"), ("Legitimate", "legit"))])
    lines += ["## Fraud rate by type (Wilson interval)", ""]
    lines += _table(["Type", "n", "Fraud", "Rate", "Lower", "Upper"], [
        [r["type"], format_count(r["n"]), format_count(r["fraud"]), format_percent(r["rate"], 2),
         format_percent(r["lower"], 2), format_percent(r["upper"], 2)] for r in document["intervals"]["wilson"]])
    d = document["difference"]
    welch = d["welch"]
    lines += ["## Amount against usual: fraud against legitimate", ""]
    lines += _table(["Quantity", "Value", "Lower", "Upper"], [
        ["Mean difference of log10", format_number(welch["diff"]), format_number(welch["lower"]),
         format_number(welch["upper"])],
        ["Ratio of typical relative amounts", format_number(welch["ratio"]), format_number(welch["ratio_lower"]),
         format_number(welch["ratio_upper"])]])
    lines += _table(["Test", "Statistic", "df", "p"], [
        ["Welch t", format_number(welch["t"]), format_number(welch["df"], 2), format_p(welch["p_value"])],
        ["Mann-Whitney U", format_number(d["mann_whitney"]["u"], 1), "", format_p(d["mann_whitney"]["p_value"])]])
    sizes = d["effect_sizes"]
    lines += _table(["Effect size", "Value"], [["Cohen's d", format_number(sizes["cohens_d"])],
                                              ["CLES", format_number(sizes["cles"])],
                                              ["Rank-biserial", format_number(sizes["rank_biserial"])],
                                              ["SD ratio (fraud / legitimate)", format_number(d["sd_ratio"])]])
    chi = document["association"]["chi_square"]
    lines += ["## Association with fraud (chi-square and Cramer's V)", ""]
    lines += _table(["Variable", "Chi-square", "df", "p", "Cramer's V"],
                    [["type", format_number(chi["statistic"]), format_count(chi["df"]), format_p(chi["p_value"]),
                      format_number(document["association"]["cramers_v"])]]
                    + [[o["name"], format_number(o["statistic"]), format_count(o["df"]), format_p(o["p_value"]),
                        format_number(o["cramers_v"])] for o in document["association"]["others"]])
    lines += ["## Correlation of amount_vs_avg with the fraud flag", ""]
    lines += _table(["Coefficient", "r", "Lower", "Upper", "p", "Interval method"], [
        [c["method"], format_number(c["r"]), format_number(c["lower"]), format_number(c["upper"]),
         format_p(c["p_value"]), c["ci_method"]]
        for c in (document["correlation"]["point_biserial"], document["correlation"]["spearman"])])
    reg = document["regression"]
    fit = reg["fit"]
    lines += [f"## Logistic regression: status `{fit['status']}`", ""]
    if fit["terms"]:
        lines += _table(["Term", "Coefficient", "SE", "Odds ratio", "Lower", "Upper", "p"], [
            [t["name"], format_number(t["coef"]), format_number(t["se"]), format_ratio(t["odds_ratio"]),
             format_ratio(t["or_lower"]), format_ratio(t["or_upper"]), format_p(t["p_value"])]
            for t in fit["terms"]])
    if reg["vif"]:
        lines += ["### Variance inflation factors", ""]
        lines += _table(["Predictor", "VIF"], [[v["name"], format_number(v["vif"])] for v in reg["vif"]])
    lines += ["## Fraud rate by group (training sample)", ""]
    lines += _table(["Variable", "Group", "n", "Fraud", "Rate"], [
        [r["variable"], r["value"], format_count(r["n"]), format_count(r["fraud"]), format_percent(r["rate"], 2)]
        for r in document["rates"]])
    return "\n".join(lines).rstrip("\n") + "\n"


def _build_parser() -> argparse.ArgumentParser:
    """The command-line options."""
    parser = argparse.ArgumentParser(prog="python -m shubha.stats_report", description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", required=True, help="the Shubha-Sim training sample "
        "(data/processed/sim/train_sample.csv)")
    parser.add_argument("--out", default=str(SHIPPED_JSON), help="the JSON file to write (default: the shipped file)")
    parser.add_argument("--markdown", help="also write the numbers as markdown tables to this file")
    parser.add_argument("--check", action="store_true",
                        help="recompute and fail when a number in --out (and in --markdown) differs")
    parser.add_argument("--allow-small", action="store_true",
                        help="let a CSV with fewer than 400,000 rows write the shipped file "
                             "(tests only)")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE,
                        help="relative tolerance for --check (default 1e-6)")
    return parser


def _same_file(a, b) -> bool:
    """True when two paths point at the same place (the file need not exist)."""
    return Path(a).resolve() == Path(b).resolve()


def _may_replace(path: Path, kind: str) -> bool:
    """A new file may always be written; an existing one only when this command wrote it (stats file or tables)."""
    if not path.exists():
        return True
    try:
        if kind == "json":
            stored = json.loads(path.read_text(encoding="utf-8"))
            return isinstance(stored, dict) and "schema_version" in stored
        return path.read_text(encoding="utf-8").startswith("# Statistics tables")
    except (OSError, ValueError):
        return False


def main(argv=None) -> int:
    """Run the command. Returns 0 on success, 1 when --check finds a difference, 2 for a usage or input problem."""
    args = _build_parser().parse_args(argv)
    for flag, target in (("--out", args.out), ("--markdown", args.markdown)):
        if target and _same_file(target, args.input):
            print(f"Error: {flag} is the input file; the report would be written over the data", file=sys.stderr)
            return 2
    if args.markdown and _same_file(args.markdown, args.out):
        print("Error: --markdown and --out are the same file", file=sys.stderr)
        return 2
    try:
        document = build_report(args.input)
    except ReportError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    markdown = render_markdown(document)
    if args.check:
        out = Path(args.out)
        try:
            stored = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print("Error: the stored statistics file is missing or not valid JSON", file=sys.stderr)
            return 2
        if not isinstance(stored, dict):
            print("Error: the stored statistics file is not a JSON object", file=sys.stderr)
            return 2
        problems = differences(stored, document, args.tolerance)
        if args.markdown:
            try:
                saved = Path(args.markdown).read_text(encoding="utf-8").replace("\r\n", "\n")
            except OSError:
                saved = ""
            if _without_date(saved) != _without_date(markdown):
                problems.append(f"{args.markdown}: the markdown tables differ from the recomputed ones")
        if problems:
            print(f"The stored numbers differ from the recomputed ones ({len(problems)} differences):", file=sys.stderr)
            for line in problems[:20]:
                print("  " + line, file=sys.stderr)
            return 1
        print("All stored numbers match the recomputed ones.")
        return 0
    if _same_file(args.out, SHIPPED_JSON) and document["meta"]["rows"] < MIN_ROWS_FOR_SHIPPED_FILE \
            and not args.allow_small:
        print(f"Error: the input has {document['meta']['rows']:,} rows; the shipped file needs at least "
              f"{MIN_ROWS_FOR_SHIPPED_FILE:,} (use --allow-small only for a test run)", file=sys.stderr)
        return 2
    for target, kind in ((args.out, "json"), (args.markdown, "markdown")):
        if target and not _may_replace(Path(target), kind):
            print(f"Error: {target} already exists and is not a file this command wrote; it is not replaced",
                  file=sys.stderr)
            return 2
    write_text_atomically(args.out, dumps(document))
    print(f"Wrote {args.out}")
    if args.markdown:
        write_text_atomically(args.markdown, markdown)
        print(f"Wrote {args.markdown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
