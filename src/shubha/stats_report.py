"""Compute every number of the Statistics page (FR11) from one CSV and save it as statistics.json.

    python -m shubha.stats_report --input data/processed/clean.csv --out src/shubha/console/data/statistics.json
    python -m shubha.stats_report --input data/processed/clean.csv --out src/shubha/console/data/statistics.json --check

The file holds only aggregates (counts, estimates, intervals, p-values) and a `meta` block (input file name, row
count, sha256 of the input, date, git commit, versions). The console page reads this file and nothing else; it
never imports this module. `--markdown PATH` also writes the same numbers as tables for docs/statistics_tables.md.
`--check` recomputes everything and fails (exit 1) when a stored number differs.

The input must be the cleaned full data (clean.csv), never train_sample.csv (fraud is over-sampled to 6.2%) or a part
of the test set. Writing to the shipped file src/shubha/console/data/statistics.json needs exactly 6,362,620 rows
(the size of PaySim; --allow-small lifts this and the 1,000,000-row minimum, for test runs only),
so numbers from a small or synthetic CSV can never end up in the shipped file.
The CSV is read with only the five needed columns and compact types (clean.csv has 6.36 million rows).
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
MIN_ROWS_FOR_SHIPPED_FILE = 1_000_000
PAYSIM_ROWS = 6_362_620   # the cleaned PaySim file; the shipped file is only ever made from exactly this many rows
SHIPPED_JSON = Path(__file__).resolve().parent / "console" / "data" / "statistics.json"
COLUMNS = ["type", "amount", "oldbalanceOrg", "newbalanceOrig", "isFraud"]
DTYPES = {"type": "category", "amount": "float64", "oldbalanceOrg": "float64", "newbalanceOrig": "float64",
          "isFraud": "int8"}
REFUSED_INPUT_NAMES = ("train_sample.csv", "test_natural.csv", "console_range.csv")
VOLATILE_META = ("date", "git_commit", "python", "packages")  # not compared by --check
DEFAULT_TOLERANCE = 1e-6


class ReportError(Exception):
    """The input or an option is not usable; the message is a fixed sentence safe to print."""


def read_input(path) -> pd.DataFrame:
    """Read the five needed columns of the PaySim CSV with compact types."""
    path = Path(path)
    if path.name.lower() in REFUSED_INPUT_NAMES:
        raise ReportError(f"{path.name} is a sample or a part of the test set; use the full cleaned data (clean.csv)")
    if not path.is_file():
        raise ReportError("The input file does not exist")
    try:
        return pd.read_csv(path, usecols=COLUMNS, dtype=DTYPES)
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError):
        raise ReportError("The input file is not a PaySim CSV with the columns "
                          + ", ".join(COLUMNS) + " (and 0/1 labels)") from None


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
    """Raise ReportError unless the table has the columns, finite money values and 0/1 labels."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ReportError("The table is missing columns: " + ", ".join(missing))
    if len(df) == 0:
        raise ReportError("The input has no rows")
    for column in ("amount", "oldbalanceOrg", "newbalanceOrig"):
        if not np.all(np.isfinite(df[column].to_numpy(dtype=float))):
            raise ReportError(f"Column {column} has NaN or infinity; use the cleaned data (clean.csv)")
    if not df["isFraud"].isin([0, 1]).all():
        raise ReportError("isFraud must contain only 0 and 1")


def _group_block(log_values: np.ndarray, raw_values: np.ndarray) -> dict:
    """Mean, sample sd and median of log10(amount) and the median raw amount of one class."""
    return {"mean": float(np.mean(log_values)), "sd": float(np.std(log_values, ddof=1)),
            "median": float(np.median(log_values)), "median_amount": float(np.median(raw_values))}


def compute_statistics(df: pd.DataFrame, confidence: float = CONFIDENCE) -> dict:
    """Every number of the page, as a dict that follows stats_schema.SCHEMA (without the meta block).

    The input is a table with the columns type, amount, oldbalanceOrg, newbalanceOrig, isFraud. Amount-based tests
    use rows with amount > 0 (log10 of 0 is undefined); the type table and the Wilson intervals use every row,
    exactly as in docs/statistics.md. Raises ReportError when a class is missing or the data are not clean.
    """
    _check_frame(df)
    amount = df["amount"].to_numpy(dtype=float)
    flag = df["isFraud"].to_numpy(dtype=np.int8)
    valid = amount > 0
    fraud_mask, legit_mask = valid & (flag == 1), valid & (flag == 0)
    n_fraud, n_legit = int(fraud_mask.sum()), int(legit_mask.sum())
    if n_fraud < 2 or n_legit < 2:
        raise ReportError("At least two fraud and two legitimate rows with a positive amount are needed")
    log_fraud, log_legit = np.log10(amount[fraud_mask]), np.log10(amount[legit_mask])

    groups = {"rows": int(len(df)), "zero_amount_rows": int((~valid).sum()),
              "zero_amount_fraud": int(((~valid) & (flag == 1)).sum()), "analysed_rows": n_fraud + n_legit,
              "fraud_n": n_fraud, "legit_n": n_legit, "fraud_rate": float(flag.mean()),
              "fraud": _group_block(log_fraud, amount[fraud_mask]),
              "legit": _group_block(log_legit, amount[legit_mask])}

    fits = {}
    for label, values in (("fraud", log_fraud), ("legit", log_legit)):
        fitted = shubha_stats.fit_distributions(values)
        fits[label] = {name: {"n": item["n"], "params": {"a": item["params"].get("a"), "loc": item["params"]["loc"],
                                                         "scale": item["params"]["scale"]},
                              "ks_d": item["ks_d"], "ks_p": item["ks_p"], "log_likelihood": item["log_likelihood"],
                              "aic": item["aic"]} for name, item in fitted.items()}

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
    student = stats.ttest_ind(log_fraud, log_legit, equal_var=True)
    interval = shubha_stats.welch_mean_diff_ci(log_fraud, log_legit, confidence)
    mann = stats.mannwhitneyu(log_fraud, log_legit, alternative="two-sided")
    difference = {
        "confidence": confidence,
        "welch": {"t": float(welch.statistic), "df": interval["df"], "p_value": float(welch.pvalue),
                  "diff": interval["diff"], "se": interval["se"], "lower": interval["lower"],
                  "upper": interval["upper"], "ratio": 10 ** interval["diff"], "ratio_lower": 10 ** interval["lower"],
                  "ratio_upper": 10 ** interval["upper"]},
        "student": {"t": float(student.statistic), "df": float(n_fraud + n_legit - 2),
                    "p_value": float(student.pvalue)},
        "sd_ratio": groups["fraud"]["sd"] / groups["legit"]["sd"],
        "mann_whitney": {"u": float(mann.statistic), "p_value": float(mann.pvalue)},
        "effect_sizes": {"cohens_d": shubha_stats.cohens_d(log_fraud, log_legit),
                         "cles": shubha_stats.common_language_effect_size(mann.statistic, n_fraud, n_legit),
                         "rank_biserial": shubha_stats.rank_biserial(mann.statistic, n_fraud, n_legit)}}

    chi2, p_value, dof, expected = stats.chi2_contingency(table.to_numpy())
    association = {
        "chi_square": {"statistic": float(chi2), "df": int(dof), "p_value": float(p_value), "n": n_all,
                       "min_expected": float(expected.min()), "cells_below_five": int((expected < 5).sum())},
        "cramers_v": shubha_stats.cramers_v(float(chi2), n_all, table.shape),
        "table": [{"type": str(name), "legit": int(row[0]), "fraud": int(row[1])} for name, row in table.iterrows()]}

    log_all = np.concatenate([log_fraud, log_legit])
    flag_all = np.concatenate([np.ones(n_fraud), np.zeros(n_legit)])
    correlation = {"rows": n_fraud + n_legit, "fraud": n_fraud,
                   "point_biserial": shubha_stats.point_biserial(log_all, flag_all, confidence),
                   "spearman": shubha_stats.correlation_with_ci(log_all, flag_all, "spearman", confidence)}
    del log_all, flag_all

    wanted = df["type"].isin(shubha_stats.REGRESSION_TYPES).to_numpy()
    subset = df.loc[wanted]
    prepared = shubha_stats.prepare_fraud_regression_data(
        subset["type"].astype(str).to_numpy(), subset["amount"].to_numpy(), subset["oldbalanceOrg"].to_numpy(),
        subset["newbalanceOrig"].to_numpy(), subset["isFraud"].to_numpy())
    prepared["rows_other_types"] = int((~wanted).sum())
    regression = _regression_block(shubha_stats.fraud_regression_analysis(prepared, confidence))

    return {"schema_version": SCHEMA_VERSION, "groups": groups, "fits": fits,
            "intervals": {"confidence": confidence, "wilson": wilson_rows}, "difference": difference,
            "association": association, "correlation": correlation, "regression": regression}


_FIT_KEYS = ("status", "n", "events", "converged", "iterations", "terms", "log_likelihood", "null_log_likelihood",
             "mcfadden_r2", "aic", "warnings")


def _regression_block(analysis: dict) -> dict:
    """Keep only the whitelisted keys of the regression analysis (no per-row data can pass through here)."""
    def fit(result):
        if result is None:
            return None
        return {key: result[key] for key in _FIT_KEYS}

    linearity = analysis["linearity"]
    block = {"confidence": analysis["confidence"], "population": analysis["population"],
             "emptied_table": analysis["emptied_table"], "ml": fit(analysis["ml"]),
             "penalised": fit(analysis["penalised"]), "within_emptied": fit(analysis["within_emptied"]),
             "vif": analysis["vif"],
             "linearity": None if linearity is None else {k: linearity[k] for k in (
                 "slope", "intercept", "r_squared", "max_abs_gap", "bins")},
             "notes": analysis["notes"]}
    return block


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
             "Generated by `python -m shubha.stats_report`; do not edit by hand. PaySim is synthetic data.", "",
             f"Source: `{meta['input_file']}`, {format_count(meta['rows'])} rows, sha256 `{meta['sha256']}`, "
             f"date {meta['date']}.", ""]
    lines += ["## Groups (rows with amount above zero)", ""]
    lines += _table(["Class", "n", "mean log10 amount", "sd", "median log10", "median amount"], [
        [label, format_count(groups[key + "_n"]), format_number(groups[key]["mean"]), format_number(groups[key]["sd"]),
         format_number(groups[key]["median"]), format_number(groups[key]["median_amount"], 2)]
        for label, key in (("Fraud", "fraud"), ("Legitimate", "legit"))])
    lines += ["## Distribution fit of log10(amount)", ""]
    fit_rows = []
    for label, key in (("Fraud", "fraud"), ("Legitimate", "legit")):
        for name in ("norm", "skewnorm"):
            fit = document["fits"][key][name]
            params = fit["params"]
            fit_rows.append([label, name, format_count(fit["n"]), format_number(params["loc"], 3),
                             format_number(params["scale"], 3), format_number(params["a"], 3),
                             format_number(fit["ks_d"]), format_p(fit["ks_p"]), format_number(fit["aic"], 1)])
    lines += _table(["Class", "Distribution", "n", "loc", "scale", "shape a", "KS D", "KS p", "AIC"], fit_rows)
    lines += ["## Fraud rate by type (Wilson interval)", ""]
    lines += _table(["Type", "n", "Fraud", "Rate", "Lower", "Upper"], [
        [r["type"], format_count(r["n"]), format_count(r["fraud"]), format_percent(r["rate"], 4),
         format_percent(r["lower"], 6), format_percent(r["upper"], 6)] for r in document["intervals"]["wilson"]])
    d = document["difference"]
    welch = d["welch"]
    lines += ["## Amounts: fraud against legitimate", ""]
    lines += _table(["Quantity", "Value", "Lower", "Upper"], [
        ["Mean difference of log10 amount", format_number(welch["diff"]), format_number(welch["lower"]),
         format_number(welch["upper"])],
        ["Ratio of typical amounts", format_number(welch["ratio"]), format_number(welch["ratio_lower"]),
         format_number(welch["ratio_upper"])]])
    lines += _table(["Test", "Statistic", "df", "p"], [
        ["Welch t", format_number(welch["t"]), format_number(welch["df"], 2), format_p(welch["p_value"])],
        ["Student t (comparison)", format_number(d["student"]["t"]), format_number(d["student"]["df"], 0),
         format_p(d["student"]["p_value"])],
        ["Mann-Whitney U", format_number(d["mann_whitney"]["u"], 1), "", format_p(d["mann_whitney"]["p_value"])]])
    sizes = d["effect_sizes"]
    lines += _table(["Effect size", "Value"], [["Cohen's d", format_number(sizes["cohens_d"])],
                                              ["CLES", format_number(sizes["cles"])],
                                              ["Rank-biserial", format_number(sizes["rank_biserial"])],
                                              ["SD ratio (fraud / legitimate)", format_number(d["sd_ratio"])]])
    chi = document["association"]["chi_square"]
    lines += ["## Type and fraud", ""]
    lines += _table(["Quantity", "Value"], [
        ["Chi-square", format_number(chi["statistic"])], ["df", format_count(chi["df"])],
        ["p", format_p(chi["p_value"])], ["Cramer's V", format_number(document["association"]["cramers_v"])],
        ["Smallest expected count", format_number(chi["min_expected"], 2)],
        ["Cells with expected count below five", format_count(chi["cells_below_five"])]])
    lines += ["## Correlation of log10(amount) with the fraud flag", ""]
    lines += _table(["Coefficient", "r", "Lower", "Upper", "p", "Interval method"], [
        [c["method"], format_number(c["r"]), format_number(c["lower"]), format_number(c["upper"]),
         format_p(c["p_value"]), c["ci_method"]]
        for c in (document["correlation"]["point_biserial"], document["correlation"]["spearman"])])
    reg = document["regression"]
    lines += ["## Logistic regression (TRANSFER and CASH_OUT rows)", ""]
    pop = reg["population"]
    lines += [f"Rows used: {format_count(pop['n'])} ({format_count(pop['fraud'])} fraud). Dropped: "
              f"{format_count(pop['rows_dropped_nonpositive_amount'])} with amount zero or less, "
              f"{format_count(pop['rows_dropped_non_finite'])} with NaN or infinity. Other types: "
              f"{format_count(pop['rows_other_types'])} rows (no fraud, complete separation).", ""]
    et = reg["emptied_table"]
    lines += _table(["", "Fraud", "Legitimate"], [
        ["Account emptied", format_count(et["emptied_fraud"]), format_count(et["emptied_legit"])],
        ["Not emptied", format_count(et["not_emptied_fraud"]), format_count(et["not_emptied_legit"])]])
    for title, key in (("Maximum likelihood", "ml"), ("Penalised (Firth)", "penalised"),
                       ("Among rows that emptied the account", "within_emptied")):
        fit = reg[key]
        if not fit:
            continue
        lines += [f"### {title}: status `{fit['status']}`", ""]
        if fit["terms"]:
            lines += _table(["Term", "Coefficient", "SE", "Odds ratio", "Lower", "Upper", "p"], [
                [t["name"], format_number(t["coef"]), format_number(t["se"]), format_ratio(t["odds_ratio"]),
                 format_ratio(t["or_lower"]), format_ratio(t["or_upper"]), format_p(t["p_value"])]
                for t in fit["terms"]])
    if reg["vif"]:
        lines += ["### Variance inflation factors", ""]
        lines += _table(["Predictor", "VIF"], [[k, format_number(v)] for k, v in reg["vif"].items()])
    return "\n".join(lines).rstrip("\n") + "\n"


def _build_parser() -> argparse.ArgumentParser:
    """The command-line options."""
    parser = argparse.ArgumentParser(prog="python -m shubha.stats_report", description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", required=True, help="the cleaned PaySim CSV (data/processed/clean.csv)")
    parser.add_argument("--out", default=str(SHIPPED_JSON), help="the JSON file to write (default: the shipped file)")
    parser.add_argument("--markdown", help="also write the numbers as markdown tables to this file")
    parser.add_argument("--check", action="store_true",
                        help="recompute and fail when a number in --out (and in --markdown) differs")
    parser.add_argument("--allow-small", action="store_true",
                        help="let a CSV that is not the full PaySim size (6,362,620 rows) write the shipped file "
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
    if _same_file(args.out, SHIPPED_JSON) and document["meta"]["rows"] != PAYSIM_ROWS and not args.allow_small:
        print(f"Error: the shipped file is made only from the cleaned PaySim file ({PAYSIM_ROWS:,} rows), "
              f"not from an input with {document['meta']['rows']:,} rows (use --allow-small only for a test run)",
              file=sys.stderr)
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
