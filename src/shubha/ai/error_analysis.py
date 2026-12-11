"""Offline error analysis of the Naive Bayes model on the TRAINING validation split.

What it does
- Reads ONE file, the training sample given by --train, and reproduces the validation split of
  `shubha.ai.train` (stratified 80/20, seed 42). The balancing strategy and the threshold come from the
  same validation comparison as in training (`train.compare_strategies`, nothing is logged).
- Fits Naive Bayes on the 80% fit part and looks at the errors on the 20% validation part: the confusion
  matrix, errors and precision / recall / F1 (with Wilson intervals) per slice (transaction type, amount band,
  sender-account state, rules), the cases where the model and the rules disagree, and the plain-words reasons
  that were shown on the false positives.
- Writes markdown tables only: counts and rates, never a row, an amount or an account name.

Safety (docs/data_split.md)
- This tool is NOT part of the console and never touches the held-out range (steps 251-743 of the natural-rate
  test set). A file whose name contains `test_natural`, `console_range` or `clean` is refused, and so is a CSV
  that looks like the natural-rate test set (steps above 250 and a fraud share under 1%).
- It never loads a saved model file (models/*.json) and never reads test labels.
- An existing --out is never overwritten; the output is written to `<out>.part` and renamed when complete.

Usage (from the project root):
    python -m shubha.ai.error_analysis --train data/processed/train_sample.csv \
        --out docs/error_analysis_tables.md --features v2

Exit codes: 0 done, 1 failure while processing, 2 bad arguments or a refused input/output.
"""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from shubha.ai import train
from shubha.ai.evaluate import precision_recall_f1
from shubha.ai.explain import explain_reasons
from shubha.ai.feature_sets import DEFAULT_SET, FEATURE_SETS, get_extractor
from shubha.ai.features_v2 import extract_features_v2
from shubha.ai.rules import RULE_NAMES, rule_hits
from shubha.sampling import stratified_split
from shubha.stats import wilson_interval

LABEL = train.LABEL
REFUSED_NAME_PARTS = ("test_natural", "console_range", "clean")  # test set, console range, cleaned full data
CONSOLE_LAST_STEP = 250
NATURAL_RATE_LIMIT = 0.01  # the natural-rate test set has 0.13% fraud; the training sample has about 6%
KNOWN_TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
AMOUNT_BANDS = ("low", "medium", "high", "very_high")
ORIG_STATES = ("no_balance", "exact_empty", "near_empty", "mostly_spent", "kept")
NO_RULE = "no rule fired"
TOP_REASONS = 10
NOT_AVAILABLE = "n/a"


class RefusedError(Exception):
    """The arguments, input or output were refused before anything was analysed (exit code 2)."""


class ProcessingError(Exception):
    """The data is not usable (exit code 1)."""


# ---- guard ----

def check_paths(train_path: Path, out_path: Path) -> None:
    """Refuse a training path that could be test or console data, and an unsafe output path."""
    names = {train_path.name.lower(), train_path.resolve().name.lower()}
    for name in names:
        for part in REFUSED_NAME_PARTS:
            if part in name:
                raise RefusedError(f"{train_path.name} may hold test or console rows (its name contains "
                                   f"'{part}'); the error analysis reads the training sample only.")
    if not train_path.is_file():
        raise RefusedError(f"Training file {train_path} does not exist.")
    if out_path.resolve() == train_path.resolve():
        raise RefusedError("--out must not be the same file as --train.")
    if out_path.exists() or out_path.is_symlink():
        raise RefusedError(f"{out_path} already exists; nothing was changed. Choose another --out.")
    if not out_path.parent.is_dir():
        raise RefusedError(f"The folder {out_path.parent} does not exist; create it first.")
    part = part_path_for(out_path)
    if part.exists() or part.is_symlink():
        raise RefusedError(f"{part} already exists (left by an earlier run); nothing was changed.")


def part_path_for(out_path: Path) -> Path:
    """The temporary name the output is written to before it is renamed."""
    return out_path.with_name(out_path.name + ".part")


def check_content(rows: pd.DataFrame) -> None:
    """Refuse a file that looks like the natural-rate test set and check the columns.

    Raises RefusedError or ProcessingError."""
    if LABEL not in rows.columns or "step" not in rows.columns:
        raise ProcessingError("The training CSV must contain 'isFraud' and 'step' columns.")
    if rows.empty:
        raise ProcessingError("The training CSV has no rows.")
    steps = pd.to_numeric(rows["step"], errors="coerce")
    labels = pd.to_numeric(rows[LABEL], errors="coerce")
    if steps.isna().any() or labels.isna().any() or not labels.isin([0, 1]).all():
        raise ProcessingError("The step and isFraud columns must hold numbers (isFraud only 0 or 1).")
    if labels.mean() < NATURAL_RATE_LIMIT:
        raise RefusedError("This file has a fraud share under 1%, like the natural-rate test set or the console "
                           "range; the error analysis reads the training sample only (about 6% fraud).")


# ---- analysis ----

def analyse(train_sample: pd.DataFrame, feature_set: str = DEFAULT_SET, seed: int = 42,
            min_recall: float = 0.8) -> dict:
    """Return the validation rows with their predictions and the setup that produced them.

    The strategy and threshold are chosen on the validation split by `train.compare_strategies` (no logging);
    the model is then fitted on the fit part only. Nothing outside `train_sample` is read.
    """
    _, chosen = train.compare_strategies(train_sample, seed=seed, min_recall=min_recall, runs_path=None,
                                         feature_set=feature_set)
    fit_rows, validation = stratified_split(train_sample, test_fraction=0.2, seed=seed)
    balanced = train._resample(fit_rows, chosen["strategy"], seed)
    model = train._fit(balanced, feature_set=feature_set)
    extract = get_extractor(feature_set)
    records = validation.to_dict("records")
    features = [extract(row) for row in records]
    probabilities = model.predict_proba(features)
    threshold = chosen["threshold"]
    cases = []
    for row, row_features, probability in zip(records, features, probabilities):
        hits = rule_hits(row)
        v2 = extract_features_v2(row)
        cases.append({
            "label": int(row[LABEL]), "model": int(probability >= threshold), "rules": int(bool(hits)),
            "type": str(row["type"]), "amount_band": v2[1], "orig_state": v2[2], "hits": hits,
            "features": row_features,
        })
    return {"cases": cases, "model": model, "strategy": chosen["strategy"], "threshold": threshold,
            "feature_set": feature_set, "seed": seed, "fit_rows": len(balanced), "fit_source_rows": len(fit_rows),
            "validation_rows": len(validation)}


def _slice_counts(cases) -> dict:
    """Confusion counts of the cases in one slice (model predictions)."""
    counts = {"rows": len(cases), "fraud": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for case in cases:
        counts["fraud"] += case["label"]
        key = ("tn", "fp", "fn", "tp")[2 * case["label"] + case["model"]]
        counts[key] += 1
    return counts


def _ratio(successes: int, total: int) -> tuple:
    """Return (rate, low, high) with a 95% Wilson interval, or None when there is nothing to divide by."""
    if total <= 0:
        return None
    low, high = wilson_interval(successes, total)
    return successes / total, low, high


def _percent(value: float) -> str:
    return f"{100 * value:.2f}%"


def _interval_text(ratio) -> str:
    if ratio is None:
        return NOT_AVAILABLE
    rate, low, high = ratio
    return f"{_percent(rate)} [{_percent(low)}, {_percent(high)}]"


def metrics_for(counts: dict) -> dict:
    """Precision, recall (each with a Wilson interval or None) and F1 (None unless both are defined)."""
    precision = _ratio(counts["tp"], counts["tp"] + counts["fp"])
    recall = _ratio(counts["tp"], counts["tp"] + counts["fn"])
    f1 = None
    if precision is not None and recall is not None:
        f1 = precision_recall_f1([1] * counts["tp"] + [1] * counts["fn"] + [0] * counts["fp"],
                                 [1] * counts["tp"] + [0] * counts["fn"] + [1] * counts["fp"])["f1"]
    return {"precision": precision, "recall": recall, "f1": f1}


def _share(part: int, total: int) -> str:
    return _percent(part / total) if total else NOT_AVAILABLE


def _slice_table(title: str, slices: list, totals: dict) -> list:
    """One markdown table; `slices` is a list of (label, cases)."""
    lines = [f"### {title}", "",
             "| Slice | Rows | Fraud | TP | FP | FN | TN | Precision (95% Wilson) | Recall (95% Wilson) | F1 "
             "| Share of all FP | Share of all FN |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |"]
    for label, cases in slices:
        counts = _slice_counts(cases)
        metrics = metrics_for(counts)
        f1 = NOT_AVAILABLE if metrics["f1"] is None else _percent(metrics["f1"])
        lines.append(f"| {label} | {counts['rows']:,} | {counts['fraud']:,} | {counts['tp']:,} | {counts['fp']:,} "
                     f"| {counts['fn']:,} | {counts['tn']:,} | {_interval_text(metrics['precision'])} "
                     f"| {_interval_text(metrics['recall'])} | {f1} | {_share(counts['fp'], totals['fp'])} "
                     f"| {_share(counts['fn'], totals['fn'])} |")
    return lines + [""]


def _group(cases, key: str, order) -> list:
    """Slices in a fixed order: the known values first, then any other value in sorted order."""
    values = list(order) + sorted({case[key] for case in cases} - set(order))
    return [(value, [case for case in cases if case[key] == value]) for value in values]


def _rule_slices(cases) -> tuple:
    """(overlapping slices, one per rule + 'no rule fired', slices by number of rules fired)."""
    overlapping = [(name, [case for case in cases if name in case["hits"]]) for name in RULE_NAMES]
    overlapping.append((NO_RULE, [case for case in cases if not case["hits"]]))
    by_count = [(str(n), [case for case in cases if len(case["hits"]) == n]) for n in range(len(RULE_NAMES) + 1)]
    return overlapping, by_count


def _disagreement_table(cases) -> list:
    lines = ["| Model flag | Rules flag | Rows | Fraud | Legitimate | Share of fraud in this group |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for model_flag in (1, 0):
        for rules_flag in (1, 0):
            group = [c for c in cases if c["model"] == model_flag and c["rules"] == rules_flag]
            fraud = sum(c["label"] for c in group)
            lines.append(f"| {'yes' if model_flag else 'no'} | {'yes' if rules_flag else 'no'} | {len(group):,} "
                         f"| {fraud:,} | {len(group) - fraud:,} | {_share(fraud, len(group))} |")
    return lines + [""]


def _reason_table(model, cases) -> list:
    false_positives = [c for c in cases if c["label"] == 0 and c["model"] == 1]
    counter = Counter()
    for case in false_positives:
        counter.update(explain_reasons(model, case["features"]))
    lines = [f"False positives analysed: {len(false_positives):,}. Each alert shows up to 3 reasons; "
             "a row can add one to several lines below.", ""]
    if not false_positives:
        return lines + ["No false positives, so no reasons to list.", ""]
    lines += ["| Reason shown on false positives | False positives showing it | Share of false positives |",
              "| --- | ---: | ---: |"]
    for reason, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:TOP_REASONS]:
        lines.append(f"| {reason} | {count:,} | {_share(count, len(false_positives))} |")
    return lines + [""]


HONESTY = (
    "This analysis uses the validation split (20%) of the training sample, which holds about 6.2% fraud, "
    "not the natural fraud rate of 0.13%: the precision values here are far higher than a real operator would "
    "see, and every probability is inflated by the training prior. The data is PaySim, which is synthetic; its "
    "fraud almost always empties the sender's account, so the rule and the `orig_state` feature look better "
    "than they would on real traffic. PaySim has no demographic attributes (no age, gender, region or "
    "customer group), so fairness across people cannot be measured here: the slices above are by transaction "
    "type, amount band and sender-account state only, and a slice with few fraud rows has a wide interval. "
    "The held-out range of the natural-rate test set was not used."
)


def build_report(result: dict) -> str:
    """Return the markdown text of the error analysis (counts and rates only)."""
    cases = result["cases"]
    totals = _slice_counts(cases)
    metrics = metrics_for(totals)
    rules_counts = _slice_counts([{**c, "model": c["rules"]} for c in cases])
    rules_metrics = metrics_for(rules_counts)
    overlapping, by_count = _rule_slices(cases)
    lines = [
        "# Error analysis (validation split of the training sample)", "",
        "Written by `python -m shubha.ai.error_analysis`. Counts and rates only; no row, amount or account name.", "",
        "## Setup", "",
        "| Item | Value |", "| --- | --- |",
        f"| Feature set | {result['feature_set']} |",
        f"| Balancing strategy (chosen on this validation split) | {result['strategy']} |",
        f"| Threshold (chosen on this validation split) | {result['threshold']:.1f} |",
        f"| Seed | {result['seed']} |",
        f"| Rows used to fit (before balancing) | {result['fit_source_rows']:,} |",
        f"| Rows after balancing | {result['fit_rows']:,} |",
        f"| Validation rows analysed | {result['validation_rows']:,} |",
        "", "## Confusion matrix (Naive Bayes)", "",
        "| | Predicted fraud | Predicted legitimate |", "| --- | ---: | ---: |",
        f"| Actually fraud | {totals['tp']:,} (TP) | {totals['fn']:,} (FN) |",
        f"| Actually legitimate | {totals['fp']:,} (FP) | {totals['tn']:,} (TN) |", "",
        "| Measure | Naive Bayes | Rules only |", "| --- | --- | --- |",
        f"| Precision (95% Wilson) | {_interval_text(metrics['precision'])} "
        f"| {_interval_text(rules_metrics['precision'])} |",
        f"| Recall (95% Wilson) | {_interval_text(metrics['recall'])} | {_interval_text(rules_metrics['recall'])} |",
        f"| F1 | {NOT_AVAILABLE if metrics['f1'] is None else _percent(metrics['f1'])} "
        f"| {NOT_AVAILABLE if rules_metrics['f1'] is None else _percent(rules_metrics['f1'])} |",
        "", "## Errors by slice", "",
        "Every slice table below covers all validation rows once, so its Rows, FP and FN columns add up to the "
        "confusion matrix above (except the overlapping rule table).", "",
    ]
    lines += _slice_table("By transaction type", _group(cases, "type", KNOWN_TYPES), totals)
    lines += _slice_table("By amount band", _group(cases, "amount_band", AMOUNT_BANDS), totals)
    lines += _slice_table("By sender-account state", _group(cases, "orig_state", ORIG_STATES), totals)
    lines += ["### By rule", "",
              "A row can fire several rules, so this table overlaps: its rows add up to more than the total.", ""]
    lines += _slice_table("Rows where each rule fired", overlapping, totals)[2:]
    lines += _slice_table("By number of rules fired", by_count, totals)
    lines += ["## Model and rules disagree", "",
              "Rows grouped by whether the Naive Bayes model and the three rules flagged them.", ""]
    lines += _disagreement_table(cases)
    lines += ["## Reasons shown on false positives", ""]
    lines += _reason_table(result["model"], cases)
    lines += ["## Honest limits", "", HONESTY, ""]
    return "\n".join(lines)


def run(train_path, out_path, feature_set: str = DEFAULT_SET, seed: int = 42) -> str:
    """Check the paths, analyse the training sample and write the report. Returns the report text.

    Raises RefusedError for a refused input/output and ProcessingError for unusable data.
    """
    train_path, out_path = Path(train_path), Path(out_path)
    check_paths(train_path, out_path)
    if feature_set not in FEATURE_SETS:
        raise RefusedError(f"unknown feature set {feature_set!r}; choose from {sorted(FEATURE_SETS)}")
    train_sample = pd.read_csv(train_path)
    check_content(train_sample)
    text = build_report(analyse(train_sample, feature_set, seed))
    part = part_path_for(out_path)
    try:
        with open(part, "x", encoding="utf-8", newline="") as handle:  # never truncates an existing file
            handle.write(text)
        os.replace(part, out_path)
    except FileExistsError:
        raise RefusedError(f"{part} already exists; nothing was changed.") from None
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return text


def main(argv=None) -> int:
    """Command line entry point; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--train", required=True, help="training sample CSV (the only file read)")
    parser.add_argument("--out", required=True, help="markdown file to write (must not exist yet)")
    parser.add_argument("--features", default=DEFAULT_SET, choices=sorted(FEATURE_SETS),
                        help="feature set: v1 (4 features) or v2 (type, amount_band, orig_state)")
    parser.add_argument("--seed", type=int, default=42, help="split seed; 42 reproduces the training validation split")
    args = parser.parse_args(argv)
    try:
        run(args.train, args.out, args.features, args.seed)
    except RefusedError as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 2
    except (ProcessingError, OSError, ValueError, KeyError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        message = str(exc) if isinstance(exc, ProcessingError) else type(exc).__name__
        print(f"Failed: {message}. No output file was created.", file=sys.stderr)
        return 1
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
