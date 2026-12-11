"""Step 2 of the feature search: which features help a categorical Naive Bayes? (training data only)

    python experiments/feature_search/prep.py      # once, builds the development set
    python experiments/feature_search/run.py       # from the project root, on Windows or Linux

Everything that matters is the project's own code: NaiveBayes (naive_bayes.py), the original features
(features.py), orig_state (features_v2.py), stratified_split (through prep.py), choose_threshold
(evaluate.py) and the experiment log (tracking.py). Only the extra CANDIDATE features that were tried and
rejected (dest_consistent, hour, ...) are defined here.

For every feature set: fit on the fit part, choose the threshold on the VALIDATION part with the usual
rule (best precision among thresholds that reach 80% recall), then report precision/recall on the
development set at that threshold. The test set is never read here. Each result is appended to
experiments/runs.jsonl (name "feature-search*"); use --no-log for a dry run.

Speed: the development set has 1.27 million rows, but every feature is categorical, so rows that share
all feature values get the same probability. They are counted once and each distinct combination is
scored once with NaiveBayes.predict_proba (tests/test_feature_search.py proves the counts equal a
row-by-row scoring).
"""

import argparse
import bisect
import math
from collections import Counter
from pathlib import Path

import pandas as pd

from shubha.ai.evaluate import choose_threshold, precision_recall_f1, precision_recall_f1_from_counts
from shubha.ai.features import extract_features
from shubha.ai.features_v2 import extract_features_v2
from shubha.ai.naive_bayes import NaiveBayes
from shubha.tracking import log_run

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(__file__).resolve().parent / "cache"
RUNS = ROOT / "experiments" / "runs.jsonl"

MIN_RECALL = 0.8
BASE = ["type", "amount_band", "balance_share", "dest_was_zero"]          # features.py (nb-v1)
CANDIDATES = ["orig_state", "dest_consistent", "dest_new_zero", "dest_kind", "amount_fine", "hour", "orig_consistent"]
ALL = BASE + CANDIDATES
FINE_EDGES = [2, 3, 4, 4.5, 5, 5.5, 6, 6.5, 7, 20]   # upper edges of the amount_fine bins on log10(amount)
TOLERANCE = 0.01                                      # PaySim amounts have two decimals


def row_features(row) -> dict:
    """All feature values of one transaction (a mapping with the PaySim column names)."""
    features = dict(zip(BASE, extract_features(row)))
    features["orig_state"] = extract_features_v2(row)[2]
    amount, old_orig, new_orig = float(row["amount"]), float(row["oldbalanceOrg"]), float(row["newbalanceOrig"])
    old_dest, new_dest = float(row["oldbalanceDest"]), float(row["newbalanceDest"])
    features["dest_consistent"] = "yes" if abs(old_dest + amount - new_dest) < TOLERANCE else "no"
    features["dest_new_zero"] = "yes" if new_dest == 0 else "no"
    features["dest_kind"] = "M" if str(row["nameDest"]).startswith("M") else "C"
    features["amount_fine"] = str(bisect.bisect_left(FINE_EDGES, math.log10(max(amount, 1))))
    features["hour"] = str((int(row["step"]) % 24) // 6)
    features["orig_consistent"] = "yes" if abs(old_orig - amount - new_orig) < TOLERANCE else "no"
    return features


def count_features(frame: pd.DataFrame, chunk: int = 100_000) -> Counter:
    """Count rows by (all feature values, label), without holding every row's features in memory."""
    counts = Counter()
    for start in range(0, len(frame), chunk):
        for row in frame.iloc[start:start + chunk].to_dict("records"):
            features = row_features(row)
            counts[(tuple(features[name] for name in ALL), int(row["isFraud"]))] += 1
    return counts


def make_context(fit: pd.DataFrame, val: pd.DataFrame, dev: pd.DataFrame) -> dict:
    """Everything the search needs: features of fit and val rows, and the counted development set."""
    return {
        "fit_features": [row_features(r) for r in fit.to_dict("records")],
        "fit_labels": fit["isFraud"].astype(int).tolist(),
        "val_rows": val.to_dict("records"),
        "val_features": [row_features(r) for r in val.to_dict("records")],
        "val_labels": val["isFraud"].astype(int).tolist(),
        "dev_counts": count_features(dev),
    }


def fit_model(cols, context) -> NaiveBayes:
    """Fit a Naive Bayes model on the fit split using only the feature columns in cols."""
    return NaiveBayes(model_version="feature-search").fit(
        [[f[c] for c in cols] for f in context["fit_features"]], context["fit_labels"])


def dev_metrics(model: NaiveBayes, cols, dev_counts: Counter, threshold: float) -> dict:
    """Confusion counts, precision, recall and F1 of the model on the counted development set."""
    index = [ALL.index(c) for c in cols]
    projected = Counter()
    for (values, label), n in dev_counts.items():
        projected[(tuple(values[i] for i in index), label)] += n
    combinations = sorted({values for values, _ in projected})
    probability = dict(zip(combinations, model.predict_proba([list(v) for v in combinations])))
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for (values, label), n in projected.items():
        flagged = probability[values] >= threshold
        counts[("tp" if label else "fp") if flagged else ("fn" if label else "tn")] += n
    return {**precision_recall_f1_from_counts(counts), "dev_fraud": counts["tp"] + counts["fn"],
            "dev_legit": counts["fp"] + counts["tn"], "distinct_combinations": len(combinations)}


def search_run(cols, context) -> dict:
    """Fit, choose the threshold on validation only, then measure on the development set."""
    model = fit_model(cols, context)
    probabilities = model.predict_proba([[f[c] for c in cols] for f in context["val_features"]])
    chosen = choose_threshold(context["val_labels"], probabilities, min_recall=MIN_RECALL)
    return {"features": list(cols), "threshold": chosen["threshold"],
            "val_precision": chosen["precision"], "val_recall": chosen["recall"],
            **dev_metrics(model, cols, context["dev_counts"], chosen["threshold"])}


def validation_table(cols, context) -> list:
    """Precision/recall/F1 on the validation part for thresholds 0.1 to 0.9, with the tied winners marked."""
    model = fit_model(cols, context)
    probabilities = model.predict_proba([[f[c] for c in cols] for f in context["val_features"]])
    table = [{"threshold": step / 10, **precision_recall_f1(context["val_labels"], [int(p >= step / 10)
        for p in probabilities])}
             for step in range(1, 10)]
    eligible = [row for row in table if row["recall"] >= MIN_RECALL]
    best = max((row["precision"], row["f1"]) for row in eligible)
    for row in table:
        row["tied_best"] = row in eligible and (row["precision"], row["f1"]) == best
    return table


def validation_false_alarms(cols, context) -> list:
    """The validation rows a model flags although they are legitimate: amount, balances and share sent."""
    model = fit_model(cols, context)
    chosen = search_run(cols, context)["threshold"]
    probabilities = model.predict_proba([[f[c] for c in cols] for f in context["val_features"]])
    rows = []
    for row, label, p in zip(context["val_rows"], context["val_labels"], probabilities):
        if p >= chosen and label == 0:
            share = row["amount"] / row["oldbalanceOrg"] if row["oldbalanceOrg"] else None
            rows.append({"amount": row["amount"], "oldbalanceOrg": row["oldbalanceOrg"],
                         "newbalanceOrig": row["newbalanceOrig"], "share": share})
    return rows


def show(label, result) -> None:
    """Print one result line: threshold, precision, recall, F1 and the TP, FP and FN counts."""
    print(f"{label}: t={result['threshold']:.1f} precision={result['precision']:.4%} recall={result['recall']:.4%} "
          f"F1={result['f1']:.4%} TP={result['tp']:,} FP={result['fp']:,} FN={result['fn']:,}", flush=True)


def main() -> None:
    """Run the feature-set search on the cached splits, print the results and log them."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-log", action="store_true", help="print only; do not append to runs.jsonl")
    args = parser.parse_args()

    def log(name, params, metrics):
        if not args.no_log:
            log_run(name, params, metrics, path=RUNS)

    # These pickles are written by prep.py on this machine into the git-ignored cache folder; they are
    # our own data, never downloaded, so loading them is safe.
    fit, val, dev = (pd.read_pickle(CACHE / f"{name}.pkl") for name in ("fit", "val", "dev"))
    context = make_context(fit, val, dev)
    results = {}

    def evaluate(cols, role):
        key = tuple(cols)
        if key not in results:
            results[key] = search_run(cols, context)
            log("feature-search", {"features": list(cols), "role": role, "min_recall": MIN_RECALL,
                                   "threshold_chosen_on": "validation split of train_sample.csv",
                                   "measured_on": "development set (training data only)"},
                {k: v for k, v in results[key].items() if k != "features"})
        return results[key]

    # --- the development set ---
    state_index = ALL.index("orig_state")
    by_state = Counter()
    for (values, label), n in context["dev_counts"].items():
        by_state[(values[state_index], label)] += n
    dev_fraud = sum(n for (_, label), n in by_state.items() if label == 1)
    dev_legit = sum(n for (_, label), n in by_state.items() if label == 0)
    print(f"development set: {dev_fraud + dev_legit:,} rows, fraud {dev_fraud:,}, legitimate {dev_legit:,}, "
          f"fraud rate {dev_fraud / (dev_fraud + dev_legit):.4%}")
    states = ["exact_empty", "near_empty", "mostly_spent", "kept", "no_balance"]
    for state in states:
        print(f"  orig_state {state}: legitimate {by_state[(state, 0)]:,}  fraud {by_state[(state, 1)]:,}")
    log("feature-search-devset-orig-state", {"development_set": "val + 25% legitimate sample"},
        {"dev_fraud": dev_fraud, "dev_legit": dev_legit, **{f"{s}_{k}": by_state[(s, v)] for s in states
                                                             for k, v in (("legit", 0), ("fraud", 1))}})

    # --- where the false alarms of the first feature set come from ---
    base = evaluate(BASE, "base (nb-v1 features)")
    alarms = validation_false_alarms(BASE, context)
    shares = [a["share"] for a in alarms if a["share"] is not None]
    print(f"nb-v1 features on validation: {len(alarms)} false alarms; share of balance sent: "
          f"{min(shares):.4f} to {max(shares):.4f}")
    for a in alarms:
        print(f"  amount {a['amount']:,.2f} of balance {a['oldbalanceOrg']:,.2f}, left {a['newbalanceOrig']:,.2f}")
    log("feature-search-validation-false-alarms", {"features": BASE, "threshold": base["threshold"]},
        {"count": len(alarms), "share_min": min(shares), "share_max": max(shares),
         "all_leave_money": all(a["newbalanceOrig"] > 0 for a in alarms),
         "examples": [[a["amount"], a["oldbalanceOrg"]] for a in alarms]})

    # --- greedy search ---
    show("base", base)
    current, best_f1 = list(BASE), base["f1"]
    step = 0
    while True:
        tries = [(evaluate(current + [c], f"greedy try {step + 1}")["f1"], c) for c in CANDIDATES if c not in current]
        if not tries:
            break
        step += 1
        print("try", [(round(f1, 4), name) for f1, name in tries], flush=True)
        f1, name = max(tries)
        if f1 > best_f1 + 1e-4:
            current.append(name)
            best_f1 = f1
            show(f"ADD {name} (greedy step {step})", evaluate(current, f"greedy add {step}"))
        else:
            break
    show("FINAL greedy " + "+".join(current), evaluate(current, "greedy final"))

    # --- the compact sets we compared against ---
    chosen = ["type", "amount_band", "orig_state"]
    for cols, role in ((chosen, "chosen (features_v2)"), (chosen + ["dest_consistent"], "chosen + dest_consistent"),
                       (chosen + ["hour"], "chosen + hour"),
                       (["type", "orig_state", "dest_consistent", "dest_was_zero"], "alternative")):
        show("+".join(cols), evaluate(cols, role))

    # --- why nb-v3's threshold is 0.9: thresholds that tie on validation ---
    table = validation_table(chosen, context)
    for row in table:
        print(f"  validation t={row['threshold']:.1f} precision={row['precision']:.4f} recall={row['recall']:.4f} "
              f"F1={row['f1']:.4f} tp={row['tp']} fp={row['fp']} fn={row['fn']} tied_best={row['tied_best']}")
    tied = [row["threshold"] for row in table if row["tied_best"]]
    print("thresholds tied for best (precision, F1) on validation:", tied)
    log("feature-search-v2-validation-thresholds", {"features": chosen, "min_recall": MIN_RECALL,
                                                    "rule": "best precision, then F1, then the higher threshold"},
        {"table": [{k: row[k] for k in ("threshold", "precision", "recall", "f1", "tp", "fp", "fn")} for row in table],
         "tied_best_thresholds": tied, "chosen_threshold": max(tied)})


if __name__ == "__main__":
    main()
