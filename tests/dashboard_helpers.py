"""Shared helpers of the console tests: random prediction rows for build_db and a logged-results fixture text."""
import json
import random

VERSION = "nb-t1"
TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]       # the order build_db creates them in


def make_specs(seed, n=300):
    """Random rows: all types, steps beyond 250, ties, duplicates, typed predictions and another version."""
    rnd = random.Random(seed)
    specs = []
    for i in range(n):
        label = 1 if rnd.random() < 0.2 else 0
        specs.append({"type": rnd.choice(TYPES), "step": rnd.choice([1, 2, 100, 249, 250, 251, 300, 743]),
                      "label": label, "p": rnd.choice([0.0, 0.05, 0.1, 0.5, 0.97, 1.0, rnd.random(), rnd.random()]),
                      "version": rnd.choice([VERSION, VERSION, VERSION, "nb-other"])})
        if i and rnd.random() < 0.15:               # a second prediction for an earlier transaction
            specs.append({"transaction_id": None, "tid_of": rnd.randint(1, sum(1 for s in specs
                if s.get("transaction_id", True) is not None)),
                          "p": rnd.random(), "version": rnd.choice([VERSION, "nb-other"])})
        if rnd.random() < 0.05:                     # a typed prediction (no transaction)
            specs.append({"transaction_id": None, "p": 0.99})
    return specs



def run_line(range_name, tp, fp, fn, tn, *, rules=(0.14, 0.99, 0.25), when="2026-12-06T10:28:12+00:00",
             name="final-test-nb-v3", **extra):
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    record = {"time": when, "name": name, "model_version": "nb-v3", "params": {"range": range_name},
              "metrics": {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "precision": precision, "recall": recall, "f1": f1,
                          "rules_only": {"precision": rules[0], "recall": rules[1], "f1": rules[2]}}}
    record.update(extra)
    return json.dumps(record)


GOOD_RUNS = "\n".join([
    run_line("all steps (1-743)", 1596, 0, 47, 1270881, when="2026-12-06T10:28:06+00:00"),
    run_line("held-out (251-743)", 1046, 0, 31, 621544),
])
