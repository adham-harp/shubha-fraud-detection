# Extra features: balancing, synthetic fraud, tracking, thresholds, replay

All of these are small modules that sit next to the main pipeline. None of them changes the database schema or the existing code.

| Module | What it does |
| --- | --- |
| `shubha.ai.balancing` | `resample(train, strategy)` with `natural`, `undersample`, `balanced` (50/50), `oversample`, `synthetic`. `smote()` is SMOTE written from scratch. |
| `shubha.tracking` | `log_run(name, params, metrics)` appends one JSON line to `experiments/runs.jsonl`. `load_runs()` and `best_run()` read it back. |
| `shubha.ai.thresholds` | `best_f1_threshold`, `cost_threshold` (cost of a missed fraud vs cost of a false alert) and `ClientThresholds` (one threshold per client company). |
| `shubha.replay` | `replay(db)` yields stored transactions in `step` order; `replay_by_step(db)` yields one hour at a time. |

## Rules that keep the results honest

1. Balancing and synthetic data are applied to the TRAIN data only. The test set is cut first and keeps the natural fraud rate (0.129%).
2. Thresholds are chosen on a validation part of the train data, never on the test set.
3. Every comparison is logged with `log_run`, so each number in a report can be traced to a run.
4. Synthetic fraud rows are only used for training. They are never counted in any test result.

## How to compare balancing strategies

```python
from shubha.ai.balancing import resample, STRATEGIES
from shubha.tracking import log_run

for strategy in STRATEGIES:
    train_balanced = resample(train, strategy, seed=42)
    # fit the model on train_balanced, score the natural test set, compute precision/recall/F1
    log_run(f"nb-{strategy}", {"strategy": strategy, "seed": 42}, {"precision": p, "recall": r, "f1": f1})
```
