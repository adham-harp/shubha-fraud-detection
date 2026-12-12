# How the test set is used: console range and held-out range

Status: decided at M3 (Phase 0). The cut is by `step`; the row and fraud counts of the held-out range are given in the last section of this page. The cut at step 250 is a design decision; step 743 is the last step in PaySim, as found in `notebooks/00_data_inspection.ipynb` (see the `step` row of [`data/README.md`](../data/README.md)).

## Why the test set is split

`data/processed/test_natural.csv` is the 20% natural-rate test set that `shubha.sampling` cuts before anything else (stratified, seed 42). The analyst console needs transactions to show, and the final evaluation needs transactions the system has never seen. If both used the same rows, the analysts' decisions would leak into the final evaluation. So the test set is split once more, by time (`step`, 1 step = 1 hour):

| Range | Steps | Used for |
| --- | --- | --- |
| Console / replay range | 1 to 250 | The alert queue, the threshold slider and replay mode show these rows. The analysts' decisions on them are stored in `predictions_log` and may later be used to retrain the model, except decisions made after the analyst looked at the threshold page (`/threshold`) or at the fraud-rate chart of the dashboard (`/dashboard`): those two show label counts, so those decisions are not independent of the labels. The rows of this range belong to the test split, so if their decisions are used for training (`python -m shubha.export_decisions` writes them to a CSV), those rows are no longer unseen: use a fresh split, or keep them out of any later final evaluation. |
| Held-out range | 251 to 743 | Final evaluation only. These rows are not shown in the console, not replayed and not used for training, tuning or choosing a threshold. The one exception is descriptive: the Statistics page and `docs/statistics_tables.md` show aggregates (counts, correlations, a regression) computed over all 6,362,620 rows of `clean.csv`, both test ranges included. They are never used for features, balancing, training or thresholds. |

The cut is by time, so the held-out range is "the future" for anything learned from the console range, as it would be for a real wallet operator.

## Rules

1. The threshold is chosen only on the validation split of the training sample (`shubha.ai.train`). It is never chosen from the slider and never from test rows, in either range.
2. The slider only shows what a threshold would do on the console range. Moving it does not change the model's threshold.
3. Balancing and synthetic rows are for training data only (see [`extras.md`](extras.md)). Neither range is balanced.
4. Rows from the held-out range are only scored for the final evaluation report.
5. `notebooks/03_model_results.ipynb`, cell 5, scores the whole test set (steps 1 to 743) with a model refit from the training sample. To stop "Run All" or a headless re-run from doing that by accident, the cell refuses to run (it raises `RuntimeError`) unless the environment variable `SHUBHA_ALLOW_TEST_SCORING=1` is set. The variable only lifts that guard. It must never be used to score steps 251 to 743 again: the held-out range has already been scored three times (see the last section of this page) and no further model may be scored on it. Leave the variable unset.

6. `data/processed/console_range.csv` (made by `shubha.console_range`) is a copy of steps 1 to 250 only; the tool refuses to write a file with any other step. The console database is loaded from that file, never from `test_natural.csv`. Scoring console-range rows with an existing model through the API (`shubha.replay_score`) is allowed; the tool only sends steps 1 to 250 and refuses a database that holds any other step. Do not set `SHUBHA_ALLOW_TEST_SCORING`, and do not score the held-out range again: it has already been scored three times (see the last section of this page).

## Console range in numbers

Measured on 6 Dec 2026 on the real data, with `python -m shubha.console_range --out data/processed/console_range.csv`, then `python -m shubha.db.load --input data/processed/console_range.csv --db data/console.db` and a read-only count over `transactions` joined to `fraud_labels`:

| Steps | Transactions | Fraud |
| --- | --- | --- |
| 1 to 24 | 114,702 | 66 |
| 1 to 48 | 205,924 | 118 |
| 1 to 72 | 206,172 | 195 |
| 1 to 168 | 385,988 | 379 |
| 1 to 250 (whole console range) | 649,903 | 566 |

`shubha.console_range` read 1,272,524 rows and skipped 622,621 (the held-out range), which matches the 621,544 legitimate and 1,077 fraud rows of the held-out range above. Scoring through the API with `python -m shubha.replay_score ... --model-version nb-v2 --steps 1-2` took 5.2 ms per transaction (757 transactions, Linux, Python 3.10, API on the same machine; nb-v2 was retired from the repository on 2026-12-11, the current model is nb-v3). At that rate steps 1 to 72 take roughly 18 minutes and the whole range roughly an hour; the threshold slider needs enough fraud rows in the scored slice to mean anything.

## Effect on reported results

The numbers in [`results.md`](results.md) were computed on the whole test set (steps 1 to 743), before this split was decided. From Phase 1 on, the final evaluation is reported on the held-out range, and `results.md` will say which range each number comes from.

Phase 1 did this with `python -m shubha.ai.final_eval` (`evaluate_csv(..., step_range=(251, 743))`), after nb-v2 was frozen. On the held-out range the test set has 1,077 fraud and 621,544 legitimate rows (from the TP, FN, FP and TN counts of the `final-test-*` runs). The precision, recall and F1 for nb-v1 and nb-v2 on both ranges are in [`experiments.md`](experiments.md), section 2. Those two models were retired from the repository on 2026-12-11 and can be recovered from git history (commit a441247, or `git log --all -- models/nb_v1.json`); their logged results stay in `experiments/runs.jsonl`.

The held-out range has been scored three times: nb-v1 and nb-v2 in Phase 1, and nb-v3 after the feature search. The nb-v3 features were chosen on training data only, but after the nb-v1 test results (432 false alarms) were known, so the held-out range is not fully untouched for nb-v3. No further model may be scored on it.
