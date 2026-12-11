# Experiments (Phase 1: model quality)

Every number on this page comes from `experiments/runs.jsonl`. The tables were produced by
`shubha.tracking.runs_table` from that file, not typed by hand. The run names are given under each table.

> **Retired models:** nb-v1 and nb-v2, which sections 1 to 4 describe, were retired from the repository on 2026-12-11. The repository keeps only the latest model, `models/nb_v3.json`. The text and numbers below are unchanged; they are the historical record of those runs. The two files can be recovered from git history (commit a441247, or `git log --all -- models/nb_v1.json`). The model-specific commands below name the retired files and are kept as they were run; to repeat one today, use `models/nb_v3.json` (it saves its threshold, so no `:0.5` is needed).

## 1. How the setup was chosen

- **Data:** the training sample only (`data/processed/train_sample.csv`, 106,570 rows). It is split once, stratified 80/20 with seed 42, into a fit part and a validation part.
- **Balancing:** only the fit part is rebalanced (`shubha.ai.balancing.resample`). Every strategy is scored on the **same untouched validation rows** (21,314 rows at the sample's fraud rate). The test set is not read.
- **Threshold per strategy:** the same rule as nb-v1. It is the best precision with recall of at least 80% on the grid 0.1 to 0.9 (`shubha.ai.evaluate.choose_threshold`).
  - `best_f1_threshold` and `cost_threshold` (`shubha.ai.thresholds`) are reported for comparison only.
  - The cost threshold assumes **one missed fraud costs 100 times one false alert**. This is an assumption, not a measured cost. It is logged in each run's `params` and can be changed with `--cost-missed` / `--cost-alert`.
- **Strategy choice (fixed before running):**
  - The highest validation precision among the strategies with recall ≥ 80% wins.
  - Ties are broken by F1, then by the strategy listed first (the simpler one).
- **Command:** `python -m shubha.ai.train --train data/processed/train_sample.csv --out models/nb_v2.json --version nb-v2`

### Strategy comparison on the validation split (runs `validation-*`)

| Strategy | Fit rows | Fit fraud share | Validation rows | Chosen threshold | Precision | Recall | F1 | TP | FP | FN | best_f1_threshold | cost_threshold (100:1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| natural | 85,256 | 6.16% | 21,314 | 0.5 | 99.47% | 99.70% | 99.58% | 1,310 | 7 | 4 | 0.5845 | 0.5845 |
| undersample | 84,096 | 6.25% | 21,314 | 0.5 | 99.47% | 99.70% | 99.58% | 1,310 | 7 | 4 | 0.5889 | 0.5889 |
| balanced | 10,512 | 50.00% | 21,314 | 0.9 | 99.47% | 99.70% | 99.58% | 1,310 | 7 | 4 | 0.9488 | 0.9488 |
| oversample | 160,000 | 50.00% | 21,314 | 0.9 | 99.47% | 99.70% | 99.58% | 1,310 | 7 | 4 | 0.9539 | 0.9539 |
| synthetic | 160,000 | 50.00% | 21,314 | 0.9 | 99.47% | 99.70% | 99.58% | 1,310 | 7 | 4 | 0.9506 | 0.9506 |

### Chosen setup (run `train-nb-v2`)

| Model | Strategy | Train rows | Train fraud share | Threshold |
| --- | --- | --- | --- | --- |
| nb-v2 | natural | 106,570 | 6.16% | 0.5 |

**Why `natural`:**
- All five strategies give exactly the same validation alerts (TP 1,310, FP 7, FN 4), each at its own threshold. The tie rule therefore picks the simplest one.
- This is what the model predicts. Naive Bayes with 4 categorical features has only 240 possible input combinations (5 types x 4 amount bands x 6 balance-share bands x 2).
- Rebalancing mostly changes the prior P(fraud), which moves every probability the same way. It changes *which threshold* gives the alerts, not *which transactions* are alerted.
- SMOTE rows copy the transaction type from a real fraud row and lie between two real fraud rows, so they fall into the same feature bands as real fraud. They add no new information to this model.

**What nb-v2 is:** nb-v2 has the same counts as nb-v1 (100,000 legitimate + 6,570 fraud). It differs only in its version and in **saving its threshold (0.5) inside the model file**. The API now reads that threshold, and `SHUBHA_THRESHOLD` is only an optional override.

(nb-v1 and nb-v2 were retired from the repository on 2026-12-11; see the note at the top of this page.)

The validation precision (99.47%) is much higher than the test precision below because the validation part keeps the sample's 6.2% fraud rate, while the test set has the real 0.129%. With rarer fraud, the same false-alert rate gives a lower precision.

## 2. Final check on the test set (runs `final-test-*`)

The script ran once, after nb-v2 was saved. Nothing was chosen or tuned on these rows.

- **Whole test set:** `test_natural`, steps 1 to 743.
- **Held-out range:** steps 251 to 743, from [`data_split.md`](data_split.md).

`python -m shubha.ai.final_eval --test data/processed/test_natural.csv --model models/nb_v1.json:0.5 --model models/nb_v2.json`

| Model | Range | Threshold | Precision | Recall | F1 | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nb-v1 | all steps (1-743) | 0.5 | 79.03% | 99.09% | 87.93% | 1,628 | 432 | 15 | 1,270,449 |
| nb-v1 | held-out (251-743) | 0.5 | 83.87% | 99.44% | 90.99% | 1,071 | 206 | 6 | 621,338 |
| nb-v2 | all steps (1-743) | 0.5 | 79.03% | 99.09% | 87.93% | 1,628 | 432 | 15 | 1,270,449 |
| nb-v2 | held-out (251-743) | 0.5 | 83.87% | 99.44% | 90.99% | 1,071 | 206 | 6 | 621,338 |

nb-v1 reproduces the published numbers (precision 79.03%, recall 99.09%, F1 87.93%). nb-v2 gives the same alerts because it has the same counts and threshold. Both models were retired from the repository on 2026-12-11 (recoverable from git history, commit a441247); the later nb-v3 check is in [`feature_search.md`](feature_search.md).

## 3. Optional prior correction (`shubha.ai.calibration`)

Training uses 6.165% fraud, but the real rate is about 0.129%, so raw probabilities are too high. The optional correction moves them to the training-pool fraud rate:

    true_prior  = 6,570 / 5,090,096   (fraud / all rows left after the test set is cut)
    train_prior = fraud share of the rows the model was trained on (from the model's counts)
    a = true_prior / train_prior,  b = (1 - true_prior) / (1 - train_prior)
    corrected = p * a / (p * a + (1 - p) * b)

- **Ranking:** this multiplies the odds by a constant, so the ranking never changes (`tests/test_calibration.py`).
- **Threshold:** the threshold goes through the same formula, so the alerts are the same.
- **Examples (nb-v2):**
  - The threshold 0.5 becomes 0.0193.
  - The account-emptying transfer that `tests/test_saved_model.py` used to score with nb-v2 (same counts as nb-v1) goes from 0.9920 to 0.7092. That test now scores the same transaction with nb-v3.
- **Examples (nb-v3, the model kept in the repository; computed with `shubha.ai.calibration.correct_prior` on `models/nb_v3.json`):**
  - The threshold 0.9 becomes 0.1504.
  - The same transaction goes from 0.9998 to 0.9922.
- **How to turn it on:** set `SHUBHA_TRUE_PRIOR` (for example `0.0012907`). It is off by default.
- **Limit:** the corrected value is only as good as the model's own probabilities. Naive Bayes multiplies features as if they were independent, so its probabilities are often too extreme even after the correction.

## 4. Scoring time against NFR4 (run `nfr4-timing`)

Each request is a full `POST /score`: input checks, features, Naive Bayes, rules, reasons, and the insert into `predictions_log`.
- It runs in-process with Flask's test client (no network), on a new temporary SQLite database.
- 20 warm-up requests come first and are not counted.

`python -m shubha.web.benchmark --model models/nb_v2.json --n 2000`

| Model | Requests | Mean (s) | Median (s) | p95 (s) | Max (s) | Meets NFR4 |
| --- | --- | --- | --- | --- | --- | --- |
| nb-v2 | 2,000 | 0.006565 | 0.006675 | 0.009216 | 0.01645 | True |

This timing was measured with nb-v2, which was retired from the repository on 2026-12-11; the current command is `python -m shubha.web.benchmark --model models/nb_v3.json --n 2000` (not re-run for this page, so the table above is not changed).

NFR4 (under one second per transaction) is met. The slowest of 2,000 requests took about 0.016 s. The numbers come from one Windows laptop, and a real network would add its own delay.

## 5. Every alert is explained

`/score` returns one `reasons` list, labelled by source:
- `"Rule: ..."` for each rule that fired (`docs/rules.md`, unchanged).
- Then `"Model: ..."` for up to three feature values that raised the Naive Bayes score most, largest first (`shubha.ai.explain`). For example, from nb-v3 on the transfer in `tests/test_saved_model.py`: "The sender sent exactly their whole balance, emptying the account. This value is about 97,541 times more common among fraud than among legitimate transactions."

Model reasons are added only when the model flags the transaction. If no value looks fraud-like, the value closest to fraud is named, so a flagged transaction never comes back without a reason.

## 6. nb-v3: why its threshold is 0.9 (run `feature-search-v2-validation-thresholds`)

nb-v3 uses the feature set v2 (`type`, `amount_band`, `orig_state`; see [`feature_search.md`](feature_search.md)). Its training run is `train-nb-v3`; the validation table below comes from the feature-search run named above (same fit and validation split, seed 42, `natural` strategy).

On the validation split, the chosen feature set (`type`, `amount_band`, `orig_state`) gives the same result at every threshold from 0.3 to 0.9 (precision 100.00%, recall 98.33%, 1,292 true alarms, 0 false alarms, 22 misses); only 0.1 and 0.2 are worse (197 and 196 false alarms). The threshold rule was fixed before the run: best precision among the thresholds that reach 80% recall, then the higher F1, then the higher threshold. Seven thresholds tie on precision and F1, so the rule picked **0.9**, the edge of the 0.1 to 0.9 grid. 0.9 is a tie-break, not a measured optimum: validation does not tell 0.3 to 0.9 apart.

| Threshold | Precision | Recall | F1 | TP | FP | FN | Tied for best |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.1 | 86.93% | 99.70% | 92.87% | 1,310 | 197 | 4 | no |
| 0.2 | 86.92% | 99.16% | 92.64% | 1,303 | 196 | 11 | no |
| 0.3 | 100.00% | 98.33% | 99.16% | 1,292 | 0 | 22 | yes |
| 0.4 | 100.00% | 98.33% | 99.16% | 1,292 | 0 | 22 | yes |
| 0.5 | 100.00% | 98.33% | 99.16% | 1,292 | 0 | 22 | yes |
| 0.6 | 100.00% | 98.33% | 99.16% | 1,292 | 0 | 22 | yes |
| 0.7 | 100.00% | 98.33% | 99.16% | 1,292 | 0 | 22 | yes |
| 0.8 | 100.00% | 98.33% | 99.16% | 1,292 | 0 | 22 | yes |
| 0.9 | 100.00% | 98.33% | 99.16% | 1,292 | 0 | 22 | yes |

## Limits

- PaySim is synthetic. Its fraud almost always empties the sender's account, which is why the "99% to 100% of the balance" value dominates both the rules and the model.
- Probabilities are inflated because training uses 6.2% fraud (see section 3).
- The cost ratio 100:1 is an assumption.
- The balancing comparison covers this 4-feature categorical model only. A model with numeric features could react to balancing differently.
