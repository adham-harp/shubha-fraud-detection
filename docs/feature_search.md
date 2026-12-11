# Feature search: what the model can learn from

Status: the feature search used training data only. The search did not score the test set: `prep.py` only reads the four identifying columns of `data/processed/test_natural.csv` (`step`, `nameOrig`, `nameDest`, `amount`, never the label) to leave those rows out of its development set. The single held-out run in the last section was made afterwards.

The held-out range has been scored three times: nb-v1 and nb-v2 in Phase 1, and nb-v3 after the feature search. The nb-v3 features were chosen on training data only, but after the nb-v1 test results (432 false alarms) were known, so the held-out range is not fully untouched for nb-v3. No further model may be scored on it.

Scripts (run from the project root, on Windows or Linux): `python experiments/feature_search/prep.py`, then `python experiments/feature_search/run.py`. They use the project's own `NaiveBayes`, `features.py`, `features_v2.py`, `stratified_split` and `choose_threshold`, and every number in the sections before the last one is a `feature-search*` run in `experiments/runs.jsonl`.

## Question

nb-v2 (Phase 1) gave exactly the same alerts as nb-v1, because the model has only 240 possible inputs and rebalancing the training data only moves the threshold. The limit is the features, so we searched for better ones. nb-v1 and nb-v2 were retired from the repository on 2026-12-11, so only `models/nb_v3.json` is kept; the two old files can be recovered from git history (commit a441247, or `git log --all -- models/nb_v1.json`), and every number about them on this page comes from `experiments/runs.jsonl`.

## Where the false alarms come from

On the validation split of the training sample (21,314 rows, 1,314 fraud) nb-v1 makes 7 false alarms and misses 4 frauds. On the natural-rate set (below) the same model makes 401. The 7 false alarms all look alike: the sender sends between 99.01% and 99.86% of the balance, so some money is always left (for example 62,174.30 out of 62,799.00, leaving 624.70). The first feature set cannot tell "sent everything" from "sent almost everything", because both fall in the same balance-share bin.

## Development set (natural rate, built from training data only)

- Fraud: the 1,314 validation fraud rows.
- Legitimate: the 20,000 legitimate validation rows plus a 25% sample (1,245,882 rows) of the legitimate rows of `clean.csv` that are in neither `train_sample.csv` nor `test_natural.csv`: 1,265,882 legitimate rows in all.
- Fraud rate 0.104%, close to the real 0.129%. The model never saw these legitimate rows. The threshold is chosen on the validation split only, with the usual rule (best precision among thresholds that reach 80% recall).

## Results on the development set

| Feature set | Threshold | Precision | Recall | F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nb-v1 (4 features) | 0.5 | 76.56% | 99.70% | 86.61% | 1,310 | 401 | 4 |
| + dest_new_zero (greedy step 1) | 0.6 | 77.06% | 99.70% | 86.93% | 1,310 | 390 | 4 |
| + orig_state (step 2) | 0.9 | 82.62% | 98.40% | 89.82% | 1,293 | 272 | 21 |
| + amount_fine (step 3) | 0.9 | 83.37% | 98.40% | 90.26% | 1,293 | 258 | 21 |
| + hour (step 4, greedy end) | 0.9 | 90.84% | 98.86% | 94.68% | 1,299 | 131 | 15 |
| type, amount_band, orig_state (chosen), also with dest_consistent or hour added | 0.9 | 100.00% | 98.33% | 99.16% | 1,292 | 0 | 22 |

The new feature `orig_state` says how the sender's balance changed: `exact_empty` (amount equals the old balance within 0.01 and the new balance is 0), `near_empty`, `mostly_spent`, `kept` or `no_balance`. In the development set:

| orig_state | Legitimate | Fraud |
| --- | ---: | ---: |
| exact_empty | 0 | 1,292 |
| near_empty | 1,570 | 0 |
| mostly_spent | 352,976 | 13 |
| kept | 491,952 | 7 |
| no_balance | 419,384 | 2 |

## What this means (limits, honestly)

1. In PaySim, fraud empties the sender's account exactly, and almost no legitimate transaction does. One feature is enough to separate nearly all fraud. The better score is a property of the simulator, not proof that the model would be this good at a real wallet provider.
2. Adding `dest_consistent`, `hour` or the other features did not improve on `orig_state` alone. We leave `dest_consistent` out of the saved feature set (`features_v2.py`: `type`, `amount_band`, `orig_state`) because PaySim does not update the receiver's balance for many fraud rows, which is a simulator artifact and not a signal a real ledger would show.
3. Zero false alarms in 1.27 million legitimate rows means the false-alarm rate is below about 3 in 1.27 million (rule of three), not exactly zero.
4. The greedy search and the compact sets were compared on this one development set, so there is a small selection effect. The honest number is the single run on the held-out range, reported in the last section.
5. The 22 missed frauds are mostly rows where the account was not exactly emptied (13 `mostly_spent`, 7 `kept`, 2 `no_balance`).

## Choosing the nb-v3 threshold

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

## Next step

Train nb-v3 on `type`, `amount_band`, `orig_state` (Phase 1 `train.py`, with `--version nb-v3`), freeze it, and run the held-out evaluation once.

## Result: nb-v3 on the held-out range (run once)

`nb-v3` was trained with `python -m shubha.ai.train --train data/processed/train_sample.csv --out models/nb_v3.json --version nb-v3 --features v2` (feature set v2: `type`, `amount_band`, `orig_state`). The strategy chosen on validation was `natural` and the threshold 0.9, both fixed before any test row was scored. The model was then evaluated once with `python -m shubha.ai.final_eval --test data/processed/test_natural.csv --model models/nb_v3.json`.

| Model | Range | Threshold | Precision | Recall | F1 | TP | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nb-v1 | held-out (251-743) | 0.5 | 83.87% | 99.44% | 90.99% | 1,071 | 206 | 6 |
| nb-v3 | held-out (251-743) | 0.9 | 100.00% | 97.12% | 98.54% | 1,046 | 0 | 31 |
| nb-v3 | all steps (1-743) | 0.9 | 100.00% | 97.14% | 98.55% | 1,596 | 0 | 47 |

Reading it honestly: nb-v3 removes all false alarms (0 of 621,544 legitimate rows in the held-out range) and loses some recall (31 missed frauds instead of 6). The gain comes from one feature that exploits how PaySim makes fraud: it empties the sender's account exactly. It does not show that the model is smarter, and it would not carry over to a real wallet provider, where legitimate customers also empty accounts. The held-out range has now been scored for nb-v1, nb-v2 and nb-v3; any further model must be judged on validation data only and the final result reported with this limit.
