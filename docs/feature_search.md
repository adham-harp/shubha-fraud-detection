# Feature search: what the model can learn from

Status: experiment on training data only. The test set was not used. Scripts: `experiments/feature_search/prep.py` and `run.py`.

## Question

nb-v2 (Phase 1) gave exactly the same alerts as nb-v1, because the model has only 240 possible inputs and rebalancing the training data only moves the threshold. The limit is the features, so we searched for better ones.

## Where the false alarms come from

On the validation split of the training sample (21,314 rows, 1,314 fraud) nb-v1 makes 7 false alarms and misses 4 frauds. On the natural-rate set (below) the same model makes 401. The 7 false alarms all look alike: the sender sends 99% or more of the balance, but not all of it (for example 62,174.30 out of 62,799.00). The first feature set cannot tell "sent everything" from "sent almost everything", because both fall in the same balance-share bin.

## Development set (natural rate, built from training data only)

- Fraud: the 1,314 validation fraud rows.
- Legitimate: a 25% sample of the training-pool legitimate rows that are in neither `train_sample.csv` nor `test_natural.csv` (1,265,882 rows).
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
4. The greedy search and the compact sets were compared on this one development set, so there is a small selection effect. The honest number is the single run on the held-out range, which has not been run for these features yet.
5. The 22 missed frauds are mostly rows where the account was not exactly emptied (13 `mostly_spent`, 7 `kept`, 2 `no_balance`).

## Next step

Train nb-v3 on `type`, `amount_band`, `orig_state` (Phase 1 `train.py`, with `--version nb-v3`), freeze it, and run the held-out evaluation once.
