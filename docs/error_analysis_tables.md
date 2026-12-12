# Error analysis (validation split of the training sample)

> Generated on 2026-12-11 by `python -m shubha.ai.error_analysis --train data/processed/train_sample.csv --out docs/error_analysis_tables.md --features v2` on the project's real `train_sample.csv` (Python 3.12, the pinned package versions). Re-run the same command (after deleting this file) to check it.

Written by `python -m shubha.ai.error_analysis`. Counts and rates only; no row, amount or account name.

## Setup

| Item | Value |
| --- | --- |
| Feature set | v2 |
| Balancing strategy (chosen on this validation split) | natural |
| Threshold (chosen on this validation split) | 0.9 |
| Seed | 42 |
| Rows used to fit (before balancing) | 85,256 |
| Rows after balancing | 85,256 |
| Validation rows analysed | 21,314 |

## Confusion matrix (Naive Bayes)

| | Predicted fraud | Predicted legitimate |
| --- | ---: | ---: |
| Actually fraud | 1,292 (TP) | 22 (FN) |
| Actually legitimate | 0 (FP) | 20,000 (TN) |

| Measure | Naive Bayes | Rules only |
| --- | --- | --- |
| Precision (95% Wilson) | 100.00% [99.70%, 100.00%] | 86.35% [84.54%, 87.99%] |
| Recall (95% Wilson) | 98.33% [97.48%, 98.89%] | 99.70% [99.22%, 99.88%] |
| F1 | 99.16% | 92.55% |

## Errors by slice

Every slice table below covers all validation rows once, so its Rows, FP and FN columns add up to the confusion matrix above (except the overlapping rule table).

### By transaction type

| Slice | Rows | Fraud | TP | FP | FN | TN | Precision (95% Wilson) | Recall (95% Wilson) | F1 | Share of all FP | Share of all FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| CASH_IN | 4,373 | 0 | 0 | 0 | 0 | 4,373 | n/a | n/a | n/a | n/a | 0.00% |
| CASH_OUT | 7,621 | 666 | 664 | 0 | 2 | 6,955 | 100.00% [99.42%, 100.00%] | 99.70% [98.91%, 99.92%] | 99.85% | n/a | 9.09% |
| DEBIT | 115 | 0 | 0 | 0 | 0 | 115 | n/a | n/a | n/a | n/a | 0.00% |
| PAYMENT | 6,822 | 0 | 0 | 0 | 0 | 6,822 | n/a | n/a | n/a | n/a | 0.00% |
| TRANSFER | 2,383 | 648 | 628 | 0 | 20 | 1,735 | 100.00% [99.39%, 100.00%] | 96.91% [95.28%, 97.99%] | 98.43% | n/a | 90.91% |

### By amount band

| Slice | Rows | Fraud | TP | FP | FN | TN | Precision (95% Wilson) | Recall (95% Wilson) | F1 | Share of all FP | Share of all FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| low | 4,065 | 41 | 40 | 0 | 1 | 4,024 | 100.00% [91.24%, 100.00%] | 97.56% [87.40%, 99.57%] | 98.77% | n/a | 4.55% |
| medium | 7,305 | 241 | 241 | 0 | 0 | 7,064 | 100.00% [98.43%, 100.00%] | 100.00% [98.43%, 100.00%] | 100.00% | n/a | 0.00% |
| high | 9,100 | 611 | 608 | 0 | 3 | 8,489 | 100.00% [99.37%, 100.00%] | 99.51% [98.57%, 99.83%] | 99.75% | n/a | 13.64% |
| very_high | 844 | 421 | 403 | 0 | 18 | 423 | 100.00% [99.06%, 100.00%] | 95.72% [93.34%, 97.28%] | 97.82% | n/a | 81.82% |

### By sender-account state

| Slice | Rows | Fraud | TP | FP | FN | TN | Precision (95% Wilson) | Recall (95% Wilson) | F1 | Share of all FP | Share of all FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| no_balance | 6,697 | 2 | 0 | 0 | 2 | 6,695 | n/a | 0.00% [0.00%, 65.76%] | n/a | n/a | 9.09% |
| exact_empty | 1,292 | 1,292 | 1,292 | 0 | 0 | 0 | 100.00% [99.70%, 100.00%] | 100.00% [99.70%, 100.00%] | 100.00% | n/a | 0.00% |
| near_empty | 20 | 0 | 0 | 0 | 0 | 20 | n/a | n/a | n/a | n/a | 0.00% |
| mostly_spent | 5,503 | 13 | 0 | 0 | 13 | 5,490 | n/a | 0.00% [0.00%, 22.81%] | n/a | n/a | 59.09% |
| kept | 7,802 | 7 | 0 | 0 | 7 | 7,795 | n/a | 0.00% [0.00%, 35.43%] | n/a | n/a | 31.82% |

### By rule

A row can fire several rules, so this table overlaps: its rows add up to more than the total.

| Slice | Rows | Fraud | TP | FP | FN | TN | Precision (95% Wilson) | Recall (95% Wilson) | F1 | Share of all FP | Share of all FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| account_emptied | 1,300 | 1,293 | 1,292 | 0 | 1 | 7 | 100.00% [99.70%, 100.00%] | 99.92% [99.56%, 99.99%] | 99.96% | n/a | 4.55% |
| empty_destination_transfer | 823 | 627 | 609 | 0 | 18 | 196 | 100.00% [99.37%, 100.00%] | 97.13% [95.51%, 98.18%] | 98.54% | n/a | 81.82% |
| night_transfer_or_cash_out | 160 | 156 | 156 | 0 | 0 | 4 | 100.00% [97.60%, 100.00%] | 100.00% [97.60%, 100.00%] | 100.00% | n/a | 0.00% |
| no rule fired | 19,797 | 4 | 0 | 0 | 4 | 19,793 | n/a | 0.00% [0.00%, 48.99%] | n/a | n/a | 18.18% |

### By number of rules fired

| Slice | Rows | Fraud | TP | FP | FN | TN | Precision (95% Wilson) | Recall (95% Wilson) | F1 | Share of all FP | Share of all FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| 0 | 19,797 | 4 | 0 | 0 | 4 | 19,793 | n/a | 0.00% [0.00%, 48.99%] | n/a | n/a | 18.18% |
| 1 | 829 | 622 | 605 | 0 | 17 | 207 | 100.00% [99.37%, 100.00%] | 97.27% [95.67%, 98.29%] | 98.61% | n/a | 77.27% |
| 2 | 610 | 610 | 609 | 0 | 1 | 0 | 100.00% [99.37%, 100.00%] | 99.84% [99.08%, 99.97%] | 99.92% | n/a | 4.55% |
| 3 | 78 | 78 | 78 | 0 | 0 | 0 | 100.00% [95.31%, 100.00%] | 100.00% [95.31%, 100.00%] | 100.00% | n/a | 0.00% |

## Model and rules disagree

Rows grouped by whether the Naive Bayes model and the three rules flagged them.

| Model flag | Rules flag | Rows | Fraud | Legitimate | Share of fraud in this group |
| --- | --- | ---: | ---: | ---: | ---: |
| yes | yes | 1,292 | 1,292 | 0 | 100.00% |
| yes | no | 0 | 0 | 0 | n/a |
| no | yes | 225 | 18 | 207 | 8.00% |
| no | no | 19,797 | 4 | 19,793 | 0.02% |

## Reasons shown on false positives

False positives analysed: 0. Each alert shows up to 3 reasons; a row can add one to several lines below.

No false positives, so no reasons to list.

## Honest limits

This analysis uses the validation split (20%) of the training sample, which holds about 6.2% fraud, not the natural fraud rate of 0.13%: the precision values here are far higher than a real operator would see, and every probability is inflated by the training prior. The data is PaySim, which is synthetic; its fraud almost always empties the sender's account, so the rule and the `orig_state` feature look better than they would on real traffic. PaySim has no demographic attributes (no age, gender, region or customer group), so fairness across people cannot be measured here: the slices above are by transaction type, amount band and sender-account state only, and a slice with few fraud rows has a wide interval. The held-out range of the natural-rate test set was not used.
