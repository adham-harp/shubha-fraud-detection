# Error analysis (validation split of the training sample)

Written by `python -m shubha.ai.error_analysis`. Counts and rates only; no row, amount or account name.

## Setup

| Item | Value |
| --- | --- |
| Feature set | v3 |
| Threshold (chosen on this validation split) | 0.9 |
| Seed | 42 |
| Rows used to fit | 384,000 |
| Validation rows analysed | 96,000 |

## Confusion matrix (Naive Bayes)

| | Predicted fraud | Predicted legitimate |
| --- | ---: | ---: |
| Actually fraud | 30,024 (TP) | 7,195 (FN) |
| Actually legitimate | 526 (FP) | 58,255 (TN) |

| Measure | Naive Bayes | Rules only |
| --- | --- | --- |
| Precision (95% Wilson) | 98.28% [98.13%, 98.42%] | 99.37% [99.24%, 99.48%] |
| Recall (95% Wilson) | 80.67% [80.26%, 81.07%] | 47.97% [47.46%, 48.48%] |
| F1 | 88.61% | 64.70% |

## Errors by slice

Every slice table below covers all validation rows once, so its Rows, FP and FN columns add up to the confusion matrix above (except the overlapping rule table).

### By transaction type

| Slice | Rows | Fraud | TP | FP | FN | TN | Precision (95% Wilson) | Recall (95% Wilson) | F1 | Share of all FP | Share of all FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| PAYMENT | 26,782 | 9,255 | 7,293 | 97 | 1,962 | 17,430 | 98.69% [98.40%, 98.92%] | 78.80% [77.96%, 79.62%] | 87.63% | 18.44% | 27.27% |
| TRANSFER | 21,165 | 12,674 | 10,605 | 334 | 2,069 | 8,157 | 96.95% [96.61%, 97.25%] | 83.68% [83.02%, 84.31%] | 89.82% | 63.50% | 28.76% |
| CASH_OUT | 15,314 | 8,475 | 6,929 | 47 | 1,546 | 6,792 | 99.33% [99.11%, 99.49%] | 81.76% [80.92%, 82.57%] | 89.69% | 8.94% | 21.49% |
| CASH_IN | 13,535 | 1,327 | 937 | 11 | 390 | 12,197 | 98.84% [97.93%, 99.35%] | 70.61% [68.10%, 73.00%] | 82.37% | 2.09% | 5.42% |
| BILL_PAY | 11,390 | 3,464 | 2,710 | 19 | 754 | 7,907 | 99.30% [98.92%, 99.55%] | 78.23% [76.83%, 79.58%] | 87.52% | 3.61% | 10.48% |
| AIRTIME | 7,814 | 2,024 | 1,550 | 18 | 474 | 5,772 | 98.85% [98.19%, 99.27%] | 76.58% [74.69%, 78.37%] | 86.30% | 3.42% | 6.59% |

### By amount band

| Slice | Rows | Fraud | TP | FP | FN | TN | Precision (95% Wilson) | Recall (95% Wilson) | F1 | Share of all FP | Share of all FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| much_lower | 5,873 | 1,140 | 759 | 22 | 381 | 4,711 | 97.18% [95.77%, 98.13%] | 66.58% [63.79%, 69.26%] | 79.02% | 4.18% | 5.30% |
| normal | 51,911 | 10,917 | 7,745 | 194 | 3,172 | 40,800 | 97.56% [97.19%, 97.87%] | 70.94% [70.09%, 71.79%] | 82.15% | 36.88% | 44.09% |
| high | 23,878 | 12,323 | 9,923 | 203 | 2,400 | 11,352 | 98.00% [97.70%, 98.25%] | 80.52% [79.82%, 81.21%] | 88.40% | 38.59% | 33.36% |
| very_high | 14,338 | 12,839 | 11,597 | 107 | 1,242 | 1,392 | 99.09% [98.90%, 99.24%] | 90.33% [89.80%, 90.83%] | 94.50% | 20.34% | 17.26% |

### By sender-account age

| Slice | Rows | Fraud | TP | FP | FN | TN | Precision (95% Wilson) | Recall (95% Wilson) | F1 | Share of all FP | Share of all FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| new | 3,052 | 47 | 33 | 1 | 14 | 3,004 | 97.06% [85.08%, 99.48%] | 70.21% [56.02%, 81.35%] | 81.48% | 0.19% | 0.19% |
| young | 17,692 | 7,039 | 5,625 | 96 | 1,414 | 10,557 | 98.32% [97.96%, 98.62%] | 79.91% [78.96%, 80.83%] | 88.17% | 18.25% | 19.65% |
| established | 48,780 | 19,517 | 15,727 | 290 | 3,790 | 28,973 | 98.19% [97.97%, 98.38%] | 80.58% [80.02%, 81.13%] | 88.52% | 55.13% | 52.68% |
| old | 26,476 | 10,616 | 8,639 | 139 | 1,977 | 15,721 | 98.42% [98.13%, 98.66%] | 81.38% [80.63%, 82.11%] | 89.09% | 26.43% | 27.48% |

### By location change

| Slice | Rows | Fraud | TP | FP | FN | TN | Precision (95% Wilson) | Recall (95% Wilson) | F1 | Share of all FP | Share of all FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| same_city | 76,964 | 23,847 | 17,469 | 290 | 6,378 | 52,827 | 98.37% [98.17%, 98.54%] | 73.25% [72.69%, 73.81%] | 83.97% | 55.13% | 88.64% |
| other_city | 12,451 | 8,084 | 7,451 | 135 | 633 | 4,232 | 98.22% [97.90%, 98.49%] | 92.17% [91.56%, 92.74%] | 95.10% | 25.67% | 8.80% |
| foreign | 6,585 | 5,288 | 5,104 | 101 | 184 | 1,196 | 98.06% [97.65%, 98.40%] | 96.52% [95.99%, 96.98%] | 97.28% | 19.20% | 2.56% |

### By channel

| Slice | Rows | Fraud | TP | FP | FN | TN | Precision (95% Wilson) | Recall (95% Wilson) | F1 | Share of all FP | Share of all FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| app | 44,193 | 17,634 | 14,299 | 290 | 3,335 | 26,269 | 98.01% [97.77%, 98.23%] | 81.09% [80.50%, 81.66%] | 88.75% | 55.13% | 46.35% |
| ussd | 24,441 | 9,706 | 7,861 | 150 | 1,845 | 14,585 | 98.13% [97.81%, 98.40%] | 80.99% [80.20%, 81.76%] | 88.74% | 28.52% | 25.64% |
| agent | 27,366 | 9,879 | 7,864 | 86 | 2,015 | 17,401 | 98.92% [98.67%, 99.12%] | 79.60% [78.80%, 80.39%] | 88.22% | 16.35% | 28.01% |

### By rule

A row can fire several rules, so this table overlaps: its rows add up to more than the total.

| Slice | Rows | Fraud | TP | FP | FN | TN | Precision (95% Wilson) | Recall (95% Wilson) | F1 | Share of all FP | Share of all FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| account_takeover_signs | 7,145 | 7,055 | 6,990 | 21 | 65 | 69 | 99.70% [99.54%, 99.80%] | 99.08% [98.83%, 99.28%] | 99.39% | 3.99% | 0.90% |
| reported_new_recipient | 7,545 | 7,545 | 7,545 | 0 | 0 | 0 | 100.00% [99.95%, 100.00%] | 100.00% [99.95%, 100.00%] | 100.00% | 0.00% | 0.00% |
| burst_large_amount | 4,983 | 4,960 | 4,948 | 4 | 12 | 19 | 99.92% [99.79%, 99.97%] | 99.76% [99.58%, 99.86%] | 99.84% | 0.76% | 0.17% |
| no rule fired | 78,033 | 19,365 | 12,247 | 501 | 7,118 | 58,167 | 96.07% [95.72%, 96.39%] | 63.24% [62.56%, 63.92%] | 76.27% | 95.25% | 98.93% |

### By number of rules fired

| Slice | Rows | Fraud | TP | FP | FN | TN | Precision (95% Wilson) | Recall (95% Wilson) | F1 | Share of all FP | Share of all FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| 0 | 78,033 | 19,365 | 12,247 | 501 | 7,118 | 58,167 | 96.07% [95.72%, 96.39%] | 63.24% [62.56%, 63.92%] | 76.27% | 95.25% | 98.93% |
| 1 | 16,261 | 16,148 | 16,071 | 25 | 77 | 88 | 99.84% [99.77%, 99.89%] | 99.52% [99.40%, 99.62%] | 99.68% | 4.75% | 1.07% |
| 2 | 1,706 | 1,706 | 1,706 | 0 | 0 | 0 | 100.00% [99.78%, 100.00%] | 100.00% [99.78%, 100.00%] | 100.00% | 0.00% | 0.00% |
| 3 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0.00% | 0.00% |

## Model and rules disagree

Rows grouped by whether the Naive Bayes model and the three rules flagged them.

| Model flag | Rules flag | Rows | Fraud | Legitimate | Share of fraud in this group |
| --- | --- | ---: | ---: | ---: | ---: |
| yes | yes | 17,802 | 17,777 | 25 | 99.86% |
| yes | no | 12,748 | 12,247 | 501 | 96.07% |
| no | yes | 165 | 77 | 88 | 46.67% |
| no | no | 65,285 | 7,118 | 58,167 | 10.90% |

## Reasons shown on false positives

False positives analysed: 526. Each alert shows up to 3 reasons; a row can add one to several lines below.

| Reason shown on false positives | False positives showing it | Share of false positives |
| --- | ---: | ---: |
| The sender never paid this receiver before. This value is about 8.6 times more common among fraud than among legitimate transactions. | 436 | 82.89% |
| The sender used a device never seen on this account. This value is about 6.4 times more common among fraud than among legitimate transactions. | 233 | 44.30% |
| The transaction is a TRANSFER to another account. This value is about 2.4 times more common among fraud than among legitimate transactions. | 156 | 29.66% |
| The receiver account is 30 to 180 days old. This value is about 4.8 times more common among fraud than among legitimate transactions. | 146 | 27.76% |
| The amount is more than 3 times what this customer usually sends. This value is about 14 times more common among fraud than among legitimate transactions. | 107 | 20.34% |
| The transaction came from a different city than usual. This value is about 2.9 times more common among fraud than among legitimate transactions. | 105 | 19.96% |
| The transaction came from another country. This value is about 6.6 times more common among fraud than among legitimate transactions. | 101 | 19.20% |
| There was one failed sign-in on the sender account in the last 24 hours. This value is about 4.4 times more common among fraud than among legitimate transactions. | 75 | 14.26% |
| The sender made two other transactions in the previous hour. This value is about 4.9 times more common among fraud than among legitimate transactions. | 73 | 13.88% |
| The sender made three or more transactions in the previous hour. This value is about 54 times more common among fraud than among legitimate transactions. | 30 | 5.70% |

## Honest limits

This analysis uses the validation split (20%) of the training sample only; every probability is inflated by the share of fraud in the training data. The data is Shubha-Sim, which is synthetic and made by the project team: its fraud follows the patterns written in docs/sim_spec.md, so a model that finds them shows only that it can learn such patterns under overlap, not that it detects real fraud. Shubha-Sim has no demographic attributes (no age, gender, region or customer group), so fairness across people cannot be measured here: the slices above are by transaction type, amount band, sender-account age, location change and channel only, and a slice with few fraud rows has a wide interval. The held-out range of the test set was not used.
