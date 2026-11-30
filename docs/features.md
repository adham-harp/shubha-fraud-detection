# Naive Bayes features and bins

Our Naive Bayes works on **categories**, so every number is cut into bins before `fit`.
Each row given to the model is a list of 4 values, always in this order:

`[type, amount_band, balance_share, dest_was_zero]`

**Where the numbers come from:** the train pool, which means all rows that are NOT in the held-out test set.
It is built with the same split as `shubha.sampling` (seed 42, 20% test) and has 5,090,096 rows, 6,570 of them fraud.
We never look at the test set when choosing bins, so the final evaluation stays fair.
"Fraud rate" is the share of rows in that bin that are fraud. "Share of fraud" is how much of all fraud falls in that bin.

## 1. `type`

What it is: the transaction type, taken as it is from the data.
Values: `PAYMENT`, `TRANSFER`, `CASH_OUT`, `CASH_IN`, `DEBIT`.

| value | fraud rate | share of fraud |
| --- | ---: | ---: |
| TRANSFER | 0.771% | 50.0% |
| CASH_OUT | 0.184% | 50.0% |
| CASH_IN, DEBIT, PAYMENT | 0% | 0% |

Why it helps: fraud happens only in TRANSFER and CASH_OUT (the fraudster transfers the money out, then cashes it out).

## 2. `amount_band`

What it is: the transaction `amount`, cut into 4 bands.

| value | rule | fraud rate | share of fraud |
| --- | --- | ---: | ---: |
| `low` | amount < 10,000 | 0.022% | 3.4% |
| `medium` | 10,000 ≤ amount < 100,000 | 0.063% | 17.2% |
| `high` | 100,000 ≤ amount < 1,000,000 | 0.142% | 46.7% |
| `very_high` | amount ≥ 1,000,000 | 2.059% | 32.7% |

Why it helps: fraud amounts are larger. The fraud rate grows with every band, and in `very_high` it is about 16 times the average rate.
The cut points (10,000, 100,000 and 1,000,000) are the ones in `src/shubha/ai/features.py`. Moving them to quantiles was proposed for M3, but that change was not made: the code still uses these fixed cut points.

## 3. `balance_share`

What it is: `amount / oldbalanceOrg`, meaning how much of the sender's balance the transaction moves.

| value | rule | fraud rate | share of fraud |
| --- | --- | ---: | ---: |
| `no_balance` | `oldbalanceOrg` is 0, so the share cannot be computed | 0.002% | 0.5% |
| `0-25` | share < 25% | 0.001% | 0.1% |
| `25-75` | 25% ≤ share < 75% | 0.018% | 1.1% |
| `75-99` | 75% ≤ share < 99% | 0.034% | 0.6% |
| `100` | 99% ≤ share ≤ 100% (the account is emptied) | **62.332%** | **97.7%** |
| `over_100` | share > 100% (the amount is bigger than the balance) | 0.000% | 0.0% |

Why it helps: emptying the account is the classic fraud sign. 97.7% of all fraud is in the `100` bin.
**Important:** `100` and `over_100` must stay separate bins. About 1.58 million legitimate rows move more money than the sender's balance (`over_100`), and almost none of them are fraud. If they were mixed into a "high share" bin, they would hide the signal.

## 4. `dest_was_zero`

What it is: `yes` if the receiver's balance before the transaction (`oldbalanceDest`) was 0, otherwise `no`.

| value | fraud rate | share of fraud |
| --- | ---: | ---: |
| `yes` | 0.198% | 65.3% |
| `no` | 0.078% | 34.7% |

Why it helps: fraudsters often send money to a new or empty account, so the fraud rate is about 2.5 times higher when the receiver started at 0.
It is a weaker signal than the others, but it adds information that `type` and `amount` do not have.
