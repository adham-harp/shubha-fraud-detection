# First fraud rules (Week 1)

These rules are explainable screening signals for a human analyst, not proof of fraud. They are written in plain text only; we code them in M3 and compare **rules vs Naive Bayes vs "never fraud"** on the held-out test set.
A rule hit must be stored with the rule name, so the analyst can see why a transaction was flagged.

**Where the numbers come from:** the train pool, which is all rows outside the held-out test set (5,090,096 rows, 6,570 fraud; same split as `shubha.sampling`, seed 42). They are a first check, not the final result.
Recall is the share of all fraud that the rule catches. Precision is the share of flagged rows that really are fraud.

## Rule 1: Account emptied

**Rule:** flag a `TRANSFER` or `CASH_OUT` when the amount is between 99% and 100% of the sender's balance before the transaction (`oldbalanceOrg`).
**Reason:** fraudsters take everything in the account.
**What it flags:** 8,030 rows; it catches 97.7% of fraud (6,419 of 6,570), with 79.9% precision.
**Note:** the upper limit of 100% matters. A rule like "more than 75% of the balance" would flag 993,059 rows, including 943,438 legitimate TRANSFER/CASH_OUT rows where the amount is bigger than the balance, and its precision would drop to 0.65%.

## Rule 2: Money sent to an empty account

**Rule:** flag a `TRANSFER` when the receiver's balance before the transaction (`oldbalanceDest`) is 0 and the amount is more than 10,000.
**Reason:** fraudsters often move the money into a new or empty account before cashing it out.
**What it flags:** 51,423 rows; it catches 48.3% of fraud (3,174 of 6,570), with 6.2% precision.
**Note:** weaker than Rule 1, but it also catches fraud that Rule 1 misses.

## Rule 3: Night-time transfer or cash-out

**Rule:** flag a `TRANSFER` or `CASH_OUT` that happens at hours 3, 4 or 5 of the day (the hour is `step mod 24`).
**Reason:** few legitimate transactions happen at night, but fraud happens at a steady pace, so a night-time transfer or cash-out is unusual (see the hour-of-day plot in `notebooks/01_eda.ipynb`).
**What it flags:** 1,558 rows; it catches 12.1% of fraud (792 of 6,570), with 50.8% precision.

## Idea we did not use

Using the simulator's flag (`isFlaggedFraud`), or its rule "TRANSFER above 200,000", is not useful. On the train pool that rule flags 327,013 rows with only 0.67% precision, and in the full data `isFlaggedFraud` is 1 for only 16 rows.
