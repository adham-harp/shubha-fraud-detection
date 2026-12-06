# Fraud rules

These rules are explainable screening signals for a human analyst, not proof of fraud. They are coded in `src/shubha/ai/rules.py` (`rule_hits` returns the rule names, `apply_rules` returns a 0/1 flag and one reason sentence per hit). The comparison of **rules vs Naive Bayes vs "never fraud"** on the held-out test set is in [`results.md`](results.md).

**What is stored today:** when `POST /score` is called, `predictions_log.reasons` holds a JSON list of the reason sentences: each rule reason (from `RULE_REASONS`) prefixed `Rule: `, then, when the model flags the transaction, up to three Naive Bayes reasons prefixed `Model: ` (`shubha.ai.explain`). The rule names are not stored, because `ScoringModel.score_transaction` calls `apply_rules`, which drops them, and `transaction_id` is NULL. **Gap:** storing the rule name with each hit, so a decision can be traced to a rule, is not built yet.

**Where the numbers on this page come from:** the train pool, which is all rows outside the held-out test set (5,090,096 rows, 6,570 fraud; same split as `shubha.sampling`, seed 42). They are a first check. The test-set numbers are in [`results.md`](results.md).
Recall is the share of all fraud that the rule catches. Precision is the share of flagged rows that really are fraud.

## Rule 1: Account emptied

**Name in code:** `account_emptied`
**Rule:** flag a `TRANSFER` or `CASH_OUT` when the amount is between 99% and 100% of the sender's balance before the transaction (`oldbalanceOrg`).
**Reason:** fraudsters take everything in the account.
**What it flags:** 8,030 rows; it catches 97.7% of fraud (6,419 of 6,570), with 79.9% precision.
**Note:** the upper limit of 100% matters. A rule like "more than 75% of the balance" would flag 993,059 rows, including 943,438 legitimate TRANSFER/CASH_OUT rows where the amount is bigger than the balance, and its precision would drop to 0.65%.

## Rule 2: Money sent to an empty account

**Name in code:** `empty_destination_transfer`
**Rule:** flag a `TRANSFER` when the receiver's balance before the transaction (`oldbalanceDest`) is 0 and the amount is more than 10,000.
**Reason:** fraudsters often move the money into a new or empty account before cashing it out.
**What it flags:** 51,423 rows; it catches 48.3% of fraud (3,174 of 6,570), with 6.2% precision.
**Note:** weaker than Rule 1, but it also catches fraud that Rule 1 misses.

## Rule 3: Night-time transfer or cash-out

**Name in code:** `night_transfer_or_cash_out`
**Rule:** flag a `TRANSFER` or `CASH_OUT` that happens at hours 3, 4 or 5 of the day (the hour is `step mod 24`).
**Reason:** few legitimate transactions happen at night, but fraud happens at a steady pace, so a night-time transfer or cash-out is unusual (see the hour-of-day plot in `notebooks/01_eda.ipynb`).
**What it flags:** 1,558 rows; it catches 12.1% of fraud (792 of 6,570), with 50.8% precision.

## Idea we did not use

Using the simulator's flag (`isFlaggedFraud`), or its rule "TRANSFER above 200,000", is not useful. On the train pool that rule flags 327,013 rows with only 0.67% precision, and in the full data `isFlaggedFraud` is 1 for only 16 rows.
