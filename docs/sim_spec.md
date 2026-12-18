# Shubha-Sim: specification of the team-made data set

Status: written before any model was trained on this data. Do not change a number in this file after a model result has been seen. A change after that point must be recorded in a dated "Changes after first results" section at the end.

Shubha-Sim is a **synthetic data set made by the project team**. It is not PaySim and it is not real. The supervisor allowed the team to generate and change the data. It is meant to show everyday mobile-wallet activity (payments, transfers, cash out, cash in, bill payments, airtime top-ups) in which fraud has several separate causes. A result on Shubha-Sim measures how well a model recovers fraud patterns that the team wrote down below, under noise. It does not measure detection of real-world fraud.

## Size and shape

| Item | Value |
| --- | --- |
| Rows | 600,000 (the generator takes `--rows`; at least 500,000 is required) |
| Period | 720 hourly steps (30 days); `step` 1 to 720; hour of day is `(step - 1) % 24` |
| Customers | 40,000 (names `C0000001` and up) |
| Merchants | 2,000 (names `M0000001` and up) |
| Agents | 500 (names `A0000001` and up), the other side of cash in and cash out |
| Seed | 2026 (default), output is byte-identical for the same seed and rows |
| Target fraud rate | about 39% (derived from the per-type rates below; the required range is 35% to 45%) |

## Transaction types and fraud rates

| Type | Share of rows | Fraud rate | Receiver |
| --- | ---: | ---: | --- |
| PAYMENT | 28% | 35% | merchant |
| TRANSFER | 22% | 60% | customer |
| CASH_OUT | 16% | 55% | agent |
| CASH_IN | 14% | 10% | agent |
| BILL_PAY | 12% | 30% | merchant |
| AIRTIME | 8% | 25% | merchant |

Amounts in EGP, lognormal per type (median, sigma of the log): PAYMENT 250, 0.9; TRANSFER 800, 1.0; CASH_OUT 1000, 0.9; CASH_IN 1200, 0.9; BILL_PAY 400, 0.7; AIRTIME 50, 0.5. Each customer has a fixed `scale` = lognormal(0, 0.6); the customer's typical amount for a type is the type median times the scale.

## Fraud mechanisms

Each fraud row has one mechanism, drawn with these shares: account takeover 55%, mule recipient 30%, quiet 15%.

## The causal features (all are columns and all are used by the model)

| # | Column | Meaning |
| --- | --- | --- |
| 1 | `sender_account_age_days` | age of the sender account on that day |
| 2 | `recipient_account_age_days` | age of the receiver account on that day |
| 3 | `new_device` | 1 if the sender used a device never seen on this account |
| 4 | `location_change` | `same_city`, `other_city` or `foreign` compared with the account's usual city |
| 5 | `tx_count_1h` | number of transactions by the sender in the previous hour |
| 6 | `amount_vs_avg` | amount divided by the customer's typical amount for that type |
| 7 | `new_recipient` | 1 if the sender never paid this receiver before |
| 8 | `recipient_reports` | earlier fraud reports against the receiver account |
| 9 | `failed_logins_24h` | failed sign-ins on the sender account in the last 24 hours |
| 10 | `channel` | `app`, `ussd` or `agent` |
| 11 | `kyc_level` | `basic` or `verified` |
| 12 | hour of day | from `step` |
| 13 | `type` | transaction type |

Balances (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`) are kept so the console can show them, but they are generated from the amount in the same way for fraud and legitimate rows, and **no balance is a cause of fraud and no model feature uses a balance**.

## Distributions by class

Legitimate rows (before the "look-alike" groups below):

- sender age: lognormal, median 400 days, sigma 1.0; receiver age: median 450 days, sigma 1.0 (merchants and agents median 900)
- `new_device` 4%; `location_change`: same_city 93%, other_city 6%, foreign 1%
- `tx_count_1h`: Poisson(0.3); `failed_logins_24h`: Poisson(0.05); `recipient_reports`: Poisson(0.02)
- `new_recipient`: TRANSFER 25%, PAYMENT 10%, other types 5%
- `amount_vs_avg`: lognormal(0, 0.5)
- `channel`: app 55%, ussd 30%, agent 15% (cash types: agent 60%, app 25%, ussd 15%)
- `kyc_level`: verified 75%
- hour of day weights: hours 0 to 5 weight 0.4 each, 6 to 8 weight 1.0, 9 to 21 weight 2.0, 22 to 23 weight 1.0

Legitimate look-alike groups (these make the problem honest, they are not noise added later): 3% of legitimate rows are travellers or new phones (`new_device` 1 and `location_change` other_city 60% or foreign 40%); 2% are large one-off purchases (`amount_vs_avg` lognormal(1.2, 0.6)); 5% are new customers (sender age 1 to 30 days); 1% pay a receiver that already has one report.

Account takeover: `new_device` 75%; `location_change` same_city 40%, other_city 35%, foreign 25%; `tx_count_1h` Poisson(2.2); `failed_logins_24h` Poisson(1.5); `new_recipient` 80%; `amount_vs_avg` lognormal(1.0, 0.8); hour weights as legitimate but hours 0 to 5 weight 1.2 each; other columns as legitimate.

Mule recipient: `new_recipient` 95%; `recipient_reports` Poisson(2.5); receiver age median 25 days (sigma 0.8); `amount_vs_avg` lognormal(0.5, 0.7); `new_device` 8%; other columns as legitimate.

Quiet fraud: all columns as legitimate except `amount_vs_avg` lognormal(0.6, 0.8) and `new_recipient` 50%.

## Balances and flags

`oldbalanceOrg` = amount times (1.02 + lognormal(1.0, 0.9)) for debit types (all except CASH_IN); `newbalanceOrig` = old minus amount (CASH_IN: old plus amount, with old = lognormal(median 1500, sigma 1.0)). Receiver balances: `oldbalanceDest` lognormal(median 3000, sigma 1.2) for customers and 50,000 for merchants and agents; `newbalanceDest` = old plus amount except for CASH_OUT where the agent balance is old minus amount floored at zero. `isFlaggedFraud` is always 0 (the simulator has no external rule engine).

## Data use

1. Generate to `data/raw/shubha_sim.csv` (git-ignored; the generator refuses to overwrite).
2. Clean (same checks as before, new column list), then cut the **test set first** (20%, stratified on `isFraud`, seed 42) at the natural fraud rate.
3. The training data is **all the remaining rows** (no re-balancing): the data set itself is balanced, about 39% fraud and 61% legitimate, which is inside the 35% to 45% range the team asked for.
4. The training sample is split 80/20 (stratified, seed 42) into a fit part and a validation part. The threshold is chosen on the validation part only.
5. Console range: steps 1 to 240 of the test set (10 days). Held-out range: steps 241 to 720, used for the final evaluation, scored once per model version, logged in `experiments/runs.jsonl`.
6. The test set has the same fraud share as the training data (about 39%), so precision on it is much higher than it would be at a real operator, where fraud is far rarer than 1 in 100. The pages and the report say so.

## What this data cannot show

The data is synthetic and the fraud patterns are the ones written in this file, so a model that recovers them proves only that it can learn such patterns under overlap between classes. The numbers must not be compared with PaySim or IEEE-CIS results. There are no age, gender or region fields, so fairness across groups cannot be measured.

## Changes after first results

- 2026-12-18: the per-type fraud rates were raised from 1.0/2.6/2.2/0.05/0.6/0.4 percent to 35/60/55/10/30/25 percent so that the whole data set is balanced (about 39% fraud). The reason is the team's decision that the data must be balanced, not a model result: a model trained at the first rates had been trained (validation only, no test or held-out file scored) and was discarded and retrained on the regenerated data. Only the three rates and the data-use step 3 and 6 changed; the mechanisms, features and distributions did not.
