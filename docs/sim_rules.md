# Shubha-Sim screening rules

Status: written before any model result on Shubha-Sim was seen. The three rules below are fixed and are never tuned (no threshold in them is changed after looking at results). They replace the three PaySim rules. The code is `src/shubha/ai/rules.py`.

The rules read only the causal features of [`sim_spec.md`](sim_spec.md). None of them reads a balance. Each rule gives a short reason in plain words that the API returns with the prefix `Rule: `.

| Rule name | Definition | Reason shown to the analyst |
| --- | --- | --- |
| `account_takeover_signs` | `new_device` = 1 AND `location_change` is `other_city` or `foreign` AND `failed_logins_24h` >= 1 | The sender used a new device from another city or country, after failed sign-in attempts. |
| `reported_new_recipient` | `recipient_reports` >= 2 AND `new_recipient` = 1 | The money goes to a receiver that was reported for fraud at least twice, and the sender never paid this receiver before. |
| `burst_large_amount` | `tx_count_1h` >= 3 AND `amount_vs_avg` >= 2 | The sender made 3 or more transactions in the last hour, and this amount is at least twice the sender's usual amount. |

## How a row is read

- A transaction is flagged by the rules if at least one rule fires. The reasons list holds one sentence per rule that fired.
- A field that is missing, empty, NaN, not a number (or not one of the allowed words) never raises an error: the rule that needs it simply does not fire.
- `new_device` and `new_recipient` must be exactly 0 or 1. `location_change` is compared as lower-case text. `failed_logins_24h`, `recipient_reports` and `tx_count_1h` must be numbers.

## What the rules cannot do

The rules were written from the fraud mechanisms of the specification (account takeover, mule recipient, burst of large amounts). The "quiet" fraud mechanism (all columns look legitimate except a slightly higher amount) has no rule, so rules alone cannot find it. A rule hit is a reason to look, not proof of fraud. Any precision or recall of the rules is measured by running the code; no number is written here.
