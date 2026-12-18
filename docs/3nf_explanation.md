# Why the database is in third normal form (3NF)

Rule of thumb: every column describes **the key, the whole key, and nothing but the key**.

- **1NF:** every cell holds one value (no lists inside a cell).
- **2NF:** every non-key column depends on the whole key. All our primary keys are a single column, so this holds.
- **3NF:** no non-key column depends on another non-key column (no "transitive" dependency).

## Table by table

| Table | Key | Why it is in 3NF |
| --- | --- | --- |
| `transaction_types` | `type_id` | `type_name` is the only other column and it describes the type. The name is stored once here instead of millions of times in `transactions`, which removes the dependency `type_id -> type_name` from that table |
| `accounts` | `account_id` | `account_name` is the only other column. An account is stored once, and `transactions` refers to it as sender or receiver |
| `transactions` | `transaction_id` | Every column describes this one transaction: step, amount, the balances of each side (kept for display) and the 11 Shubha-Sim causal columns (sender and receiver account age on that day, new device, location change, transactions in the last hour, amount against the customer's usual amount, new recipient, earlier reports against the receiver, failed sign-ins, channel, KYC level). Type and account details live in their own tables, reached by `type_id`, `sender_id` and `receiver_id` |
| `fraud_labels` | `transaction_id` (also a foreign key) | `is_fraud` and `is_flagged_fraud` describe this transaction only. We keep the label apart from the facts on purpose: the label is what the AI must predict, so it should not sit in the same table as the inputs. This is a design choice; the table would also be in 3NF if merged |
| `predictions_log` | `prediction_id` | Each column describes this one prediction: when it was made, which model and version made it, the probability, the verdict, the reasons and the analyst's later decision. `transaction_id` is empty when the user typed the transaction by hand |

## Two decisions worth knowing for the viva

1. **Why the balances and the account ages stay in `transactions` and not in `accounts`.** A balance is not a property of the account for ever; it changes with every transaction. `old_balance_orig` and the others record what the balance was at the moment of this transaction, so they depend on the transaction. The same holds for `sender_account_age_days` and `recipient_account_age_days` (the age on that day), `tx_count_1h`, `failed_logins_24h` and `recipient_reports` (counts at that moment): they change over time, so they describe the transaction, not the account. The 11 causal columns are `NULL`-able with `CHECK` constraints, so a row loaded from a file that has none of them is still valid.
2. **A known simplification in `predictions_log`.** `model_name` and `model_version` are stored as text exactly as they were when the prediction was made, like a history log. In a stricter design we would add a `models` table and store only `model_id`. We did not, to keep to 5 tables and because a log should keep what was true at that time.

## Relationships (as in the ER diagram)

- One transaction type has many transactions.
- One account sends many transactions and receives many transactions (two separate foreign keys).
- One transaction has exactly one fraud label (1 to 1).
- One transaction can appear in many prediction logs, and a log entry may have no transaction.
