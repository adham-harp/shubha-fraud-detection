# Data

**Source:** Shubha-Sim, a synthetic mobile-wallet data set made by the project team. The specification is [`docs/sim_spec.md`](../docs/sim_spec.md) (types, causal features, fraud rates, mechanisms; written before any model was trained). It is not real, not Egyptian data and contains no real people. The project uses no other data set.

Nothing under `data/raw/` or `data/processed/` is committed. Make the files with the project's own code (from the project root):

```bash
python -m shubha.sim.generator --out data/raw/shubha_sim.csv                       # 600,000 rows, seed 2026
python -m shubha.sim.prepare --input data/raw/shubha_sim.csv --out data/processed/sim
```

`prepare` writes `train_sample.csv`, `test_natural.csv`, `console_range.csv` (test steps 1 to 240) and `held_out.csv` (test steps 241 to 720) into `data/processed/sim/`; the split is explained in [`docs/data_split.md`](../docs/data_split.md). Row and fraud counts are not written here; count them from the files (`final_report.md`, section 4, lists them).

## Data dictionary (22 columns)

| Column | Meaning (plain words) | Type |
| --- | --- | --- |
| `step` | The hour of the simulation (1 to 720, 30 days). The hour of day is `(step - 1) % 24` | number |
| `type` | `PAYMENT`, `TRANSFER`, `CASH_OUT`, `CASH_IN`, `BILL_PAY` or `AIRTIME` | category |
| `amount` | The amount in EGP | number |
| `nameOrig` | The sending customer (`C0000001` and up) | ID |
| `oldbalanceOrg`, `newbalanceOrig` | The sender's balance before and after. Display only: generated from the amount in the same way for fraud and legitimate rows | number |
| `nameDest` | The receiver: a customer (`C...`), a merchant (`M0000001` and up) or an agent (`A0000001` and up) | ID |
| `oldbalanceDest`, `newbalanceDest` | The receiver's balance before and after. Display only | number |
| `isFraud` | **The label:** 1 if the transaction is fraud, 0 if it is legitimate. This is the target the model predicts | 0/1 |
| `isFlaggedFraud` | Always 0 (the simulator has no external rule engine) | 0/1 |
| `sender_account_age_days` | Age of the sender account on that day | number |
| `recipient_account_age_days` | Age of the receiver account on that day | number |
| `new_device` | 1 if the sender used a device never seen on this account | 0/1 |
| `location_change` | `same_city`, `other_city` or `foreign`, compared with the account's usual city | category |
| `tx_count_1h` | Transactions by the sender in the previous hour | number |
| `amount_vs_avg` | The amount divided by the customer's typical amount for that type | number |
| `new_recipient` | 1 if the sender never paid this receiver before | 0/1 |
| `recipient_reports` | Earlier fraud reports against the receiver account | number |
| `failed_logins_24h` | Failed sign-ins on the sender account in the last 24 hours | number |
| `channel` | `app`, `ussd` or `agent` | category |
| `kyc_level` | `basic` or `verified` | category |

The model uses 13 features built from `type`, `step` and the 11 causal columns (`docs/features.md`); it never uses a balance. The fraud rate per type, the three fraud mechanisms and the look-alike groups of legitimate rows are in `docs/sim_spec.md`.
