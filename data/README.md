# Data

**Source:** PaySim synthetic mobile-money dataset on Kaggle, <https://www.kaggle.com/datasets/ealaxi/paysim1> (`ealaxi/paysim1`).
**Size:** 6,362,620 rows × 11 columns, one CSV of about 470 MB (`PS_20174392719_1491204439457_log.csv`).
**Reference:** E. A. Lopez-Rojas, A. Elmir and S. Axelsson, "PaySim: A financial mobile money simulator for fraud detection", 28th European Modeling and Simulation Symposium (EMSS), 2016.
**Important:** the data is **synthetic**. It was produced by a simulator (based on logs from a mobile-money service), so these are **not real Egyptian transactions** and not real people.

Download the CSV into `data/raw/` (it is git-ignored). The cleaning script writes `data/processed/clean.csv` (also git-ignored):

```bash
python -m shubha.cleaning
```

Never commit anything from `data/raw/` or `data/processed/`.

## Data dictionary

| Column | Meaning (plain words) | Type | Note |
| --- | --- | --- | --- |
| `step` | The hour of the simulation in which the transaction happened. | number | **1 step = 1 hour** of simulated time. Values 1 to 743 (about 31 days). It is a time counter, not an amount. |
| `type` | The kind of transaction. | category | 5 values: `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`. |
| `amount` | The amount of money moved, in the local currency of the simulation. | number | Never negative; 16 rows have amount 0 (all are CASH_OUT fraud). Very skewed: median ≈ 75,000, max ≈ 92.4 million. |
| `nameOrig` | The customer who sends the money (starts the transaction). | ID | Always starts with `C` (customer). Used only to identify accounts, not as a number. |
| `oldbalanceOrg` | The sender's balance **before** the transaction. | number | About 33% of rows have 0 here. (The column name is spelled `Org`, not `Orig`, in the original data; we keep it.) |
| `newbalanceOrig` | The sender's balance **after** the transaction. | number | Never negative. |
| `nameDest` | The account that receives the money. | ID | Starts with `C` (customer) or `M` (merchant). |
| `oldbalanceDest` | The receiver's balance **before** the transaction. | number | Always 0 for merchants (`M...`): the simulator has no balance information for them. |
| `newbalanceDest` | The receiver's balance **after** the transaction. | number | Always 0 for merchants, as above. |
| `isFraud` | **The real label:** 1 if the transaction is fraud, 0 if it is legitimate. | category (0/1) | This is the target our model predicts. 8,213 rows are fraud (≈ 0.129%). |
| `isFlaggedFraud` | 1 if the **simulator's own simple rule** flagged the transaction (Kaggle describes the rule as an attempt to transfer more than 200,000 in a single transaction), else 0. | category (0/1) | **Not our model's output and not the label.** Do not confuse it with `isFraud`: it flags only 16 rows (all real fraud) and misses 8,197 fraud rows, so we do not use it as a label. |

## Fraud rate overall and per type

Computed on the full file (6,362,620 rows) in `notebooks/00_data_inspection.ipynb`:

| type | fraud rows (`sum`) | transactions (`count`) | fraud rate (`mean`) |
| --- | ---: | ---: | ---: |
| TRANSFER | 4,097 | 532,909 | 0.769% |
| CASH_OUT | 4,116 | 2,237,500 | 0.184% |
| CASH_IN | 0 | 1,399,284 | 0% |
| DEBIT | 0 | 41,432 | 0% |
| PAYMENT | 0 | 2,151,495 | 0% |
| **All** | **8,213** | **6,362,620** | **0.129%** |

**Summary.** Only 8,213 of 6,362,620 transactions are fraud, an overall rate of about 0.13%, so the data is very unbalanced. We checked every type: fraud appears only in TRANSFER (4,097 rows, rate ≈ 0.77%) and CASH_OUT (4,116 rows, rate ≈ 0.18%), and CASH_IN, DEBIT and PAYMENT contain no fraud at all. The statistics work and the AI rules can therefore focus on TRANSFER and CASH_OUT, and must be judged with precision/recall rather than accuracy.
