# Naive Bayes features and bins (feature set v3)

Our Naive Bayes works on **categories**, so every number is cut into bins before `fit`. The model `nb-v4` (`models/nb_v4.json`) uses feature set `v3` (`src/shubha/ai/features_v3.py`): 13 features, always in this order:

`type, amount_rel_band, sender_age_band, recipient_age_band, new_device, location_change, velocity_band, new_recipient, recipient_reports_band, failed_logins_band, channel, kyc_level, hour_band`

They are the 13 causal features of [`sim_spec.md`](sim_spec.md), which was written before any model was trained. **No balance is used**: the balances are generated in the same way for fraud and legitimate rows, so they carry no signal and the model never sees them. A missing, NaN or out-of-range value becomes the category `unknown`; the extractor never raises.

**Where the numbers come from.** The tables below were counted by running `extract_features_v3` on every row of `data/processed/sim/train_sample.csv` (480,000 rows, 186,097 fraud, 38.77%), the training sample; the test set and the held-out range were not read. "Fraud rate" is the share of rows in that bin that are fraud. "Share of fraud" is how much of all fraud falls in that bin. The fraud rate of the whole sample is 38.77%, so a bin is informative when its rate is far from that.

## 1. `type`

What it is: the transaction type as it is.
Values: `PAYMENT`, `TRANSFER`, `CASH_OUT`, `CASH_IN`, `BILL_PAY`, `AIRTIME`.

| value | rows | fraud rate | share of fraud |
| --- | ---: | ---: | ---: |
| `AIRTIME` | 38,260 | 25.3% | 5.2% |
| `BILL_PAY` | 57,366 | 29.9% | 9.2% |
| `CASH_IN` | 66,929 | 9.9% | 3.6% |
| `CASH_OUT` | 76,811 | 54.9% | 22.7% |
| `PAYMENT` | 134,883 | 34.9% | 25.3% |
| `TRANSFER` | 105,751 | 59.9% | 34.0% |

Why it helps: The fraud rate differs by type (the per-type rates are fixed in `sim_spec.md`); TRANSFER and CASH_OUT are the riskiest.

## 2. `amount_rel_band`

What it is: `amount_vs_avg` (the amount divided by the customer's usual amount for that type), cut into 4 bands: `much_lower` below 0.5, `normal` 0.5 up to 1.5, `high` 1.5 up to 3, `very_high` 3 or more.
Values: `much_lower`, `normal`, `high`, `very_high`.

| value | rows | fraud rate | share of fraud |
| --- | ---: | ---: | ---: |
| `high` | 119,936 | 51.5% | 33.2% |
| `much_lower` | 29,568 | 19.4% | 3.1% |
| `normal` | 258,856 | 21.0% | 29.2% |
| `very_high` | 71,640 | 89.7% | 34.5% |

Why it helps: Account takeover and mule fraud send amounts larger than usual. The raw amount is not used, because what is large depends on the customer.

## 3. `sender_age_band`

What it is: `sender_account_age_days`, cut into `new` (below 30 days), `young` (30 up to 180), `established` (180 up to 720), `old` (720 or more).
Values: `new`, `young`, `established`, `old`.

| value | rows | fraud rate | share of fraud |
| --- | ---: | ---: | ---: |
| `established` | 243,770 | 40.0% | 52.4% |
| `new` | 14,711 | 1.4% | 0.1% |
| `old` | 132,555 | 40.0% | 28.5% |
| `young` | 88,964 | 39.7% | 19.0% |

Why it helps: The only informative bin is `new` (1.4% fraud): new customers are one of the legitimate look-alike groups of the specification (5% of legitimate rows) and no fraud mechanism uses a young sender account. The other bins stay close to the overall rate.

## 4. `recipient_age_band`

What it is: `recipient_account_age_days`, same four bands.
Values: `new`, `young`, `established`, `old`.

| value | rows | fraud rate | share of fraud |
| --- | ---: | ---: | ---: |
| `established` | 163,628 | 32.7% | 28.8% |
| `new` | 14,847 | 99.8% | 8.0% |
| `old` | 232,792 | 28.4% | 35.6% |
| `young` | 68,733 | 75.1% | 27.7% |

Why it helps: Mule accounts are young (median age 25 days in the specification), so a new receiver is a strong sign.

## 5. `new_device`

What it is: 1 if the sender used a device never seen on this account.
Values: `yes`, `no`.

| value | rows | fraud rate | share of fraud |
| --- | ---: | ---: | ---: |
| `no` | 377,806 | 27.6% | 55.9% |
| `yes` | 102,194 | 80.2% | 44.1% |

Why it helps: Used in 75% of account takeovers; legitimate travellers also change device (a look-alike group), so it is a strong but not a perfect sign.

## 6. `location_change`

What it is: the place compared with the account's usual city, as it is.
Values: `same_city`, `other_city`, `foreign`.

| value | rows | fraud rate | share of fraud |
| --- | ---: | ---: | ---: |
| `foreign` | 32,859 | 80.6% | 14.2% |
| `other_city` | 63,117 | 64.5% | 21.9% |
| `same_city` | 384,024 | 31.0% | 63.9% |

Why it helps: Takeovers come from another city or country in 60% of cases (same city 40%); legitimate rows in 7% (before the look-alike groups).

## 7. `velocity_band`

What it is: `tx_count_1h`, the number of transactions by the sender in the previous hour: `none` (0), `one` (1), `few` (2), `burst` (3 or more).
Values: `none`, `one`, `few`, `burst`.

| value | rows | fraud rate | share of fraud |
| --- | ---: | ---: | ---: |
| `burst` | 40,053 | 97.2% | 20.9% |
| `few` | 40,133 | 75.7% | 16.3% |
| `none` | 290,863 | 25.2% | 39.3% |
| `one` | 108,951 | 40.0% | 23.4% |

Why it helps: Account takeover has more transactions in the previous hour (Poisson mean 2.2 in the specification, against 0.3 for legitimate rows).

## 8. `new_recipient`

What it is: 1 if the sender never paid this receiver before.
Values: `yes`, `no`.

| value | rows | fraud rate | share of fraud |
| --- | ---: | ---: | ---: |
| `no` | 303,425 | 12.2% | 19.9% |
| `yes` | 176,575 | 84.4% | 80.1% |

Why it helps: Most fraud goes to a receiver the sender never paid before; it is also true of 5% to 25% of everyday transactions.

## 9. `recipient_reports_band`

What it is: `recipient_reports`, earlier fraud reports against the receiver: `none` (0), `one` (1), `several` (2 or more).
Values: `none`, `one`, `several`.

| value | rows | fraud rate | share of fraud |
| --- | ---: | ---: | ---: |
| `none` | 417,411 | 31.7% | 71.0% |
| `one` | 22,703 | 61.9% | 7.6% |
| `several` | 39,886 | 99.8% | 21.4% |

Why it helps: The mark of a mule account.

## 10. `failed_logins_band`

What it is: `failed_logins_24h`, failed sign-ins in the last 24 hours: `none`, `one`, `several` (2 or more).
Values: `none`, `one`, `several`.

| value | rows | fraud rate | share of fraud |
| --- | ---: | ---: | ---: |
| `none` | 382,035 | 26.8% | 55.0% |
| `one` | 52,301 | 73.5% | 20.7% |
| `several` | 45,664 | 99.2% | 24.3% |

Why it helps: Account takeover often follows failed sign-in attempts.

## 11. `channel`

What it is: the channel as it is.
Values: `app`, `ussd`, `agent`.

| value | rows | fraud rate | share of fraud |
| --- | ---: | ---: | ---: |
| `agent` | 137,169 | 36.4% | 26.8% |
| `app` | 220,315 | 39.8% | 47.1% |
| `ussd` | 122,516 | 39.6% | 26.1% |

Why it helps: No cause of fraud in the specification: it should show almost no signal (a check that the model is not given a hint by accident).

## 12. `kyc_level`

What it is: the KYC level as it is.
Values: `basic`, `verified`.

| value | rows | fraud rate | share of fraud |
| --- | ---: | ---: | ---: |
| `basic` | 120,252 | 38.5% | 24.9% |
| `verified` | 359,748 | 38.9% | 75.1% |

Why it helps: No cause of fraud in the specification, like `channel`.

## 13. `hour_band`

What it is: the hour of the day, from `step` as `(step - 1) % 24`: `night` 0 to 5, `morning` 6 to 11, `afternoon` 12 to 17, `evening` 18 to 23.
Values: `night`, `morning`, `afternoon`, `evening`.

| value | rows | fraud rate | share of fraud |
| --- | ---: | ---: | ---: |
| `afternoon` | 168,227 | 37.2% | 33.6% |
| `evening` | 139,898 | 37.0% | 27.8% |
| `morning` | 125,545 | 37.0% | 24.9% |
| `night` | 46,330 | 54.6% | 13.6% |

Why it helps: Account takeover is drawn more often at night (hours 0 to 5 weigh 1.2 each for takeover, against 0.4 for legitimate rows).

## What the tables say

The strongest bins are a receiver with several reports (99.8% fraud), a receiver account under 30 days old (99.8%), several failed sign-ins (99.2%), a burst of transactions in one hour (97.2%) and an amount 3 or more times the usual (89.7%). `channel` and `kyc_level` are close to the overall rate in every bin, as the specification says they should be. The quiet fraud mechanism (15% of fraud) looks like legitimate traffic in almost every column, so no bin catches it; that is why recall stops near 80% (`final_report.md`, section 6).
