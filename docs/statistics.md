# Statistical analysis (Shubha-Sim)

This document reports the statistical evaluation of the two core research questions of the project, plus the secondary analyses (association with the signs of a transaction, correlation, logistic regression). Every number is in [`statistics_tables.md`](statistics_tables.md), which `python -m shubha.stats_report` writes from `src/shubha/console/data/statistics.json`; nothing here was typed from memory.

- **Data used**: the training sample of Shubha-Sim (`data/processed/sim/train_sample.csv`, 480,000 rows, 186,097 fraud, 38.77%; the input fingerprint is in the `meta` block of `statistics.json`). The test set and the held-out range are not read by `stats_report`. These tests describe the data; they are not used to tune the model or its threshold (the threshold is chosen on a validation split of the same training sample, see `docs/data_split.md`).
- **The data is synthetic.** Shubha-Sim was made by the team and its fraud patterns are the ones written in [`sim_spec.md`](sim_spec.md). A "significant" result here says that the generator did what the specification says; it says nothing about real fraud.
- **Multiple testing.** Two primary questions are fixed: Question 1 (is the amount of a fraud larger than usual, Section 1) and Question 2 (is the transaction type associated with fraud, Section 2). Welch's t-test and the Mann-Whitney U test answer the same Question 1 (the second is a robustness check of the first), and the chi-square test answers Question 2. Each is read from its effect size and confidence interval first. No correction is applied, and a Bonferroni correction for the two primary questions would change no conclusion: every p-value is below 1e-300. Sections 3 and 4 are descriptive and decide nothing.

---

## 0. Why `amount_vs_avg` and not the raw amount

Amounts in Shubha-Sim are lognormal per type (median 50 EGP for AIRTIME up to 1,200 EGP for CASH_IN) and every customer has a typical amount. What is large depends on the type and the customer, so the analysis uses `amount_vs_avg`, the amount divided by the customer's usual amount for that type, on the log10 scale (a ratio of 1 becomes 0).

## 1. Question 1: is a fraud amount larger than usual?

Hypotheses: H0, equal mean log10(`amount_vs_avg`) in the two groups; H1, the means differ (two-sided). We paired **Welch's t-test** (valid for unequal variances and unequal group sizes) with the non-parametric **Mann-Whitney U test** (ranks only, no bell-curve assumption), a 95% confidence interval for the difference of means turned back to a ratio (10 to the power of the difference), and the effect sizes Cohen's d and the common-language effect size. We do not use Shapiro-Wilk: on hundreds of thousands of rows it rejects trivial gaps.

Results (see `statistics_tables.md`, "Amount against usual"):

- Mean log10 of `amount_vs_avg`: fraud 0.3421 (sd 0.3503), legitimate 0.0103 (sd 0.2302); medians of `amount_vs_avg` 2.17 and 1.01.
- Difference of the means 0.3317, 95% interval 0.3299 to 0.3335; as a ratio, the typical fraud amount is 2.1465 times the typical legitimate one (95% interval 2.1376 to 2.1554).
- Welch t = 362.0100 (df 288,093.52, p below 1e-300); Mann-Whitney U = 43,050,924,143.0 (p below 1e-300).
- Cohen's d = 1.1727 (large; Cohen, 1988), CLES = 0.7871 (the chance that a random fraud amount is larger than a random legitimate one), rank-biserial correlation 0.5742. The standard deviation of the fraud group is 1.5221 times that of the legitimate group, so the equal-variance assumption of Student's test is not met, which is why Welch is used.

**Plain words.** Yes: a fraud amount is about twice the customer's usual amount, a large effect. With 480,000 rows the p-value is always tiny and says little; the effect size and the interval carry the message. This is the pattern the specification writes (account takeover draws `amount_vs_avg` from lognormal(1.0, 0.8), legitimate rows from lognormal(0, 0.5)); the statistics recover it, they do not discover it.

**Limits.** Rows are not independent: the same customers and receivers repeat (40,000 customers, 2,000 merchants, 500 agents), so standard errors are too small and p-values too optimistic. The look-alike groups of the specification (for example the 2% of legitimate rows that are large one-off purchases) make the two groups overlap.

## 2. Question 2: is the transaction type associated with fraud?

Pearson chi-square test of independence on the 6 by 2 table of type against label (Agresti, 2013): chi-square = 57,463.1688, df = 5, p below 1e-300. All expected counts are large (smallest 14,833.48, no cell below five), so the test is valid in that respect. Cramer's V = 0.3460, a medium association. The fraud rate by type with 95% Wilson intervals (Wilson, 1927) ranges from 9.89% (CASH_IN) to 59.88% (TRANSFER); the overall rate is 38.77% (interval 38.63% to 38.91%). The rates equal the per-type rates written in the specification (10%, 25%, 30%, 35%, 55%, 60%) to within sampling error, which is what a correct generator must give.

**Two more associations.** `new_device` against the label: chi-square 94,028.1304 (df 1), Cramer's V 0.4426; `location_change`: chi-square 51,646.6747 (df 2), Cramer's V 0.3280. Fraud rate with a new device 80.23% against 27.55% with a known device; abroad 80.62%, other city 64.47%, same city 30.97% (`statistics_tables.md`, "Fraud rate by group"). Fraud at night (hours 0 to 5) is 54.64% against 36.98% to 37.22% in the other three parts of the day.

**Limit.** The independence assumption is again violated by repeated accounts.

## 3. Correlation

`amount_vs_avg` against the fraud flag: point-biserial r = 0.4163 (95% interval 0.4140 to 0.4187, Fisher z; Fisher, 1921) and Spearman rho = 0.4846 (0.4823 to 0.4869, the Bonett-Wright standard error, approximate; Bonett and Wright, 2000). A moderate positive correlation; the effect sizes of Section 1 are the better summary.

## 4. Logistic regression: which signs predict fraud?

Model: logit P(fraud) = b0 + b1 `new_device` + b2 `new_recipient` + b3 `recipient_reports_1plus` + b4 `failed_logins_1plus` + b5 log2(`amount_vs_avg`) + b6 `tx_count_1h_2plus`. It uses all 480,000 rows (186,097 events). Maximum likelihood converged in 8 iterations, and every estimate is finite.

| Term | Odds ratio | 95% interval |
| --- | ---: | --- |
| new device | 4.558 | 4.421 to 4.700 |
| new recipient | 22.263 | 21.743 to 22.796 |
| receiver with 1 or more reports | 19.018 | 18.402 to 19.655 |
| 1 or more failed sign-ins | 7.731 | 7.489 to 7.981 |
| amount, per doubling of `amount_vs_avg` | 2.960 | 2.923 to 2.997 |
| 2 or more transactions in the last hour | 6.584 | 6.352 to 6.826 |

McFadden's pseudo R squared is 0.6673 and the AIC 213,279.4639. The variance inflation factors are all below 1.7 (1.3106 to 1.6422), so the predictors overlap little. Each odds ratio is read with the other terms held fixed: a new recipient multiplies the odds of fraud by about 22, a receiver with a report by about 19. **Limits.** The coefficients describe the generator: each sign was written into the specification with a probability, and the regression gives them back. The intervals are too narrow because rows are not independent. Odds ratios describe association in a simulator, not cause.

## 5. How the numbers are produced

`python -m shubha.stats_report --input data/processed/sim/train_sample.csv --out src/shubha/console/data/statistics.json --markdown docs/statistics_tables.md` computes everything with the functions of `src/shubha/stats.py` (Wilson interval, Cohen's d, Welch interval, CLES, rank-biserial, Cramer's V, correlation, logistic regression) and writes the aggregates; the Evidence page only reads the file. `--check` recomputes every stored number and exits with 1 if one differs. The functions are tested against `scipy` and `statsmodels`, against hand values and against seeded simulations (`tests/test_stats.py`, `tests/test_stats_regression.py`).

## 6. Limits of the analysis

Rows are not independent; the data is synthetic and its patterns are the written ones; with hundreds of thousands of rows every p-value is tiny, so we read effects and intervals; the distribution of the amounts was not fitted (the earlier fit of log10(amount) described another data set and was removed with it). The numbers describe the training sample and were never used to tune the model or its threshold.
