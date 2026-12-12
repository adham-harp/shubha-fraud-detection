# Statistical Hypothesis Testing & Analysis Report

This document reports the statistical evaluation of the two core research questions proposed in Milestone 1 (M1) for the **Shubha Fraud Detection** project.

- **Data Used**: The analysis was conducted on the full PaySim dataset (`data/processed/clean.csv`, 6,362,620 rows). These tests describe the overall underlying distribution of transactions; they are not used to tune or evaluate model decision thresholds (thresholds are chosen on a validation split taken from the training data only; the test set is never used for tuning).
- **Multiple Testing Note**: There are two pre-specified primary research questions from our M1 proposal: Question 1 (amounts, Section 2) and Question 2 (type, Section 3). Welch's $t$-test and the Mann-Whitney $U$ test answer the same Question 1 (the second is a robustness check of the first, not a second chance to find a result), and the chi-square test answers Question 2. Each primary question is read from its effect size and confidence interval first. No correction for several tests is applied, and none would change a conclusion: even a Bonferroni correction for the two primary questions (dividing the significance level by two) leaves both $p$-values far below the cut-off (Sections 2 and 3). The distribution fits (Section 4) and the correlation and regression (Section 5) are descriptive, secondary analyses: they report estimates and intervals, they decide nothing, and they need no correction.

---

## 1. Assumptions & Data Transformation

### Log Transformation and Zero-Amount Rows
Raw transaction amounts exhibit extreme positive skewness (heavy-tailed power law: legitimate median is 74,684.72 whereas maximum exceeds 92,000,000). Standard parametric tests on raw amounts would be distorted by these extreme values. Transforming amounts to $\log_{10}(\text{amount})$ stabilizes variance and brings the distribution closer to symmetric bell-shaped forms.

Rows with `amount == 0` must be excluded from logarithmic analysis because $\log_{10}(0)$ is mathematically undefined ($-\infty$). In PaySim, exactly **16 transactions** have an amount of 0. All 16 are fraudulent (`isFraud == 1`) and represent simulator edge cases (system cancellations / aborts). They are only 0.19% of all fraud cases and do not alter the conclusions.

### Distribution Shape and Spread
Visual inspection reveals:
1. **Shape**: The distribution of $\log_{10}(\text{amount})$ for legitimate transactions is multimodal (reflecting routine small purchases vs large corporate transfers). Fraud amounts are unimodal and concentrated at higher log values (peaking between $10^5$ and $10^7$).
2. **Spread**: The standard deviations are unequal (Fraud: $s = 0.8074$, Legit: $s = 0.7877$), and group sizes are drastically imbalanced ($N_{\text{fraud}} = 8,197$ vs $N_{\text{legit}} = 6,354,407$).

**Why Welch's $t$-test and Mann-Whitney $U$ test?**
- Student's classic two-sample $t$-test assumes equal population variances (homoscedasticity). Welch's $t$-test relaxes this assumption and adjusts the degrees of freedom via the Welch-Satterthwaite equation, providing valid inference under unequal variances and unequal sample sizes.
- The Mann-Whitney $U$ test is non-parametric; it operates on rank order and does not assume a normal (bell-shaped) distribution.
- **Why NOT the Shapiro-Wilk test?** On millions of observations, Shapiro-Wilk has excessive statistical power, rejecting normality for negligible, scientifically irrelevant deviations. Visual checks and non-parametric verification are the correct methodology.

---

## 2. Question 1: Are Fraud Amounts Larger Than Legitimate Amounts?

### Method & Justification
Hypotheses: $H_0$: equal mean $\log_{10}(\text{amount})$ in both groups; $H_1$: the means differ (two-sided tests). The direction of the difference is read from the confidence interval and the medians.

We paired **Welch's $t$-test** on $\log_{10}(\text{amount})$ with the non-parametric **Mann-Whitney $U$ test**. To quantify the magnitude and precision of the difference, we constructed a 95% confidence interval for the difference in means and transformed it back to the original monetary scale ($10^{\Delta \mu}$), alongside standardized effect sizes (**Cohen's $d$** and the **Common-Language Effect Size**).

### Statistical Results
- **Welch's $t$-test**:
  - $t = 101.1867$, degrees of freedom $df \approx 8,216.13$, $p < 10^{-300}$ ($p = 0.0$).
- **Mann-Whitney $U$ test**:
  - $U = 41,224,999,611.0$, $p < 10^{-300}$ ($p = 0.0$).
- **Mean Difference & Confidence Interval**:
  - Difference in mean $\log_{10}(\text{amount})$ ($\bar{x}_{\text{fraud}} - \bar{x}_{\text{legit}}$): **0.9030** [95% CI: **0.8855, 0.9205**].
  - Ratio of geometric means ($10^{\Delta \mu}$): **7.9978x** (approximately **8.00 times larger**) [95% CI: **7.6821x to 8.3265x**].
- **Effect Sizes**:
  - **Cohen's $d$**: **1.1464** (Large effect size; conventional benchmark $d \ge 0.8$).
  - **Common-Language Effect Size (CLES)**: **0.7915** (There is a 79.15% probability that a randomly drawn fraudulent transaction is strictly larger than a randomly drawn legitimate transaction).
  - **Rank-Biserial Correlation ($r_{\text{rb}}$)**: **0.5829** (Substantial positive rank association).
- **Sanity Check**:
  - The median fraud amount is 442,290.23 compared to 74,684.72 for legitimate transactions, confirming the direction of the effect.

### Plain-Words Answer
Yes, fraudulent transaction amounts are substantially larger than legitimate amounts. In typical transactions, fraud amounts are roughly **8 times larger** than legitimate ones (with 95% confidence between 7.7x and 8.3x). This is not just a statistical artifact of the huge sample size: with a Cohen's $d$ of 1.15, the difference represents a large and practically critical separation between the two groups.

### Limitations
1. **Lack of complete independence**: Multiple transactions originate from or target the same customer accounts. Repeated account behaviors violate strict IID (independent and identically distributed) assumptions, causing standard errors to be underestimated and $p$-values to be overly optimistic.
2. **Synthetic simulator nature**: PaySim is an agent-based synthetic simulation calibrated to mobile money patterns from an African operator. Its rules (e.g., maximum limits and fraudulent agent drain behaviors) reflect the simulator design and may differ from real Egyptian digital wallet dynamics.
3. **Overwhelming sample size**: With over 6.36 million records, statistical significance ($p < 0.05$) is virtually guaranteed for any microscopic difference. The effect size ($d = 1.15$) and confidence interval are the true indicators of practical importance.

---

## 3. Question 2: Is Transaction Type Associated with Fraud?

### Method & Justification
We constructed a $5 \times 2$ contingency table crossing transaction type (`CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`) with fraud status (`isFraud`). We evaluated statistical independence using Pearson's **Chi-square ($\chi^2$) test of independence** and measured association strength via **Cramer's $V$**.

To estimate the fraud rate for each type, we computed **95% Wilson score confidence intervals**.
- **Why the Wilson interval?** In three transaction types (`CASH_IN`, `DEBIT`, `PAYMENT`), the observed fraud count is exactly zero ($k = 0$). The classic Wald normal approximation ($\hat{p} \pm z \sqrt{\hat{p}(1-\hat{p})/n}$) produces a zero-width interval $[0, 0]$, misleadingly suggesting 100% certainty that fraud is impossible. The Wilson interval inverts the score test, correctly providing a non-zero, mathematically rigorous upper confidence bound even when zero successes are observed.

### Statistical Results
- **Contingency Table**:

| Transaction Type | Legitimate ($0$) | Fraudulent ($1$) | Total | Fraud Rate |
| :--- | :--- | :--- | :--- | :--- |
| **CASH_IN** | 1,399,284 | 0 | 1,399,284 | 0.0000% |
| **CASH_OUT** | 2,233,384 | 4,116 | 2,237,500 | 0.1840% |
| **DEBIT** | 41,432 | 0 | 41,432 | 0.0000% |
| **PAYMENT** | 2,151,495 | 0 | 2,151,495 | 0.0000% |
| **TRANSFER** | 528,812 | 4,097 | 532,909 | 0.7688% |
| **TOTAL** | **6,354,407** | **8,213** | **6,362,620** | **0.1291%** |

- **Chi-Square Test**:
  - $\chi^2 = 22,082.5357$, degrees of freedom $df = 4$, $p < 10^{-300}$ ($p = 0.0$).
- **Effect Size (Cramer's $V$)**:
  - $V = 0.0589$ ($\approx 0.059$).
  - *Plain-words meaning of Cramer's V*: Because the overall fraud rate across 6.36 million transactions is very low (0.129%), the global correlation coefficient over all rows is modest (~0.06). However, the association is absolute in structure: fraud occurs **only** in `TRANSFER` and `CASH_OUT`.
- **95% Wilson Confidence Intervals for Fraud Rate**:
  - **CASH_IN**: 0.0000% [0.0000%, 0.000275%] (Upper bound: $2.75 \times 10^{-6}$)
  - **CASH_OUT**: 0.1840% [0.1784%, 0.1897%]
  - **DEBIT**: 0.0000% [0.0000%, 0.009271%] (Upper bound: $9.27 \times 10^{-5}$)
  - **PAYMENT**: 0.0000% [0.0000%, 0.000179%] (Upper bound: $1.79 \times 10^{-6}$)
  - **TRANSFER**: 0.7688% [0.7457%, 0.7926%]
  - **OVERALL**: 0.1291% [0.1263%, 0.1319%]

### Plain-Words Answer
Yes, transaction type is strongly associated with fraud. In fact, fraud in this dataset is **exclusively restricted to transfers and cash-outs**: `TRANSFER` has the highest fraud rate at ~0.77%, and `CASH_OUT` has ~0.18%, while payments, debits, and cash-ins have zero recorded fraud.

### Limitations
1. **Structural simulation limitation**: In real-world banking, fraud does occur in merchant payments and debit cards (e.g., account takeover, unauthorized merchant debits). The complete absence of fraud in `PAYMENT` and `DEBIT` is an artifact of the PaySim simulator scenario where fraudsters exclusively transfer money to mule accounts and cash out.
2. **Account correlation**: Fraud transactions frequently occur in paired sequences (a `TRANSFER` immediately followed by a `CASH_OUT` of the same amount). Treating these as independent observations inflates the $\chi^2$ statistic.
3. **Sample size dominance**: The huge sample size yields an astronomical $\chi^2 = 22,082$, but Cramer's $V$ reminds us that fraud is an ultra-rare event overall.

---

## 4. Distribution Fit of $\log_{10}(\text{amount})$ (FR11)

### Method
For each class, we fit two candidate distributions by maximum likelihood to $\log_{10}(\text{amount})$ (`shubha.stats.fit_distributions`):
- the **normal** distribution, which means a log-normal distribution for the raw amount;
- the **skew-normal** distribution, which adds one shape parameter $a$ for a lopsided bell.

The data is the full `data/processed/clean.csv`. The same 16 zero-amount rows are excluded as in Section 1, which gives the same group sizes.

How well each candidate fits is reported with:
- **Kolmogorov-Smirnov distance $D$**: the largest gap between the data's cumulative share and the fitted curve. 0 is a perfect fit, and 0.05 means the curves are never more than 5 percentage points apart. This is the main measure.
- **KS $p$-value**: on millions of rows this test, like Shapiro-Wilk (Section 1), rejects even negligible gaps. A $p$ of about 0 is expected and says little about how *large* the misfit is.
- **AIC** ($2k - 2\log L$): compares the two candidates for the same class. Lower is better.

The numbers below come from the runs `fit-log10-amount-*` in `experiments/runs.jsonl`.

| Class | Distribution | $n$ | loc | scale | shape $a$ | KS $D$ | KS $p$ | AIC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fraud | normal | 8,197 | 5.610 | 0.8074 | | 0.0426 | $2.5 \times 10^{-13}$ | 19,758.6 |
| Fraud | skew-normal | 8,197 | 6.454 | 1.168 | -2.129 | 0.0248 | $8.0 \times 10^{-5}$ | 19,425.8 |
| Legit | normal | 6,354,407 | 4.707 | 0.7877 | | 0.0906 | 0.0 | 14,999,563.0 |
| Legit | skew-normal | 6,354,407 | 5.647 | 1.226 | -3.309 | 0.0438 | 0.0 | 14,496,284.4 |

The normal fit's mean and spread are the sample mean and standard deviation, and they match Section 1 (Fraud $s = 0.8074$, Legit $s = 0.7877$).

### Plain-Words Answer
- **Fraud amounts:** $\log_{10}(\text{amount})$ is close to a bell curve. A skew-normal with a longer left tail (negative $a$) fits best: its curve is never more than about 2.5 percentage points from the data ($D = 0.025$).
- **Legitimate amounts:** they fit less well. The best candidate (skew-normal, $D = 0.044$) still misses by up to about 4.4 points, and the plain normal misses by about 9 points. This matches the multimodal shape described in Section 1, which no single bell curve can follow.
- **Both classes:** the skew-normal has the lower AIC, so its extra parameter is worth it.

### Limitations
1. With $n$ in the millions, every $p$-value rejects the fit. Neither candidate is the "true" distribution; $D$ tells how good the approximation is.
2. Only two simple candidates were compared. A mixture of normals would follow the legitimate peaks better, but it would be harder to explain.
3. Rows are not independent (paired transfer and cash-out fraud), so the $p$-values are optimistic.

---

## 5. Correlation and Regression (FR11)

The course requires "a correlation or regression analysis". This section adds both, and states what each one can and cannot say. **The numbers are filled in by running `python -m shubha.stats_report` on `clean.csv`** (see "How the numbers are produced" below); nothing in this section is estimated by hand, and no number is written here until that command has been run. The Statistics page of the analyst console shows the same numbers, read from the file the command writes.

### 5.1 Correlation of $\log_{10}(\text{amount})$ with the fraud flag

- **Which coefficient.** The fraud flag is binary and the logarithm of the amount is numeric, so the right Pearson-type coefficient is the **point-biserial correlation**: Pearson's $r$ computed with one binary variable. It is a re-scaling of the pooled-variance $t$-statistic ($r = t / \sqrt{t^2 + df}$), so it measures the same group difference as Section 2, on a scale from $-1$ to $1$. The **Spearman** rank correlation is reported next to it because it does not need a straight-line link and is not affected by the long right tail of the raw amounts.
- **Population.** The rows with amount above zero (the same rows as Section 2).
- **Interval.** A 95% confidence interval from the Fisher $z$ transformation ($z = \operatorname{arctanh}(r)$, standard error $1/\sqrt{n-3}$, then transformed back). For Spearman's $\rho$ the same transformation is only an **approximation** (the Bonett-Wright standard error is used); it is labelled as approximate wherever it is shown.
- **How to read it.** A binary outcome that is rare (fraud is about 0.13% of rows) cannot correlate strongly with anything, so a small $r$ does not mean that amount is unimportant; Section 2's effect sizes are the better summary of the group difference. $r^2$ is the share of the variation of the flag that the amount accounts for.

### 5.2 Logistic regression of fraud on amount and on "account emptied"

Model: $\operatorname{logit} P(\text{fraud}) = b_0 + b_1 \log_{10}(\text{amount}) + b_2\,\text{emptied}$, where *emptied* is 1 when `oldbalanceOrg > 0` and `newbalanceOrig == 0` (the sender's account was emptied), else 0. The odds ratio for the amount is per **tenfold** larger amount; the odds ratio for *emptied* compares emptied with not emptied, holding the amount fixed. Intervals are Wald intervals.

- **Rows used.** Only `TRANSFER` and `CASH_OUT`. The other three types have no fraud at all, which is complete separation by type: maximum likelihood would not converge. Rows with `amount == 0` (16 in PaySim, Section 1) are dropped because the logarithm of zero is undefined. The counts of dropped rows are part of the output.
- **Quasi-separation (rule 10 of `CLAUDE.md`: PaySim fraud almost always empties the sender's account).** If the table of *emptied* against fraud has an empty cell, or an estimate or standard error is huge or not finite, maximum likelihood has no finite answer and its odds ratios would be meaningless. The code then returns a status (`quasi_separation`, `perfect_separation`, `not_converged`, `singular_design`, `too_few_rows`, `single_class`) instead of numbers or a crash, and the page says so. In that case the output also holds (a) a **penalised (Firth) fit**, which keeps the estimates finite (for one yes-or-no predictor it equals adding one half to each cell of the table) with *approximate* Wald intervals, and (b) a fit of the amount alone **among the rows where the account was emptied**, the one subgroup where the amount effect can be estimated cleanly. On the real data the status is `ok` (see Section 5.4), so the penalised fit was not computed and the file holds none.
- **Assumption checks (all in the output).** *Overlap of the predictors:* variance inflation factor (VIF) of the two predictors; a value near 1 is fine, above 5 is a warning. *Linearity of the log-odds in $\log_{10}(\text{amount})$:* the rows are cut into ten groups of about equal size; the observed log-odds of each group are compared with a straight line (R-squared and the largest gap are reported). This check is marginal: it ignores the other predictor. *Independence:* **not met**. Accounts repeat across rows and PaySim fraud comes as a transfer followed by a cash-out, so the standard errors are too small and the intervals too narrow. No correction is made (a cluster-robust standard error would need the account names, which this analysis does not read).
- **Status of this analysis.** It is a descriptive, secondary analysis (see the multiple-testing note at the top): odds ratios describe association in a simulator, not cause, and no decision depends on them.

### 5.3 How the numbers are produced

```
python -m shubha.stats_report --input data/processed/clean.csv --out src/shubha/console/data/statistics.json --markdown docs/statistics_tables.md
python -m shubha.stats_report --input data/processed/clean.csv --out src/shubha/console/data/statistics.json --markdown docs/statistics_tables.md --check
```

The first command computes every number of the Statistics page from one CSV (it reads only five columns, with compact types, because `clean.csv` has 6.36 million rows) and writes (a) the JSON file the page reads, with a `meta` block (input file name, row count, sha256 of the input, date, git commit when the run is inside a git checkout (it is null in the shipped file), Python and package versions) and nothing but aggregates, and (b) the same numbers as tables in `docs/statistics_tables.md`. The second recomputes everything and fails (exit code 1) when a stored number differs. Writing to the shipped `statistics.json` needs an input of exactly 6,362,620 rows, the size of PaySim (`--allow-small` lifts this check and the 1,000,000-row minimum, for a test run only), so numbers from a small or synthetic file cannot end up in it. The tool refuses `train_sample.csv` (fraud is over-sampled there), `test_natural.csv` and `console_range.csv`.

### 5.4 Results (from `python -m shubha.stats_report` on the full `clean.csv`, run on 2026-12-11)

Input: `clean.csv`, 6,362,620 rows, sha256 `6f4328676fd2220080bef852de478b62cced4235f7710b483dd06939566bfc8e`. The full tables are in `docs/statistics_tables.md` and the numbers on the console's Statistics page come from the same file.

| Quantity | Value |
| --- | --- |
| Point-biserial $r$ [95% CI] (6,362,604 rows with amount above zero) | 0.0411 [0.0403, 0.0419] |
| Spearman $\rho$ [approximate 95% CI] | 0.0362 [0.0354, 0.0370] |
| Regression status (maximum likelihood) | `ok` (converged, no empty cell) |
| Rows in the regression | 2,770,393 (8,197 fraud); 16 rows with amount zero dropped |
| Odds ratio per tenfold amount [95% CI] | 4.53 [4.34, 4.73] |
| Odds ratio for "account emptied" [95% CI] | 48.67 [42.06, 56.31] |
| Odds ratio per tenfold amount among rows that emptied the account [95% CI] | 4.06 [3.88, 4.25] |
| VIF of the two predictors | 1.04 and 1.04 |
| Linearity check: R-squared of the group log-odds; largest gap | 0.561; 1.15 |

The table of *emptied* against fraud has no empty cell (8,012 fraud and 1,180,062 legitimate rows with the account emptied; 185 fraud and 1,582,134 legitimate rows without), so maximum likelihood is finite and its status is `ok`.

**Plain-words answer.**

- The correlation of the amount with the fraud flag is real but small: $r = 0.04$, so the amount accounts for well under one percent of the variation of the flag. This is expected for a flag that is set on only about 0.13% of the rows; Section 2 (fraud amounts about 8 times larger, Cohen's $d$ = 1.15) is the better summary of how different the groups are.
- A tenfold larger amount multiplies the odds of fraud by about 4.5, holding *emptied* fixed, and an emptied sender account multiplies them by about 49, holding the amount fixed. Both effects are large and the intervals are narrow, but the intervals are too narrow (rows are not independent), and the *emptied* effect is a property of how PaySim generates fraud (rule 10 of `CLAUDE.md`).
- The two predictors overlap very little (VIF 1.04), so each odds ratio can be read on its own.
- **The straight-line assumption is not well met.** The group log-odds fall from the smallest amounts to the middle amounts and then rise steeply in the top group, a curve and not a line (R-squared 0.56 on the ten groups; the largest gap between the observed and the straight-line log-odds is 1.15). The amount odds ratio is therefore a rough average slope, not a constant effect. The group of the smallest amounts also has a higher fraud rate than the groups just above it.

### 5.5 Limitations

1. Rows are not independent, so intervals are too narrow and $p$-values too small (Sections 2 and 3 have the same limit).
2. PaySim is synthetic. Its fraud follows simulator rules, in particular that it almost always empties the sender's account, so the odds ratio of *emptied* is a property of the simulator.
3. With millions of rows every $p$-value is tiny; read the coefficients, odds ratios and intervals, not the $p$-values.
4. The penalised intervals are approximate Wald intervals; under separation, profile-likelihood intervals would be better and are not computed.
5. The linearity check is marginal and uses ten groups; a curved pattern means the straight-line term is only a rough summary.
