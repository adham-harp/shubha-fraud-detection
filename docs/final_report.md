<div class="cover">

<p class="small">Section 1 of the final report structure (course guidelines, Appendix D): title page, team, supervisors, AI-use statement</p>

# Shubha: mobile-wallet fraud triage on PaySim {.title}

**Final report (milestone M5)** for the Integrated Mega Project, Fall 2026\
School of Computing and Data Science, Badya University

Date: 2026-12-11 · Team number: [to be filled by the team]\
Repository: <https://github.com/adham-harp/shubha-fraud-detection> · Access for the TA and the three instructors: [to be filled by the team]

| Member | ID | Lead role |
| --- | --- | --- |
| Adham Mohamed | 2400517 | Project manager, and quality and documentation lead |
| Fathy Ahmed | 2400740 | Data and statistics lead |
| Nasr Yousef | 2400825 | AI lead |
| Abdelrahman Ahmed | 2400736 | Database and web lead |

| Course | Instructor and supervisor |
| --- | --- |
| CO 208 Introduction to AI | Dr. Ghada Khoriba |
| AI 306 Probability and Statistics for Data Science | Dr. Amal Foad |
| CS 312 Programming with Python | Dr. Abdulla Mamdouh |

Teaching assistant: [to be filled by the team]

**AI-use statement (summary).** We used AI tools: Claude (Anthropic), mainly as Claude Code with review subagents, for much of the code, tests and documents, and ChatGPT / Codex (OpenAI) for the evaluation code and the results notebook. Outputs were run and tested, numbers in documents come from running the project's own code, and no data was invented; the members must read and be able to explain every part. The full table (tool, use, how each output was checked, who explains it at the viva) is in [`ai_use_statement.md`](ai_use_statement.md). Team policy: every member must be able to explain their own parts; the parts written with AI help are listed, none is hidden.

</div>

## 2 Abstract

Fraud analysts at mobile-wallet companies cannot read every transaction. Shubha is a fraud-triage tool that scores each transaction, explains every alert in plain words, and stores the analyst's decision. It was built on PaySim, a synthetic data set of 6,362,620 transactions, of which 8,213 are fraud. Fraud amounts are about eight times larger than legitimate ones (95% interval 7.68 to 8.33), and fraud occurs only in transfers and cash-outs. A Naive Bayes classifier written from scratch, with three readable rules, reached precision 100.00%, recall 97.12% and F1 98.54% on the held-out range, against 25.09% F1 for the rules alone; these results describe the simulator, not a real provider, and that range was scored three times. On real data (IEEE-CIS) a gradient boosting model written from scratch reached a test PR-AUC of 0.5429 on a time-ordered split, against 0.1286 for Naive Bayes. Shubha only flags transactions; people always make the decision.

## 3 Introduction

**Problem.** A mobile-wallet company handles millions of transactions, and only a tiny share is fraud. In PaySim it is 0.129%. A fraud analyst cannot read everything, so a tool must say which transactions to look at first and why. A model that only returns a score is hard to trust; a rule list alone raises far too many false alarms (Section 6).

**What Shubha does.** It scores each transaction with Naive Bayes plus three explicit rules, ranks the alerts by risk, writes the reasons in plain words, and records the analyst's decision (fraud or legitimate) next to the prediction and the model version, so a future model can learn from it. It flags transactions for human review. It never blocks a payment.

**Objectives (measurable).**

1. Beat two baselines, "never fraud" and "rules only", on F1 on a natural-rate test set (requirements, section 8).
2. Reach at least 80% recall on validation data when choosing the alert threshold.
3. Answer two statistical questions fixed in the M1 proposal with intervals and tests: are fraud amounts larger, and is the transaction type associated with fraud?
4. Score one transaction in under one second (NFR4), and keep every prediction in a log with the model version.
5. Run from a clean machine by following the README, with at least 10 automated tests.

**Users.** The main user is a fraud analyst who needs the riskiest transactions first, the reason for each, a way to record a decision, and a view of how a different threshold would change the results. The second user is the maintainer, who rebuilds the sample, loads the database and trains a model. A non-technical visitor can try the model on a typed transaction.

**Scope.** Out of scope, as in the course terms of reference: public deployment, paid cloud services, real customer data, GPU models, real-time streaming.

## 4 Data

**Source.** PaySim, a synthetic mobile-money data set on Kaggle (`ealaxi/paysim1`), made by a simulator that is based on logs of a real mobile-money service (Lopez-Rojas, Elmir and Axelsson, 2016). It is not Egyptian data and contains no real people. Download size: one CSV of about 470 MB, 6,362,620 rows and 11 variables (`data/README.md`). The course minimum is 1,000 records and 8 variables.

**Data dictionary (short).** `step` is the simulated hour (1 to 743, about 31 days); `type` has five values (CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER); `amount`; `nameOrig` and `nameDest` (anonymous account names, C for customer, M for merchant); the sender's and receiver's balance before and after (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`); `isFraud` (the label); `isFlaggedFraud` (the simulator's own simple rule, which flags only 16 rows, all fraud, so we do not use it as a label). The full dictionary is in [`data/README.md`](../data/README.md).

**Cleaning** (`src/shubha/cleaning.py`, `python -m shubha.cleaning`). It removes exact duplicate rows (0 were found), checks that no amount or balance is negative and stops with an error if one is, makes sure the label is an integer 0 or 1, and never renames columns. All 6,362,620 rows are kept. There are no missing values. 16 rows have amount 0; all 16 are fraud, so they are kept and only left out of the logarithm in the statistics.

**Fraud is rare and sits in two types.** 8,213 rows are fraud (0.129%): 4,097 of 532,909 TRANSFER rows (0.7688%) and 4,116 of 2,237,500 CASH_OUT rows (0.1840%). CASH_IN, DEBIT and PAYMENT contain no fraud at all. Because of this, accuracy is useless ("never fraud" is 99.87% accurate and catches nothing) and we report precision, recall and F1.

**Splitting (`src/shubha/sampling.py`).** The natural-rate test set is cut first (20%, stratified on the label, seed 42): 1,272,524 rows, 1,643 fraud (0.129%). The training sample is built only from the remaining rows: all 6,570 fraud rows plus 100,000 legitimate rows, 106,570 rows with 6.165% fraud. No row is in both sets. The test set is then cut once more by time (`docs/data_split.md`): steps 1 to 250 (649,903 rows, 566 fraud) are the **console range** that the analyst pages show, and steps 251 to 743 (621,544 legitimate and 1,077 fraud rows) are the **held-out range**, used for final evaluation only. The threshold is chosen only on a validation split of the training sample.

**Database** (`src/shubha/db/schema.sql`, loader `python -m shubha.db.load`). Five tables in third normal form: `transaction_types`, `accounts`, `transactions`, `fraud_labels` and `predictions_log` (Section 7). The loader never overwrites an existing database unless `--rebuild` is given.

## 5 Statistical analysis

All numbers in this section were computed on the full cleaned file (6,362,620 rows) by `python -m shubha.stats_report` on 2026-12-11 (input fingerprint `6f4328676fd2…`), and are stored in `docs/statistics_tables.md` and in the file that the Statistics page reads. The reasoning is in [`statistics.md`](statistics.md).

### 5.1 Exploratory analysis

Raw amounts are heavy-tailed (legitimate median 74,684.72, maximum above 92 million), so we analyse log10(amount) for the 8,197 fraud and 6,354,407 legitimate rows with amount above zero.

| Class | n | mean log10 amount | sd | median amount |
| --- | ---: | ---: | ---: | ---: |
| Fraud | 8,197 | 5.6098 | 0.8074 | 442,290.23 |
| Legitimate | 6,354,407 | 4.7069 | 0.7877 | 74,684.72 |

![Distribution of log10(amount) and box plots for the two classes (figure made by `notebooks/02_statistics.ipynb` on the full cleaned PaySim file).](figures/nb02_log_amount_by_class.png){width=15cm}

Legitimate amounts are multimodal (routine small payments against large transfers); fraud amounts are one hump at higher values. Fraud rate by type is in 5.3.

### 5.2 Distribution fit

We fitted a normal distribution (which makes the raw amount log-normal) and a skew-normal distribution by maximum likelihood to log10(amount), per class, and judged them with the Kolmogorov-Smirnov distance D (the largest gap between the data's cumulative share and the curve), and with AIC (Akaike, 1974). With millions of rows the KS p-value rejects any fit, so D is the measure.

| Class | Distribution | D | AIC |
| --- | --- | ---: | ---: |
| Fraud | normal | 0.0426 | 19,758.6 |
| Fraud | skew-normal (shape -2.129) | 0.0248 | 19,425.8 |
| Legitimate | normal | 0.0906 | 14,999,563.0 |
| Legitimate | skew-normal (shape -3.309) | 0.0438 | 14,496,284.4 |

Fraud amounts are close to a (skewed) bell curve on the log scale: the best curve is never more than about 2.5 percentage points from the data. Legitimate amounts fit worse (4.4 points at best), which matches the multimodal shape; a mixture would fit better but would be harder to explain. In the model, the fitted idea is used through probabilities: Naive Bayes multiplies class-conditional probabilities of binned amount, type and balance state, and the Wilson intervals below are probabilities of a fraud rate.

### 5.3 Confidence intervals

**Fraud rate by type, 95% Wilson interval** (Wilson, 1927). The Wilson interval is used because three types have zero fraud, where the usual Wald interval collapses to zero width.

| Type | n | Fraud | Rate | 95% interval |
| --- | ---: | ---: | ---: | --- |
| CASH_IN | 1,399,284 | 0 | 0.0000% | 0 to 0.000275% |
| CASH_OUT | 2,237,500 | 4,116 | 0.1840% | 0.178426% to 0.189656% |
| DEBIT | 41,432 | 0 | 0.0000% | 0 to 0.009271% |
| PAYMENT | 2,151,495 | 0 | 0.0000% | 0 to 0.000179% |
| TRANSFER | 532,909 | 4,097 | 0.7688% | 0.745701% to 0.792607% |
| All | 6,362,620 | 8,213 | 0.1291% | 0.126322% to 0.131902% |

**Difference of the mean log10 amount** (fraud minus legitimate): 0.9030, 95% interval 0.8855 to 0.9205 (Welch interval). Back on the money scale, typical fraud amounts are **7.9978 times** the typical legitimate amount, 95% interval 7.6821 to 8.3265. Further intervals (correlation, odds ratios) are in 5.6 and 5.7.

### 5.4 Question 1: are fraud amounts larger? (two tests)

Hypotheses: H0, equal mean log10(amount) in the two groups; H1, the means differ (two-sided).

- **Welch t-test** (Welch, 1947; parametric): t = 101.1867, df = 8,216.13, p below 1e-300. Student's t test gives 103.7214 (comparison). Welch is used because it does not assume equal variances. In fact the spread is almost equal (sd ratio 1.0251), but the groups are very different in size (8,197 against 6,354,407).
- **Mann-Whitney U test** (Mann and Whitney, 1947; non-parametric, a check that does not assume a bell curve): U = 41,224,999,611.0, p below 1e-300.
- **Effect sizes**: Cohen's d = 1.1464 (large; Cohen, 1988), common-language effect size 0.7915 (the chance that a random fraud amount is larger than a random legitimate one), rank-biserial correlation 0.5829.
- **Assumptions.** Independent observations: **not met** (the same accounts repeat, and PaySim fraud comes as a transfer followed by a cash-out), so standard errors are too small and p-values too small. Normality: we do not use Shapiro-Wilk on millions of rows (it rejects trivial gaps); we checked the histogram and used Mann-Whitney as a distribution-free confirmation. Equal variance: not needed for Welch.

**Reading.** Yes, fraud amounts are larger: about 8 times (7.68 to 8.33), a large effect. With 6.36 million rows the p-value is always tiny and says little; the effect size and the interval carry the message.

### 5.5 Question 2: is the type associated with fraud?

Pearson chi-square test of independence on the 5 by 2 table of type against label (Agresti, 2013): chi-square = 22,082.5357, df = 4, p below 1e-300. All expected counts are large (smallest 53.48, no cell below five), so the test is valid in that respect. Cramer's V = 0.0589. V is small only because fraud is rare overall; the association is nevertheless absolute in structure: fraud occurs only in TRANSFER and CASH_OUT (Table in 5.3). The independence assumption is again violated by paired rows.

**Multiple tests.** Only two primary questions were fixed in M1, each with its own test (Welch and Mann-Whitney answer the same question, the second is a robustness check). A Bonferroni correction for two questions would change no conclusion. Sections 5.2, 5.6 and 5.7 are descriptive and decide nothing.

### 5.6 Correlation

For the label (binary) against log10(amount) on 6,362,604 rows: point-biserial r = 0.0411, 95% interval 0.0403 to 0.0419 (Fisher, 1921, z transformation); Spearman rho = 0.0362, approximate interval 0.0354 to 0.0370 (Bonett and Wright, 2000, standard error). The correlation is real but small, as it must be for a flag set on 0.13% of the rows; r squared is well under 1%. The effect sizes of 5.4 are the better summary.

### 5.7 Logistic regression

Model: logit P(fraud) = b0 + b1 log10(amount) + b2 emptied, where emptied is 1 when the sender's old balance was above zero and the new balance zero. It uses only TRANSFER and CASH_OUT rows (the other types have no fraud: complete separation), 2,770,393 rows with 8,197 fraud; 16 zero-amount rows are dropped. The table of emptied against fraud has no empty cell (8,012 fraud and 1,180,062 legitimate rows with the account emptied; 185 and 1,582,134 without), so maximum likelihood converged (13 iterations) and every estimate is finite. A Firth penalised fit (Firth, 1993) is built into the code for the separated case and is not needed here.

| Term | Odds ratio | 95% interval |
| --- | ---: | --- |
| Amount, per tenfold increase | 4.533 | 4.339 to 4.735 |
| Sender account emptied (against not emptied) | 48.667 | 42.064 to 56.306 |
| Amount, among rows that emptied the account | 4.060 | 3.881 to 4.247 |

A tenfold larger amount multiplies the odds of fraud by about 4.5, and an emptied sender account by about 49, holding the other term fixed. The variance inflation factor of both predictors is 1.04, so the two predictors overlap little. **The straight-line assumption is not well met**: the observed log-odds in ten equal groups of amount are curved (R squared 0.561, largest gap from the line 1.15), so the amount odds ratio is a rough average slope. Independence is not met (the intervals are too narrow). The odds ratio of "emptied" is a property of how PaySim makes fraud (Section 9). Odds ratios describe association in a simulator, not cause.

### 5.8 Limits of the analysis

Rows are not independent; PaySim is synthetic and its fraud follows simulator rules; with millions of rows every p-value is tiny, so we read effects and intervals; the linearity check is marginal. The numbers in this section describe the whole file and were never used to tune the model or its threshold.

## 6 AI component

### 6.1 Formulation

- **Task.** Binary classification of one transaction as FRAUD or NOT_FRAUD, with a probability and plain-words reasons.
- **Input.** `type`, `amount`, the sender's balance before and after, (for the rules) the receiver's balance before, and `step`. The model sees categories only.
- **Target.** `isFraud`. **Why AI.** Rules alone are readable but raise too many false alarms (6.4); a probabilistic model ranks alerts and gives a reason for each.
- **Course technique.** Bayesian reasoning (Naive Bayes) and logic or rule-based reasoning (three rules).

### 6.2 Naive Bayes written from scratch (`src/shubha/ai/naive_bayes.py`)

The class `NaiveBayes` learns by counting: for each class and each feature value it stores how often it was seen. The score of a class is log P(class) plus the sum over features of log P(value | class), with Laplace smoothing (add 1 to every count, so an unseen value never gives probability zero). Adding logarithms instead of multiplying avoids numbers too small for the computer; the two class scores are turned into a probability after subtracting the larger one. "Naive" means the features are treated as independent, which is not true (amount band and balance state are linked), so the ranking is useful but the probability is too extreme. The model is saved as a small JSON file of counts together with its feature set and its alert threshold. scikit-learn is used only in a notebook to cross-check metric functions, not to train or score.

**Reasons.** For an alert the model lists up to three feature values with the largest log-likelihood ratio, in words, for example "The sender sent exactly their whole balance, emptying the account. This value is about 97,541 times more common among fraud than among legitimate transactions" (`src/shubha/ai/explain.py`). The prefix `Model:` marks these and `Rule:` marks rule reasons.

### 6.3 Rules (`src/shubha/ai/rules.py`, `docs/rules.md`)

| Rule | Fires when | Catches (train pool) | Precision |
| --- | --- | ---: | ---: |
| `account_emptied` | TRANSFER or CASH_OUT moves 99% to 100% of the sender's balance | 97.7% of fraud | 79.9% |
| `empty_destination_transfer` | TRANSFER above 10,000 to a receiver with a balance of 0 | 48.3% | 6.2% |
| `night_transfer_or_cash_out` | TRANSFER or CASH_OUT at hours 3, 4 or 5 of the day | 12.1% | 50.8% |

These numbers are on the 5,090,096 rows outside the test set (6,570 fraud). The upper limit of 100% in the first rule matters: "more than 75% of the balance" would flag 943,438 legitimate rows whose amount exceeds the balance.

### 6.4 Features v1 and v2 and baselines

**Features v1** (nb-v1, nb-v2): `type`, `amount_band` (below 10,000; 10,000 to 100,000; 100,000 to 1,000,000; above 1,000,000), `balance_share` (amount divided by the sender's old balance, in six bins; the bin "99% to 100%" holds 97.7% of fraud) and `dest_was_zero`. Only 240 input combinations exist, so rebalancing the training data could change only the threshold, not the alerts.

**Features v2** (nb-v3, the model kept in the repository): `type`, `amount_band` and `orig_state`, which says how the sender's balance changed: `exact_empty` (the amount equals the old balance within 0.01 and the new balance is 0), `near_empty`, `mostly_spent`, `kept` or `no_balance`. It was found by a search on training data only (`docs/feature_search.md`) after the 7 false alarms of nb-v1 on validation were all seen to be transfers of 99.01% to 99.86% of the balance, which the old bin could not separate from 100%.

**Baselines.** "Never fraud" (always NOT_FRAUD) and "rules only" (alert if any rule fires). The "NB or rules" combination was also logged.

### 6.5 Training, balancing and the threshold (validation only)

The training sample is split 80/20 (stratified, seed 42) into a fit part and a validation part (21,314 rows). Five balancing strategies (natural, undersample, balanced 50/50, oversample, SMOTE from scratch; Chawla et al., 2002) were compared on the same untouched validation rows. All five gave exactly the same alerts (1,310 true alerts, 7 false alarms, 4 misses for the four-feature model), so the simplest, `natural`, was chosen: rebalancing moves the prior and the threshold, not which transactions are alerted. The **threshold rule** was fixed before running: among thresholds 0.1 to 0.9 take the best precision with recall of at least 80%, then the higher F1, then the higher threshold. For nb-v3 the validation result is identical for every threshold from 0.3 to 0.9 (precision 100.00%, recall 98.33%, 1,292 true alerts, 0 false alarms, 22 misses), so the rule picked 0.9, the edge of the grid. **0.9 is a tie-break, not a measured optimum.** The test set and the held-out range were never used for balancing, tuning or choosing a threshold (CLAUDE.md rule 2).

### 6.6 Evaluation on the held-out range

Held-out range: steps 251 to 743 of the natural-rate test set, 1,077 fraud and 621,544 legitimate rows. Every number below is a `final-test-*` run in `experiments/runs.jsonl`, printed by `python -m shubha.ai.final_eval`.

| System | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Never fraud | 0 | 0 | 1,077 | n/a | 0.00% | 0.00% |
| Rules only | 1,074 | 6,411 | 3 | 14.35% | 99.72% | 25.09% |
| nb-v1 (4 features, threshold 0.5) | 1,071 | 206 | 6 | 83.87% | 99.44% | 90.99% |
| **nb-v3** (3 features, threshold 0.9) | 1,046 | 0 | 31 | 100.00% | 97.12% | 98.54% |

On the whole test set (steps 1 to 743) nb-v1 had precision 79.03%, recall 99.09% and F1 87.93% with 432 false alarms, about 14 per simulated day on this 20% sample of PaySim; the rules only had precision 11.35% and F1 20.37%. These earlier numbers are on another range and must not be compared with the table as one experiment.

**What this shows, and what it does not.**

1. nb-v3 removes all false alarms (0 of 621,544 legitimate rows; by the rule of three the false-alarm rate is below about 3 in 621,544, not exactly zero) and pays with recall: 31 missed fraud rows instead of 6.
2. **The held-out range was scored three times**: nb-v1 and nb-v2 in the first phase and nb-v3 after the feature search. The nb-v3 features were chosen on training data only, but **after the nb-v1 test results (432 false alarms) were known**. So the 100.00% precision of nb-v3 is not a fully independent test. No further model may be scored on the held-out range (`docs/data_split.md`).
3. The gain comes from one feature that uses how PaySim makes fraud: it empties the sender's account exactly (1,292 of 1,314 validation fraud rows are `exact_empty` and no legitimate validation row is). This is a property of the simulator. In a real wallet legitimate customers also empty accounts, and the model would not be this good.
4. The score of an unseen model on real data is unknown. The comparison with the baselines is the finding: Naive Bayes plus the better feature beats rules on F1 on this data.

### 6.7 Error analysis (validation split, `docs/error_analysis_tables.md`)

Generated by `python -m shubha.ai.error_analysis` on the validation split of the training sample (21,314 rows, 1,314 fraud; never the held-out range). nb-v3 has 1,292 true alerts, 0 false alarms and 22 misses. Where the 22 misses are:

| Slice | Misses | Reading |
| --- | ---: | --- |
| TRANSFER / CASH_OUT | 20 / 2 | recall 96.91% for TRANSFER, 99.70% for CASH_OUT |
| Amount band very_high | 18 of 22 | recall 95.72% (the largest amounts are missed most) |
| Sender state mostly_spent / kept / no_balance | 13 / 7 / 2 | fraud that did not empty the account is never alerted |
| No rule fired | 4 | 4 fraud rows are missed by both model and rules |

Rows that the rules flag and the model does not: 225 rows, of which 18 are fraud and 207 legitimate. The slices are by type, amount band, sender state and rule only, because PaySim has no customer attributes. For nb-v1 the errors were the other way: 7 false alarms on validation, all with 99.01% to 99.86% of the balance sent, and 401 false alarms on the natural-rate development set built from training data (1,314 fraud and 1,265,882 legitimate rows). Limits: this split has 6.2% fraud, so its precision is far higher than a real operator would see, and slices with few fraud rows have wide intervals.

### 6.8 Main model: gradient boosting on real data (IEEE-CIS)

One model per dataset: besides Naive Bayes on PaySim the project has a gradient boosting model written from scratch and an offline pipeline for the real IEEE-CIS tables (`docs/real_data.md`). It splits by time, picks thresholds and the best model on validation data only and scores the test slice once per model version. The running console and API still serve Naive Bayes on PaySim, because the two data sets have different columns.

| Method | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Never fraud | 0.0348 | 0.5000 | none | 0.00% | 0.00% |
| Naive Bayes (readable features) | 0.1286 | 0.7445 | 16.23% | 36.43% | 22.45% |
| Gradient boosting gbm-ieee-v1, 400 trees | 0.5283 | 0.9067 | 49.45% | 49.95% | 49.70% |
| Gradient boosting gbm-ieee-v2, 732 trees | 0.5355 | 0.9050 | 54.54% | 49.08% | 51.66% |
| Gradient boosting gbm-ieee-v3b, 658 trees (main) | 0.5429 | 0.9113 | 57.48% | 48.98% | 52.89% |

The split is by time, 70/15/15: 413,378 training, 88,581 validation and 88,581 test rows (590,540 in all). The test slice holds 3,083 fraud rows (3.48%). The main model (gbm-ieee-v3b, behaviour features "v2") was chosen by its validation PR-AUC (0.6046), never by the test result; its threshold (0.2266) also comes from validation data. On the test slice it raised 1,510 true alarms and 1,117 false alarms and missed 1,573 frauds. Looking only at the 1% of transactions with the highest scores, 87.92% of the alerts are fraud and they cover 25.27% of all fraud. Naive Bayes on the same tables reaches a PR-AUC of 0.1286, so the stronger model, not the data, explains most of the gain over it. The test slice was scored four times (gbm-ieee-v1, gbm-ieee-v2, gbm-ieee-v3 and gbm-ieee-v3b; v3b is the same model and settings as v3, retrained with the current code only to add the threshold curves to its report, and it gave identical test numbers), `experiments/runs.jsonl`, lines `real-ieee-never`, `real-ieee-nb`, `real-ieee-gbm`.

These numbers are far below the 99% recall seen on PaySim: PaySim is synthetic and its fraud is easy to see. They come from one data set (one processor, one period) and one time split, and they are not a promise for another bank. A throw-away script saw the same test slice before this pipeline was written, and the slice was scored four times here (once per model version, the later versions only after changing the number of trees or the features), so the result is not a fully clean test. The ceiling is limited by the data: amounts barely separate fraud from legitimate payments, and about 85% PR-AUC or recall and precision of 85 to 90% together are not reachable without using information from the future.

## 7 System design

### 7.1 Requirements

The full list is in [`requirements.md`](requirements.md); the check against the code is in [`traceability.md`](traceability.md). In short, 13 functional requirements and 8 non-functional ones.

| ID | Functional requirement (short) |
| --- | --- |
| FR1 to FR3 | Build the training sample and a separate test set; store data in at least 5 tables in 3NF; train, save and load a Naive Bayes model from scratch |
| FR4 to FR5 | Explicit rules with reasons; a probability, a verdict and reasons for a transaction |
| FR6 to FR7 | Dashboard (charts with tables); "Try the AI" page |
| FR8 to FR10 | Alert queue ranked by risk; analyst decision saved with the model version; threshold exploration |
| FR11 to FR13 | Statistics page; About page (shortened to three paragraphs on 2026-12-17, see Section 8.1); every prediction logged with model name and version |

Non-functional: Python 3.12 or later, Flask and SQLite (NFR1); runs from a clean machine by the README (NFR2); at least 10 tests, CI on every pull request (NFR3); under one second per transaction (NFR4); modules, docstrings and PEP 8 (NFR5); a model that can be swapped (NFR6); no real personal data (NFR7); Docker as a bonus (NFR8).

### 7.2 UML

![Use-case diagram, rendered from `docs/diagrams/use_cases.mmd`.](diagrams/use_cases.png){width=10cm}

![Class diagram as built, rendered from `docs/diagrams/class_diagram.mmd`. Boxes marked "module" are Python modules; NaiveBayes and ScoringModel are classes.](diagrams/class_diagram.png){width=15cm}

### 7.3 ER diagram and third normal form

![ER diagram of the five tables (`docs/er_diagram.mmd`).](er_diagram.png){width=11cm}

`transaction_types` and `accounts` store each type name and account once. `transactions` holds the facts of one transaction (the balances are the values at that moment, so they belong to the transaction and not to the account). `fraud_labels` keeps the answer key apart from the inputs (1 to 1). `predictions_log` holds each prediction with its model name and version, the probability, the verdict, the reasons and the analyst's later decision; `transaction_id` is empty when the user typed the transaction. Every non-key column depends only on its table's key, so each table is in 3NF; the explanation is in [`3nf_explanation.md`](3nf_explanation.md). One known simplification: model name and version are stored as text, like a history log, instead of in a separate `models` table. All SQL uses `?` placeholders.

### 7.4 Architecture: three separate layers

```
Analyst console (Flask pages) --HTTP--> Scoring API (/score, /decisions) --> Model (NaiveBayes + rules)
        |  reads, read-only                       |  writes predictions and decisions
        +--------------------> SQLite <-----------+
```

- **Model** (`src/shubha/ai/`): `fit`, `predict_proba`, `predict`, `save`, `load`. The API receives it as a parameter (`create_app(db_path, model)`).
- **API** (`src/shubha/web/`): `GET /health` (open), `POST /score` and `POST /decisions` (both need `Authorization: Bearer <key>`). Inputs are validated, error messages never include internal details, and one prediction can get only one decision.
- **Console** (`src/shubha/console/`): a separate Flask app. It never imports the model or the API code; it reads the database read-only and saves a decision, or scores a typed transaction, only by calling the API. The queue and the decision never read the fraud labels. No console file reads the labels (the Dashboard draws a saved file of the real data). Security: shared-password login, signed 8-hour session cookie, CSRF token on every POST, a strict Content-Security-Policy, fixed messages instead of echoing input.

A test checks that the console package does not import the model packages. The layers can be replaced one at a time.

## 8 Implementation and testing

### 8.1 The pages

The console has six pages in the menu, the login page and the case file of one alert. Every page except the login page needs the login, and after the login the console opens on Review. The sidebar groups them as Work (Review, Alerts), Analysis (Dashboard, Evidence) and Learn (Try it, About); the page titles below are the headings on the pages. An earlier version also had an Overview page, which was removed on 2026-12-17 as a product decision (its figures live on in Review and the sidebar strip), the PaySim Performance and What-if pages and the Real data page, which were merged on the same day into the one Dashboard on the real data, and a longer How it works page, which was shortened on the same day to the three-paragraph About page (how it works, what not to trust, the data is synthetic; no numbers).

| Page | Requirement | What it does |
| ------------ | ---- | ------------------------------------------------------------ |
| Review `/review` (menu: Review; the page the console opens on) | FR8, FR9 | One open alert at a time, highest probability first like the queue, with key shortcuts and a progress count (alerts decided and open, from the predictions log only). The decision is saved through the API like on the queue. Reads no labels |
| Alert queue `/queue` (menu: Alerts) | FR8, FR9 | Open FRAUD alerts of one model version as cards, highest probability first or newest first (`?sort=new`; first 50 and the total). Each card has the probability with a thin bar, the sender and receiver balances before and after, the reasons (`Rule:` and `Model:` in separate lists) and an "Open case file" link. "Confirm fraud" and "Mark legitimate" save a decision through the API. While rows are being scored a "N new alerts" link appears |
| Case file `/alerts/<id>` (from a card; menu: Alerts) | FR8, FR9 | One open alert in full: the reasons, the balances before and after, the history of the receiver and of the sender, each account in both roles (as receiver and as sender: count, total, first and last step, the 10 latest transactions with their own verdict), steps 1 to 250 only, and the same decision form. In PaySim most sending accounts appear once while receiving accounts repeat much more often (measured, see `number_audit.md`). The sentence "This account has no other transactions in the data." appears only when an account has none in either role; otherwise the page names the empty role |
| Dashboard `/dashboard` (menu: Dashboard) | FR6, FR10 | One analysis page on the real IEEE-CIS data, read from one saved file (`data/processed/real_dashboard.json`, written by `python -m shubha.ai.real_dashboard`; the page recomputes nothing and shows a fixed sentence and the command when the file is missing or damaged). It opens with a sentence stating the finding and four key figures (transactions analysed, fraud rate, best PR-AUC, precision and recall at the saved threshold); then a "Models compared" card (PR-AUC bars from zero to one, and precision, recall and F1 of never fraud, Naive Bayes and gradient boosting, with the statement whether the test slice was scored); a "What-if threshold" card (a plain form with a range input that works without JavaScript: alerts, true alarms, false alarms, missed fraud, precision, recall and F1 of one saved threshold, a precision-recall chart with the chosen point and a table of every saved threshold; it explores and does not change the model); and the data charts (fraud rate by product, card type and network, device, e-mail domain, hour, day and amount range with the overall rate as a line, and the emptiest columns). Every chart has a table under "Show the numbers". The PaySim performance numbers are in Sections 6 and 7 of this report, not in the console |
| Statistics `/statistics` (menu: Evidence) | FR11 | Opens with "What the data says": four plain-language cards (fraud amounts larger, the emptied account, the size of the correlation, whether the straight-line assumption holds) and a forest plot of the odds ratios with 95% intervals on a logarithmic axis. Below: distribution fits, intervals, the tests, the correlation and the regression of Section 5, each with a plain-words reading; everything is read from a file written by `stats_report` |
| Try the AI `/try` (menu: Try it) | FR7 | A plain-words form (type, amount, balances) sent to `POST /score`; shows the verdict, the probability with a note that it is inflated, and the reasons |
| About `/about` (menu: About) | FR12 | Three short paragraphs of fixed text with no numbers: how the model works, what not to trust, and that the alerts come from synthetic data, with a link to the Dashboard |
| Login `/login` | | Shared password |

::: pair
![Case file of one alert, opened from a card. Same demo data set (invented, synthetic, NOT PaySim): the receiver history and every number on it are not results of this project.](figures/console_casefile.png){width=100%}
:::

::: pair
![Alert queue (cards with the probability bar, the Rule and Model reasons and the case file link). Made with the demo data set (invented, synthetic, NOT PaySim): the numbers on it are not results of this project.](figures/console_queue.png){width=100%}

:::

::: pair
![Try the AI, after the example "a transfer that empties the account". Same demo data set (invented, synthetic, NOT PaySim). The probability of 100.0% is the inflated model probability.](figures/console_try.png){width=100%}

![Dashboard page on the real IEEE-CIS data (model gbm-ieee-v3b): finding sentence, key figures, models compared and the start of the What-if threshold card. The page reads the saved real-data file; only the sidebar strip (last scored alerts) comes from the demo data set.](figures/console_dashboard.png){width=100%}
:::

![Evidence page, forest plot of the odds ratios with its table. The screenshot was taken in the console that runs on the demo data set (hence the banner), but this page reads the real-data file `src/shubha/console/data/statistics.json` made from the full cleaned PaySim; its numbers equal Section 5.](figures/console_statistics_2.png){width=12cm}

### 8.2 API, replay and Docker

`POST /score` returns `prediction_id`, `probability`, `verdict`, `reasons` and `model_version`, and logs the prediction. An optional `transaction_id` must match the stored row exactly, so a decision can later be joined to its label. `python -m shubha.replay_score` scores the stored console-range rows through the API; it refuses a database holding any step above 250. The Docker demo (`Dockerfile`, `docker-compose.yml`) builds an image with the runtime packages pinned, the model and invented demo data (made by the demo-data generator described in the README, 5,000 rows, a made-up 3% of fraud), starts the API, a one-shot scorer and the console, and shows a banner on every page that says the data is not PaySim. **What was verified:** the image was built and run in the development environment with a stand-in base image; the files are checked by `tests/test_docker_files.py`. **Not yet confirmed by the team:** a build on the real `python:3.12-slim` image, on Windows with Docker Desktop, and the `docker` job of the CI workflow on the real runner.

### 8.3 Testing: three levels

1. **Automated tests (pytest).** 94 test files. A full run on 2026-12-17 (Python 3.12, Linux) gave **6,458 passed, 1 skipped, 4 xfailed** in about 270 seconds (the one skipped test checks file permissions and cannot run as the root user that ran the suite; the number of skipped tests depends on the machine, because tests that need node, docker compose, git or a pip that can build wheels are skipped where those tools are missing). They cover cleaning, sampling, the loader and schema, the model, features, rules and explanations, training and evaluation, the statistics functions (against `scipy` and `statsmodels`, hand values and seeded simulations), the API (key, validation, decisions, concurrent decisions, fuzzed bodies), every console page (login, CSRF, hostile inputs, the security headers), the Docker files, and repository hygiene (no data files, no secrets, `nb_v3.json` unchanged). Four tests are strict `xfail` and document known limits of the console; a strict `xfail` fails as soon as its bug is fixed.
2. **Smoke test of a running API** (`python -m shubha.web.smoke`): the scenarios listed in `docs/testing.md` (wrong key, bad body, second decision and others), played over HTTP, such as a wrong key (401), an invalid body (400), a second decision on the same prediction (409).
3. **By hand:** `curl` against the API and clicking through every page.

Scoring one transaction through `POST /score` took a mean of 1.69 ms (95th percentile 2.27 ms, maximum 7.40 ms) over 2,000 requests with nb-v3 (`python -m shubha.web.benchmark --model models/nb_v3.json --n 2000`, run on 2026-12-11 on a Linux sandbox, in-process, without network), far below the one second of NFR4. An earlier run with nb-v2 on a Windows laptop gave a mean of 6.57 ms.

**CI.** `.github/workflows/python-app.yml` runs `pytest` on Python 3.12 and 3.14 for every pull request and push to `main`, and a `docker` job builds the image and starts the stack with random secrets. **Process.** One branch and one pull request per task, no push to `main`. Each task went through plan review, test design, code review and security review by separate reviewer agents (`.claude/agents/`) and a judge agent before the commit; these are AI reviews and do not replace the team's own pull-request review. The weekly log is in [`progress_log.md`](progress_log.md).

## 9 Responsible AI

**Synthetic data and what the results mean.** PaySim is simulated. Its fraud almost always empties the sender's account exactly (97.7% of fraud falls in the "99% to 100% of the balance" bin; 1,292 of 1,314 validation fraud rows are `exact_empty`). One feature therefore separates nearly all fraud, and the scores (0 false alarms) describe the simulator. They do not predict performance at a real provider, where honest customers also empty accounts. The same is true of the statistics: the absence of fraud in PAYMENT and DEBIT is a simulator artifact.

**Inflated probabilities.** The model is trained on a sample with 6.165% fraud, while the real rate is 0.129%, so its probabilities are much higher than the true chance of fraud. We use the ranking and the threshold, and the pages say so. An optional prior correction (`SHUBHA_TRUE_PRIOR`) moves the nb-v3 threshold of 0.9 to 0.1504 and does not change which transactions are alerted; it is off by default and is only as good as Naive Bayes' own probabilities.

**Bias and fairness.** PaySim has no age, gender, region or customer group, so fairness across people cannot be measured, and we do not claim it. What we can check are the slices of 6.7: the misses of nb-v3 are concentrated in TRANSFER (20 of 22) and in the largest amounts (18 of 22), so the largest losses are the likeliest to be missed. In a real deployment the model would have to be checked for different error rates across customer groups and regions before use, and "does the account emptying rule hit customers who legitimately withdraw everything" would be the first question.

**Privacy.** The data has anonymous account names and no real person. The repository contains no data files (a test enforces it), the database is git-ignored, the API key and console secrets are required settings with a minimum length and are never in the code, and the Docker demo uses invented data. The console shows account names only as they are in the data. The error-analysis output holds counts only, never a row, an amount or an account name. A real deployment would need a privacy and licensing review, as the roadmap says.

**Human in the loop.** Shubha flags; it never blocks a payment. The analyst's decision is stored once per prediction with the model version and is the training data of a future model; decisions are not used to retrain today. The queue and the decision never read the fraud labels, so the analyst decides without the answer key. The threshold page and one dashboard chart do show label counts, so decisions made after reading them are not independent training labels, and the pages and `docs/data_split.md` say so. The login is one shared password and there is no analyst name yet.

**Further limits.** Rows are not independent (Section 5). The 100:1 cost ratio used for a comparison threshold is an assumption. The held-out range was scored three times (6.6). The statistics are about the simulator.

**Before real use** the team would need: real, consented, anonymised data and a legal basis; retraining and a new, untouched test set; a calibration of probabilities to the real fraud rate; fairness checks by customer group; per-analyst accounts, rate limiting, HTTPS and audit logs; a monitoring plan for drift; and a clear rule that a person decides every case.

## 10 Conclusion and future work

Shubha meets its objectives on PaySim: it ranks and explains alerts, stores analyst decisions with the model version, keeps the model, API and console as separate layers, answers the two statistical questions with intervals and tests, and beats both baselines on F1 on the held-out range (98.54% against 25.09% for the rules and 0.00% for "never fraud"). It scores one transaction in a few milliseconds and has 7,071 passing automated tests. The honest reading is narrower than the numbers: the data is synthetic, the best feature copies the way PaySim makes fraud, and the held-out range was scored three times, so nb-v3 is not fully independently tested.

**Future work** (`ROADMAP.md`): retrain from the analysts' saved decisions (the feedback loop); stronger models behind the same interface; per-client and cost-based thresholds in the console; alert reasons in more languages; storing the name of each fired rule with the alert; per-analyst accounts; and an evaluation on real, consented data with a fresh test set.

## 11 References

- Agresti, A. (2013). *Categorical Data Analysis*, 3rd ed. Wiley.
- Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on Automatic Control*, 19(6), 716-723.
- Bonett, D. G. and Wright, T. A. (2000). Sample size requirements for estimating Pearson, Kendall and Spearman correlations. *Psychometrika*, 65(1), 23-28.
- Chawla, N. V., Bowyer, K. W., Hall, L. O. and Kegelmeyer, W. P. (2002). SMOTE: synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321-357.
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences*, 2nd ed. Lawrence Erlbaum.
- Firth, D. (1993). Bias reduction of maximum likelihood estimates. *Biometrika*, 80(1), 27-38.
- Fisher, R. A. (1921). On the "probable error" of a coefficient of correlation deduced from a small sample. *Metron*, 1, 3-32.
- Harris, C. R. et al. (2020). Array programming with NumPy. *Nature*, 585, 357-362.
- Hunter, J. D. (2007). Matplotlib: a 2D graphics environment. *Computing in Science and Engineering*, 9(3), 90-95.
- Lopez-Rojas, E. A., Elmir, A. and Axelsson, S. (2016). PaySim: A financial mobile money simulator for fraud detection. 28th European Modeling and Simulation Symposium (EMSS). Data: Kaggle `ealaxi/paysim1`, <https://www.kaggle.com/datasets/ealaxi/paysim1>.
- Mann, H. B. and Whitney, D. R. (1947). On a test of whether one of two random variables is stochastically larger than the other. *Annals of Mathematical Statistics*, 18(1), 50-60.
- McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*.
- Pallets Projects. Flask documentation, <https://flask.palletsprojects.com>.
- Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830 (used only to cross-check metric functions in a notebook).
- Seabold, S. and Perktold, J. (2010). Statsmodels: econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*.
- SQLite documentation, <https://www.sqlite.org>.
- Virtanen, P. et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 17, 261-272.
- Welch, B. L. (1947). The generalization of "Student's" problem when several different population variances are involved. *Biometrika*, 34(1-2), 28-35.
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209-212.

<div class="appendices"></div>

## 12 Appendices

### Appendix A: individual contributions

Source: [`contributions.md`](contributions.md), drafted from the Git history of `origin/main` at commit `db14e3e` on 2026-12-11 (109 commits, 66 without merge commits; 40 merged pull requests, #5 to #53). **Commit counts are not a measure of effort or quality.** A member can contribute without a commit (design, review, hand testing, writing that a teammate committed), and the counts include the merge commits that GitHub makes for whoever presses "merge". The last column is empty on purpose: each member must fill it in their own words; nobody fills it for a teammate. The mapping of identities to members is an assumption that the team must confirm.

| Member and lead role | Git identities | Commits (all / no merges) | Pull requests with own commits | Other contributions not visible in Git |
| --- | --- | --- | --- | --- |
| Adham Mohamed, project manager, quality and documentation lead | five identities (`Adham Harp`, `adham107harp`, `adham-harp`; two e-mail addresses) | 97 / 55 | most of the 40 pull requests, for example #5, #7, #8, #10 to #12, #14, #15, #17, #19, #20, #25 to #28, #36 to #45, #47 to #53 | [to be filled by Adham] |
| Fathy Ahmed, data and statistics lead | `FathyAhmed-1` | 2 / 2 | #16 (cleaning script, data dictionary, inspection and EDA notebooks), #30 (statistics: Welch, Mann-Whitney, chi-square, Wilson intervals, effect sizes) | [to be filled by Fathy] |
| Nasr Yousef, AI lead | `nasr-youssef` | 3 / 3 | #18 (Naive Bayes skeleton, features, first rules), #29 (evaluation, rules, training script, results) | [to be filled by Nasr] |
| Abdelrahman Ahmed, database and web lead | `Abdelrahman Ahmed`, `bodadaana12361-bot` (same e-mail address) | 7 / 6 | #13 (SQLite schema, ER diagram source, 3NF explanation), #34 (scoring API files and tests) | [to be filled by Abdelrahman] |

What the history shows, stated plainly: 55 of the 66 non-merge commits are under Adham's identities, 6 under Abdelrahman's, 3 under Nasr's and 2 under Fathy's. The last commit on `main` by Abdelrahman is dated 2026-12-01, by Fathy 2026-11-30 and by Nasr 2026-11-28. This is what `git shortlog` prints; it does not say what the members did outside Git. The course counts "every member commits" in the process criterion, and the team must talk about it before M5. Since `db14e3e`, 13 more commits by Adham's identity were added on the way to this report (122 commits, 79 without merges, at `e4ccb33`). The files of the later work are the Statistics page, the Docker demo, the Dashboard, Try the AI and About pages, the error analysis and the M5 documents; the AI-assisted parts are listed in [`ai_use_statement.md`](ai_use_statement.md), each with the member who is to explain it.

### Appendix B: user guide

**Install** (Python 3.12 or later; Windows PowerShell shown, Linux and macOS use `source .venv/bin/activate`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
```

**Prepare the data** (download PaySim from Kaggle into `data/raw/` first; nothing under `data/` is committed):

```powershell
python -m shubha.cleaning
python -m shubha.sampling --input data/processed/clean.csv --out data/processed
python -m shubha.db.load --input data/processed/train_sample.csv --db data/shubha.db
python -m shubha.console_range --out data/processed/console_range.csv
python -m shubha.db.load --input data/processed/console_range.csv --db data/console.db
```

**Train a model** (a new `--out` and `--version` every time; the trainer never overwrites). The repository already contains `models/nb_v3.json`:

```powershell
python -m shubha.ai.train --train data/processed/train_sample.csv --out models/nb_v4.json --version nb-v4 --features v2
```

**Run the API** on the console database and score the first 24 steps (set a key of 16 or more characters):

```powershell
$env:SHUBHA_MODEL="models/nb_v3.json"; $env:SHUBHA_DB="data/console.db"; $env:SHUBHA_API_KEY="choose-a-long-secret-here"
flask --app shubha.web.wsgi run
python -m shubha.replay_score --db data/console.db --api-url http://127.0.0.1:5000 --model-version nb-v3 --steps 1-24
```

**Run the console** (second terminal; the key is the same as the API's, the secret needs 32 or more characters and the password 12 or more, all three different):

```powershell
$env:SHUBHA_DB="data/console.db"; $env:SHUBHA_API_KEY="choose-a-long-secret-here"
$env:SHUBHA_CONSOLE_SECRET="a-different-random-text-of-32-or-more-characters"; $env:SHUBHA_CONSOLE_PASSWORD="the-analysts-shared-password"
$env:SHUBHA_CONSOLE_INSECURE_COOKIE="1"
flask --app shubha.console.wsgi run --port 5001
```

Open <http://127.0.0.1:5001> and log in. **Using the pages.** *Alert queue*: read the reasons of an alert, then press "Confirm fraud" or "Mark legitimate"; the decision is saved once. *Dashboard*: read the finding sentence and the key figures, compare the models, then move the range input of the "What-if threshold" card and press Show (it only explores); the data charts and their tables follow. If it says "Not generated yet", run the command printed on the page. *Statistics* (Evidence): read "What the data says" first, then the results; if it says "Not generated yet", run `python -m shubha.stats_report --input data/processed/clean.csv --out src/shubha/console/data/statistics.json --markdown docs/statistics_tables.md`. *Try the AI*: choose an example or type a transaction and press "Check this payment". *Log out*: top right.

::: pair
![Login page, with the demo data set banner (the banner appears only when `SHUBHA_DEMO=1` is set, as in the Docker demo).](figures/console_login.png){width=100%}
:::

![Top of the Evidence page: the four finding cards. The banner comes from the demo console; the page reads the real-data file and shows the input file name, its fingerprint and the date further down.](figures/console_statistics.png){width=9cm}

**Docker demo** (needs Docker with the Compose plugin; demo data only; commands are the same on Linux, macOS and Windows PowerShell; copied from the README):

```bash
cp .env.example .env              # PowerShell: Copy-Item .env.example .env ; then replace the three REPLACE_ME values
docker compose build
docker compose run --rm build-db
docker compose up --wait
```

Open <http://127.0.0.1:5001> (API on port 5000) and log in with `SHUBHA_CONSOLE_PASSWORD` from `.env`. Stop with `docker compose down`; `docker compose down -v` also deletes the database volume. The demo data is invented, NOT PaySim, and must not be quoted as a result.

**Check a running API:** `python -m shubha.web.smoke --url http://127.0.0.1:5000 --db data/shubha.db` with the same `SHUBHA_API_KEY`. Do not set `SHUBHA_ALLOW_TEST_SCORING`, and do not score steps 251 to 743.

### Appendix C: what only people can do (to-do list)

Nothing below was done by the documents or the tools that wrote them.

1. Fill every `[to be filled by the team]` (team number, TA name, who was added to the repository) and every `[member to confirm]` in [`ai_use_statement.md`](ai_use_statement.md).
2. Each member fills the last column of the contributions table (Appendix A and `docs/contributions.md`) in their own words, and confirms which Git identities are theirs.
3. Fill the weekly log weeks 5 to 8 with real entries from each member (`docs/progress_log.md`); weeks 7 and 8 are blank on purpose.
4. Submit the confidential peer evaluations (`docs/peer_evaluation_template.md`); never commit a filled form.
5. Record the 5-minute demo video (`docs/demo_script.md`), after ticking every page in the version that is recorded.
6. Confirm the Docker setup: a build on the real `python:3.12-slim` image, on Windows with Docker Desktop, and the `docker` job of the CI workflow on the real runner.
7. Repeat the clean-machine check on a fresh clone, on Windows, following the README from the top, with the real PaySim file (the last one on record is from week 4).
8. Take screenshots with the real console range if the team prefers them to the demo-data screenshots in this report, and replace the figure files.
9. Review and push the branch, open the pull request and merge it (the tools only commit locally).
10. Read every AI-assisted part you own and be able to explain it at the viva without a tool; decide who explains which part (`docs/viva_guide.md`, `docs/presentation_outline.md`).
11. Build the ZIP `Team<number>_M5.zip` and upload it to the LMS before 11:59 pm on the deadline (20 Dec 2026); check the PDF page count of sections 1 to 11 again if the text is edited.
12. Rehearse the 15-minute presentation and the live demo; agree on the fallbacks.
