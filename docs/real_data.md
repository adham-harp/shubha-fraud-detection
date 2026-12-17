# Real data check: IEEE-CIS

Shubha is one system with one model per dataset. PaySim has the Naive Bayes model `nb-v3` that the API and the console serve. This page describes a second, separate check on **IEEE-CIS Fraud Detection** (Kaggle, `ieee-fraud-detection`): real e-commerce transactions from one payment processor, with anonymised columns. Nothing here changes the API, the database or the console scoring: they still serve Naive Bayes only (a `SHUBHA_MODEL` that points at a gradient boosting file is refused with a fixed message, and a test checks it).

## Status

**Main result: the real-data check.** Results, all read from `experiments/runs.jsonl`:

| Method | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Never fraud | 0.0348 | 0.5000 | none | 0.00% | 0.00% |
| Naive Bayes (readable features) | 0.1286 | 0.7445 | 16.23% | 36.43% | 22.45% |
| Gradient boosting gbm-ieee-v1, 400 trees | 0.5283 | 0.9067 | 49.45% | 49.95% | 49.70% |
| Gradient boosting gbm-ieee-v2, 732 trees | 0.5355 | 0.9050 | 54.54% | 49.08% | 51.66% |
| Gradient boosting gbm-ieee-v3b, 658 trees (main) | 0.5429 | 0.9113 | 57.48% | 48.98% | 52.89% |

The split is by time, 70/15/15: 413,378 training, 88,581 validation and 88,581 test rows (590,540 in all). The test slice holds 3,083 fraud rows (3.48%). The main model (gbm-ieee-v3b, behaviour features "v2") was chosen by its validation PR-AUC (0.6046), never by the test result; its threshold (0.2266) also comes from validation data. On the test slice it raised 1,510 true alarms and 1,117 false alarms and missed 1,573 frauds. Looking only at the 1% of transactions with the highest scores, 87.92% of the alerts are fraud and they cover 25.27% of all fraud. Naive Bayes on the same tables reaches a PR-AUC of 0.1286, so the stronger model, not the data, explains most of the gain over it. The test slice was scored four times (gbm-ieee-v1, gbm-ieee-v2, gbm-ieee-v3 and gbm-ieee-v3b; v3b is the same model and settings as v3, retrained with the current code only to add the threshold curves to its report, and it gave identical test numbers), `experiments/runs.jsonl`, lines `real-ieee-never`, `real-ieee-nb`, `real-ieee-gbm`.

These numbers are far below the 99% recall seen on PaySim: PaySim is synthetic and its fraud is easy to see. They come from one data set (one processor, one period) and one time split, and they are not a promise for another bank. A throw-away script saw the same test slice before this pipeline was written, and the slice was scored four times here (once per model version, the later versions only after changing the number of trees or the features), so the result is not a fully clean test. The ceiling is limited by the data: amounts barely separate fraud from legitimate payments, and about 85% PR-AUC or recall and precision of 85 to 90% together are not reachable without using information from the future. The console page Dashboard shows the same figures from the saved dashboard file.

## What was built

| Part | File | What it does |
| --- | --- | --- |
| Gradient boosting | `src/shubha/ai/gbm.py` | Histogram gradient boosting written from scratch with numpy: 64 bins (one is for missing values), level-wise trees of depth 6 at most, L2 regularisation, a minimum number of rows per leaf, row and column sampling, early stopping on validation data, JSON save and load (no pickle). It is checked against scikit-learn's `HistGradientBoostingClassifier` in the tests only (scikit-learn is not used in the product). |
| Ranking metrics | `src/shubha/ai/ranking_metrics.py` | PR-AUC (average precision), ROC-AUC with midranks, precision and recall at a threshold, precision and recall of the top 1% of scores, Wilson intervals. Compared with `sklearn.metrics` in the tests. |
| Registry | `src/shubha/ai/registry.py` | `load_model(path)` reads a saved file and returns the right class: no `model_type` key means Naive Bayes (every file so far, including `nb_v3.json` and the old formats), `"gbm"` means gradient boosting. |
| Pipeline | `src/shubha/ai/real_data.py`, `train_real.py` | Reads both tables, splits by time, trains Naive Bayes (readable features) and gradient boosting (numeric features), chooses each threshold on validation data, scores the test slice once, writes a model, a report and three log lines. |
| Dashboard block | `src/shubha/ai/real_dashboard.py`, `src/shubha/console/dashboard.py` | The command writes one JSON file from the training report and the analysis summary; the console page reads that file defensively and shows the charts, or a fixed "not generated yet" sentence. |

## Method

- **Split by time.** Rows are sorted by `TransactionDT` (then `TransactionID`). The first 70% are the training slice, the next 15% the validation slice and the last 15% the test slice. Rows with the same `TransactionDT` are never split across slices. The origin of `TransactionDT` (the real date of time zero) is unknown, so the derived `hour` and `weekday` are only relative cycles, not real clock times.
- **Join.** The identity table is joined to the transaction table with a LEFT join. Identity rows whose id is not in the transaction table are ignored; `has_identity` records whether a transaction had an identity row.
- **Learned from the training slice only:** the list of the 30 most frequent values of each categorical column (any other or unseen value becomes "other", a missing value stays missing), the five amount bands of the readable model, and the subset of the `V` columns (drop a column that is missing in more than 90% of training rows, then drop a column that has an absolute correlation above 0.95 with a column already kept, measured on the first 50,000 training rows). The gradient boosting bin edges are also fitted on the training slice.
- **Validation slice:** early stopping, the alert threshold of each model (the threshold with the best F1) and nothing else. **The test slice** is scored once per run and decides nothing.
- **Two models, two feature sets.** Naive Bayes uses readable categorical features (product, card type, e-mail domains, device type, the `M` flags, an amount band, the hour and `has_identity`). Gradient boosting uses the numeric and coded columns (amount, card and address fields, the `C` and `D` counters, identity numbers, the chosen `V` columns, the same categories as codes). The `V`, `C` and `D` columns are anonymised by the data owner, so no sentence can say what they mean.
- **Baselines.** "Never fraud" (no alert; PR-AUC equals the fraud rate of the slice) and the Naive Bayes model.
- **What is logged.** For each system on the test slice: PR-AUC, ROC-AUC, precision, recall, F1, number of alerts, precision and recall of the top 1% of scores, fraud rate and row counts. The report file also holds Wilson 95% intervals of precision and recall, the feature list, the columns that were missing from the files, and the category lists. A metric that cannot be worked out (a slice with only one class) is `null` in the log and "not available" on the page.

## Limits, stated plainly

1. **The choice of features may be informed by the test slice.** A throw-away script was run on the same IEEE-CIS file with the same time split, and its test-slice results were seen before this pipeline was written. So the feature choice may be informed by them, and the result is not a fully clean test. This applies to the feature list, the rule for the `V` columns, the number of bins and the settings of the gradient boosting. They are now fixed in code by a rule that uses training and validation data only, and each run is logged, but the result is not a fully clean test.
2. **One look per model.** `train_real` refuses to score the same model version on the same file a second time unless `--allow-repeat` is given; a run with `--allow-repeat` must be reported as a repeat.
3. **A single time split**, no cross-validation, no tuning search. The numbers have an interval that the report file gives; they are not a guarantee for other time periods.
4. **Real but narrow.** One processor, one period, anonymised columns, and a fraud label that comes from chargebacks, so the label arrives late and is noisy.
5. **PaySim and IEEE-CIS cannot be compared.** They are different data sets with different base rates, and the models are different kinds. The dashboard shows them in separate blocks and never in one chart.
6. **Approximate contributions.** The gradient boosting model can split its score into one share per feature (the Saabas method: each step down a tree is credited to the feature that made the split). The shares add up to the score within 1e-9, but they are approximate because the credit depends on the order of the splits. They are not used in the API or the console.
7. **No promise about the score.** The aim is only that the gradient boosting model ranks fraud above the Naive Bayes model and above "never fraud" on the validation slice. If it does not, that is the finding.
8. **The saved model file cannot score new rows alone.** The gradient boosting JSON holds the trees, the feature names and the threshold, but not the category lists or the amount-band edges; they are in the `.report.json` next to it. Keep the two files together.
9. **The one-look guard is advisory.** It compares a hash (SHA-256) of the transaction file and the version name (stripped, lower-case) with the lines of the experiment log it is given. It does not stop someone who passes another `--runs` file, deletes the log, or edits the CSV, and it cannot know about copies of the data it never saw. It covers the normal case: the same file and the same version name, even if the file was renamed or copied. The log keeps the file's name and hash, not its path. The three log lines are written right after the test slice is scored, before the model and report are saved, so a run that fails while saving still counts as a look.
10. **Duplicate identity rows.** If the identity table repeats a `TransactionID`, only the first row is kept. A repeated `TransactionID` in the transaction table is refused. Infinite values in numeric columns count as missing; a column that has nothing else is left out and listed in the report.
11. **Probabilities** from a model trained on the natural fraud rate are not inflated as PaySim's are, but they are still not calibrated; use them to rank.

## How to run

You need the two files of the Kaggle competition `ieee-fraud-detection`, `train_transaction.csv` and `train_identity.csv`, saved outside the repository's `data/` folder (for example `C:\ieee\`). The files stay on your computer; the trained model and its report are ignored by git (`models/gbm_*.json`, `models/*.report.json`) and must not be committed. For that reason `--out` must be named `gbm_<something>.json`; any other name is refused. Close other programs first and have at least 8 GB of RAM free; the tables are large.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python -m shubha.ai.train_real --dataset ieee-cis `
  --transaction C:\ieee\train_transaction.csv `
  --identity C:\ieee\train_identity.csv `
  --out models\gbm_ieee_v1.json --version gbm-ieee-v1
```

It prints progress (every 10 trees) and then one line with the test PR-AUC and ROC-AUC. It writes `models\gbm_ieee_v1.json`, `models\gbm_ieee_v1.report.json` and three lines in `experiments\runs.jsonl` (`real-ieee-never`, `real-ieee-nb`, `real-ieee-gbm`). It refuses, with one sentence and without writing anything, when the model or report file already exists, when `--out` is inside `data\`, when an input is under `data\raw` or `data\processed` (PaySim files), when `--out` is not named `gbm_*.json`, when a required column (`TransactionID`, `TransactionDT`, `isFraud`) is missing or `TransactionID` repeats, and when the same `--version` was already scored on the same file (choose a new `--version`, or add `--allow-repeat` on purpose).

Then build the dashboard file (see "Dashboard file and Power BI tables" below), start the console as usual and open **Dashboard**. Runtime and memory have **not been measured on the real files**. After your run, please note how long it took and how much memory it used (Task Manager, Details tab) and tell the team. A `--allow-repeat` run is recorded as a repeat (`repeat: true`, not a first look).

## Data analysis page

The summary file feeds the console page **Dashboard** (`/dashboard`, menu group Analysis), which describes the IEEE-CIS tables: key figures, fraud rate by product type, card type, card network, device and e-mail domain, by hour and by day, by amount range, and the emptiest columns. It draws only a summary file that the project's own code writes:

```
python -m shubha.ai.real_analysis --transactions C:\ieee\train_transaction.csv --identity C:\ieee\train_identity.csv --out data\processed\real_analysis.json
```

The command reads the tables in chunks, refuses to overwrite an existing output file and describes only the first 85% of the time line (training and validation), so the test slice labels are not studied. The summary holds derived counts and rates, is not committed (it sits under `data/processed`) and is read by the console from `data/processed/real_analysis.json`. Without that file the page shows the command to run. Every number on the page comes from this file; the page recomputes nothing. The hour and day axes are relative because the origin of `TransactionDT` is unknown.


## Dashboard file and Power BI tables

```
python -m shubha.ai.real_dashboard --report models\gbm_ieee_v3_final.report.json --analysis data\processed\real_analysis.json --out data\processed\real_dashboard.json --csv-dir powerbi\data
```

The command joins the model report and the analysis summary into one JSON file and refuses to overwrite it. It reads only those two files (each at most 20 MB, strict JSON), checks the required keys and, on a problem, prints a fixed sentence without echoing file content. A report from a validation-only run is accepted; its test parts are then empty (`null`).

The file has these keys: `version` (1), `analysis` (the analysis summary, unchanged), `main_model` (`version`, `feature_set`, `threshold`, `best_iteration`, `rows`, `features` = number of features, `test_fraud`, `test_fraud_rate`, `test_scored`), `models` (three entries `name`, `validation`, `test`: Never fraud, Naive Bayes, Gradient boosting; the metrics are those of the report, NaN and infinity become `null`), `curve` (`grid`, `validation`, `test`) and `top_features` (an empty list, reserved).

The training report holds `curves`: for a fixed grid of thresholds (0.01 to 0.9) plus the model's chosen threshold, the alerts, tp, fp, fn, precision, recall and F1 of the gradient boosting scores on the validation slice and, when the test slice was scored, on the test slice. The curves are descriptive. The threshold is chosen on validation only; the test curve is never used to choose anything. A report written before this change has no curves and is refused with a message to train again.

With `--csv-dir` the command also writes nine UTF-8 tables with a header, a `.` decimal and no thousands separators (an empty cell means no value), for Power BI: `kpis.csv`, `models.csv`, `threshold_curve.csv`, `fraud_by_group.csv`, `fraud_by_hour.csv`, `fraud_by_day.csv`, `amount_bands.csv`, `missing_columns.csv`, `amount_quantiles.csv`. It refuses, before writing anything, when one of them already exists.
