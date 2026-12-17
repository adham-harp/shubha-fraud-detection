# Building the Shubha dashboard in Power BI (real IEEE-CIS data)

Expected time: about 30 minutes. Every number comes from the CSV files that the project's own code writes; no figure is typed by hand.

## 0. Files

- `powerbi/data/*.csv`: nine tables, written by the project code (command below). They are derived from the Kaggle data and are not committed.
- `powerbi/Shubha-theme.json`: colours and fonts.
- `powerbi/measures.dax`: the measures.
- `powerbi/Shubha-Dashboard.pbix`: the finished report. It holds data, so it is not committed either.

Write the tables from the project (after the final training run):

```
python -m shubha.ai.real_dashboard --report models\gbm_ieee_v3b.report.json --analysis data\processed\real_analysis.json --out data\processed\real_dashboard.json --csv-dir powerbi\data
```

## 1. Import the data

1. In Power BI Desktop choose Get data, Text/CSV, and load the files of `powerbi\data` (or use the Folder connector).
2. In Power Query check that the first row is the header and that numeric columns are Decimal Number.
3. Close and apply. Keep the table names equal to the file names (`kpis`, `models`, `threshold_curve`, and so on).
4. No relationships are needed: each table is shown on its own.

## 2. Theme

View, Themes, Browse for themes, then choose `Shubha-theme.json`. Blue is the main series colour; red is only for fraud.

## 3. Measures

Modeling, New measure, then copy each measure from `measures.dax`. The TMDL view can create all tables and measures from one pasted script.

## 4. Pages (four pages, 16:9 canvas)

### Page 1: Overview
- Cards: `Transactions`, `Fraud Cases`, `Fraud Rate` (percent format).
- Column chart: `fraud_by_hour[hour]` against `fraud_rate`.
- Line chart: `fraud_by_day[day]` against `fraud_rate`.

### Page 2: Segments
- Slicer on `fraud_by_group[group]`.
- Bar chart of `Fraud Rate (group)` by `fraud_by_group[value]`, sorted from high to low, with data labels.
- Column chart of `amount_bands[fraud_rate]` by band.

### Page 3: Model and what-if
- Slicers: `threshold_curve[slice]` and `threshold_curve[threshold]`.
- Table of the threshold measures: `Alerts at Threshold`, `True Alarms`, `False Alarms`, `Missed Fraud`, `Precision at Threshold`, `Recall at Threshold`, `F1 at Threshold` (this is the what-if page, requirement FR10).
- Clustered bar of `models[pr_auc]` by `models[model]`, with the slice as legend.

### Page 4: Data quality
- Bar chart of `missing_columns[missing_share]` by `column`, sorted from high to low, percent format.
- Cards: `Columns Over 50 Percent Missing` and `Average Missing (top 15)`.
- Text box: a missing value is part of the signal, not only a gap (the boosting model treats it as its own category).

## 5. Finishing

- Remove extra grid lines, align the visuals, name the four pages (Overview, Segments, Model and what-if, Data quality).
- Save as `powerbi\Shubha-Dashboard.pbix`. Do not commit it: it holds data derived from the Kaggle data set.
- In the demo, open Overview and pick one segment on page 2 to show the cross-filtering.

## Honest limits to say in the demo

- The test slice was scored four times during development; the report says so.
- The data come from one payment processor and one period; they are not a promise for another bank.
- The PR-AUC and ROC-AUC measures show a warning icon in some Power BI versions; the pages use the raw `pr_auc` column instead.
