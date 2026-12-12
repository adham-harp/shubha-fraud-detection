# Shubha roadmap

Shubha is a fraud-triage tool for mobile-wallet companies. A fraud analyst cannot review millions of transactions, so Shubha ranks them by risk, explains each alert, and learns from the analyst's decisions.

## Now (course project, Fall 2026)

- Scoring service: `POST /score` takes a transaction and returns the fraud probability, a verdict and the reasons.
- Analyst console with seven pages in the menu, the login page and the case file of one alert:
  1. Overview: the home page after login. A pulse strip with one bar per scored transaction (alerts are tall bars with a cap), four counts (scored, alerts raised, alerts decided, share that needed a person) and the decisions collected.
  2. Alert queue, ranked by risk, with the reason for each alert, and the analyst's decision (fraud / legitimate) saved in the database. Each card opens the case file of one alert: the transaction in full and the history of the receiver and of the sender.
  3. Dashboard (Performance): the workload funnel (scored, alerts, decided, confirmed fraud), precision, recall and F1 against the baselines, scored transactions and alerts over time, the fraud rate by type and the logged probabilities.
  4. Threshold slider that shows precision, recall, F1 and the number of daily alerts live.
  5. Statistics: distribution fit, intervals, tests, correlation and logistic regression, read from a file made from the full data.
  6. Try the AI: a plain-words form that scores one payment through the API.
  7. About: how the model works and its limits.
  8. Login.
  The menu groups them as Work (Overview, Alerts), Analysis (Performance, What-if, Evidence) and Learn (Try it, How it works).
- Naive Bayes written from scratch plus explicit rules, compared against two baselines.
- Every prediction is logged with `model_version`.
- Training-data balancing (under-sampling, 50/50, over-sampling) and synthetic fraud rows (SMOTE written from scratch), compared on the natural test set.
- Experiment tracking: every training and evaluation run is logged with its parameters and metrics.
- Threshold chosen by F1 or by cost (missed fraud vs false alert), with a separate threshold per client company.
- Replay mode: play the stored transactions in `step` order as if they were live.

## Next

- Retrain the model from the analysts' saved decisions (the feedback loop).
- Stronger models behind the same interface (`fit`, `predict_proba`, `save`, `load`).
- Alert reasons in Arabic.

## Later

- Real-time streaming instead of batch scoring.
- A mobile app for analysts.
- Integration with real wallet APIs.
- Privacy and licensing review before using real customer data.

## Honest limits

- PaySim is synthetic and not Egyptian. Results on it do not prove the system works on real data.
- The system flags transactions for human review. It never blocks a payment by itself.
