# Shubha roadmap

Shubha is a fraud-triage tool for mobile-wallet companies. A fraud analyst cannot review millions of transactions, so Shubha ranks them by risk, explains each alert, and learns from the analyst's decisions.

## Now (course project, Fall 2026)

- Scoring service: `POST /score` takes a transaction and returns the fraud probability, a verdict and the reasons.
- Analyst console with six pages in the menu, the login page and the case file of one alert:
  1. Review: the home page after login. One open alert at a time, with the share of the sender balance that left, the Rule and Model reasons, and buttons or keys (F, L, S) to confirm fraud, mark legitimate or skip.
  2. Alert queue, ranked by risk, with the reason for each alert, and the analyst's decision (fraud / legitimate) saved in the database. Each card opens the case file of one alert: the transaction in full and the history of the receiver and of the sender.
  3. Dashboard on the real IEEE-CIS data: key figures, the models compared, a what-if threshold card (alerts, true and false alarms, missed fraud, precision, recall, F1 and a precision-recall chart) and the fraud rate by group, hour, day and amount range. It replaces the earlier PaySim Performance and What-if pages.
  4. Evidence (statistics): distribution fit, intervals, tests, correlation and logistic regression, read from a file made from the full data.
  5. Try the AI: a plain-words form that scores one payment through the API.
  6. About: how the model works and its limits.
  7. Login.
  The menu groups them as Work (Review, Alerts), Analysis (Dashboard, Evidence) and Learn (Try it, About).
- Naive Bayes written from scratch plus explicit rules, compared against two baselines.
- Every prediction is logged with `model_version`.
- Training-data balancing (under-sampling, 50/50, over-sampling) and synthetic fraud rows (SMOTE written from scratch), compared on the natural test set.
- Experiment tracking: every training and evaluation run is logged with its parameters and metrics.
- Threshold chosen by F1 or by cost (missed fraud vs false alert), with a separate threshold per client company.
- Replay mode: play the stored transactions in `step` order as if they were live.

## Next

- Retrain the model from the analysts' saved decisions (the feedback loop).
- Stronger models behind the same interface (`fit`, `predict_proba`, `save`, `load`).
- Alert reasons in more languages.

## Later

- Real-time streaming instead of batch scoring.
- A mobile app for analysts.
- Integration with real wallet APIs.
- Privacy and licensing review before using real customer data.

## Honest limits

- PaySim is synthetic and not Egyptian. Results on it do not prove the system works on real data.
- The system flags transactions for human review. It never blocks a payment by itself.
