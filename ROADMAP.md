# Shubha roadmap

Shubha is a fraud-triage tool for mobile-wallet operators: it scores each transaction, explains the alert in plain words, and stores the analyst's decision. All data is Shubha-Sim, a synthetic data set made by the project team (`docs/sim_spec.md`).

## Done (course project, Fall 2026)

- Scoring API (`POST /score`, `POST /decisions`) with Naive Bayes written from scratch, three rules and plain-words reasons.
- Analyst console: review, alert queue and case file, dashboard, statistics, try-it form, about page.
- Threshold chosen on a validation split of the training data; one look at the held-out range per model.
- Experiment log (`experiments/runs.jsonl`), replay of stored transactions in `step` order, Docker demo with invented data.

## Left

- Learning loop: retrain the model from the analysts' saved decisions.
- A bigger model behind the same interface (`fit`, `predict_proba`, `save`, `load`) when Naive Bayes is not enough.
- Real data, later: a privacy and licensing review first, then a new data adapter and a new evaluation. Results on Shubha-Sim do not carry over.

## Honest limits

- Shubha-Sim is invented by the team, with about 39% fraud. Precision here is higher than a real operator would see, and the probabilities are not calibrated for a rarer fraud rate.
- The system flags transactions for human review. It never blocks a payment by itself.
