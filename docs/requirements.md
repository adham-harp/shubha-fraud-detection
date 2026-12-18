# Shubha: requirements

Draft by the project manager. Review it as a team and edit anything that does not match what we build.

## 1. Purpose

Shubha helps a fraud analyst at a mobile-wallet company decide which transactions to review first. It scores each transaction with Naive Bayes plus explicit rules, ranks the alerts by risk, explains each alert in plain words, and records the analyst's decision.

The system flags transactions for human review. It never blocks a payment by itself.

## 2. Users

| User | What they need |
| --- | --- |
| Fraud analyst (main user) | See the riskiest transactions first, understand why each was flagged, record a decision, and see how changing the alert threshold changes the results |
| Team / maintainer | Generate the data, load the database, train and save a model |

## 3. Data

Shubha-Sim: a synthetic data set made by the project team and written down in [`sim_spec.md`](sim_spec.md) before any model was trained (600,000 mobile-wallet transactions, 22 columns, about 39% fraud, six transaction types, fraud with three separate mechanisms). The data is synthetic, so results show how well a model recovers the patterns written in the specification, not how it would perform at a real company. The report must say this clearly. The project uses no other data set.

## 4. Functional requirements

| ID | Requirement |
| --- | --- |
| FR1 | The system generates the data set (at least 500,000 rows) and builds a training sample (every row outside the test set) and a separate test set cut first (20%, stratified, seed 42), with no row in both; the test set is split by time into a console range and a held-out range |
| FR2 | The system stores transactions, accounts, transaction types, fraud labels and prediction logs in a relational database with at least 5 tables in third normal form |
| FR3 | The system trains a Naive Bayes model written from scratch and can save it to a file and load it again |
| FR4 | The system applies three explicit rules (`docs/sim_rules.md`: account-takeover signs, a reported new recipient, a burst of large amounts) and returns the reason for each rule that fired |
| FR5 | The system returns, for a transaction, a fraud probability, a verdict and a list of reasons |
| FR6 | Dashboard page (menu label Dashboard) on Shubha-Sim: a sentence that states the finding, key figures, the models compared (never fraud, rules only, Naive Bayes, with precision, recall and F1 on the held-out range, read from the final-test runs of `experiments/runs.jsonl`), and charts of the fraud rate by group (type, location, device, hour of the day) read from `statistics.json`. The page recomputes nothing and each chart has a table with the same numbers |
| FR7 | "Try the AI" page: a non-technical user enters a transaction and sees the verdict, the probability and the reasons |
| FR8 | Alert queue: transactions ranked by risk, each with its reasons |
| FR9 | The analyst can record a decision (fraud or legitimate) for an alert, and it is saved with the model version |
| FR10 | The analyst can change the alert threshold and see the alerts, true alarms, false alarms, missed fraud, precision, recall and F1 change: the "What-if threshold" card of the Dashboard (a plain form, working without JavaScript) picks one row of the validation threshold table that training logged. It explores and does not change the model |
| FR11 | Statistics page (menu label Evidence): intervals, hypothesis tests, association, correlation and logistic regression on the training sample, with their interpretation, plain-language findings and a forest plot of the odds ratios |
| FR12 | About page: how the model works, what not to trust, and that the data is synthetic. Three short paragraphs without numbers |
| FR13 | Every prediction is logged with the model name and version |
| FR14 | Investigation page (a decision aid, opened from the case file): for one open alert it shows numbered evidence from the console range only (stored reasons, sender and receiver history, earlier alerts on the accounts, similar earlier transactions, the stored probability), a points tally and a suggestion (fraud, legitimate or needs a person) with a stated confidence. It writes nothing; the analyst decides in the queue. The points are design choices, not validated, and no accuracy is claimed |

FR8 to FR10 are the "triage" features. FR6, FR7, FR11 and FR12 are the four pages required by the course.

## 5. Non-functional requirements

| ID | Requirement |
| --- | --- |
| FR15 | "Ask about this alert" chat on the case file and the investigation page: the analyst asks why an alert was flagged or whether it looks like fraud and gets a short answer built from templates over stored data (the stored reasons and probability, the transaction's own features, the history and the investigation points), every sentence citing an evidence number. It is not a language model, decides nothing, reads no fraud labels and stores nothing |
| NFR1 | Python 3.12 or later; Flask for the web app; SQLite for the database |
| NFR2 | The repository runs from a clean machine by following the README (install, build the sample, load the database, start the app) |
| NFR3 | At least 10 automated tests (pytest) pass; the CI workflow runs them on every pull request |
| NFR4 | Scoring one transaction takes under one second on a normal laptop |
| NFR5 | Code is organized in modules, with docstrings and PEP 8 style |
| NFR6 | The model code can be swapped for another model without changing the web app (same methods: `fit`, `predict_proba`, `predict`, `save`, `load`; the API itself only needs an object with `score_transaction`, `model_name`, `model_version` and `threshold`, see `docs/traceability.md`) |
| NFR7 | No real personal data is used; every account name in Shubha-Sim is generated |
| NFR8 | A Dockerfile that builds and runs the app is a bonus, not a requirement |

## 6. Use cases

| ID | Use case | Main flow |
| --- | --- | --- |
| UC1 | View dashboard | The analyst opens the dashboard and sees the finding, the models compared (from the logged final test results) and the fraud-rate charts (from the statistics file) |
| UC2 | Try the AI on a transaction | The user enters the type, the amount and the signs of the transaction (device, location, receiver and so on); the system returns the verdict, probability and reasons, and logs the prediction |
| UC3 | Review alert queue | The analyst opens the queue, sees the highest-risk transactions first, and reads the reasons |
| UC4 | Record decision | From an alert, the analyst chooses fraud or legitimate; the system saves it with the model version |
| UC5 | Change alert threshold | The analyst moves the what-if threshold; the page shows the precision, recall, F1 and alert count that the validation table logged for it |
| UC6 | Read statistics | The analyst opens the statistics page and reads the tests and what they mean |
| UC7 | Read about the model | The user reads how the model works and what its limits are |
| UC8 | Generate the data and load the database | The maintainer runs the generator, the preparation step and then the loader |
| UC9 | Train and save model | The maintainer trains Naive Bayes on the training sample and saves it with its threshold |

The use-case diagram is in `docs/design.md`.

## 7. Constraints and scope

- Time: 8 weeks, with milestones on 1 Nov, 15 Nov, 29 Nov, 13 Dec and 20 Dec. Demo day is 23 Dec.
- Out of scope: deployment to a public server, paid cloud services, real customer data, GPU deep learning, real-time streaming.
- Added to the scope in week 4 (see `src/shubha/tracking.py` and `src/shubha/replay.py`): experiment tracking and replay mode. Training-data balancing and the F1, cost-based and per-client thresholds were also added then and were removed on 2026-12-18, when the data set itself became balanced and the threshold rule became the single validation rule of `train.py`.
- Future work (see `ROADMAP.md`): retraining from analyst decisions, stronger models, alerts in more languages.

## 8. Acceptance: how we know we are done

- All FR1 to FR15 work in the final demo.
- At least 10 tests pass in the CI workflow.
- The README works on a clean machine.
- The Naive Bayes model beats both baselines ("never fraud" and rules only) on F1 on the held-out range, or we report honestly why not.
- Every member can explain the code they wrote.
