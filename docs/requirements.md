# Shubha: requirements

Draft by the project manager. Review it as a team and edit anything that does not match what we build.

## 1. Purpose

Shubha helps a fraud analyst at a mobile-wallet company decide which transactions to review first. It scores each transaction with Naive Bayes plus explicit rules, ranks the alerts by risk, explains each alert in plain words, and records the analyst's decision.

The system flags transactions for human review. It never blocks a payment by itself.

## 2. Users

| User | What they need |
| --- | --- |
| Fraud analyst (main user) | See the riskiest transactions first, understand why each was flagged, record a decision, and see how changing the alert threshold changes the results |
| Team / maintainer | Rebuild the sample, load the database, train and save a model |

## 3. Data

PaySim (Kaggle `ealaxi/paysim1`): about 6.36 million simulated mobile-money transactions, 11 variables. The data is synthetic, so results show how the method behaves, not how it performs in a real company. The report must say this clearly and cite the PaySim paper.

## 4. Functional requirements

| ID | Requirement |
| --- | --- |
| FR1 | The system builds a training sample (all fraud rows plus about 100,000 legitimate rows) and a separate test set at the natural fraud rate, with no row in both |
| FR2 | The system stores transactions, accounts, transaction types, fraud labels and prediction logs in a relational database with at least 5 tables in third normal form |
| FR3 | The system trains a Naive Bayes model written from scratch and can save it to a file and load it again |
| FR4 | The system applies explicit rules (for example: TRANSFER or CASH_OUT that empties the sender's balance) and returns the reason for each rule that fired |
| FR5 | The system returns, for a transaction, a fraud probability, a verdict and a list of reasons |
| FR6 | Dashboard page (menu label Dashboard) on the real IEEE-CIS data: a sentence that states the finding, four key figures, the models compared (PR-AUC of never fraud, Naive Bayes and gradient boosting, with precision, recall and F1), and charts of the fraud rate by product, card, device, e-mail domain, hour, day and amount range with the overall rate as a reference line. Every number is read from one saved file (`data/processed/real_dashboard.json`, written by `python -m shubha.ai.real_dashboard`), not recomputed by the page, and each chart has a table with the same numbers. The PaySim performance numbers (precision, recall and F1 of nb-v3 on the held-out range) are no longer drawn in the console; they remain in the final report and in `experiments/runs.jsonl`. This requirement replaces the earlier PaySim Performance page (removed 2026-12-17) |
| FR7 | "Try the AI" page: a non-technical user enters a transaction and sees the verdict, the probability and the reasons |
| FR8 | Alert queue: transactions ranked by risk, each with its reasons |
| FR9 | The analyst can record a decision (fraud or legitimate) for an alert, and it is saved with the model version |
| FR10 | The analyst can change the alert threshold and see the alerts, true alarms, false alarms, missed fraud, precision, recall and F1 change: the "What-if threshold" card of the Dashboard (a plain form with a range input, working without JavaScript) picks one row of the saved threshold curve of the real data and draws the precision-recall chart with the chosen point. It replaces the earlier PaySim What-if page (removed 2026-12-17) |
| FR11 | Statistics page: distribution fit, confidence intervals and hypothesis test results with their interpretation |
| FR12 | About page: how the model works, its limits, and the fact that the data is synthetic. Shortened on 2026-12-17 to three paragraphs without numbers or a diagram |
| FR13 | Every prediction is logged with the model name and version |
| FR14 | Investigation page (a decision aid, opened from the case file): for one open alert it shows numbered evidence from the console range only (stored reasons, sender and receiver history, earlier alerts on the accounts, share of the balance that left, similar earlier transactions, the stored probability), a points tally and a suggestion (fraud, legitimate or needs a person) with a stated confidence. It writes nothing; the analyst decides in the queue. The points are design choices, not validated, and no accuracy is claimed |

FR8 to FR10 are the "triage" features. FR6, FR7, FR11 and FR12 are the four pages required by the course.

## 5. Non-functional requirements

| ID | Requirement |
| --- | --- |
| NFR1 | Python 3.12 or later; Flask for the web app; SQLite for the database |
| NFR2 | The repository runs from a clean machine by following the README (install, build the sample, load the database, start the app) |
| NFR3 | At least 10 automated tests (pytest) pass; the CI workflow runs them on every pull request |
| NFR4 | Scoring one transaction takes under one second on a normal laptop |
| NFR5 | Code is organized in modules, with docstrings and PEP 8 style |
| NFR6 | The model code can be swapped for another model without changing the web app (same methods: `fit`, `predict_proba`, `predict`, `save`, `load`; the API itself only needs an object with `score_transaction`, `model_name`, `model_version` and `threshold`, see `docs/traceability.md`) |
| NFR7 | No real personal data is used; account names in PaySim are anonymous |
| NFR8 | A Dockerfile that builds and runs the app is a bonus, not a requirement |

## 6. Use cases

| ID | Use case | Main flow |
| --- | --- | --- |
| UC1 | View dashboard | The analyst opens the dashboard and sees charts that are read from the database, and from the logged final test results |
| UC2 | Try the AI on a transaction | The user enters type, amount and balances; the system returns the verdict, probability and reasons, and logs the prediction |
| UC3 | Review alert queue | The analyst opens the queue, sees the highest-risk transactions first, and reads the reasons |
| UC4 | Record decision | From an alert, the analyst chooses fraud or legitimate; the system saves it with the model version |
| UC5 | Change alert threshold | The analyst moves the threshold; the system recomputes precision, recall, F1 and the alert count |
| UC6 | Read statistics | The analyst opens the statistics page and reads the tests and what they mean |
| UC7 | Read about the model | The user reads how the model works and what its limits are |
| UC8 | Build sample and load database | The maintainer runs the sampler and then the loader |
| UC9 | Train and save model | The maintainer trains Naive Bayes on the training sample and saves it |

The use-case diagram is in `docs/design.md`.

## 7. Constraints and scope

- Time: 8 weeks, with milestones on 1 Nov, 15 Nov, 29 Nov, 13 Dec and 20 Dec. Demo day is 21 Dec (moved from 23 Dec).
- Out of scope: deployment to a public server, paid cloud services, real customer data, GPU deep learning, real-time streaming.
- Added to the scope in week 4 (see `docs/extras.md`): training-data balancing and synthetic fraud (SMOTE), experiment tracking, F1 and cost-based thresholds, per-client thresholds, replay mode.
- Future work (see `ROADMAP.md`): retraining from analyst decisions, stronger models, alerts in more languages.

## 8. Acceptance: how we know we are done

- All FR1 to FR13 work in the final demo.
- At least 10 tests pass in the CI workflow.
- The README works on a clean machine.
- The Naive Bayes model beats both baselines ("never fraud" and rules only) on F1 on the natural-rate test set, or we report honestly why not.
- Every member can explain the code they wrote.
