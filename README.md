# Shubha — Mobile-Wallet Fraud Detection

Integrated Mega Project, Fall 2026 — School of Computing and Data Science, Badya University.
Courses: CS 312 Programming with Python, AI 306 Probability and Statistics for Data Science, CO 208 Introduction to AI.

Shubha screens mobile-money transactions and flags suspicious ones, with the reasons behind each flag. It combines a Naive Bayes classifier (implemented from scratch) with logic-based rules, and is evaluated against a "never fraud" baseline using precision, recall and F1. It is built for a fraud analyst: it ranks alerts by risk, explains each one, and records the analyst's decision. It flags transactions for human review and never blocks a payment by itself.

**Main result (real data).** On real data (IEEE-CIS, one payment processor, split by time) a gradient boosting model written from scratch reaches a test PR-AUC of 0.5355 and a ROC-AUC of 0.9050; at a threshold chosen on validation data it finds 49.08% of the fraud with 54.54% precision. Naive Bayes on the same data reaches a PR-AUC of 0.1286 and "never fraud" 0.0348. The running system (API and analyst console) is demonstrated on PaySim, a synthetic data set, with Naive Bayes; the gradient boosting model is evaluated offline on the real data (see [`docs/real_data.md`](docs/real_data.md) for the method and the limits).

## Team

| Member | ID | Lead role |
| --- | --- | --- |
| Adham Mohamed | 2400517 | Project manager + Quality and documentation lead |
| Fathy Ahmed | 2400740 | Data and statistics lead |
| Nasr Yousef | 2400825 | AI lead |
| Abdelrahman Ahmed | 2400736 | Database and web lead |

Supervisors: Dr. Ghada Khoriba (CO 208), Dr. Amal Foad (AI 306), Dr. Abdulla Mamdouh (CS 312).

## Project documents

| Document | What it is |
| --- | --- |
| [Requirements](docs/requirements.md) | What the system must do: functional and non-functional requirements, use cases |
| [Design diagrams](docs/design.md) | Use-case diagram and class diagram |
| [ER diagram](docs/er_diagram.mmd) and [3NF explanation](docs/3nf_explanation.md) | The 5 database tables and why they are in third normal form |
| [Fraud rules](docs/rules.md) | The 3 explainable rules and their numbers on the train pool |
| [Features](docs/features.md) | The 4 categorical features of the first feature set (the 3-feature set of the kept model `nb_v3` is in [`docs/feature_search.md`](docs/feature_search.md)) |
| [Statistics](docs/statistics.md) | Hypothesis tests, effect sizes, distribution fit, correlation and logistic regression (notebook: [`notebooks/02_statistics.ipynb`](notebooks/02_statistics.ipynb); generated tables: [`docs/statistics_tables.md`](docs/statistics_tables.md)) |
| [Model results](docs/results.md) | Never-fraud vs rules vs Naive Bayes on the held-out test set |
| [Test-set split](docs/data_split.md) | Which test rows the console shows (steps 1 to 250) and which are kept for the final evaluation (steps 251 to 743) |
| [Extra modules](docs/extras.md) | Balancing, SMOTE, experiment tracking, thresholds, replay |
| [Real data check](docs/real_data.md) | The second dataset (IEEE-CIS): gradient boosting from scratch, time split, how to run it on your own computer; first run result: test PR-AUC 0.5283 against 0.1286 for Naive Bayes |
| [Roadmap](ROADMAP.md) | What we build now and what comes next |
| [Contributing guide](CONTRIBUTING.md) | Git workflow, pull requests and code review rules |
| [Data dictionary](data/README.md) | The 11 PaySim variables and the data source |
| [Progress log](docs/progress_log.md) | Weekly progress |
| [AI-use statement](docs/ai_use_statement.md) | Which AI tools we used and how we checked the output |
| [Final report](docs/final_report.md) | The final report (course Appendix D structure); build the PDF with the commands in the "Final report" section below |
| [Traceability](docs/traceability.md) and [number audit](docs/number_audit.md) | Requirement to code to test table; where every number of the report comes from |
| [Testing](docs/testing.md) | The three test levels and the review agents |

## Data

PaySim synthetic mobile-money dataset (Kaggle: `ealaxi/paysim1`). Place the downloaded CSV in `data/raw/` (not committed). See [`data/README.md`](data/README.md) for the data dictionary. The data is simulated and not Egyptian, so results show how the method behaves, not how it would perform in a real company.

Reference: E. A. Lopez-Rojas, A. Elmir and S. Axelsson, "PaySim: A financial mobile money simulator for fraud detection", 28th European Modeling and Simulation Symposium (EMSS), 2016.

## Requirements

Python 3.12 or later (the tests pass on 3.12, 3.13 and 3.14). (`requirements.txt` is the development set; the Docker image installs only `requirements-runtime.txt`, see "Docker".)

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Running

Run these steps in order from the project root.

1. Download PaySim from https://www.kaggle.com/datasets/ealaxi/paysim1 and put the CSV in `data/raw/`.
2. Clean the data (written by the data lead):
   ```bash
   python -m shubha.cleaning
   ```
3. Build the training sample and the held-out test set:
   ```bash
   python -m shubha.sampling --input data/processed/clean.csv --out data/processed
   ```
4. Train the Naive Bayes model. The balancing strategy and the threshold are chosen on a validation split of the training sample only, every run is logged to `experiments/runs.jsonl`, and an existing model file is never overwritten (give a new `--out`; `--version` is required, so a model never gets a version by accident):
   ```bash
   python -m shubha.ai.train --train data/processed/train_sample.csv --out models/nb_v4.json --version nb-v4
   ```
   `--features v2` trains on the three features `type`, `amount_band`, `orig_state` (`features_v2.py`); without it the four original features are used. `models/nb_v3.json`, the only model kept in the repository, was made with `--features v2` (see `docs/experiments.md` and `docs/feature_search.md`). nb-v1 and nb-v2 used the four original features; they were retired from the repository on 2026-12-11 and can be recovered from git history (commit a441247, or `git log --all -- models/nb_v1.json`). Each model file records its own feature set, and every scorer reads it from the file.
   Then open `notebooks/03_model_results.ipynb` to compare never-fraud, the rules and Naive Bayes on the held-out test set. The results are explained in `docs/results.md`. Do not run that notebook from the top again: its scoring cell covers the whole test set, including the held-out range, and refuses to run unless `SHUBHA_ALLOW_TEST_SCORING=1` is set. Its last section only reads the logged `final-test-*` runs and shows nb-v1, nb-v2 and nb-v3 side by side.
5. Create and load the database:
   ```bash
   python -m shubha.db.load --input data/processed/train_sample.csv --db data/shubha.db
   ```
   The loader only creates a new database. If `data/shubha.db` already exists it stops and changes nothing, so stored predictions and analyst decisions are never lost by accident. To delete the database and load it again, add `--rebuild` (this also deletes `predictions_log` and every analyst decision).
6. Run the automated tests:
   ```bash
   pytest
   ```

7. Start the scoring API (Windows PowerShell). Steps 4 and 5 must have run first:
   ```powershell
   $env:SHUBHA_MODEL="models/nb_v3.json"; $env:SHUBHA_DB="data/shubha.db"; $env:SHUBHA_API_KEY="choose-a-long-secret-here"
   flask --app shubha.web.wsgi run
   ```
   The API checks these settings before it starts and stops with a clear message if the API key is missing or shorter than 16 characters, the threshold is not a number from 0 to 1, the model file is missing, or the database file does not exist (it never creates an empty database). It serves `GET /health` and `POST /score`. `POST /score` needs the header `Authorization: Bearer <SHUBHA_API_KEY>`; `GET /health` does not. Every authorised `POST /score` call writes one row to the `predictions_log` table. The analyst console (alert queue and decisions) is a separate app, see "Analyst console" below.

The statistical analysis is in `notebooks/02_statistics.ipynb` and is explained in [`docs/statistics.md`](docs/statistics.md). Its calculations use the tested functions in `src/shubha/stats.py`. To re-run a notebook from the command line (`nbclient` and `ipykernel` are in `requirements.txt`):
```bash
python -c "import nbformat; from nbclient import NotebookClient; nb = nbformat.read('notebooks/02_statistics.ipynb', 4); NotebookClient(nb, timeout=1800, resources={'metadata': {'path': 'notebooks'}}).execute(); nbformat.write(nb, 'notebooks/02_statistics.ipynb')"
```

## Console data

The analyst console shows real transactions from the console range only (steps 1 to 250 of the natural-rate test set, see [`docs/data_split.md`](docs/data_split.md)). The held-out range (steps 251 to 743) is never copied, loaded or scored here. Three commands, from the project root, after the sampling step above:

```bash
python -m shubha.console_range --out data/processed/console_range.csv
python -m shubha.db.load --input data/processed/console_range.csv --db data/console.db
python -m shubha.replay_score --db data/console.db --api-url http://127.0.0.1:5000 --model-version nb-v3 --steps 1-24
```

1. `shubha.console_range` reads `data/processed/test_natural.csv`, keeps only steps 1 to 250 and writes a new CSV. It refuses an input named `train_sample.csv` or `clean.csv` (also through a link), an existing output file and an output folder that does not exist, and a bad output never gets the final file name.
2. `data/console.db` is a separate database from `data/shubha.db` (the training sample): the transaction ids differ, so never point one tool at the other file. The loader only creates a new database. `--rebuild` deletes the whole file, including `predictions_log` and every analyst decision stored in it, so do not use it on a console database that analysts have already worked on.
3. `shubha.replay_score` sends each stored transaction to `POST /score` with its `transaction_id`, so every prediction is saved linked to its row. Start the API first, with `SHUBHA_DB` set to the same `data/console.db`, and with `SHUBHA_API_KEY` set in both terminals (the tool reads the key only from that variable and never prints it). `--model-version` must be the version the API runs; rows that already have a prediction of that version are skipped, so a stopped run can simply be started again. Run one copy at a time: nothing in the database stops two parallel runs from logging the same transaction twice. The tool does not use a proxy, does not follow redirects, and refuses plain `http` to a non-local host unless you add `--allow-remote`. `--pace SECONDS` (0 to 5, default 0) waits that long after each scored transaction, for a live demo (see "Live demo" below); any other value is refused. At the end it prints how many rows were scored, how many alerts (`FRAUD`) it raised and how many fraud labels the scored rows hold; with very few fraud labels, the threshold-slider numbers from that slice are unreliable.

Limits to keep in mind when you read the console: PaySim is synthetic, its fraud almost always empties the sender's account, and the probabilities are inflated because the model was trained on a sample with 6.2% fraud.

## Error analysis

An offline script looks at where the model and the rules go wrong, on the validation split of the training sample only (never the test set, never the held-out range):

```bash
python -m shubha.ai.error_analysis --train data/processed/train_sample.csv --out docs/error_analysis_tables.md --features v2
```

It reproduces the training validation split (stratified 80/20, seed 42), picks the strategy and threshold on that split as `shubha.ai.train` does, and writes markdown tables only: the confusion matrix, errors and precision / recall / F1 (with Wilson intervals) per transaction type, amount band, sender-account state and rule, the cases where the model and the rules disagree, and the plain-words reasons shown on the false positives. It never writes a row, an amount or an account name, refuses a file named `test_natural`, `console_range` or `clean`, and never overwrites `--out`. PaySim has no demographic attributes, so only these slices can be checked, not fairness across people.

## Analyst console

The first analyst pages: log in, see the open alerts of one model version ranked by probability with their reasons, and record "fraud" or "legitimate". It is a separate Flask app (`src/shubha/console/`): it reads the database read-only and saves a decision only by calling the API's `POST /decisions` with the API key, which stays on the server and never reaches the browser. Start the scoring API first (see "Web API" below) on the console database, score some rows (see "Console data"), then, from the project root in Windows PowerShell:

```powershell
$env:SHUBHA_DB="data/console.db"; $env:SHUBHA_API_KEY="the-same-key-as-the-api"
$env:SHUBHA_CONSOLE_SECRET="a-different-random-text-of-32-or-more-characters"; $env:SHUBHA_CONSOLE_PASSWORD="the-analysts-shared-password"
$env:SHUBHA_CONSOLE_INSECURE_COOKIE="1"   # only for http on this computer; leave it unset behind https
flask --app shubha.console.wsgi run --port 5001
```

Open `http://127.0.0.1:5001`. After the login you land on the **Review** page (`/review`, see below). The console used to have an Overview page, removed on 2026-12-17 as a product decision; its How it works page was shortened to a three-paragraph **About** page. What the Overview showed is still computed (by `console/overview.py`) for the other pages: a thin strip of the last 60 scored transactions of the page's `?version=` (else of the newest version) sits in the sidebar of every page, and the counts feed Review and Performance. They read only `predictions_log` and `transactions`, only steps 1 to 250, and never the labels; the counts are cached for 3 seconds, and strip, sparkline and counts all use the latest prediction of each transaction. `static/live.js` asks `GET /live.json` every 4 seconds while the Alerts page is open (paused while the tab is hidden; a failed poll backs off to 8, 16 and at most 30 seconds and keeps trying; a refusal or an ended login stops it with a fixed sentence) and offers a link when new alerts arrive. The offline tool `python -m shubha.export_decisions --db ... --model-version ... --out ...` writes the analyst decisions of one model version to a new CSV (`transaction_id,decision`; it opens the database read-only, never overwrites a file and never reads the label table). Those decisions are made on rows of the test split (the console range, steps 1 to 250 of `test_natural`): if they are used for training, those rows are no longer unseen, so use a fresh split or keep them out of any later final evaluation (the tool prints this note, and `docs/data_split.md` has the rule). The Alerts page also works before anything is scored: it waits, and reloads itself once the first rows arrive. The **Review** page (`/review`, first item of the sidebar) shows one open alert at a time in the order of the queue (highest probability first): the amount, the probability with its note, a drain strip that shows how much of the sender's balance left, the receiver balances, the reasons and a link to the case file. The keys F (confirm fraud), L (mark legitimate), S (skip) and O (case file) click the visible buttons, so everything also works without the script (`static/review.js`, which does not poll and sends nothing itself). The position is part of the address (`/review?version=...&i=N`, 0-based; a bad or missing value means 0, a position past the end wraps to the first alert); the server keeps no state. A decision uses the same code as the queue (CSRF check, validation, the API's `POST /decisions`, fixed messages) and returns to `/review` with a checked position; no address from the request is ever followed. The sidebar groups the pages: Work (Review, Alerts), Analysis (Performance, What-if, Real data, Evidence), Try (Try it); below 56rem it becomes a top bar with a menu (a `details` element, no script). The page headings stay as they were (Alert queue, Dashboard, Threshold explorer, Statistics, Try the AI); the browser tab title starts with the menu label (for example "Alerts - Shubha console"). The fonts (Schibsted Grotesk and Figtree, SIL Open Font License, texts next to them) are served from `static/fonts`; there is no external request. The console refuses to start with a missing or weak setting (key 16+, secret 32+, password 12+ characters, all three different, an existing database that has the tables it needs); it never creates a database. It also refuses an `http` API address that is not on this computer unless `SHUBHA_CONSOLE_ALLOW_REMOTE_API=1`. Do not use it with an API started with `SHUBHA_ALLOW_NO_AUTH=1`: decisions would still be saved, but so could anyone who reaches that API. If the API is not running, the console still shows the queue and says that a decision could not be saved.

What the queue shows: each alert is a card with the type and amount, the fraud probability as a percentage with a thin bar (values are almost all near 100% on PaySim, so it is not drawn as a gauge), sender and receiver with their balances before and after, the reasons in separate lists (a `Rule:` reason and a `Model:` reason have different markers; the text keeps its prefix), the two decision buttons and an "Open case file" link. `?sort=new` shows the newest prediction first instead of the highest probability (any other `sort` value, or two of them, gives the default order). While you read, a "N new alerts" link appears when the scoring goes on. Predictions with verdict `FRAUD` that have no decision yet, linked to a stored transaction (predictions typed by hand have none and are not queued), the newest prediction of each transaction only, for the model version of the latest prediction in the log (or `?version=`), highest probability first, the first 50 and the total. The queue and the decision buttons never read the fraud labels, so the analyst decides without the answer key.

The **case file** (`/alerts/<prediction_id>?version=`) opens from a card: the whole transaction, the reasons, the balances before and after as a pair of bars for each side, and the **history of the receiver** and of the sender. Each of the two accounts is shown in both roles ("As receiver" and "As sender": how many other transactions it has in the database, the total, the first and last step, and the 10 latest with their own verdict). It leads with the receiver because in PaySim most sending accounts appear once, while receiving accounts repeat much more often (the measurements are in `docs/number_audit.md`). The sentence "This account has no other transactions in the data." is printed only when an account has none in either role; if only one role is empty the page says which ("No other transactions as sender."). It opens only for an open alert of the model version in the address (decided, typed, held-out, other-version or superseded predictions get the same fixed 404 page), counts only steps 1 to 250, reads no labels, and has the same decision form as the card.

The **Threshold** page (`/threshold`) and the fraud-rate chart of the **Dashboard** (below) are the only places where the console reads the labels, and only counts of them (`metrics.py`, a separate read-only connection that may read just `fraud_labels.transaction_id` and `is_fraud`). A slider (0.00 to 1.00, steps of 0.01) shows, for the scored transactions of one model version, how many alerts a threshold gives, how many are real fraud, how many fraud cases are missed, precision, recall, F1 and (with at least 24 steps of data) alerts per day, plus the same numbers for five common thresholds and for the verdicts the API stored. The server does the counting; the only script of that page is `static/slider.js`, which sends the form when the slider is released (the only other script of the console is `static/live.js`, on the Alerts page). This slice is part of the test set and the model's own threshold was chosen on the training validation split, so the page is for exploring, not for choosing a new threshold; per-client and cost-based thresholds are not covered. Because the queue shows every alert's probability, comparing two neighbouring thresholds can reveal the true label of single alerts, so an analyst who has looked at this page no longer decides blind: decisions made after viewing it must not be used as independent training labels.

The **Dashboard** page (`/dashboard`, FR6, menu label Performance) is an analysis page: a sentence at the top states the finding (scored, alerts, decided, confirmed, and the logged held-out precision and recall), then five panels, each drawn on the server as inline SVG with a table of the same numbers and an aria label. (a) The workload funnel: transactions scored, alerts, alerts decided by an analyst and decisions that confirmed fraud, with the share of the step before (these are analyst decisions, never labels). (b) Precision, recall and F1 of "never fraud", "rules only" and nb-v3 on the held-out range as grouped horizontal bars, read from the `final-test-nb-v3` runs in `experiments/runs.jsonl` (set another file with the optional `SHUBHA_RUNS_LOG`; a missing or damaged file only gives an explanation on the page, it does not stop the console). That chart is not recomputed: the page shows the date of the logged run and repeats the limits (synthetic data, the held-out range was scored three times, precision 100% on synthetic data does not mean the system is perfect). "Never fraud" is not logged, so it is derived from the logged fraud count, and its precision is shown as n/a. (c) Scored transactions and alerts per step of the console range as two aligned bar charts (one prediction per transaction; joined to `transactions`, steps 1 to 250 only, cached for 3 seconds like the other shared counts; no labels). (d) Fraud rate by transaction type with 95% Wilson intervals as a dot-and-whisker chart; this chart uses label counts (`metrics.type_counts`), so the page says that decisions made after reading it are not independent of the labels. (e) A histogram of the logged fraud probabilities of that version (20 bins; counted in SQL through the connection that cannot read the labels; a transaction scored twice counts once, damaged probability cells are left out), with the sentence that on PaySim the model is almost binary when the counts say so. A tab strip "Performance / What-if threshold" links the dashboard and the threshold page (it is a plain group, not a navigation landmark). On a narrow screen a chart keeps its readable text and scrolls sideways; its table has every number.

The **Statistics** page (`/statistics`, menu label Evidence) now opens with "What the data says": four plain-language cards (fraud amounts larger and by how much, the emptied sender account, the size of the correlation, whether the straight-line assumption holds) and a forest plot of the odds ratios with their 95% intervals on a logarithmic axis. Both are built only from the saved `statistics.json`; a value that is missing or not finite is shown as n/a and gets no mark. All existing tables and texts follow below it.

The **Try the AI** page (`/try`) is for learning how the model behaves, not for real cases. A plain-words form (transaction type, amount, the sender's balance before, the receiver's balance before) is sent to the API's `POST /score` with fixed placeholder values for the step and the account names; the sender's balance after is worked out as `max(before - amount, 0)`. The receiver's balance is asked for because one screening rule reads it; the model does not use it. The page sends no `transaction_id`, so the API logs the check with `transaction_id` NULL: it is never queued and never counted on the threshold page (it is still a row in `predictions_log`, and as the newest prediction it can decide which model version the queue shows by default). Numbers must be plain digits (up to 2 decimals, at most 10,000,000,000); anything else gets a fixed sentence and nothing is sent. The result (verdict, probability with the "inflated" note, the reasons in plain sentences, the model version) is kept in the signed session for one page view, so a refresh never sends the form again. Two links, `?example=normal` and `?example=emptying`, only fill the form in. Every problem with the API (wrong key, rejected input, failure, no answer, unusable answer) shows one fixed sentence, never the API's own text. The limits (what not to trust: synthetic PaySim data, inflated probabilities, fraud that almost always empties the sender) are in the "Limits" part of this README.

The **Statistics** page (`/statistics`, FR11) shows the distribution fit of the amounts, confidence intervals (Wilson intervals by type, the interval of the amount difference, the correlation and the odds ratios), the three tests (Welch and Mann-Whitney on the amounts, chi-square on the type) with the assumptions checked, a correlation of the amount with the fraud flag and a logistic regression, each with a plain-words reading, and the limits (rows are not independent, synthetic data, huge samples, quasi-separation). The page computes nothing: it reads a file that one command writes from the full cleaned data, and it shows "Not generated yet" with that command until the file exists. From the project root (needs `data/processed/clean.csv` from the cleaning step and a few minutes; it reads only five columns with compact types):

```powershell
python -m shubha.stats_report --input data/processed/clean.csv --out src/shubha/console/data/statistics.json --markdown docs/statistics_tables.md
python -m shubha.stats_report --input data/processed/clean.csv --out src/shubha/console/data/statistics.json --markdown docs/statistics_tables.md --check   # recompute; exit 1 if a stored number differs
```

The file holds only aggregates plus a `meta` block (input file name, row count, sha256 of the input, date, git commit, versions). Writing to the shipped path needs an input of at least 1,000,000 rows (`--allow-small` is for test runs only), and the tool refuses `train_sample.csv`, `test_natural.csv` and `console_range.csv`. The method and the limits are in [`docs/statistics.md`](docs/statistics.md), Section 5. Do not commit a `statistics.json` made from a small or synthetic file.

Limits: one shared password and no analyst name (the API stores no analyst identity yet); a wrong password waits one second, but there is no rate limit and no lock-out, so parallel guesses are not slowed; a session ends 8 hours after the last page request and is a signed cookie (logging out removes the cookie in that browser, it cannot cancel a copy); a model version with a space or other unusual character in its name is skipped when the console picks the default version and cannot be opened with `?version=` (use names like `nb-v4`); a typed prediction of another model version becomes the default queue, so use `?version=` (there is no version picker); there is no HTTPS in the app, put a reverse proxy in front of it. PaySim is synthetic, its fraud almost always empties the sender's account, and the probabilities are inflated because the model was trained on a sample with 6.2% fraud. The threshold page counts only steps 1 to 250 (the console range), whatever the database holds.


## Web API (scoring)

A small Flask API. Other programs (the analyst pages) send one transaction as JSON to `POST /score` and receive a `prediction_id`, a fraud probability, a verdict (`FRAUD` / `NOT_FRAUD`), short reasons and the model version. Every successful answer is also saved in the `predictions_log` table (the `prediction_id` is that row's id), so the analyst's later decision can be stored next to it with `POST /decisions`.

The API does not import the model itself: `create_app(db_path, model)` receives it. `src/shubha/web/scorer.py` wraps Nasr's `NaiveBayes` and the rules into the one method the API needs.

### Requirements

Flask and pytest are already in `requirements.txt`:

```bash
pip install -r requirements.txt
pip install -e .
```

### Configuration (environment variables)

| Variable | Meaning |
| --- | --- |
| `SHUBHA_DB` | SQLite file, built by the loader (`python -m shubha.db.load ...`). Default `data/shubha.db`. Never commit it. |
| `SHUBHA_MODEL` | Path of the trained Naive Bayes JSON file (written by `NaiveBayes.save`). Required. |
| `SHUBHA_THRESHOLD` | Optional override of the threshold saved in the model file, a number from 0 to 1. `nb_v3.json` saves 0.9, so the variable can stay unset; an older model file without a saved threshold needs it. |
| `SHUBHA_API_KEY` | Required secret for `POST /score` (at least 16 characters, no spaces). Callers send it as `Authorization: Bearer <key>`; a missing or wrong key gets `401 {"error": "Unauthorized"}` and nothing is scored or saved. `GET /health` needs no key. Keep it out of git. For local development only, `SHUBHA_ALLOW_NO_AUTH=1` starts the API without a key (a key, if set, always wins). |
| `SHUBHA_TRUE_PRIOR` | Optional fraud rate (strictly between 0 and 1) for the prior correction of probabilities, e.g. `0.0012907`. Alerts do not change. See `docs/experiments.md`. |

### Start the API

Linux / macOS:

```bash
export SHUBHA_DB=data/shubha.db
export SHUBHA_MODEL=models/nb_v3.json
export SHUBHA_API_KEY=choose-a-long-secret-here
flask --app shubha.web.wsgi run
```

Windows PowerShell:

```powershell
$env:SHUBHA_DB="data/shubha.db"
$env:SHUBHA_MODEL="models/nb_v3.json"
$env:SHUBHA_API_KEY="choose-a-long-secret-here"
flask --app shubha.web.wsgi run
```

If `SHUBHA_MODEL` or `SHUBHA_API_KEY` is missing, or the model has no saved threshold and `SHUBHA_THRESHOLD` is not set, the app stops and says which one.

Limits of this protection: it is one shared key, sent over plain HTTP by the development server, so use it behind HTTPS and do not treat it as per-user login. There is no rate limit.

### Linking a prediction to a stored transaction

`POST /score` also accepts one optional field, `transaction_id` (a whole number, 1 or more): the id of a transaction already loaded in the `transactions` table, for example one the analyst opened from the replay. The API checks that the request describes exactly that stored transaction (same step, type, accounts and amounts) and then saves the prediction with that id in `predictions_log.transaction_id`, so the analyst's later decision belongs to a real transaction and can be joined to its `fraud_labels` row. The model never sees this field, and the answer has the same five keys as any other score.

| Situation | Answer |
| --- | --- |
| No `transaction_id` (a transaction typed in by the analyst) | 200, saved with `transaction_id` empty (NULL), as before |
| `transaction_id` exists and the request matches it | 200, saved with the id |
| `transaction_id` is not a whole number of 1 or more | 400 |
| `transaction_id` does not exist in `transactions` | 404, nothing saved |
| `transaction_id` exists but the request describes a different transaction | 400, nothing saved |

If a stored transaction is deleted later, the prediction stays and its `transaction_id` becomes NULL (`ON DELETE SET NULL`).

### Example request

```bash
curl -X POST http://127.0.0.1:5000/score \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $SHUBHA_API_KEY" \
  -d '{"step": 1, "type": "TRANSFER", "amount": 181, "nameOrig": "C1305486145",
       "oldbalanceOrg": 181, "newbalanceOrig": 0, "nameDest": "C553264065",
       "oldbalanceDest": 0, "newbalanceDest": 0}'
```

Successful answer (HTTP 200; the numbers depend on the trained model):

```json
{"prediction_id": 17, "probability": 0.9998, "verdict": "FRAUD",
 "reasons": ["Rule: The sender moved 99% to 100% of their balance in a transfer or cash-out.",
             "Model: The sender sent exactly their whole balance, emptying the account. This value is about 97,541 times more common among fraud than among legitimate transactions.",
             "Model: The transaction is a TRANSFER to another account. This value is about 5.9 times more common among fraud than among legitimate transactions."],
 "model_version": "nb-v3"}
```

Reasons are labelled by source: `Rule:` for each rule that fired, then `Model:` for the feature values that raised the Naive Bayes score most (only when the model flags the transaction, so every alert has at least one reason).

Invalid request (HTTP 400), for example `"type": "GIFT"`:

```json
{"error": "Field 'type' must be one of: CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER."}
```

HTTP 500 means a problem on the server side (the model failed or the database could not be written); nothing is saved in that case.

### Recording the analyst's decision

After the analyst has looked at an alert, the page sends the decision to `POST /decisions`, using the `prediction_id` that `POST /score` returned. It needs the same `Authorization: Bearer <key>` header as `/score`, and the key is checked before the body is read. Each prediction can get one decision; it is stored in `predictions_log` (`analyst_decision`, `reviewed_at`) and never changed afterwards.

```bash
curl -X POST http://127.0.0.1:5000/decisions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $SHUBHA_API_KEY" \
  -d '{"prediction_id": 17, "decision": "fraud"}'
```

The body has exactly two fields: `prediction_id` (a whole number, 1 or more) and `decision` (exactly `"fraud"` or `"legitimate"`, in lower case). Successful answer (HTTP 200); `reviewed_at` is the UTC time of the decision, in the same `YYYY-MM-DD HH:MM:SS` format as `created_at`:

```json
{"prediction_id": 17, "decision": "fraud", "reviewed_at": "2026-12-06 10:15:30", "model_version": "nb-v3"}
```

| Situation | Answer |
| --- | --- |
| Decision saved | 200 with `prediction_id`, `decision`, `reviewed_at`, `model_version` |
| Body is not valid JSON, not an object, a field is missing, an extra field is sent, or a value is wrong | 400 with a short sentence saying what is wrong (naming the field when one is at fault); nothing saved |
| Missing or wrong API key | 401 `{"error": "Unauthorized"}` with `WWW-Authenticate: Bearer`; nothing saved |
| No prediction has this `prediction_id` | 404; nothing saved |
| The prediction already has a decision | 409; the stored decision and time are unchanged |
| The database could not be written | 500 `{"error": "The decision could not be saved."}`; no internal details |

A decision on a prediction that was linked to a stored transaction (see above) can be joined to that transaction's label: `predictions_log.transaction_id = fraud_labels.transaction_id`.

### Tests

```bash
pytest tests/test_web.py tests/test_web_scorer.py
```

To check a running API end to end, start it and run `python -m shubha.web.smoke --url http://127.0.0.1:5000 --db data/shubha.db` with the same `SHUBHA_API_KEY`. It prints PASS or FAIL for each scenario. [`docs/testing.md`](docs/testing.md) lists every scenario, how to test by hand and how each task is reviewed.

## Docker

A reproducible local demo of the whole stack (API, scoring, analyst console) in containers. Needs Docker with the Compose plugin (`docker compose version`). Nothing from your Python installation or your `data/` folder is used: the image is built from `Dockerfile`, installs the exact versions in `requirements-runtime.txt` + `constraints.txt` (the runtime packages only: no pytest, notebooks or plotting libraries), installs `shubha` as a normal package (not editable), contains `models/nb_v3.json` and `experiments/runs.jsonl`, and makes its own DEMO data while it is built.

**Local demo only.** The demo data is invented (`python -m shubha.demo_data`, 5,000 rows, steps 1 to 250, seed 7): it has the same columns as PaySim but is NOT PaySim, its fraud is a made-up 3% of the rows, and nothing shown by the demo console may be quoted as a result of this project. The console shows the banner "DEMO DATA - not PaySim" on every page. There is no HTTPS, the console has one shared password, and the login cookie is allowed over plain http (`SHUBHA_CONSOLE_INSECURE_COOKIE=1`, local use only). Do not put this on a server.

### Start (Linux, macOS, Windows PowerShell: the Docker commands are the same)

1. Make the settings file and put three different random secrets into it:
   ```bash
   cp .env.example .env            # PowerShell: Copy-Item .env.example .env
   ```
   Open `.env` and replace the three `REPLACE_ME` values (`SHUBHA_API_KEY` 16+ characters, `SHUBHA_CONSOLE_SECRET` 32+, `SHUBHA_CONSOLE_PASSWORD` 12+, all different; `.env.example` shows ways to make them). The placeholders are too short on purpose: nothing starts until you replace them. `.env` is ignored by git and by the image build.
2. Build the image (the first build downloads the base image and the packages):
   ```bash
   docker compose build
   ```
3. Build the database once, in the named volume `shubha_db`, from the DEMO data inside the image. It refuses to run again on an existing database, so analyst decisions are never overwritten:
   ```bash
   docker compose run --rm build-db
   ```
4. Start the API, score the first 100 steps through it and start the console, and wait until everything is healthy:
   ```bash
   docker compose up --wait
   ```
5. Open http://127.0.0.1:5001 and log in with the value of `SHUBHA_CONSOLE_PASSWORD` from your `.env`. The API answers on http://127.0.0.1:5000 (`GET /health` needs no key; `POST /score` needs `Authorization: Bearer <SHUBHA_API_KEY>`). Logs: `docker compose logs -f api console`; what the scorer did: `docker compose logs scorer`.

Running `docker compose up --wait` again keeps the database and the decisions; the scorer skips rows that already have a prediction.

### Live demo (optional)

To watch the console fill while rows are being scored, start the stack as above, open the Alerts page (`/queue`) in a browser and watch the sidebar strip, and then, in a second terminal:

```bash
docker compose run --rm scorer-live
```

`scorer-live` is the same read-only scorer as `scorer`, but it scores steps 101 to 250 and waits 0.2 seconds after each row (`--pace 0.2`). It belongs to the compose profile `live`, so the plain `docker compose up --wait` and `docker compose config` never include it. The Alerts page shows a "N new alerts" link. Without Docker, the same thing in a second terminal (the API must run on the same database, `SHUBHA_API_KEY` set):

```bash
python -m shubha.replay_score --db data/console.db --api-url http://127.0.0.1:5000 --model-version nb-v3 --steps 101-250 --pace 0.2
```

Stop it with Ctrl+C; run it again later and it skips the rows that already have a prediction.

On the real console database, steps 101 to 250 hold a very large number of rows, so at 0.2 seconds per row this run takes hours. For a demo, limit it (for example `--steps 101-110`) or stop it when you have seen enough.

### Stop and clean up

```bash
docker compose down        # stops and removes the containers; the database volume (and every decision) stays
docker compose down -v     # also deletes the database volume: the next start needs `run --rm build-db` again
docker image rm shubha:local
```

### Use your own CSV instead of the DEMO data

Only the console range is allowed (steps 1 to 250 of the natural-rate test set, made by `python -m shubha.console_range`, see "Console data"; `replay_score` refuses a database with other steps). The CSV file is mounted read-only at `/input/console_range.csv`; use the second compose file on every command, and start from an empty volume (`docker compose down -v` first if you already ran the demo):

```bash
docker compose -f docker-compose.yml -f docker-compose.real-data.yml run --rm build-db
docker compose -f docker-compose.yml -f docker-compose.real-data.yml up --wait
```

By default it reads `./data/processed/console_range.csv`; set `SHUBHA_INPUT_FILE` in `.env` for another file (only that one file is mounted, read-only, so the held-out test set in the same folder is never visible to the container). The banner is off in this mode. Real data stays on your computer: `.dockerignore` keeps `data/`, `*.csv` and `*.db` out of the image.

### Ports, settings and mounts

| What | Value |
| --- | --- |
| API | `127.0.0.1:5000` on your computer (change with `SHUBHA_API_PORT`); not reachable from other computers |
| Console | `127.0.0.1:5001` (change with `SHUBHA_CONSOLE_PORT`); not reachable from other computers |
| `SHUBHA_API_KEY` (required) | API key, 16+ characters; the console and the scorer send it to the API |
| `SHUBHA_CONSOLE_SECRET` (required) | signs the console session cookie, 32+ characters |
| `SHUBHA_CONSOLE_PASSWORD` (required) | the analysts' shared password, 12+ characters |
| `SHUBHA_REPLAY_STEPS` | steps the scorer sends through the API, default `1-100` (1 to 250) |
| `SHUBHA_CONSOLE_INSECURE_COOKIE` | default `1` (plain http on this computer). Set `0` only behind an https proxy |
| Set by the compose file, not by you | `SHUBHA_DB=/data/shubha.db`, `SHUBHA_MODEL=/app/models/nb_v3.json`, `SHUBHA_API_URL=http://api:5000` with `SHUBHA_CONSOLE_ALLOW_REMOTE_API=1` (plain http on the private compose network), `SHUBHA_DEMO=1`, `SHUBHA_RUNS_LOG=/app/experiments/runs.jsonl` (the experiment log inside the image, for the dashboard page) |
| Volume `shubha_db` at `/data` | the SQLite file; read-write for `build-db` and the API, read-only for the scorer and the console. A named volume on purpose: do not bind-mount the database from a Windows or network folder (SQLite locking) |
| `/demo/demo.csv` | the DEMO data inside the image (read-only) |
| `${SHUBHA_INPUT_FILE}` (default `./data/processed/console_range.csv`) at `/input/console_range.csv` | only with `docker-compose.real-data.yml`; one file, read-only, used by `build-db` only |

The containers run as a non-root user with a read-only file system, no extra Linux capabilities and no new privileges. The API and the console each run one gunicorn worker with four threads (SQLite allows one writer at a time). Secrets are visible to anyone who can run `docker inspect` on your machine. `requirements-runtime.txt` lists what the image installs (the app's imports only); `requirements.txt` is the development set.

CI is configured to build the image and start this stack with random secrets on every pull request (`docker` job in `.github/workflows/python-app.yml`). So far the image was built and run only with a stand-in base image, not with the real `python:3.12-slim` and not on a CI runner (see the final report, Appendix C).

## Real data check (IEEE-CIS)

Shubha has one model per dataset. Besides PaySim (Naive Bayes `nb-v3`, served by the API and the console) there is an offline check on the real IEEE-CIS tables with a gradient boosting model written from scratch (`src/shubha/ai/gbm.py`). It is trained with `python -m shubha.ai.train_real` on files you download yourself; the trained model and its report are not committed. The API still serves Naive Bayes only. It was run once on the full tables; the results are in [`docs/real_data.md`](docs/real_data.md), section "How to run". The model registry (`ai/registry.py`) loads a saved file of either kind.

## Final report

The final report is `docs/final_report.md` (the structure of the course guidelines, Appendix D; the main text is sections 1 to 11, the appendices follow). The PDF is not committed (`build/` is git-ignored). To build it, install `pandoc` and `wkhtmltopdf`, then from the project root:

```bash
mkdir -p build
pandoc docs/final_report.md -f markdown -t html5 --standalone --embed-resources --resource-path=docs -c docs/report.css --metadata pagetitle="Shubha final report" -o build/final_report.html
wkhtmltopdf --quiet --enable-local-file-access -s A4 -T 20mm -B 20mm -L 20mm -R 20mm --disable-smart-shrinking build/final_report.html build/final_report.pdf
pdfinfo build/final_report.pdf | grep Pages
```

`docs/report.css` sets the 11 pt text size (it scales the page because the unpatched `wkhtmltopdf` build ignores `--zoom`). `docs/traceability.md` maps every requirement to its code and tests, and `docs/number_audit.md` says where each number of the report comes from. The screenshots in `docs/figures/` were made with the invented demo data set (not PaySim), except that the Statistics page reads the real-data file; each caption says so.

## Repository layout

```
README.md          Installation and execution instructions
CONTRIBUTING.md    Team rules: Git, pull requests, code review
ROADMAP.md         What is built now and what comes next
requirements.txt   Python dependencies (development)
requirements-runtime.txt, constraints.txt   What the Docker image installs, with exact versions
Dockerfile, docker-compose*.yml, .env.example, .dockerignore   Docker demo (see "Docker")
pyproject.toml     Package metadata (pip install -e .)
.github/workflows/ CI: runs the tests on every push and pull request
data/              Raw and cleaned data + data dictionary
notebooks/         EDA and statistical analysis
src/shubha/        Python package: cleaning, sampling, database loader, AI component (features, rules, Naive Bayes, gradient boosting, registry, evaluation, real-data training), experiment tracking, replay, console data (console_range.py, replay_score.py), statistics (stats.py, stats_report.py), scoring API (web/), analyst console (console/)
tests/             Automated tests (pytest)
docs/              Requirements, diagrams, proposal, reports, rules, features, statistics, results, AI-use statement, progress log, extra modules (extras.md)
models/            Saved model files (small JSON)
experiments/       Experiment log (runs.jsonl), one line per run, plus the feature-search scripts in experiments/feature_search/
```

## Architecture

Three layers, kept separate on purpose so each can be replaced later.

```
Analyst console (Flask pages)  -->  Scoring API (POST /score, POST /decisions)  -->  Model (NaiveBayes + rules)
        |  reads (read-only)                          |
        +----------------------> SQLite <-------------+
                       transactions, alerts, analyst decisions
```

- **Model** (`src/shubha/ai/`): a class with `fit`, `predict_proba`, `predict`, `save`, `load`. Swapping in another model must not change the other layers.
- **API** (`src/shubha/web/`): `POST /score` receives a transaction and returns `{probability, verdict, reasons, model_version}`.
- **Console** (`src/shubha/console/`): pages read the database read-only and save decisions by calling the API like any other client; it never imports the model.
- **Database** (`src/shubha/db/schema.sql`): every prediction is logged with `model_version`, and the analyst's decision is stored next to it. These decisions are the training data for future models.

See [`docs/design.md`](docs/design.md) for the use-case and class diagrams.

## Workflow

- One-week sprints on GitHub Projects.
- Work on a branch, open a pull request, get a review from a teammate, then merge.
- Every member commits their own work.
- Full rules are in [`CONTRIBUTING.md`](CONTRIBUTING.md).
