# Shubha user guide: setup, running and reference

This guide is the full reference of the project [README](../README.md). Everything here runs on **Shubha-Sim**, the synthetic data set that the team generates from [`sim_spec.md`](sim_spec.md). The project uses no other data set.

## Install

Python 3.12 or later. Windows PowerShell shown; on Linux and macOS use `source .venv/bin/activate` and `export NAME=value` instead of `$env:NAME="value"`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
```

`requirements.txt` is the development set; the Docker image installs only `requirements-runtime.txt`.

## Data (steps in order)

Nothing under `data/` is committed.

```powershell
python -m shubha.sim.generator --out data/raw/shubha_sim.csv
python -m shubha.sim.prepare --input data/raw/shubha_sim.csv --out data/processed/sim
python -m shubha.db.load --input data/processed/sim/console_range.csv --db data/console.db
```

1. `shubha.sim.generator` writes the 22-column data set (600,000 rows by default, seed 2026; `--rows` takes at least 500,000). The same seed and rows always give the same file. It refuses to overwrite.
2. `shubha.sim.prepare` checks the columns, removes exact duplicate rows, cuts the **test set first** (20%, stratified on `isFraud`, seed 42) and writes four files into `data/processed/sim/`: `train_sample.csv` (every other row), `test_natural.csv`, `console_range.csv` (test steps 1 to 240) and `held_out.csv` (test steps 241 to 720). See [`data_split.md`](data_split.md).
3. `shubha.db.load` creates a new SQLite database. If the file already exists it stops and changes nothing, so stored predictions and analyst decisions are never lost by accident. `--rebuild` deletes the whole file first, including `predictions_log` and every decision, so never use it on a console database analysts have worked on. The console database `data/console.db` holds the console range only; never load `held_out.csv` into it.

## Train a model

```powershell
python -m shubha.ai.train --train data/processed/sim/train_sample.csv --out models/nb_v5.json --version nb-v5 --features v3
```

The threshold is chosen on a validation split (stratified 80/20, seed 42) of the training sample only: among the thresholds 0.1 to 0.9, the best precision with recall of at least 80%, then the higher F1, then the higher threshold. The data set is balanced, so nothing is re-balanced. Every run is logged to `experiments/runs.jsonl`, `--version` is required, and an existing model file is never overwritten (give a new `--out` and a new version). The repository keeps one model, `models/nb_v4.json`.

The final check of a frozen model on the test set (one look per model version; it refuses a model that already has a final run unless `--allow-repeat` is given on purpose):

```powershell
python -m shubha.ai.final_eval --test data/processed/sim/test_natural.csv --model models/nb_v4.json
```

It logs `final-test-<version>` runs for all steps and for the held-out range. Do not run `notebooks/03_model_results.ipynb` from the top again: its scoring cell covers the whole test set, including the held-out range, and refuses to run unless `SHUBHA_ALLOW_TEST_SCORING=1` is set. Leave that variable unset ([`data_split.md`](data_split.md), "Rules").

Error analysis on the validation split only (never the test set): `python -m shubha.ai.error_analysis --train data/processed/sim/train_sample.csv --out docs/error_analysis_tables.md --features v3` (it never overwrites `--out`; counts only, never a row or an account name). The tables are in [`error_analysis_tables.md`](error_analysis_tables.md).

The statistics file for the Evidence and Dashboard pages: `python -m shubha.stats_report --input data/processed/sim/train_sample.csv --out src/shubha/console/data/statistics.json --markdown docs/statistics_tables.md`, and with `--check` to recompute and exit 1 if a stored number differs. It reads the training sample only and refuses `test_natural.csv`, `console_range.csv` and `held_out.csv`. Method: [`statistics.md`](statistics.md).

## Web API (scoring)

A small Flask API. `POST /score` takes one transaction as JSON and returns `prediction_id`, `probability`, `verdict` (`FRAUD` or `NOT_FRAUD`), `reasons` and `model_version`; every answer is also saved in `predictions_log`, so the analyst's decision can be stored next to it with `POST /decisions`. The API does not import the model itself: `create_app(db_path, model, api_key=None)` receives it.

| Variable | Meaning |
| --- | --- |
| `SHUBHA_DB` | SQLite file built by the loader. Default `data/shubha.db`; use `data/console.db`. Never commit it. |
| `SHUBHA_MODEL` | Path of the saved Naive Bayes JSON file. Required. |
| `SHUBHA_THRESHOLD` | Optional override of the threshold saved in the model file, a number from 0 to 1. `nb_v4.json` saves its threshold, so the variable can stay unset. |
| `SHUBHA_API_KEY` | Required secret for `POST /score` and `POST /decisions` (16 or more characters, no spaces). Callers send `Authorization: Bearer <key>`; a missing or wrong key gets `401 {"error": "Unauthorized"}` and nothing is scored or saved. `GET /health` needs no key. For local development only, `SHUBHA_ALLOW_NO_AUTH=1` starts the API without a key. |

```powershell
$env:SHUBHA_MODEL="models/nb_v4.json"; $env:SHUBHA_DB="data/console.db"; $env:SHUBHA_API_KEY="choose-a-long-secret-here"
flask --app shubha.web.wsgi run
```

The app checks its settings before it starts and stops with a message that names the one that is missing or weak; it never creates a database. It is one shared key over plain HTTP from the development server, so use HTTPS in front of it; there is no rate limit.

**The request** needs the 14 fields of the specification that the model and rules read (extra fields are ignored): `step` (1 to 720), `type`, `amount`, and the 11 causal columns (`sender_account_age_days`, `recipient_account_age_days`, `new_device`, `location_change`, `tx_count_1h`, `amount_vs_avg`, `new_recipient`, `recipient_reports`, `failed_logins_24h`, `channel`, `kyc_level`), plus the optional `transaction_id`. Balances are not sent: no model feature uses one.

```bash
curl -X POST http://127.0.0.1:5000/score \
  -H "Content-Type: application/json" -H "Authorization: Bearer $SHUBHA_API_KEY" \
  -d '{"step": 3, "type": "TRANSFER", "amount": 2400.0, "sender_account_age_days": 300,
       "recipient_account_age_days": 12, "new_device": 1, "location_change": "foreign",
       "tx_count_1h": 3, "amount_vs_avg": 3.1, "new_recipient": 1, "recipient_reports": 3,
       "failed_logins_24h": 2, "channel": "app", "kyc_level": "basic"}'
```

Answer (HTTP 200; this is what `nb_v4.json` returned for that body):

```json
{"prediction_id": 1, "probability": 0.9999999999999927, "verdict": "FRAUD", "model_version": "nb-v4",
 "reasons": ["Rule: The sender used a new device from another city or country, after failed sign-in attempts.",
             "Rule: The money goes to a receiver that was reported for fraud at least twice, and the sender never paid this receiver before.",
             "Rule: The sender made 3 or more transactions in the last hour, and this amount is at least twice the sender's usual amount.",
             "Model: The receiver account has two or more earlier fraud reports. This value is about 968 times more common among fraud than among legitimate transactions.",
             "Model: The receiver account is less than 30 days old. This value is about 836 times more common among fraud than among legitimate transactions.",
             "Model: There were two or more failed sign-ins on the sender account in the last 24 hours. This value is about 199 times more common among fraud than among legitimate transactions."]}
```

Reasons are labelled by source: `Rule:` for each rule that fired (see [`sim_rules.md`](sim_rules.md)), then `Model:` for the feature values that raised the Naive Bayes score most. The probability is inflated because training used about 39% fraud: use the ranking and the threshold, not the probability as a real-world risk. A bad request gets HTTP 400 with one sentence, for example `{"error": "Field 'type' must be one of: PAYMENT, TRANSFER, CASH_OUT, CASH_IN, BILL_PAY, AIRTIME."}`. HTTP 500 means a problem on the server side; nothing is saved then and no internal detail is returned.

### Linking a prediction to a stored transaction

The optional `transaction_id` (a whole number of 1 or more) names a transaction already in the `transactions` table. The API checks that the request describes exactly that stored row, then saves the prediction with that id, so a later decision belongs to a real transaction.

| Situation | Answer |
| --- | --- |
| No `transaction_id` (typed by an analyst) | 200, saved with `transaction_id` NULL |
| `transaction_id` exists and the request matches it | 200, saved with the id |
| `transaction_id` is not a whole number of 1 or more | 400 |
| `transaction_id` does not exist | 404, nothing saved |
| `transaction_id` exists but the request describes another transaction | 400, nothing saved |

### Recording the analyst's decision

```bash
curl -X POST http://127.0.0.1:5000/decisions \
  -H "Content-Type: application/json" -H "Authorization: Bearer $SHUBHA_API_KEY" \
  -d '{"prediction_id": 1, "decision": "fraud"}'
```

The body has exactly two fields: `prediction_id` (1 or more) and `decision` (exactly `"fraud"` or `"legitimate"`). Each prediction gets one decision, stored in `predictions_log` and never changed.

| Situation | Answer |
| --- | --- |
| Decision saved | 200 with `prediction_id`, `decision`, `reviewed_at`, `model_version` |
| Not valid JSON, not an object, a field missing, extra or wrong | 400 with a short sentence; nothing saved |
| Missing or wrong API key | 401 `{"error": "Unauthorized"}`; nothing saved |
| No prediction has this id | 404 |
| The prediction already has a decision | 409; the stored decision is unchanged |
| The database could not be written | 500 `{"error": "The decision could not be saved."}` |

### Check a running API

`python -m shubha.web.smoke --url http://127.0.0.1:5000 --db data/console.db` with the same `SHUBHA_API_KEY` prints PASS or FAIL for each scenario ([`testing.md`](testing.md)). `python -m shubha.web.benchmark --model models/nb_v4.json --n 2000` times `POST /score` (NFR4) and logs an `nfr4-timing` run.

## Analyst console

A separate Flask app (`src/shubha/console/`). It reads the database read-only and saves a decision only by calling the API's `POST /decisions` with the API key, which stays on the server. It never imports the model or `shubha.ai`, and no console file reads fraud labels. Start the API on the console database first, then score some rows (`replay_score` sends each stored row to `POST /score` with its `transaction_id`; the key comes only from `SHUBHA_API_KEY`; `--model-version` must be the version the API runs; rows that already have a prediction of that version are skipped; run one copy at a time):

```powershell
python -m shubha.replay_score --db data/console.db --api-url http://127.0.0.1:5000 --model-version nb-v4 --steps 1-24
$env:SHUBHA_DB="data/console.db"; $env:SHUBHA_API_KEY="the-same-key-as-the-api"
$env:SHUBHA_CONSOLE_SECRET="a-different-random-text-of-32-or-more-characters"; $env:SHUBHA_CONSOLE_PASSWORD="the-analysts-shared-password"
$env:SHUBHA_CONSOLE_INSECURE_COOKIE="1"   # only for http on this computer; leave it unset behind https
flask --app shubha.console.wsgi run --port 5001
```

`SHUBHA_API_URL` defaults to the local API. `replay_score` takes `--pace 0.2` for a live demo (it waits after each row) and accepts steps 1 to 240 only; it refuses a database that holds any other step.

Open <http://127.0.0.1:5001>. After the login you land on **Review**. A slim rail on the left lists the six pages (Review, Alerts, Dashboard, Evidence, Try it, About); the top bar shows the page, the live counts of scored and open alerts, a jump box for an alert number, the theme button and a shortcut sheet.

| Page | What it does |
| --- | --- |
| Review `/review` | One open alert at a time, highest probability first, with the keys F, L, S and O and a progress count |
| Alerts `/queue` | A two-pane workbench: a filterable list of the open alerts of one model version (highest probability first, or newest first with `?sort=new`) and the selected alert beside it with its unusual signs, a "Why it was flagged" disclosure (`Rule:` and `Model:` reasons), the two decision buttons, the question panel and an "Open case file" link. Without JavaScript it is a plain list of cards. A "N new alerts" link appears while rows are being scored |
| Case file `/alerts/<id>` | The whole transaction, the reasons, the history of the receiver and the sender (both roles), and an "Investigate this alert" button (`/alerts/<id>/investigation`: numbered evidence, a points tally and a suggestion; a heuristic decision aid that writes nothing and claims no accuracy) |
| Dashboard `/dashboard` | A finding sentence, the models compared on the held-out range (read from the `final-test` runs of `experiments/runs.jsonl`), the "What-if threshold" card (read from the validation table logged by training; it explores and does not change the model) and the fraud rate by group (read from `statistics.json`). It recomputes nothing |
| Evidence `/statistics` | Plain-language findings, a forest plot of the odds ratios, and the tests and intervals of [`statistics.md`](statistics.md), read from `statistics.json` |
| Try it `/try` | A plain-words form (type, hour, amount, amount compared with usual, new device, location, transactions in the last hour, new recipient, reports, failed sign-ins, account ages, channel, KYC level) sent to `POST /score`; shows the verdict, the probability with a note that it is inflated, and the reasons. Two examples fill the form. It sends no `transaction_id` |
| About `/about` | Three short paragraphs: how it works, what not to trust, and that the data is synthetic |

### Shortcuts and theme

On the Alerts page: `J` and `K` select the next and the previous alert, `F` and `L` mark fraud or legitimate (press the key twice within 2 seconds; the first press shows a confirmation), `/` searches. Anywhere: `T` switches the theme (system, light, dark; remembered), `?` opens the shortcut sheet, and a click on an id copies it. The rail can be collapsed to icons with the button at its foot. Review keeps its own keys (F, L, S, O).

### Ask about this alert

The Alerts workbench, the case file and the investigation page have a panel "Ask about this alert". Press a question button or type a short question. It answers: why the alert was flagged, whether it looks like fraud (the investigation suggestion, a heuristic), what would have lowered the points, the strongest signal, how the amount compares with the usual, what to check next, the recipient and the customer's history. Each sentence ends with a citation such as E3; pressing it scrolls to that evidence item. It explains from stored signals only. It is not a language model, it does not decide (you do), it claims no accuracy, it reads no fraud labels, and nothing you ask or read is stored. A question it does not know gets a list of what it can answer.

Limits: one shared password and no analyst name; a wrong password waits one second but there is no lock-out; a session is a signed cookie that ends after 8 hours; there is no HTTPS in the app (put a reverse proxy in front of it and leave `SHUBHA_CONSOLE_INSECURE_COOKIE` unset). The decisions are made on rows of the test split, so those rows are no longer unseen: `python -m shubha.export_decisions --db data/console.db --model-version nb-v4 --out decisions.csv` writes the decisions of one model version to a CSV for a later training run, and the final evaluation of any such model must use a fresh split ([`data_split.md`](data_split.md)).

## Docker demo

Needs Docker with the Compose plugin. The image installs the runtime packages only, contains `models/nb_v4.json`, and makes an invented DEMO data file while it is built (`python -m shubha.demo_data`, 5,000 rows, steps 1 to 240, seed 7, the project's own generator with another seed). **Nothing the demo console shows is a result of this project**; it shows the banner "DEMO DATA - invented rows" on every page. There is no HTTPS, the console has one shared password, and the login cookie is allowed over plain http (local use only).

```bash
cp .env.example .env              # PowerShell: Copy-Item .env.example .env ; then replace the three REPLACE_ME values
docker compose build
docker compose run --rm build-db
docker compose up --wait
```

`.env` needs three different secrets: `SHUBHA_API_KEY` (16+ characters), `SHUBHA_CONSOLE_SECRET` (32+) and `SHUBHA_CONSOLE_PASSWORD` (12+). Open <http://127.0.0.1:5001> and log in with that password; the API answers on <http://127.0.0.1:5000>. `docker compose up --wait` again keeps the database and the decisions. Stop with `docker compose down` (`down -v` also deletes the database volume). The containers run as a non-root user with a read-only file system. CI builds the image and starts the stack on every pull request; a build on the real `python:3.12-slim` image and on Windows with Docker Desktop is not yet confirmed by the team.

## Final report

The final report is [`final_report.md`](final_report.md). The PDF is not committed (`build/` is git-ignored). With `pandoc` and `wkhtmltopdf` installed, from the project root:

```bash
mkdir -p build
pandoc docs/final_report.md -f markdown -t html5 --standalone --embed-resources --resource-path=docs -c docs/report.css --metadata pagetitle="Shubha final report" -o build/final_report.html
wkhtmltopdf --quiet --enable-local-file-access -s A4 -T 20mm -B 20mm -L 20mm -R 20mm --disable-smart-shrinking build/final_report.html build/final_report.pdf
```

[`traceability.md`](traceability.md) maps every requirement to its code and tests, and [`number_audit.md`](number_audit.md) says where each number of the report comes from.

## Repository layout

```text
README.md, ROADMAP.md, CONTRIBUTING.md, LICENSE
requirements.txt, requirements-runtime.txt, constraints.txt, pyproject.toml
Dockerfile, docker-compose.yml, .env.example, .dockerignore   Docker demo
.github/workflows/   CI: tests on every push and pull request
data/                Raw and prepared data (git-ignored) and the data dictionary
notebooks/           Inspection, EDA, statistics and model-result notebooks
src/shubha/          sim/ (generator, preparation), ai/ (features, rules, Naive Bayes, training, evaluation),
                     db/, web/ (API), console/ (analyst pages), stats.py, stats_report.py, tracking.py, replay*.py
tests/               Automated tests (pytest)
docs/                Specification, requirements, design, statistics, report, testing
models/              The saved model (small JSON)
experiments/         runs.jsonl, one line per run
```

Work flow: one branch and one pull request per task, reviewed by a teammate before it is merged; rules in [`CONTRIBUTING.md`](../CONTRIBUTING.md).
