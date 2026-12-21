<div align="center">

# Shubha

**Fraud triage for mobile-wallet operators.** It scores each transaction, explains every alert in plain words, and stores the analyst's decision so future models can learn from it.

[![Tests](https://github.com/adham-harp/shubha-fraud-detection/actions/workflows/python-app.yml/badge.svg)](https://github.com/adham-harp/shubha-fraud-detection/actions/workflows/python-app.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-API%20%2B%20console-000000?logo=flask)
![SQLite](https://img.shields.io/badge/SQLite-3NF-003B57?logo=sqlite&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-demo%20stack-2496ED?logo=docker&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Project page](https://adham-harp.github.io/shubha-fraud-detection/) · [Final report](docs/final_report.md) · [User guide](docs/user_guide.md) · [Demo video](site/assets/shubha-demo.mp4) · [Issues](https://github.com/adham-harp/shubha-fraud-detection/issues)

<img src="docs/figures/console_queue.png" alt="The alert queue workbench of the Shubha analyst console: filters and a list on the left, the selected alert and the Ask about this alert panel on the right" width="860">

<img src="docs/figures/console_casefile.png" alt="A case file in the Shubha analyst console" width="860">

</div>

Integrated Mega Project, Fall 2026, School of Computing and Data Science, Badya University (CS 312, AI 306, CO 208).

## What it does

- **Scores** every transaction with a Naive Bayes classifier written from scratch (13 features) plus three readable rules.
- **Explains** each alert with reasons prefixed `Rule:` or `Model:`.
- **Ranks** open alerts by risk in an analyst console: a workbench (list, filters and search beside the selected alert), a case file per alert, a Dashboard with a what-if threshold and chart tooltips, an Evidence (statistics) page, "Try it" and About. It has a left rail and top bar, a light and dark theme button, and keyboard shortcuts (`J` and `K` to move, `F` and `L` to decide, `?` for the list).
- **Answers questions** about an alert in an "Ask about this alert" panel: it explains from stored signals and cites the evidence item for each sentence. It is not a language model and it does not decide.
- **Records** one analyst decision per prediction (through the API only), as training data for a later model.
- It flags transactions for human review and never blocks a payment by itself.

## The data: Shubha-Sim

All data is **Shubha-Sim**, a synthetic data set that the team generated from a written specification ([`docs/sim_spec.md`](docs/sim_spec.md)): 600,000 everyday mobile-wallet transactions (payments, transfers, cash in and out, bill payments, airtime), 30 days, about 39% fraud, with three separate fraud mechanisms (account takeover, mule recipient, quiet fraud) and legitimate look-alikes such as travellers and new customers. No balance is a cause of fraud and no model feature uses one. The project uses no other data set.

## Results

Held-out range of the test set (steps 241 to 720, 80,066 rows, 31,086 fraud), threshold 0.9 chosen on the validation split of the training data. Every number is a `final-test-nb-v4` run in [`experiments/runs.jsonl`](experiments/runs.jsonl), printed by `python -m shubha.ai.final_eval`.

| System | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Never fraud | n/a | 0.00% | 0.00% |
| Rules only (3 rules) | 99.36% | 48.44% | 65.13% |
| Naive Bayes nb-v4 | 98.35% | 80.27% | 88.39% |

## Honest limits

- The data is synthetic and made by the team: a good result means the model recovers the patterns written in the specification under overlap between classes, not that it detects real fraud.
- About 39% of the rows are fraud, far above a real operator's rate, so precision here is much higher than it would be in production, and the probabilities are not calibrated for a rarer fraud rate. Use the ranking and the threshold, not the probability as a real-world risk.
- The quiet fraud mechanism (15% of fraud) is only weakly separated by the features (a slightly higher amount and 50% new recipients); recall per mechanism was not measured.
- The held-out range is scored once per model version. Decisions saved with `python -m shubha.export_decisions` are made on rows of the test split, so those rows are no longer unseen: keep them out of any later final evaluation ([data split](docs/data_split.md)).
- One shared password and no analyst name; no HTTPS in the app.

## Quick start

Python 3.12 or later. Commands for Windows PowerShell, from the project root (Linux and macOS: `source .venv/bin/activate`, `export` instead of `$env:`).

Shortcut on Windows: run `.\run.ps1` (or double-click `run.bat`). It does all the steps below that are still missing (environment, packages, data, database, three random secrets in `.env`), starts the API and the console and opens the browser; Ctrl+C stops both. `.\run.ps1 -Action test` runs the tests, `-Action stop` stops leftover servers.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
python -m shubha.sim.generator --out data/raw/shubha_sim.csv
python -m shubha.sim.prepare --input data/raw/shubha_sim.csv --out data/processed/sim
python -m shubha.db.load --input data/processed/sim/console_range.csv --db data/console.db
$env:SHUBHA_MODEL="models/nb_v4.json"; $env:SHUBHA_DB="data/console.db"; $env:SHUBHA_API_KEY="a-long-secret-of-16+-chars"
flask --app shubha.web.wsgi run
```

In a second terminal (same `SHUBHA_API_KEY`) score the first steps through the API, then start the console:

```powershell
python -m shubha.replay_score --db data/console.db --api-url http://127.0.0.1:5000 --model-version nb-v4 --steps 1-24
$env:SHUBHA_DB="data/console.db"; $env:SHUBHA_API_KEY="a-long-secret-of-16+-chars"
$env:SHUBHA_CONSOLE_SECRET="32+ random characters, different from the key"; $env:SHUBHA_CONSOLE_PASSWORD="12+ characters"; $env:SHUBHA_CONSOLE_INSECURE_COOKIE="1"
flask --app shubha.console.wsgi run --port 5001
```

Open <http://127.0.0.1:5001> and log in with the console password. To train a new model: `python -m shubha.ai.train --train data/processed/sim/train_sample.csv --out models/nb_v5.json --version nb-v5 --features v3` (`--version` is required and an existing model file is never overwritten). Docker demo (invented data, nothing it shows is a result): see the [user guide](docs/user_guide.md).

## Architecture

```text
Analyst console (Flask)  ->  Scoring API (POST /score, POST /decisions)  ->  Model (Naive Bayes + rules)
        | reads (read-only)                      |
        +--------------->  SQLite (3NF)  <------+
```

Three layers kept apart on purpose: the model, the API (it receives the model as a parameter) and the console (it never imports the model and saves decisions only through the API). The database has five tables; see the [design](docs/design.md), the [ER diagram](docs/er_diagram.mmd) and the [3NF explanation](docs/3nf_explanation.md).

## Repository map

| Path | Content |
| --- | --- |
| `src/shubha/sim/` | The data generator and the preparation step (test set cut first) |
| `src/shubha/ai/` | Features, rules, Naive Bayes, training, evaluation, explanations |
| `src/shubha/web/` | Scoring API |
| `src/shubha/console/` | Analyst console |
| `src/shubha/db/` | Hand-written schema and loader |
| `models/nb_v4.json` | The model (feature set v3, threshold saved inside) |
| `experiments/runs.jsonl` | The experiment log that every result in the documents comes from |
| `tests/` | Automated tests (pytest) |
| `notebooks/` | Inspection, EDA, statistics, model results |
| `docs/` | Specification, requirements, design, statistics, report, testing |

## Tests

`python -m pytest` runs the whole suite. How the tests, the smoke test and the review agents fit together: [docs/testing.md](docs/testing.md). The count of the last full run is in [docs/number_audit.md](docs/number_audit.md).

## Documents

[Specification of the data](docs/sim_spec.md) · [Rules](docs/sim_rules.md) · [Data split](docs/data_split.md) · [Requirements](docs/requirements.md) · [Design](docs/design.md) · [Features](docs/features.md) · [Statistics](docs/statistics.md) · [Error analysis](docs/error_analysis_tables.md) · [Final report](docs/final_report.md) · [Traceability](docs/traceability.md) · [Number audit](docs/number_audit.md) · [AI-use statement](docs/ai_use_statement.md) · [Roadmap](ROADMAP.md) · [Contributing](CONTRIBUTING.md) · [Data dictionary](data/README.md)

## License

The code is released under the [MIT License](LICENSE). Shubha-Sim is generated by this repository's own code and is not committed.

## Team

Adham Mohamed (project manager, quality and documentation), Fathy Ahmed (data and statistics), Nasr Yousef (AI), Abdelrahman Ahmed (database and web). Supervisors: Dr. Ghada Khoriba (CO 208), Dr. Amal Foad (AI 306), Dr. Abdulla Mamdouh (CS 312).
