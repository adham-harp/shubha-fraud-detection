<div align="center">

# Shubha

**Fraud triage for mobile-wallet operators.** It scores each transaction, explains every alert in plain words, and stores the analyst's decision so future models can learn from it.

[![Tests](https://github.com/adham-harp/shubha-fraud-detection/actions/workflows/python-app.yml/badge.svg)](https://github.com/adham-harp/shubha-fraud-detection/actions/workflows/python-app.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-API%20%2B%20console-000000?logo=flask)
![SQLite](https://img.shields.io/badge/SQLite-3NF-003B57?logo=sqlite&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-demo%20stack-2496ED?logo=docker&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Project page](https://adham-harp.github.io/shubha-fraud-detection/) · [Final report](docs/final_report.md) · [User guide](docs/user_guide.md) · [Demo video](site/assets/shubha-demo.mp4)

<img src="site/assets/queue.png" alt="The alert queue of the Shubha analyst console" width="860">

</div>

Integrated Mega Project, Fall 2026, School of Computing and Data Science, Badya University (CS 312, AI 306, CO 208).

## What it does

- **Scores** every transaction with a Naive Bayes classifier written from scratch plus three readable rules.
- **Explains** each alert with reasons prefixed `Rule:` or `Model:`.
- **Ranks** open alerts by risk in an analyst console, with a case file, a what-if view and a statistics page.
- **Records** one analyst decision per prediction (through the API only), as training data for a later model.
- It flags transactions for human review and never blocks a payment by itself.

## Results

| Data | Model | Test result |
| --- | --- | --- |
| IEEE-CIS (real, one processor, split by time) | Gradient boosting from scratch | PR-AUC **0.5429**, ROC-AUC 0.9113; precision 57.48%, recall 48.98% |
| IEEE-CIS | Naive Bayes | PR-AUC 0.1286 |
| IEEE-CIS | "Never fraud" baseline | PR-AUC 0.0348 |
| PaySim (synthetic) | Naive Bayes nb-v3 | The running system (API and console) is demonstrated on it |

The method, the time split and the limits are in [docs/real_data.md](docs/real_data.md). Every number in the documents comes from the project's own code ([number audit](docs/number_audit.md)).

## Quick start (Docker demo)

Needs Docker with the Compose plugin. The demo uses invented data, so nothing it shows is a result of this project.

```bash
cp .env.example .env          # then replace the three REPLACE_ME secrets
docker compose build
docker compose run --rm build-db
docker compose up --wait
```

Open <http://127.0.0.1:5001> and log in with the password from your `.env`. The API answers on <http://127.0.0.1:5000>. Without Docker, with your own copy of PaySim, or on Windows, follow the [user guide](docs/user_guide.md).

## Architecture

```text
Analyst console (Flask)  ->  Scoring API (POST /score, POST /decisions)  ->  Model (Naive Bayes + rules)
        | reads (read-only)                      |
        +--------------->  SQLite (3NF)  <------+
```

Three layers kept apart on purpose: the model, the API (it receives the model as a parameter) and the console (it never imports the model and saves decisions only through the API). The database has five tables; see the [design](docs/design.md) and the [ER diagram](docs/3nf_explanation.md).

## Repository map

| Path | Content |
| --- | --- |
| `src/shubha/ai/` | Features, rules, Naive Bayes, gradient boosting, balancing, thresholds, evaluation |
| `src/shubha/web/` | Scoring API |
| `src/shubha/console/` | Analyst console |
| `src/shubha/db/` | Hand-written schema and loader |
| `tests/` | Automated tests (pytest) |
| `docs/` | Requirements, design, statistics, results, report, testing |
| `notebooks/` | Inspection, EDA, statistics, model results |

## Tests

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
```

How the tests, the smoke test and the review agents fit together: [docs/testing.md](docs/testing.md).

## Limits

PaySim is synthetic, its fraud almost always empties the sender's account, and the probabilities are inflated because the model was trained on a sample with 6.2% fraud. The real-data model is evaluated offline only, and the test slice was scored four times. Decisions saved with `python -m shubha.export_decisions` are made on rows of the test split, so those rows are no longer unseen: keep them out of any later final evaluation ([data split](docs/data_split.md)).

## Documents

[Requirements](docs/requirements.md) · [Design](docs/design.md) · [Statistics](docs/statistics.md) · [Results](docs/results.md) · [Traceability](docs/traceability.md) · [Roadmap](ROADMAP.md) · [Contributing](CONTRIBUTING.md) · [AI-use statement](docs/ai_use_statement.md) · [Data dictionary](data/README.md)

## License

The code is released under the [MIT License](LICENSE). The data sets (PaySim, IEEE-CIS) keep their own terms on Kaggle and are not part of this repository.

## Team

Adham Mohamed (project manager, quality and documentation), Fathy Ahmed (data and statistics), Nasr Yousef (AI), Abdelrahman Ahmed (database and web). Supervisors: Dr. Ghada Khoriba (CO 208), Dr. Amal Foad (AI 306), Dr. Abdulla Mamdouh (CS 312).

Data: PaySim, E. A. Lopez-Rojas, A. Elmir and S. Axelsson, "PaySim: A financial mobile money simulator for fraud detection", EMSS 2016 (Kaggle `ealaxi/paysim1`); IEEE-CIS Fraud Detection (Kaggle). Neither data set is committed.
