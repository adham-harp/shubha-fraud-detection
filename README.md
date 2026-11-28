# Shubha — Mobile-Wallet Fraud Detection

Integrated Mega Project, Fall 2026 — School of Computing and Data Science, Badya University.
Courses: CS 312 Programming with Python, AI 306 Probability and Statistics for Data Science, CO 208 Introduction to AI.

Shubha screens mobile-money transactions and flags suspicious ones, with the reasons behind each flag. It combines a Naive Bayes classifier (implemented from scratch) with logic-based rules, and is evaluated against a "never fraud" baseline using precision, recall and F1. It is built for a fraud analyst: it ranks alerts by risk, explains each one, and records the analyst's decision. It flags transactions for human review and never blocks a payment by itself.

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
| [Roadmap](ROADMAP.md) | What we build now and what comes next |
| [Contributing guide](CONTRIBUTING.md) | Git workflow, pull requests and code review rules |
| [Data dictionary](data/README.md) | The 11 PaySim variables and the data source |
| [Progress log](docs/progress_log.md) | Weekly progress |
| [AI-use statement](docs/ai_use_statement.md) | Which AI tools we used and how we checked the output |

## Data

PaySim synthetic mobile-money dataset (Kaggle: `ealaxi/paysim1`). Place the downloaded CSV in `data/raw/` (not committed). See [`data/README.md`](data/README.md) for the data dictionary. The data is simulated and not Egyptian, so results show how the method behaves, not how it would perform in a real company.

## Requirements

Python 3.10 or later.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Running

Run these steps in order from the project root. Steps 3 to 6 need the earlier ones to be finished and merged, so the later milestones add the missing commands.

1. Download PaySim from https://www.kaggle.com/datasets/ealaxi/paysim1 and put the CSV in `data/raw/`.
2. Clean the data (written by the data lead):
   ```bash
   python -m shubha.cleaning
   ```
3. Build the training sample and the held-out test set:
   ```bash
   python -m shubha.sampling --input data/processed/clean.csv --out data/processed
   ```
4. Train the Naive Bayes model (the threshold is chosen on a validation split of the training sample only):
   ```bash
   python -m shubha.ai.train --train data/processed/train_sample.csv --out models/nb_v1.json
   ```
   Then open `notebooks/03_model_results.ipynb` to compare never-fraud, the rules and Naive Bayes on the held-out test set. The results are explained in `docs/results.md`.
5. Create and load the database:
   ```bash
   python -m shubha.db.load --input data/processed/train_sample.csv --db data/shubha.db
   ```
6. Run the automated tests:
   ```bash
   pytest
   ```

The command to start the web app will be added at milestone M4.

## Repository layout

```
README.md          Installation and execution instructions
CONTRIBUTING.md    Team rules: Git, pull requests, code review
ROADMAP.md         What is built now and what comes next
requirements.txt   Python dependencies
pyproject.toml     Package metadata (pip install -e .)
.github/workflows/ CI: runs the tests on every push and pull request
data/              Raw and cleaned data + data dictionary
notebooks/         EDA and statistical analysis
src/shubha/        Python package: cleaning, sampling, database loader, AI component (features, rules, Naive Bayes, evaluation), experiment tracking, replay (web app from M4)
tests/             Automated tests (pytest)
docs/              Requirements, diagrams, proposal, report, AI-use statement, progress log, extra modules (extras.md)
models/            Saved model files (small JSON)
experiments/       Experiment log (runs.jsonl), one line per training/evaluation run
```

## Architecture

Three layers, kept separate on purpose so each can be replaced later.

```
Analyst console (Flask pages)  -->  Scoring API (POST /score)  -->  Model (NaiveBayes + rules)
                                              |
                                              v
                                   SQLite: transactions, alerts, analyst decisions
```

- **Model** (`src/shubha/ai/`): a class with `fit`, `predict_proba`, `predict`, `save`, `load`. Swapping in another model must not change the other layers.
- **API** (`src/shubha/web/`): `POST /score` receives a transaction and returns `{probability, verdict, reasons, model_version}`.
- **Console** (`src/shubha/web/`): pages call the API like any other client.
- **Database** (`src/shubha/db/schema.sql`): every prediction is logged with `model_version`, and the analyst's decision is stored next to it. These decisions are the training data for future models.

See [`docs/design.md`](docs/design.md) for the use-case and class diagrams.

## Workflow

- One-week sprints on GitHub Projects.
- Work on a branch, open a pull request, get a review from a teammate, then merge.
- Every member commits their own work.
- Full rules are in [`CONTRIBUTING.md`](CONTRIBUTING.md).
