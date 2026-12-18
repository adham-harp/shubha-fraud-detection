# Shubha: project guide for Claude Code

Shubha is a fraud-triage tool for mobile-wallet operators. It scores each transaction, explains every alert in plain words, and stores the analyst's decision so future models can learn from it. **All data is Shubha-Sim, a synthetic data set made by the project team** (`docs/sim_spec.md`). The project uses no other data set: PaySim and IEEE-CIS were removed on 2026-12-18 (they stay in git history). If a file, test or document mentions another data set, it is out of date: fix or delete it, never bring the old data back.

## Source of truth
- `docs/sim_spec.md` is the specification of the data (types, causal features, fraud rates, mechanisms). Its numbers were fixed before any model was trained. A change after a model result must be added to its "Changes after first results" section, with the reason. Never tune the generator to improve a result.
- `docs/sim_rules.md` defines the three rules. `docs/data_split.md` defines the split.
- Every number in a document must come from running the project's code (`experiments/runs.jsonl`, `python -m shubha.stats_report`, the generator). Never estimate, remember or invent a number. If you cannot run the code, write no number.
- Do not invent facts about the project, the team, the course or the supervisors. If something is not in the repository, say so and ask.

## Layout
- `src/shubha/sim/`: `generator.py` (seeded generator, 22 columns, 600,000 rows by default, about 39% fraud, refuses to overwrite), `prepare.py` (cleans, cuts the test set FIRST at 20% stratified seed 42, writes the train, test, console-range and held-out files under `data/processed/sim/`).
- `src/shubha/ai/`: `features_v3.py` (13 categorical features, no balance), `feature_sets.py`, `naive_bayes.py` (from scratch), `rules.py` (3 rules with readable reasons), `evaluate.py`, `train.py` (`--version` required, never overwrites, logs runs), `explain.py` (plain-words reasons), `final_eval.py` (one look per model at the test set).
- `src/shubha/stats.py`, `stats_report.py`: Wilson interval, Cohen's d, Welch CI, CLES, rank-biserial, Cramer's V and the statistics page file.
- `src/shubha/db/schema.sql`, `load.py`: SQLite, 3NF, 5 tables (`transaction_types`, `accounts`, `transactions`, `fraud_labels`, `predictions_log`). Hand-written schema; no ORM.
- `src/shubha/web/`: Flask API. `create_app(db_path, model, api_key=None)`; `GET /health` (open), `POST /score` and `POST /decisions` (Bearer key; one decision per prediction, 400/404/409); `scorer.py`, `settings.py` (`SHUBHA_DB`, `SHUBHA_MODEL`, `SHUBHA_API_KEY` 16+ characters, `SHUBHA_ALLOW_NO_AUTH=1` local opt-out, optional `SHUBHA_THRESHOLD`), `wsgi.py`, `benchmark.py`, `smoke.py`.
- `src/shubha/console/`: analyst console (separate Flask app). `chat.py` + `_chat.html` + `static/chat.js`/`chat.css`: the "Ask about this alert" template chat (`POST /alerts/<id>/chat`, no language model, reuses `investigate.py`, stores nothing). It never imports the model or `shubha.ai`, reads the database read-only, never reads `fraud_labels` except in `metrics.py` (own connection), and saves decisions only through the API's `POST /decisions`. Strict CSP (`script-src 'self'`), CSRF token, signed 8 h session.
- `src/shubha/console_range.py`, `replay_score.py`, `replay.py`, `demo_data.py`, `tracking.py`: console range, replay through the API, invented demo database, experiment log.
- `models/nb_v4.json`: the model (feature set v3, threshold saved inside). Never overwrite a model file; train a new version.
- `experiments/runs.jsonl`: experiment log (tracked). `docs/`: requirements, design, ER diagram, spec, rules, split, features, statistics, results, testing, final report. `notebooks/`: the course notebooks. `.claude/agents/`: review agents.
- `docs/testing.md`: the three test levels and the review agents (plan-reviewer, test-designer, code-reviewer, security-reviewer, judge, Explore). Every task: plan review before coding, test-designer + code + security review after, judge before the commit.

## Commands (Windows PowerShell, from the project root)
```
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
python -m shubha.sim.generator --out data/raw/shubha_sim.csv
python -m shubha.sim.prepare --input data/raw/shubha_sim.csv --out data/processed/sim
python -m shubha.db.load --input data/processed/sim/console_range.csv --db data/console.db   # refuses an existing DB; --rebuild deletes and reloads
python -m shubha.ai.train --train data/processed/sim/train_sample.csv --out models/nb_v5.json --version nb-v5 --features v3   # --version required; refuses an existing --out
$env:SHUBHA_MODEL="models/nb_v4.json"; $env:SHUBHA_DB="data/console.db"; $env:SHUBHA_API_KEY="a-long-secret-of-16+-chars"
flask --app shubha.web.wsgi run
$env:SHUBHA_CONSOLE_SECRET="32+ random characters"; $env:SHUBHA_CONSOLE_PASSWORD="12+ characters"; $env:SHUBHA_CONSOLE_INSECURE_COOKIE="1"   # plus SHUBHA_DB, SHUBHA_API_URL and SHUBHA_API_KEY
flask --app shubha.console.wsgi run --port 5001
```
If a command here fails or a file named here does not exist, the document is wrong: check the code and fix this file.

## Rules for every change
1. Never commit data: no CSV, no `.db`, nothing under `data/raw` or `data/processed`.
2. Never tune, choose a threshold or select features on the test set or the held-out file. The threshold comes only from the validation split inside the training data. The held-out range is for one final look per model version; the test set already has the same fraud share as the training data (the data set is balanced), so nothing is ever re-balanced after the cut.
3. Every change has tests; `python -m pytest` must pass before a commit. Do not weaken or delete a test to make it pass. A test may be deleted only together with the code it tests.
4. SQL always uses `?` placeholders. Validate every API input. Never return internal error details to the caller.
5. Keep the three layers separate: model, API, analyst pages. The API receives the model as a parameter.
6. Commits use the repository owner's identity only. Do not add any co-author line, "Generated with" line or session link to commits or pull requests.
7. One branch and one pull request per task; never push directly to `main`.
8. All code, comments and documents are in English. No Arabic script anywhere in the repository.
9. Every number written in a document must come from running the project's code (see Source of truth).
10. Report limits honestly: the data is synthetic and its fraud patterns are the ones written in `docs/sim_spec.md`, so a good result means the model recovers those patterns under overlap between classes, not that it detects real fraud. The fraud share (about 39%) is far above a real operator's, so precision on this data is higher than it would be in production; probabilities are not calibrated for a rarer fraud rate. Do not compare these results with results on other data sets.
11. Keep the project small: do not add a file, folder, dependency or setting that the task does not need, and delete code that nothing uses.

## Gotchas
- Splits (`docs/data_split.md`): the test set is cut first; steps 1-240 of the test set are the console and replay range, steps 241-720 are the held-out range (final evaluation only).
- The training sample is all rows outside the test set; the validation split (80/20 stratified, seed 42) is inside it and only it chooses the threshold.
- Re-run a notebook headless with `nbclient`, with the notebook folder as the working directory.
- Windows line endings: if `git status` shows whole files changed with no visible edit, it is CRLF/LF noise.
- `predict_proba` takes a list of feature lists, not one transaction; use `ScoringModel.score_transaction` in the API.
- The scorer must use the feature set recorded in the model file and the rules of `docs/sim_rules.md`.
