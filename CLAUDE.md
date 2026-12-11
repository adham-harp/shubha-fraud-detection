# Shubha: project guide for Claude Code

Shubha is a fraud-triage tool for mobile-wallet operators. It scores each transaction, explains every alert in plain words, and stores the analyst's decision so future models can learn from it. It is trained and evaluated on PaySim (synthetic, Kaggle `ealaxi/paysim1`).

## Layout
- `src/shubha/cleaning.py`, `sampling.py`: clean the raw CSV; cut the natural-rate test set FIRST (20%, stratified, seed 42), then build the train sample (all remaining fraud + 100,000 legitimate rows).
- `src/shubha/db/schema.sql`, `load.py`: SQLite, 3NF, 5 tables (`transaction_types`, `accounts`, `transactions`, `fraud_labels`, `predictions_log`). Hand-written schema; do not replace it with an ORM.
- `src/shubha/ai/`: `features.py` (4 categorical features), `features_v2.py` (3 features incl. `orig_state`), `feature_sets.py` (maps a model's recorded feature set to its extractor), `naive_bayes.py` (written from scratch), `rules.py` (3 rules with readable reasons), `evaluate.py` (incl. `step_range`), `train.py` (compares balancing strategies on validation, `--version`, never overwrites, logs runs), `balancing.py` (incl. SMOTE from scratch), `thresholds.py`, `explain.py` (plain-words NB reasons), `calibration.py` (optional prior correction), `final_eval.py` (final test-set check), `error_analysis.py` (offline error analysis on the training validation split; markdown tables only; refuses test/console/clean file names).
- `src/shubha/stats.py`: Wilson interval, Cohen's d, Welch mean-difference CI, CLES, rank-biserial, Cramer's V (the statistics notebook calls these).
- `src/shubha/stats.py` also has the correlation (point-biserial, Spearman, Fisher z CI) and the fraud logistic regression (statsmodels; TRANSFER and CASH_OUT only; reports quasi-separation as a status; Firth fit; VIF; binned linearity). `src/shubha/stats_report.py` (`python -m shubha.stats_report --input data/processed/clean.csv --out src/shubha/console/data/statistics.json [--markdown ...] [--check]`) computes every number of the Statistics page into that JSON (aggregates only; layout in `stats_schema.py`; refuses to write the shipped file from fewer than 1,000,000 rows). The console's `/statistics` page (`console/statistics_page.py`) only reads that file and shows a "Not generated yet" state until it exists; never commit a `statistics.json` made from a small or synthetic file.
- `src/shubha/web/`: Flask API. `create_app(db_path, model, api_key=None)`; `GET /health` (open), `POST /score` (needs `Authorization: Bearer <key>` when a key is given; takes an optional `transaction_id` that must match the stored row and is saved in `predictions_log.transaction_id`, else NULL) and returns `prediction_id`; `POST /decisions` (same Bearer key; body `prediction_id` + `decision` "fraud"/"legitimate"; one decision per prediction, 400/404/409); `scorer.py` adapts the model; `settings.py` checks `SHUBHA_DB`, `SHUBHA_MODEL`, `SHUBHA_API_KEY` (required, 16+ chars; `SHUBHA_ALLOW_NO_AUTH=1` is the local-development opt-out), optional `SHUBHA_THRESHOLD` (override of the threshold saved in the model) and `SHUBHA_TRUE_PRIOR`, and raises `ConfigError` (never creates a database); `wsgi.py` calls `app_from_env(os.environ)`; `benchmark.py` times `POST /score` (NFR4); `smoke.py` plays the main scenarios against a running API (`python -m shubha.web.smoke`). Reasons are prefixed `Rule:` / `Model:`.
- `src/shubha/console/`: analyst console (separate Flask app): `create_console(db_path, api_url, api_key, secret_key, password)`; login (shared password, signed 8 h session, CSRF token), alert queue (read-only DB; queue and decisions never read `fraud_labels`), threshold page `/threshold` (`threshold.py`, `metrics.py`: the only file that reads label counts (threshold page and the dashboard's fraud-rate chart), own connection allowing just `transaction_id` and `is_fraud`; dashboard `/dashboard` (`dashboard.py`: three inline-SVG charts with tables; `results.py` reads the logged final test results from `experiments/runs.jsonl`, path from optional `SHUBHA_RUNS_LOG`); `static/slider.js` and `static/live.js` are the only scripts: slider.js on `/threshold`, live.js on the Overview and Alerts only), alert cards with a `?sort=new` order and the case file `/alerts/<prediction_id>` (`casefile.py` + `templates/casefile.html`: an open alert of the current slice only, receiver history first, console range only, indices `idx_tx_receiver` / `idx_tx_sender`), `live.py` (`GET /live.json`, fixed schema, login, no-store, 3 s cache shared with the Overview; `after` = digits only), `overview.py` + `templates/overview.html` (page `/overview`, the home page: pulse strip, four counts, decisions collected; also the sidebar sparkline; queries joined to `transactions` and limited to `metrics.CONSOLE_STEPS`, never labels, 3 s cache cleared by a decision), the sidebar shell in `templates/base.html` (groups Work / Analysis / Learn, `<details>` menu below 56rem, icons in `templates/_icons.html`) and `static/console.css` (light and dark tokens, self-hosted fonts in `static/fonts` with their OFL texts, CSP `font-src 'self'` and `connect-src 'self'` for the live polling), decisions saved only through the API's `POST /decisions`; `settings.py` checks `SHUBHA_DB`, `SHUBHA_API_URL`, `SHUBHA_API_KEY`, `SHUBHA_CONSOLE_SECRET`, `SHUBHA_CONSOLE_PASSWORD` and raises `ConfigError`; `wsgi.py`; `try_ai.py` + `templates/try.html` (page `/try`, FR7: plain-words form, strict ASCII number parsing, calls `POST /score` with placeholders and no `transaction_id`, result kept in the session for one view) and `about.py` + `templates/about.html` (page `/about`, FR12: fixed text, no numbers). It never imports the model.
- `src/shubha/console_range.py` (cuts steps 1-250 of `test_natural.csv` into `console_range.csv`; refuses an input named train_sample.csv or clean.csv and never overwrites), `src/shubha/replay_score.py` (scores the console database's rows through the running API with `transaction_id`, read-only DB, key only from `SHUBHA_API_KEY`, one run at a time; `--pace SECONDS` 0 to 5 waits after each scored row for a live demo), `src/shubha/export_decisions.py` (offline tool, never imported by the console: writes the analyst decisions of one model version to a new CSV, read-only DB, never overwrites, never reads the label table).
- Docker demo: `Dockerfile` (python:3.12-slim, non-root, installs `requirements-runtime.txt` with `constraints.txt`, `pip install .` not editable), `docker-compose.yml` (`build-db` one-shot, `api`, `scorer` one-shot, `console`; ports on 127.0.0.1 only; the three secrets are required variables from `.env`, see `.env.example`), `docker-compose.real-data.yml` (optional read-only CSV mount), `.dockerignore`, `src/shubha/demo_data.py` (invented PaySim-shaped DEMO csv, steps 1-250; never quote its numbers anywhere). The console's `SHUBHA_DEMO=1` shows a banner on every page. Commands are in README "Docker".
- `src/shubha/tracking.py` (experiment log in `experiments/runs.jsonl`), `replay.py` (play stored transactions in `step` order).
- `notebooks/`: 00 inspection, 01 EDA, 02 statistics, 03 model results. `docs/`: requirements, design, ER diagram, rules, features, statistics, results, extras, reports.
- `models/nb_v3.json`: feature set v2 (`type`, `amount_band`, `orig_state`), threshold 0.9 saved inside. It is the only model kept in the repository: nb-v1 and nb-v2 were retired on 2026-12-11 and can be recovered from git history (commit a441247, or `git log --all -- models/nb_v1.json`); the loader still reads their old file format (4 features, no saved threshold). Each file records its feature set; scorers must use it. Never overwrite a model file; train a new version.
- `experiments/runs.jsonl`: experiment log (tracked); `docs/experiments.md` tables come from it.
- `docs/testing.md`: the three test levels (pytest, smoke test, by hand) and the review agents in `.claude/agents/` (plan-reviewer, test-designer, code-reviewer, security-reviewer, judge, Explore). Every task: plan review before coding, test-designer + code + security review after, judge before the commit.

## Commands (Windows PowerShell, from the project root)
```
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
python -m ruff check .   # style, unused names, import order, docstrings of public code (config in pyproject.toml)
python -m shubha.cleaning
python -m shubha.sampling --input data/processed/clean.csv --out data/processed
python -m shubha.db.load --input data/processed/train_sample.csv --db data/shubha.db   # refuses an existing DB; add --rebuild to delete and reload
python -m shubha.ai.train --train data/processed/train_sample.csv --out models/nb_v4.json --version nb-v4   # --version is required; refuses an existing --out; add --features v2 for the 3-feature set
$env:SHUBHA_MODEL="models/nb_v3.json"; $env:SHUBHA_DB="data/shubha.db"; $env:SHUBHA_API_KEY="a-long-secret-of-16+-chars"   # SHUBHA_THRESHOLD optional override
flask --app shubha.web.wsgi run
python -m shubha.console_range --out data/processed/console_range.csv   # steps 1-250 only; refuses an existing --out
python -m shubha.db.load --input data/processed/console_range.csv --db data/console.db   # separate from data/shubha.db
python -m shubha.replay_score --db data/console.db --api-url http://127.0.0.1:5000 --model-version nb-v3 --steps 1-24   # API must use the same console.db; one run at a time
$env:SHUBHA_CONSOLE_SECRET="32+ random characters"; $env:SHUBHA_CONSOLE_PASSWORD="12+ characters"; $env:SHUBHA_CONSOLE_INSECURE_COOKIE="1"   # plus SHUBHA_DB and SHUBHA_API_KEY as for the API
flask --app shubha.console.wsgi run --port 5001   # the analyst console
```

## Key numbers (verified on the real data)
- 6,362,620 rows; 8,213 fraud (0.129%), only in TRANSFER and CASH_OUT.
- Test set: 1,272,524 rows, 1,643 fraud. Train sample: 106,570 rows, 6.165% fraud.
- Naive Bayes on the test set: precision 79.03%, recall 99.09%, F1 87.93%. Rules only: precision 11.35%, recall 99.33%.
- Fraud amounts are about 8.0x larger (95% CI 7.68 to 8.33), Cohen's d 1.15.

## Rules for every change
1. Never commit data: no CSV, no `.db`, nothing under `data/raw` or `data/processed`.
2. Never balance, tune or choose a threshold on the test set. Balancing and synthetic rows are for training data only.
3. Every change has tests; `python -m pytest` must pass before a commit. Do not weaken or delete a test to make it pass.
4. SQL always uses `?` placeholders. Validate every API input. Never return internal error details to the caller.
5. Keep the three layers separate: model, API, analyst pages. The API receives the model as a parameter.
6. Commits use the repository owner's identity only. Do not add any co-author line, "Generated with" line or session link to commits or pull requests.
7. One branch and one pull request per task; never push directly to `main`.
8. All code, comments and documents are in English.
9. Every number written in a document must come from running the project's code; never estimate or invent one.
10. Report limits honestly: PaySim is synthetic, its fraud almost always empties the sender's account, and probabilities are inflated because training uses 6.2% fraud.

## Gotchas
- Test-set split (`docs/data_split.md`): steps 1-250 of `test_natural` = console/replay range, steps 251-743 = held-out (final evaluation only). The threshold comes only from the training validation split.
- Re-run a notebook headless with `nbclient` (in `requirements.txt`), with the notebook folder as the working directory. EXCEPT `notebooks/03_model_results.ipynb`: its cell 5 scores the whole test set, including the held-out range, so it refuses to run (RuntimeError) unless `SHUBHA_ALLOW_TEST_SCORING=1` is set. That flag only lifts the guard; it must never be used on steps 251-743 again (the held-out range has been scored three times, see `docs/data_split.md`), so leave it unset. The last section of that notebook (after the heading "Final test results logged so far") only reads `experiments/runs.jsonl`; it is already executed and saved and needs no re-run.
- Windows line endings: if `git status` shows whole files changed with no visible edit, it is CRLF/LF noise.
- `predict_proba` takes a list of feature lists, not one transaction; use `ScoringModel.score_transaction` in the API.
- Scoring the 1.27 million-row test set takes about 10 to 20 seconds; keep evaluation chunked.
