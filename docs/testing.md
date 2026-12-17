# How Shubha is tested

There are three levels. Run them in this order after every change.

## 1. Automated tests (pytest)

From the project root, with the virtual environment active:

```powershell
python -m pytest
```

Run `python -m ruff check .` too (it must say "All checks passed!"; GitHub Actions runs it before the tests). Every test must pass before a commit (CLAUDE.md rule 3). GitHub Actions runs the same suite on Python 3.12 and 3.14 for every pull request.

What the suite covers, by file:

| Area | Files |
| --- | --- |
| Data cleaning, sampling, loader, schema | `test_cleaning.py`, `test_sampling.py`, `test_load.py`, `test_schema.py`, `test_scenarios_data.py` |
| Model, features, rules, explanations, calibration | `test_naive_bayes.py`, `test_features*.py`, `test_feature_sets.py`, `test_rules.py`, `test_explain.py`, `test_calibration.py`, `test_saved_model.py` |
| Training, evaluation, final test-set check, experiment log | `test_train.py`, `test_evaluate.py`, `test_final_eval.py`, `test_feature_search.py`, `test_extras.py` |
| Statistics | `test_stats.py` |
| Error analysis (offline script: confusion counts, slices, Wilson intervals, file-name and content guard, no row data in the output) | `test_error_analysis.py` |
| Correlation and regression (against scipy, statsmodels, hand values, seeded simulations), statistics report command, Statistics page (login, empty states, hostile JSON, CSP rules, wheel contents) | `test_stats_regression.py`, `test_stats_report.py`, `test_statistics_page.py` |
| API: scoring, API key, transaction link, analyst decisions | `test_web.py`, `test_web_scorer.py`, `test_scenarios_api.py` |
| API start-up settings | `test_web_settings.py` |
| Analyst console: queue, login, CSRF, decisions through a real API, settings | `test_console.py`, `test_scenarios_console.py`, `test_console_dashboard_real.py` (the Dashboard on the real data: empty state, full render, hostile files, the what-if form, XSS, charts and tables), `test_console_evidence.py` (finding cards and forest plot of the Evidence page), `test_console_about_diagram.py` (pipeline diagram) |
| Console "Try the AI" page (strict number parsing, CSRF, every kind of API trouble, PRG, examples, real model and API) and "About" page (limits stated, no numbers) | `test_try_ai.py`, `test_about.py` |
| Console shell and design: shared counts and pulse-strip helpers of `overview.py` (the Overview page itself was removed on 2026-12-17) and the sidebar sparkline (counts, pulse bars, empty states, held-out steps never shown, cache), design-independent page rules, layout rules, self-hosted fonts and the CSP word `font-src`, AA colour contrast read from `console.css` | `test_console_overview.py`, `test_console_sparkline.py`, `test_console_shell_rules.py`, `test_console_layout.py`, `test_console_fonts.py`, `test_console_contrast.py` |
| Alert cards, `?sort=new` and the case file `/alerts/<id>` (kept markers, Rule/Model lists, sort values, the 404 matrix, receiver and sender history, held-out steps never shown, query plans that use `idx_tx_receiver` / `idx_tx_sender` / `idx_pred_tx`, both roles of each account with a check against SQL, a 650,000-row synthetic database whose plans must use the indices and whose time is only a generous 2 s guard, printed for information) | `test_console_cards.py`, `test_console_casefile.py` |
| Investigation page `/alerts/<id>/investigation` (evidence E1 to E6, points and suggestion boundaries, earlier steps only, held-out steps never counted, same model version only, no writes, no model import, hostile ids, versions and texts, headers) | `test_console_investigate.py`, `test_console_investigate_extra.py` |
| Review mode `/review` (stateless position, `i` variants, held-out step never shown, login/CSRF/hostile input, fixed messages for every API failure, label-free page, CSP, `review.js` rules, self-hosted fonts, contrast of the review card, the offset query); 98 tests (`pytest --collect-only -q tests/test_console_review.py`) | `test_console_review.py`; more scenarios (written by the test-designer agent): `test_scenarios_review.py` (27 tests) |
| Live updates: `GET /live.json` (fixed schema, bounds, hostile `after` and `version`, held-out steps never present, 3 s cache, a writer with 8 pollers and no 503), `static/live.js` run under node against a fake page (polling, pause, back-off after failures, stop on a 4xx or an ended login, empty pages that reload once, re-scored transactions, bars, figures, pill), a mutation check that keeps `fetch(` to one call and one URL in `live.js`, the empty states and the contrast of the new colours and tied to the real templates, `replay_score --pace`, the offline `export_decisions` tool, the optional compose profile `live` | `test_console_live.py`, `test_console_live_js.py`, `test_replay_pace.py`, `test_export_decisions.py`, `test_docker_files.py` |
| Timing (NFR4) and the smoke-test command | `test_benchmark.py`, `test_smoke.py` |
| Results notebook reads only the experiment log | `test_notebook_results.py` |
| Repository hygiene (no data, no secrets) | `test_repo_hygiene.py` |
| Docker files (Dockerfile, compose, `.dockerignore`, `.env.example`, pinned runtime packages), the DEMO data generator and the demo banner | `test_docker_files.py`, `test_demo_data.py`, `test_console_demo.py` |
| Real data check (gradient boosting from scratch against scikit-learn, ranking metrics against `sklearn.metrics`, hostile model JSON, registry and the API refusing a gradient boosting file, the IEEE-shaped pipeline on synthetic tables: time split, no leak from validation or test labels, one look per model, refusals; the dashboard block with and without a logged run). Synthetic tables come from `tests/ieee_fixture.py`; no real IEEE-CIS file exists in the repository | `test_gbm.py`, `test_ranking_metrics.py`, `test_registry.py`, `test_real_data.py`, `test_real_mutants.py` (each test fails when one named line of the code is broken), `test_scenarios_real_*.py` (hostile JSON, metrics against sklearn, pipeline edge cases, registry and console; written by the test-designer agent), `test_repo_hygiene.py` |
| Final documents (every relative link and image in `docs/*.md` and the README resolves, the report abstract has 150 words, the traceability table names only existing files, the figures are small) | `test_final_docs.py` |

Final scenario tests (670 tests, written by the test-designer agent): `test_scenarios_final_day.py` (a whole analyst day through the real API), `test_scenarios_final_layers.py` (layer separation), `test_scenarios_final_fuzz.py` (hostile input), `test_scenarios_final_config.py` (settings matrices), `test_scenarios_final_api_trouble.py` (API down, slow or lying), `test_scenarios_final_concurrency.py`, `test_scenarios_final_tools.py` (offline tools), with shared helpers in `test_scenarios_final_helpers.py`; `test_console_layout.py` checks the phone layout rules in the stylesheet and the templates.

Product scenario tests (1,291 tests, written by the test-designer agent after the product pass; counted with `pytest --collect-only -q tests/test_scenarios_product_*.py`): `test_scenarios_product_day.py` (a whole analyst day: Review, queue, case file, live answer and the sidebar must agree), `test_scenarios_product_damaged.py` (damaged databases, a damaged statistics file), `test_scenarios_product_fuzz.py` (hostile input), `test_scenarios_product_js.py` (`live.js` run under node against the server's pages), `test_scenarios_product_layout.py`, `test_scenarios_product_shapes.py` (database sizes and query plans), `test_scenarios_product_tools.py` (offline tools and default versions) and `test_scenarios_product_concurrency.py`, with shared helpers in `test_scenarios_product_helpers.py`. The thirteen tests it first wrote as strict `xfail` (queue range filter, account-row joins, default version, live.js rounding and pill, ASCII digits in the case-file address, the statistics file read limit, the strip query plan) each found a real bug; the bugs are fixed and the tests now pass without a marker. The Evidence additions have their own tests: `test_console_evidence.py` (the Performance page and its tests were removed on 2026-12-17; the the How it works page and its tests were removed on 2026-12-17).

`test_scenarios_console.py` has 4 strict `xfail` tests that document known limits of the console, to be fixed in later tasks: a model version outside `[A-Za-z0-9._-]{1,100}` is never shown or decided, a text value in a numeric database column or a lone surrogate in a reason breaks the queue page, and a copied session cookie stays valid until it expires. A strict `xfail` fails the suite as soon as the bug is fixed, so the mark must then be removed.

`test_scenarios_api.py` and `test_scenarios_data.py` hold the long scenarios: the full analyst workflow, an auth matrix over every route and method, seeded random fuzzing of the request bodies, concurrent decisions, broken databases and every combination of start-up settings.

Tests that need a real saved model read `models/nb_v3.json`, the only model kept in the repository (nb-v1 and nb-v2 were retired on 2026-12-11; they stay in git history). The old file format (four features, no saved threshold) must still load, so those tests build tiny old-format models in `tmp_path` with the project's own code (`tests/old_models.py`). `test_repo_hygiene.py` checks that `models/nb_v3.json` is unchanged (a model file is never overwritten) and that the retired files do not come back.

## 2. Smoke test of the running API

This checks the real server over HTTP, the way the analyst console will use it.

Terminal 1, start the API (use a development database, because the smoke test writes predictions and decisions):

```powershell
$env:SHUBHA_DB="data/shubha.db"
$env:SHUBHA_MODEL="models/nb_v3.json"
$env:SHUBHA_API_KEY="choose-a-long-secret-here"
flask --app shubha.web.wsgi run
```

Terminal 2, same key:

```powershell
$env:SHUBHA_API_KEY="choose-a-long-secret-here"
python -m shubha.web.smoke --url http://127.0.0.1:5000 --db data/shubha.db
```

It prints `PASS` or `FAIL` for each scenario. Exit code 0 means every scenario passed, 1 that a scenario failed, 2 that the key is missing, the API cannot be reached or `--db` is not a readable database. It ignores proxies and never follows redirects, so the key only goes to `--url`. The scenarios:

| Scenario | Expected |
| --- | --- |
| `GET /health` without a key | 200 `{"status": "ok"}` |
| `POST /score` without a key / with a wrong key | 401 |
| `POST /score` with invalid JSON / a missing field | 400 |
| `GET /score` | 405 |
| A TRANSFER that empties the sender's account | 200, five keys, `FRAUD`, reasons listed |
| A normal PAYMENT | 200, `NOT_FRAUD` |
| `POST /decisions` without a key | 401 |
| First decision on a prediction | 200 |
| Second decision on the same prediction | 409 |
| Decision on an unknown prediction / with a bad value | 404 / 400 |
| A stored transaction scored with its `transaction_id` (needs `--db`) | 200 |
| The same transaction with a changed amount | 400 |
| An unknown `transaction_id` | 404 |

`--db` is only read, to pick one stored transaction for the link scenarios.

## 3. By hand

To see one answer yourself (Windows 10 and later include `curl.exe`), from the project root in PowerShell:

```powershell
curl.exe -s -X POST http://127.0.0.1:5000/score -H "Content-Type: application/json" -H "Authorization: Bearer $env:SHUBHA_API_KEY" --data-binary "@body.json"
```

with `body.json` holding a transaction such as:

```json
{"step": 1, "type": "TRANSFER", "amount": 181, "nameOrig": "C1", "oldbalanceOrg": 181, "newbalanceOrig": 0,
 "nameDest": "C2", "oldbalanceDest": 0, "newbalanceDest": 0}
```

Then send the decision for the `prediction_id` it returned, with `{"prediction_id": <id>, "decision": "fraud"}` to `/decisions`.

## How each task is checked (review agents)

Each task goes through the same steps. The agent definitions are in `.claude/agents/` and work in Claude Code and in Claude sessions that read this repository.

| Step | Agent | Model | What it does |
| --- | --- | --- | --- |
| Before coding | `plan-reviewer` | Sonnet | Checks the plan against CLAUDE.md, the requirements and the test-set rules; lists missing tests and risks |
| Before coding (web, db, settings tasks) | `security-reviewer` | Sonnet | Points out security risks in the plan |
| Coding | main session | Opus or Sonnet | Writes the code and its first tests |
| After coding | `test-designer` | Sonnet | Writes many extra scenario and fuzz tests; never edits `src/`; marks suspected bugs as strict xfail |
| After coding | `code-reviewer` | Sonnet | Reviews the diff for correctness, test strength and the rules |
| After coding | `security-reviewer` | Sonnet | Tries hostile inputs; reports only real issues |
| Before the commit | `judge` | Opus | Checks every finding against the code, rules each one confirmed or rejected, and gives READY TO COMMIT or NOT READY |
| Searching | `Explore` | Haiku | Finds files and usages; never judges code |

Nothing is committed until the judge says READY TO COMMIT and the full suite passes on Python 3.12 and 3.14.
