# How Shubha is tested

There are three levels. Run them in this order after every change.

## 1. Automated tests (pytest)

From the project root, with the virtual environment active:

```powershell
python -m pytest
```

Run `python -m ruff check .` too (it must say "All checks passed!"; GitHub Actions runs it before the tests). Every test must pass before a commit (CLAUDE.md rule 3). GitHub Actions runs the same suite on Python 3.12 and 3.14 for every pull request.

What the suite covers, by area:

| Area | Files |
| --- | --- |
| The data: generator and preparation (22 columns, seed, size, fraud rates against `sim_spec.md`, test cut first, no row in both sets, ranges), loader and schema | `test_sim_generator.py`, `test_sim_prepare.py`, `test_load.py`, `test_schema.py`, `test_scenarios_data.py` |
| Model, features, rules, explanations, saved model | `test_naive_bayes.py`, `test_features_v3.py`, `test_feature_sets.py`, `test_rules.py`, `test_explain.py`, `test_saved_model.py` |
| Training, evaluation, final test-set check, experiment log, error analysis | `test_train.py`, `test_evaluate.py`, `test_final_eval.py`, `test_extras.py`, `test_error_analysis.py` |
| Statistics: functions against `scipy` and `statsmodels`, hand values and seeded simulations; the `stats_report` command; the Evidence page (login, empty states, hostile JSON, CSP rules) | `test_stats.py`, `test_stats_regression.py`, `test_stats_report.py`, `test_statistics_page.py` |
| API: scoring, API key, transaction link, analyst decisions, start-up settings | `test_web.py`, `test_web_scorer.py`, `test_web_settings.py`, `test_scenarios_api.py` |
| Analyst console: queue, login, CSRF, decisions through a real API, settings, Review, case file, Investigation, Dashboard, Evidence cards, Try it, About, live updates (`/live.json` and `live.js` run under node), sidebar strip | `test_console*.py`, `test_try_ai.py`, `test_scenarios_console*.py`, `test_scenarios_review.py` |
| Console design rules: shared page rules, phone layout, self-hosted fonts and the CSP word `font-src`, AA colour contrast read from `console.css` | `test_console_design.py`, `test_console_layout.py`, `test_console_fonts.py`, `test_console_contrast.py`, `test_console_shell_rules.py` |
| Replay and offline tools: `replay_score` (with `--pace`), `console_range`, `export_decisions` | `test_replay_score.py`, `test_replay_pace.py`, `test_console_range.py`, `test_export_decisions.py` |
| Timing (NFR4) and the smoke-test command | `test_benchmark.py`, `test_smoke.py` |
| Results notebook reads only the experiment log | `test_notebook_results.py` |
| Repository hygiene (no data, no secrets, the model file unchanged) | `test_repo_hygiene.py` |
| Docker files (Dockerfile, compose, `.dockerignore`, `.env.example`, pinned runtime packages), the DEMO data generator and the demo banner | `test_docker_files.py`, `test_demo_data.py`, `test_console_demo.py` |
| Final documents (every relative link and image resolves, the abstract has 150 words, the traceability table names only existing files, the test counts and the numbers in the documents agree with the code and the experiment log, no Arabic script, no removed data set named) | `test_final_docs.py` |

Scenario tests (`test_scenarios_final_*.py`, `test_scenarios_product_*.py`) were written by the test-designer agent: a whole analyst day through the real API, layer separation, hostile input, settings matrices, an API that is down, slow or lying, concurrency, damaged databases and offline tools. `test_scenarios_console.py`, `test_scenarios_product_damaged.py` and `test_scenarios_product_js.py` hold the strict `xfail` tests that document known limits (for example a model version outside `[A-Za-z0-9._-]{1,100}` is never shown or decided, and a copied session cookie stays valid until it expires). A strict `xfail` fails the suite as soon as the bug is fixed, so the mark must then be removed.

The model tests read `models/nb_v4.json`, the only model kept in the repository. `test_repo_hygiene.py` checks that the model file is unchanged (a model file is never overwritten) and that no other model file is tracked. The count of the last full run (passed, skipped, xfailed, duration) is pinned in [`number_audit.md`](number_audit.md); the number of skipped tests depends on the machine, because tests that need node, docker compose, git or a pip that can build wheels are skipped where those tools are missing.

## 2. Smoke test of the running API

This checks the real server over HTTP, the way the analyst console will use it.

Terminal 1, start the API (use a development database, because the smoke test writes predictions and decisions):

```powershell
$env:SHUBHA_DB="data/console.db"
$env:SHUBHA_MODEL="models/nb_v4.json"
$env:SHUBHA_API_KEY="choose-a-long-secret-here"
flask --app shubha.web.wsgi run
```

Terminal 2, same key:

```powershell
$env:SHUBHA_API_KEY="choose-a-long-secret-here"
python -m shubha.web.smoke --url http://127.0.0.1:5000 --db data/console.db
```

It prints `PASS` or `FAIL` for each scenario. Exit code 0 means every scenario passed, 1 that a scenario failed, 2 that the key is missing, the API cannot be reached or `--db` is not a readable database. It ignores proxies and never follows redirects, so the key only goes to `--url`. The scenarios:

| Scenario | Expected |
| --- | --- |
| `GET /health` without a key | 200 `{"status": "ok"}` |
| `POST /score` without a key / with a wrong key | 401 |
| `POST /score` with invalid JSON / a missing field | 400 |
| `GET /score` | 405 |
| A TRANSFER with the signs of an account takeover (new device, foreign location, failed sign-ins, a reported new receiver) | 200, five keys, `FRAUD`, reasons listed |
| An everyday PAYMENT (known device, same city, usual amount, long-standing receiver) | 200, `NOT_FRAUD` |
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
{"step": 3, "type": "TRANSFER", "amount": 2400.0, "sender_account_age_days": 300, "recipient_account_age_days": 12,
 "new_device": 1, "location_change": "foreign", "tx_count_1h": 3, "amount_vs_avg": 3.1, "new_recipient": 1,
 "recipient_reports": 3, "failed_logins_24h": 2, "channel": "app", "kyc_level": "basic"}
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
