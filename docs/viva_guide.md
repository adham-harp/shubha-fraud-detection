# Viva study guide

Date: 2026-12-18. Updated for Shubha-Sim, the data set that the team generated (the questions about the earlier data sets were replaced).

**Read this first.** Every member must read, run and understand their own code (course rules A6 and A7). The viva on demo day is individual: 15 of the 20 individual marks are for explaining your own work and answering follow-up and "what if" questions, and a student who cannot explain any part of the work they claim is referred to the project committee, whatever the team's mark. AI tools are not allowed during the viva.

**This guide is a study aid, not an answer sheet.** It lists the questions a panel can reasonably ask and the file and function where the answer can be found in this repository. It does not give the answers. If you can only repeat a sentence from a document, you do not yet understand it: close the file and explain it again in your own words, then change one thing in the code (a number, a threshold, a test) and predict what happens before you run it.

## How to use it

1. For your own area, open every file in the list, run it, and tick the box only when you can explain it out loud in two or three plain sentences, without reading.
2. For each question, find the answer in the named file first, then say it aloud. Then answer the "what if".
3. Practise with a teammate who asks the question in different words and interrupts you. The panel will do the same.
4. Learn the limits as well as the results. "We do not know" and "this is a limit of our synthetic data" are good answers when they are true. A wrong confident answer is the worst answer.
5. The areas below follow the lead roles in `README.md`. They show where to start, not what you are allowed to know. If you wrote or changed a file outside your area, add it to your list. Every member should also be able to answer the shared questions at the end.

Run the tests once, so you know what "green" looks like: `python -m pytest` (see `docs/testing.md`).

---

## Area 1: data and statistics

Files: `src/shubha/sim/generator.py`, `src/shubha/sim/prepare.py`, `src/shubha/stats.py`, `src/shubha/stats_report.py`, `src/shubha/console/statistics_page.py`, `notebooks/00_data_inspection.ipynb`, `notebooks/01_eda.ipynb`, `notebooks/02_statistics.ipynb`, `data/README.md`, `docs/sim_spec.md`, `docs/statistics.md`, `docs/statistics_tables.md`, `docs/data_split.md`, tests `tests/test_sim_generator.py`, `tests/test_sim_prepare.py`, `tests/test_stats.py`

Can you explain this in plain words?

- [ ] What each column of Shubha-Sim means and which 11 are the causal features (`data/README.md`, `docs/sim_spec.md`).
- [ ] How the generator makes a fraud row: the three mechanisms, the look-alike groups, why the balances carry no signal (`generator.py`, `docs/sim_spec.md`).
- [ ] What `prepare` does and in which order (`sim/prepare.py`: check, cut the test set first, console and held-out ranges).
- [ ] Each function in `stats.py`: what goes in, what comes out, and what the number means.
- [ ] The two statistical questions, the method for each, and the result in one sentence each (`docs/statistics.md`).

Questions:

| # | Question and "what if" | Where to look |
| --- | --- | --- |
| 1 | Why do we generate the data ourselves, and what can a result on it prove and not prove? Why was the specification written before any model was trained? | `docs/sim_spec.md` (first paragraph, "What this data cannot show"); `CLAUDE.md` rule 10 |
| 2 | The fraud rates were changed once, on 2026-12-18. Why, what had been trained before, and why does that not make the test set leak? | `docs/sim_spec.md` ("Changes after first results"); `docs/final_report.md` section 4 |
| 3 | Why is the test set cut before anything else? What would happen to the results if you selected features or a threshold on it? | `sim/prepare.py` (module docstring); `CLAUDE.md` rule 2 |
| 4 | What does "stratified" mean here, and what is the seed for? What if the seed were different: which numbers would change, and which would not? | `prepare.stratified_split`; `docs/data_split.md` |
| 5 | The data is about 39% fraud. What does that do to precision, to the probabilities and to the comparison with a real provider? | `docs/final_report.md` sections 6.6 and 9; `CLAUDE.md` rule 10 |
| 6 | Why Welch's t-test and not Student's? What changes if the two variances really are equal? | `stats.welch_mean_diff_ci` (docstring); `docs/statistics.md` section 1 |
| 7 | Why is the amount analysed as `amount_vs_avg` on the log10 scale? How do you read "about twice the usual amount, 95% interval 2.14 to 2.16"? What does 95% mean, and what does it not mean? | `docs/statistics.md` sections 0 and 1; `notebooks/02_statistics.ipynb` |
| 8 | What does Mann-Whitney add to Welch? What are CLES and the rank-biserial correlation, and what does `_check_u` protect against? | `stats.common_language_effect_size`, `stats.rank_biserial`, `stats._check_u` |
| 9 | Why the Wilson interval and not the Wald interval? When does the difference matter? | `stats.wilson_interval`; `docs/statistics.md` section 2 |
| 10 | Cohen's d is 1.17 (large) and Cramer's V for type is 0.346 (medium). Are these contradictory? What does each one measure? | `stats.cohens_d`, `stats.cramers_v`; `docs/statistics.md` sections 1 and 2 |
| 11 | With 480,000 rows every p-value is about 0. Why do the documents still report effect sizes and intervals? Which assumption of the tests is violated by this data (hint: repeated customers and receivers)? | `docs/statistics.md` sections 1, 2 and 6 |
| 12 | The regression gives an odds ratio of 22.263 for a new recipient. What is an odds ratio and what does "holding the other terms fixed" mean? Why do the statistics recover what we wrote into the generator, and what does that show? | `docs/statistics.md` section 4; `stats.logistic_fit` |

---

## Area 2: AI

Files: `src/shubha/ai/naive_bayes.py`, `features_v3.py`, `feature_sets.py`, `rules.py`, `evaluate.py`, `train.py`, `explain.py`, `final_eval.py`, `error_analysis.py`, `src/shubha/tracking.py`, `docs/features.md`, `docs/sim_rules.md`, `docs/error_analysis_tables.md`, `docs/final_report.md` section 6, tests `tests/test_naive_bayes.py`, `test_rules.py`, `test_evaluate.py`, `test_features_v3.py`, `test_train.py`, `test_final_eval.py`

Can you explain this in plain words?

- [ ] The AI task: what goes in (13 features, no balance), what comes out (probability, verdict, reasons), and why AI is needed instead of rules alone.
- [ ] How `NaiveBayes.fit` learns (it counts) and how `predict_proba` turns counts into a probability.
- [ ] The three rules and what each one catches (`rules.py`, `docs/sim_rules.md`), and what none of them can catch.
- [ ] How the threshold is chosen, step by step (`evaluate.choose_threshold`, `train.select_threshold`).
- [ ] The baselines and the metrics: precision, recall, F1, and what accuracy hides.
- [ ] What `final_eval.py` does and why it has guards.

Questions:

| # | Question and "what if" | Where to look |
| --- | --- | --- |
| 1 | What does Naive Bayes assume? Which of our features are probably not independent given the class, and what does that do to the probabilities (not only to the ranking)? | `naive_bayes.py` module docstring; `docs/final_report.md` section 6.2 |
| 2 | Why do we add logarithms instead of multiplying probabilities? Why does `predict_proba` subtract the largest score before `exp`? | `NaiveBayes._log_scores`, `predict_proba` |
| 3 | What is Laplace smoothing? What would happen with `alpha` very small, and what happens when a value never appeared in training or appears only for one class? | `NaiveBayes._log_likelihood`, constructor (`alpha`) |
| 4 | How does an alert get its reasons? What is a log-likelihood ratio, and what does "about 968 times more common among fraud" mean? What if no value looks like fraud? | `NaiveBayes.log_likelihood_ratios`, `explain.explain_reasons` |
| 5 | Why is the threshold chosen on a validation split of the training sample and never on the test set? What if you had picked it by looking at the test results? | `train.select_threshold`, `evaluate.choose_threshold`; `CLAUDE.md` rule 2; `docs/data_split.md` rule 1 |
| 6 | The nb-v4 threshold is 0.9. Is 0.9 the best threshold? Which rule picked it, which threshold has the best validation F1, and what do you not know about thresholds above 0.9? | `evaluate.choose_threshold` docstring; `docs/final_report.md` section 6.5 |
| 7 | Why compare with "never fraud" and "rules only"? Why is accuracy of little use even here? What do precision and recall each tell the analyst? The rules have higher precision than the model: why is the model still better on F1? | `docs/final_report.md` section 6.6; `evaluate.precision_recall_f1` |
| 8 | Why are `channel` and `kyc_level` in the feature list when the specification gives them no part in fraud? What do their bins show? | `docs/features.md`; `docs/sim_spec.md` |
| 9 | Probabilities are inflated. Why? Why do we use the ranking and the threshold, and what would a real operator's fraud share do to precision? | `docs/final_report.md` section 9 |
| 10 | Where is recall lost? Which slices have the lowest recall, and what is the quiet mechanism? Did we measure recall per mechanism? (No: say so.) How does `final_evaluation` stop a second look at the held-out range? | `docs/error_analysis_tables.md`; `final_eval.final_evaluation`; `docs/data_split.md` |

If you have time: why is a model saved as JSON counts and not as a pickle file (`NaiveBayes.save`)? How does a model record which feature set it needs (`feature_sets.extractor_for`), and what goes wrong if a scorer used the wrong one?

---

## Area 3: database and web

Files: `src/shubha/db/schema.sql`, `db/load.py`, `src/shubha/web/app.py`, `web/scorer.py`, `web/settings.py`, `web/wsgi.py`, `web/smoke.py`, `web/benchmark.py`, `src/shubha/console/app.py`, `console/queries.py`, `console/dashboard.py`, `console/try_ai.py`, `console/statistics_page.py`, `console/settings.py`, `console/templates/`, `console/static/`, `src/shubha/console_range.py`, `src/shubha/replay_score.py`, `src/shubha/replay.py`, `docs/er_diagram.mmd`, `docs/3nf_explanation.md`, `docs/design.md`, tests `test_schema.py`, `test_load.py`, `test_web.py`, `test_web_settings.py`, `test_scenarios_api.py`, `test_console.py`, `test_scenarios_console.py`, `test_console_dashboard_real.py`, `test_try_ai.py`, `test_statistics_page.py`.

Can you explain this in plain words?

- [ ] The five tables, their keys, and how they connect (draw the ER diagram from memory).
- [ ] What `load_csv` does, in order, and what it does when something fails halfway.
- [ ] What happens, step by step, when `POST /score` is called (validation, model, verdict, saving, answer).
- [ ] What happens, step by step, when an analyst clicks "Confirm fraud" in the console.
- [ ] Every environment variable and what the program does when one is missing or weak (`settings.py` in both apps).
- [ ] What the console reads from the database and what it is not allowed to read.
- [ ] How Review mode knows which alert to show (the position `i` is in the address, the server keeps no state), where the CSRF token is checked (the shared `save_decision` helper, before any validation or API call) and why the redirect after a decision cannot be sent to another site (it is built with `url_for` from a version that matched the pattern and a position that is at most six ASCII digits).

Questions:

| # | Question and "what if" | Where to look |
| --- | --- | --- |
| 1 | Why is the schema in third normal form? Why do the balances stay in `transactions` and not in `accounts`? Where is the one known simplification? | `docs/3nf_explanation.md`; `schema.sql` |
| 2 | Why are the fraud labels in their own table? What happens to `fraud_labels` rows and to `predictions_log` rows when a transaction is deleted (`CASCADE` against `SET NULL`), and why different? | `schema.sql` (`fk_label_tx`, `fk_pred_tx`) |
| 3 | Why must SQL use `?` placeholders? Show one place where a value reaches SQL and one place where the SQL text itself is assembled, and explain why that second one is safe. | `web/app.py` (`INSERT_SQL`, `DECIDE_SQL`); `db/load.py` (`COUNT_QUERIES`); `console/queries.py` |
| 4 | Why does the loader refuse an existing database, build into a `.loading` file and then replace it? What does `--rebuild` delete, and why is that dangerous on the console database? | `load.load_csv`, `load.create_database`; `docs/user_guide.md` ("Data") |
| 5 | What does `validate` reject, and why is a `bool` rejected as a number? What is the request size limit for? What does the caller see when the model crashes, and why not the real error text? | `web/app.py` (`validate`, `_is_number`, `MAX_BODY_BYTES`, `unexpected_error`) |
| 6 | How is the API key checked, and why `hmac.compare_digest` and not `==`? What does the API do with no key, and what is `SHUBHA_ALLOW_NO_AUTH` for? Why is the key checked before the body is read? | `app.is_authorized`, `app.create_app` (`reject_unauthorized`); `web/settings.read_api_key` |
| 7 | How does the API make sure that one prediction gets only one decision, even if two analysts click at the same time? What status codes can `POST /decisions` return? | `app.save_decision`, `DECIDE_SQL`; `docs/user_guide.md` (decisions table) |
| 8 | Why does `/score` check that a request matches the stored transaction when it carries a `transaction_id`? What error would silently go into the training data without that check? | `app.find_stored_transaction`, `app.matches_stored` |
| 9 | What is CSRF? Show where the console creates the token, where it checks it, and which requests need it. What do `SameSite=Strict`, `HttpOnly` and the Content-Security-Policy each add? | `console/app.py` (`csrf_token`, `csrf_ok`, `decide`, session config, `CSP`) |
| 10 | Why does the console never import the model, and why does it save decisions only through the API? What does the analyst see if the API is down, and what still works? | `console/app.py` (`decide`, the `except` and `SAVE_FAILED`); `console/settings.warn_if_api_down`; `docs/user_guide.md` ("Analyst console") |

If you have time: how does the console stop the queue from reading `fraud_labels` (`queries._deny_label_reads`), and why does no console file read the labels at all (the Dashboard and the Evidence page draw saved files)? What does the login do against session fixation (`session.clear()`) and guessing (the one-second delay)? Why does the console database hold the console range only (steps 1 to 240) and never the held-out range?

---

## Area 4: quality, documentation and integration

Files: `tests/` (all), `.github/workflows/python-app.yml`, `CONTRIBUTING.md`, `README.md`, `ROADMAP.md`, `docs/testing.md`, `docs/requirements.md`, `docs/design.md`, `docs/data_split.md`, `docs/ai_use_statement.md`, `docs/progress_log.md`, `docs/contributions.md`, `.claude/agents/`, `src/shubha/tracking.py`, `experiments/runs.jsonl`, `tests/test_repo_hygiene.py`.

Can you explain this in plain words?

- [ ] The three test levels, and what each one can and cannot catch (`docs/testing.md`).
- [ ] How a change travels from a branch to `main` (branch, tests, pull request, review, merge) and what the rules in `CLAUDE.md` forbid.
- [ ] Where every number in the documents comes from (`tracking.log_run`, `runs.jsonl`, rule 9).
- [ ] The test-set rules and the history of how the held-out range was used (`docs/data_split.md`).
- [ ] What the requirements promise (FR1 to FR14) and which ones exist in the final version.
- [ ] What `docs/ai_use_statement.md` says: which tools, for what, how the output was checked.

Questions:

| # | Question and "what if" | Where to look |
| --- | --- | --- |
| 1 | What are the three test levels and why do we need all three? What does a smoke test find that a unit test cannot? | `docs/testing.md`; `web/smoke.py` |
| 2 | What is a strict `xfail` and why do we have some instead of deleting or weakening failing tests? What happens to the suite when the bug behind one is fixed? | `docs/testing.md` (xfail paragraph); `tests/test_scenarios_console.py`; `CLAUDE.md` rule 3 |
| 3 | How do we know the repository runs from a clean machine? What does the CI workflow run, and what would make it fail? | `.github/workflows/python-app.yml`; `README.md` ("Quick start"); `docs/progress_log.md` |
| 4 | Why one branch and one pull request per task, and never a push to `main`? Who reviews, and which review steps are done by people and which by review agents? Be honest about which is which. | `CONTRIBUTING.md` sections 3 and 5; `docs/testing.md` (review agents table); `.claude/agents/` |
| 5 | Where does every number in `docs/final_report.md` section 6 come from? Pick one number and trace it back to the command that produced it. | `tracking.log_run`, `tracking.runs_table`; `experiments/runs.jsonl`; `CLAUDE.md` rule 9 |
| 6 | The held-out range was scored once for nb-v4. Why does that matter, and what is still valid? What stops a second look? | `docs/data_split.md` (rules 3 to 6); `final_eval.final_evaluation`; `notebooks/03_model_results.ipynb` cell 5 guard |
| 7 | Why is a saved model file never overwritten, and what do the hygiene tests check? What would you do to ship a better model? | `train.train_model`; `tests/test_repo_hygiene.py`; `CLAUDE.md` Layout |
| 8 | How did the team use AI tools, what does the course allow and forbid, and how was each AI-drafted file checked? What do you answer if the panel asks about a line you did not write? | `docs/ai_use_statement.md`; course rules A6 and A7 |
| 9 | Which functional requirements (FR1 to FR14) are met in the final version, which are not, and how do you know? Does the code match the class diagram? | `docs/requirements.md` section 4; `docs/design.md` status lines; the pages of the console |
| 10 | Name five limits of this project, with the document where each is written. What would you not claim to a bank? | `docs/sim_spec.md` ("What this data cannot show"); `docs/final_report.md` section 9; `README.md` ("Honest limits"); `docs/data_split.md` |

If you have time: what does the git history show about who did what, and what does it not show? (`docs/contributions.md`, `docs/progress_log.md`.) How is the rubric criterion "contribution evidence" met by each member?

---

## Shared questions (everyone)

Every member should answer these without notes.

1. Follow one transaction from the CSV to an alert on the analyst's screen: which files and which tables does it pass through?
2. What is the fraud rate in Shubha-Sim, how does it differ by type, and what does that tell you about the data and about the comparison with a real provider?
3. What are the three systems compared, and which is best on which metric? (Say the range of the test data each time.)
4. Why is a probability of 0.99 from this model not "a 99% chance of fraud"?
5. What are the three layers and why are they kept apart?
6. What does the analyst's decision do to the model today? (Nothing yet: it is stored for future retraining.)
7. What could go wrong if this were used at a real wallet provider?
8. What did you personally write, which function would you change first, and how would you test the change?
