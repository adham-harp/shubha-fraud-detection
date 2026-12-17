# Viva study guide

Date: 2026-12-11. Updated 2026-12-16: questions 11 to 16 of Area 2 cover the real-data check.

**Read this first.** Every member must read, run and understand their own code (course rules A6 and A7). The viva on demo day is individual: 15 of the 20 individual marks are for explaining your own work and answering follow-up and "what if" questions, and a student who cannot explain any part of the work they claim is referred to the project committee, whatever the team's mark. AI tools are not allowed during the viva.

**This guide is a study aid, not an answer sheet.** It lists the questions a panel can reasonably ask and the file and function where the answer can be found in this repository. It does not give the answers. If you can only repeat a sentence from a document, you do not yet understand it: close the file and explain it again in your own words, then change one thing in the code (a number, a threshold, a test) and predict what happens before you run it.

## How to use it

1. For your own area, open every file in the list, run it, and tick the box only when you can explain it out loud in two or three plain sentences, without reading.
2. For each question, find the answer in the named file first, then say it aloud. Then answer the "what if".
3. Practise with a teammate who asks the question in different words and interrupts you. The panel will do the same.
4. Learn the limits as well as the results. "We do not know" and "this is a limit of PaySim" are good answers when they are true. A wrong confident answer is the worst answer.
5. The areas below follow the lead roles in `README.md`. They show where to start, not what you are allowed to know. If you wrote or changed a file outside your area, add it to your list. Every member should also be able to answer the shared questions at the end.

Run the tests once, so you know what "green" looks like: `python -m pytest` (see `docs/testing.md`).

---

## Area 1: data and statistics

Files: `src/shubha/cleaning.py`, `src/shubha/sampling.py`, `src/shubha/stats.py`, `src/shubha/stats_report.py`, `src/shubha/console/statistics_page.py`, `notebooks/00_data_inspection.ipynb`, `notebooks/01_eda.ipynb`, `notebooks/02_statistics.ipynb`, `data/README.md`, `docs/statistics.md`, `docs/statistics_tables.md`, `docs/data_split.md`, tests `tests/test_cleaning.py`, `tests/test_sampling.py`, `tests/test_stats.py`, `tests/test_stats_regression.py`, `tests/test_stats_report.py`, `tests/test_statistics_page.py`.

Can you explain this in plain words?

- [ ] What each PaySim column means, and what `step` is (`data/README.md`).
- [ ] What `clean()` does and what it refuses to do (`cleaning.clean`, `check_no_negative_money`, `fix_label`).
- [ ] How the test set is cut and how the training sample is built (`sampling.build_sample`).
- [ ] Each function in `stats.py`: what goes in, what comes out, and what the number means.
- [ ] The two statistical questions, the method for each, and the result in one sentence each (`docs/statistics.md`).

Questions:

| # | Question and "what if" | Where to look |
| --- | --- | --- |
| 1 | Why is the test set cut before the training sample is built? What would happen to the results if you balanced first and split afterwards? | `sampling.build_sample`, module docstring; `CLAUDE.md` rule 2 |
| 2 | What does "stratified" mean here, and what is the seed for? What if the seed were different: which numbers would change, and which would not? | `sampling.stratified_split`; `CLAUDE.md` key numbers |
| 3 | Why is the training sample under-sampled but the test set left at the natural 0.129% fraud rate? What would precision look like if you tested on a 50/50 set? | `sampling.undersample`; `docs/results.md` |
| 4 | Why does the cleaning script keep the 16 rows with amount 0 and stop with an error on a negative amount instead of deleting the row? | `cleaning.clean` (comments), `cleaning.check_no_negative_money`; `docs/statistics.md` section 1 |
| 5 | Why Welch's t-test and not Student's? What changes if the two variances really are equal? | `stats.welch_mean_diff_ci` (docstring); `docs/statistics.md` section 1 |
| 6 | Why was the test done on log10 of the amount, and why were the zero amounts left out of that analysis? How do you read "8 times larger, 95% confidence interval 7.68 to 8.33"? What does 95% mean, and what does it not mean? | `docs/statistics.md` section 2; `notebooks/02_statistics.ipynb` |
| 7 | What does Mann-Whitney add to Welch? What are CLES and the rank-biserial correlation, and what does `_check_u` protect against? | `stats.common_language_effect_size`, `stats.rank_biserial`, `stats._check_u` |
| 8 | Why the Wilson interval and not the Wald interval? What does Wilson give when there are 0 frauds in 1.4 million rows, and what would Wald give? | `stats.wilson_interval` (the `successes == 0` branch); `docs/statistics.md` section 3 |
| 9 | Cohen's d is 1.15 (large) but Cramer's V is only 0.059 (small). Are these contradictory? What does each one measure? | `stats.cohens_d`, `stats.cramers_v`; `docs/statistics.md` sections 2 and 3 |
| 10 | With 6.36 million rows every p-value is about 0. Why do the documents still report effect sizes and intervals, and why did we not use Shapiro-Wilk? Which assumption of the tests is violated by this data (hint: repeated accounts, paired transfer and cash-out)? | `docs/statistics.md` sections 1, 2 "Limitations", 4 |
| 11 | The regression gives an odds ratio of 48.667 for "account emptied" and 4.533 per tenfold amount. What is an odds ratio and what does "holding the other term fixed" mean? Why were only TRANSFER and CASH_OUT rows used, what is quasi-separation, and what would the code do if it happened? Which assumption of the regression is not met, and which is not met by the data as a whole? | `docs/statistics.md` section 5; `docs/statistics_tables.md`; `stats.logistic_fit`, `stats.firth_fit` |

If you have time: how are the distribution fits judged (KS distance, AIC), and why does the normal fit fail for legitimate amounts? (`stats.fit_distributions`, `docs/statistics.md` section 4.)

---

## Area 2: AI

Files: `src/shubha/ai/naive_bayes.py`, `features.py`, `features_v2.py`, `feature_sets.py`, `rules.py`, `evaluate.py`, `train.py`, `balancing.py`, `thresholds.py`, `explain.py`, `calibration.py`, `final_eval.py`, `src/shubha/ai/gbm.py`, `ai/real_data.py`, `ai/train_real.py`, `ai/ranking_metrics.py`, `ai/registry.py`, `src/shubha/tracking.py`, `docs/features.md`, `docs/rules.md`, `docs/results.md`, `docs/experiments.md`, `docs/feature_search.md`, tests `tests/test_naive_bayes.py`, `test_rules.py`, `test_evaluate.py`, `test_train.py`, `test_explain.py`, `test_calibration.py`.

Can you explain this in plain words?

- [ ] The AI task: what goes in (features), what comes out (probability, verdict, reasons), and why AI is needed instead of rules alone.
- [ ] How `NaiveBayes.fit` learns (it counts) and how `predict_proba` turns counts into a probability.
- [ ] The three rules and what each one catches (`rules.py`, `docs/rules.md`).
- [ ] How the threshold is chosen, step by step (`evaluate.choose_threshold`, `train.select_threshold`).
- [ ] The three baselines and the metrics: precision, recall, F1, and what accuracy hides.
- [ ] What `final_eval.py` does and why it has guards.

Questions:

| # | Question and "what if" | Where to look |
| --- | --- | --- |
| 1 | What does Naive Bayes assume? Which of our features are probably not independent, and what does that do to the probabilities (not only to the ranking)? | `naive_bayes.py` module docstring; `docs/experiments.md` section 3 "Limit" |
| 2 | Why do we add logarithms instead of multiplying probabilities? Why does `predict_proba` subtract the largest score before `exp`? | `NaiveBayes._log_scores`, `predict_proba` |
| 3 | What is Laplace smoothing? What would happen with `alpha` very small, and what happens when a value never appeared in training or appears only for one class? | `NaiveBayes._log_likelihood`, constructor (`alpha`) |
| 4 | How does an alert get its reasons? What is a log-likelihood ratio, and what does "about 97,541 times more common among fraud" mean? What if no value looks like fraud? | `NaiveBayes.log_likelihood_ratios`, `explain.explain_reasons`, `explain._times` |
| 5 | Why is the threshold chosen on a validation split of the training sample and never on the test set? What if you had picked it by looking at the test results? | `train.select_threshold`, `evaluate.choose_threshold`; `CLAUDE.md` rule 2; `docs/data_split.md` rule 1 |
| 6 | The nb-v3 threshold is 0.9. Is 0.9 the best threshold? Which rule picked it, and what does the table of tied thresholds say? | `evaluate.choose_threshold` docstring; `docs/experiments.md` section 6 |
| 7 | Why compare with "never fraud" and "rules only"? Why is accuracy useless here? What do precision and recall each tell the analyst? What changes if the cost of a missed fraud is 100 times a false alert? | `docs/results.md`; `evaluate.precision_recall_f1`; `thresholds.cost_threshold`; `docs/experiments.md` section 1 |
| 8 | What does balancing change? Why did all five strategies give the same validation alerts, and why is SMOTE not useful for this model? Why must balancing never touch the test set? | `balancing.resample`, `balancing.smote`; `docs/experiments.md` section 1 |
| 9 | Probabilities are "inflated". Why, and what does `correct_prior` do? Why does it not change the ranking or the alerts? | `calibration.correct_prior` (module docstring); `docs/experiments.md` section 3 |
| 10 | Why did the features change from 4 to 3 (nb-v1 to nb-v3)? Which false alarms led to `orig_state`? Why is the held-out range "not fully untouched" for nb-v3, and how does `final_evaluation` stop a second look? | `features_v2.orig_state`; `docs/feature_search.md`; `final_eval.final_evaluation`; `docs/data_split.md` |
| 11 | Why is there a second model (gradient boosting) and a separate pipeline for IEEE-CIS? Why not train one model on PaySim and IEEE-CIS together? What did the team see when it tried? | `docs/real_data.md` "Status" and "Limits"; `ai/train_real.py` |
| 12 | How does a gradient boosting model learn compared with Naive Bayes? What are a tree, a leaf value, the learning rate and L2 in `gbm.py`, and why are values put into 64 bins? | `ai/gbm.py` module docstring, `fit`, the bin and histogram code |
| 13 | The real-data split is by time, not random. Why? What would a random split do to the result, and where are thresholds and early stopping chosen? | `ai/real_data.py` (split, `train_real`), `docs/real_data.md` "Method" |
| 14 | PaySim recall is above 99%, the IEEE-CIS gradient boosting is far lower. Why are the two not comparable, and what does "PR-AUC" say that accuracy does not? What is the PR-AUC of "never fraud"? | `ai/ranking_metrics.py`; the lines `real-ieee-*` in `experiments/runs.jsonl`; `docs/real_data.md` "Status" |
| 15 | Why does `train_real` refuse a second run on the same file and version? Why is the test slice scored once, and what limit does the document admit about that slice? | `train_real` repeat guard; `docs/real_data.md` limit 1 |
| 16 | The API still serves only Naive Bayes. Why, and what would be needed to serve the gradient boosting model? Why is the model file not committed? | `web/settings.py`; `ai/registry.py`; `.gitignore`; `docs/real_data.md` |

If you have time: why is a model saved as JSON counts and not as a pickle file (`NaiveBayes.save`)? How does a model record which feature set it needs (`feature_sets.extractor_for`), and what goes wrong if a scorer used the wrong one?

---

## Area 3: database and web

Files: `src/shubha/db/schema.sql`, `db/load.py`, `src/shubha/web/app.py`, `web/scorer.py`, `web/settings.py`, `web/wsgi.py`, `web/smoke.py`, `web/benchmark.py`, `src/shubha/console/app.py`, `console/queries.py`, `console/metrics.py`, `console/threshold.py`, `console/dashboard.py`, `console/results.py`, `console/try_ai.py`, `console/about.py`, `console/statistics_page.py`, `console/settings.py`, `console/templates/`, `console/static/`, `src/shubha/console_range.py`, `src/shubha/replay_score.py`, `src/shubha/replay.py`, `docs/er_diagram.mmd`, `docs/3nf_explanation.md`, `docs/design.md`, tests `test_schema.py`, `test_load.py`, `test_web.py`, `test_web_settings.py`, `test_scenarios_api.py`, `test_console.py`, `test_scenarios_console.py`, `test_threshold.py`, `test_dashboard.py`, `test_try_ai.py`, `test_about.py`, `test_statistics_page.py`.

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
| 3 | Why must SQL use `?` placeholders? Show one place where a value reaches SQL and one place where the SQL text itself is assembled, and explain why that second one is safe. | `web/app.py` (`INSERT_SQL`, `DECIDE_SQL`); `db/load.py` (`COUNT_QUERIES`); `console/metrics._build_sql` |
| 4 | Why does the loader refuse an existing database, build into a `.loading` file and then replace it? What does `--rebuild` delete, and why is that dangerous on the console database? | `load.load_csv`, `load.create_database`; `README.md` "Console data" |
| 5 | What does `validate` reject, and why is a `bool` rejected as a number? What is the request size limit for? What does the caller see when the model crashes, and why not the real error text? | `web/app.py` (`validate`, `_is_number`, `MAX_BODY_BYTES`, `unexpected_error`) |
| 6 | How is the API key checked, and why `hmac.compare_digest` and not `==`? What does the API do with no key, and what is `SHUBHA_ALLOW_NO_AUTH` for? Why is the key checked before the body is read? | `app.is_authorized`, `app.create_app` (`reject_unauthorized`); `web/settings.read_api_key` |
| 7 | How does the API make sure that one prediction gets only one decision, even if two analysts click at the same time? What status codes can `POST /decisions` return? | `app.save_decision`, `DECIDE_SQL`; `README.md` decisions table |
| 8 | Why does `/score` check that a request matches the stored transaction when it carries a `transaction_id`? What error would silently go into the training data without that check? | `app.find_stored_transaction`, `app.matches_stored` |
| 9 | What is CSRF? Show where the console creates the token, where it checks it, and which requests need it. What do `SameSite=Strict`, `HttpOnly` and the Content-Security-Policy each add? | `console/app.py` (`csrf_token`, `csrf_ok`, `decide`, session config, `CSP`) |
| 10 | Why does the console never import the model, and why does it save decisions only through the API? What does the analyst see if the API is down, and what still works? | `console/app.py` (`decide`, the `except` and `SAVE_FAILED`); `console/settings.warn_if_api_down`; `README.md` "Analyst console" |

If you have time: how does the console stop the queue from reading `fraud_labels` (`queries._deny_label_reads`), and why is `metrics.py` the only exception and why only two columns (`metrics._label_authorizer`)? What does the login do against session fixation (`session.clear()`) and guessing (the one-second delay)? Why are there two databases (`data/shubha.db` and `data/console.db`)?

---

## Area 4: quality, documentation and integration

Files: `tests/` (all), `.github/workflows/python-app.yml`, `CONTRIBUTING.md`, `README.md`, `ROADMAP.md`, `docs/testing.md`, `docs/requirements.md`, `docs/design.md`, `docs/data_split.md`, `docs/ai_use_statement.md`, `docs/progress_log.md`, `docs/contributions.md`, `.claude/agents/`, `src/shubha/tracking.py`, `experiments/runs.jsonl`, `tests/test_repo_hygiene.py`.

Can you explain this in plain words?

- [ ] The three test levels, and what each one can and cannot catch (`docs/testing.md`).
- [ ] How a change travels from a branch to `main` (branch, tests, pull request, review, merge) and what the rules in `CLAUDE.md` forbid.
- [ ] Where every number in the documents comes from (`tracking.log_run`, `runs.jsonl`, rule 9).
- [ ] The test-set rules and the history of how the held-out range was used (`docs/data_split.md`).
- [ ] What the requirements promise (FR1 to FR13) and which ones exist in the final version.
- [ ] What `docs/ai_use_statement.md` says: which tools, for what, how the output was checked.

Questions:

| # | Question and "what if" | Where to look |
| --- | --- | --- |
| 1 | What are the three test levels and why do we need all three? What does a smoke test find that a unit test cannot? | `docs/testing.md`; `web/smoke.py` |
| 2 | What is a strict `xfail` and why do we have some instead of deleting or weakening failing tests? What happens to the suite when the bug behind one is fixed? | `docs/testing.md` (xfail paragraph); `tests/test_scenarios_console.py`; `CLAUDE.md` rule 3 |
| 3 | How do we know the repository runs from a clean machine? What does the CI workflow run, and what would make it fail? | `.github/workflows/python-app.yml`; `README.md` "Installation"; `docs/progress_log.md` |
| 4 | Why one branch and one pull request per task, and never a push to `main`? Who reviews, and which review steps are done by people and which by review agents? Be honest about which is which. | `CONTRIBUTING.md` sections 3 and 5; `docs/testing.md` (review agents table); `.claude/agents/` |
| 5 | Where does every number in `docs/results.md` or `docs/experiments.md` come from? Pick one number and trace it back to the command that produced it. | `tracking.log_run`, `tracking.runs_table`; `experiments/runs.jsonl`; `CLAUDE.md` rule 9 |
| 6 | The held-out range has been scored three times. Say when, why that matters, and what is still valid. What stops a fourth time? | `docs/data_split.md` (last section and rule 5); `final_eval.final_evaluation`; `notebooks/03_model_results.ipynb` cell 5 guard |
| 7 | Why is a saved model file never overwritten, and what do the hygiene tests check? What would you do to ship a better model? | `train.train_model`; `tests/test_repo_hygiene.py`; `CLAUDE.md` Layout |
| 8 | How did the team use AI tools, what does the course allow and forbid, and how was each AI-drafted file checked? What do you answer if the panel asks about a line you did not write? | `docs/ai_use_statement.md`; course rules A6 and A7 |
| 9 | Which functional requirements (FR1 to FR13) are met in the final version, which are not, and how do you know? Does the code match the class diagram? | `docs/requirements.md` section 4; `docs/design.md` status lines; the pages of the console |
| 10 | Name five limits of this project, with the document where each is written. What would you not claim to a bank? | `docs/feature_search.md` "What this means"; `docs/experiments.md` "Limits"; `README.md` "Analyst console" limits; `docs/data_split.md` |

If you have time: what does the git history show about who did what, and what does it not show? (`docs/contributions.md`, `docs/progress_log.md`.) How is the rubric criterion "contribution evidence" met by each member?

---

## Shared questions (everyone)

Every member should answer these without notes.

1. Follow one transaction from the CSV to an alert on the analyst's screen: which files and which tables does it pass through?
2. What is the fraud rate in PaySim, in which types does fraud occur, and what does that tell you about the data?
3. What are the three systems compared, and which is best on which metric? (Say the range of the test data each time.)
4. Why is a probability of 0.99 from this model not "a 99% chance of fraud"?
5. What are the three layers and why are they kept apart?
6. What does the analyst's decision do to the model today? (Nothing yet: it is stored for future retraining.)
7. What could go wrong if this were used at a real wallet provider?
8. What did you personally write, which function would you change first, and how would you test the change?
