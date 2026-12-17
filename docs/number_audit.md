# Number audit

Date: 2026-12-11. Rule 9 of `CLAUDE.md`: every number written in a document must come from running the project's code. This page lists the numbers of [`final_report.md`](final_report.md) (and the key numbers of `README.md` and `CLAUDE.md`), where each is used, and which file or command produced it.

**Method.** (1) Numbers copied from a file that project code generated (`docs/statistics_tables.md` from `python -m shubha.stats_report`, `docs/error_analysis_tables.md` from `python -m shubha.ai.error_analysis`, `experiments/runs.jsonl` from `shubha.tracking.log_run`, the data and results documents from the notebooks and commands named in them) were **only copied** by the author of the report. A script then searched each number in the named file; the column "Check" says whether it was found. The script is a few dozen lines and is not kept in the repository; it only reads files. (2) Numbers from commands that were run now are listed under "Commands run on 2026-12-11" with their output. (3) No number in the report was estimated by hand; a few ratios are derived and the calculation is named.

Where a table cell is formatted differently from its source (for example `442,290.23` against `442290.23`), the script accepted the comma-free form.

## Commands run on 2026-12-11

| What | Command | Result |
| --- | --- | --- |
| Full test suite | `PYTHONPATH=src:. python -m pytest -q -p no:cacheprovider` (Python 3.12, Linux) | `6303 passed, 1 skipped, 4 xfailed in 235.21s (0:03:55)` (run on 2026-12-17; `pytest --collect-only -q` lists 6308 tests = 6303 + 1 + 4) |
| Test files | `ls tests/test_*.py \| wc -l` | 92 |
| Real data check | 0.5429, 0.9113, 57.48%, 48.98%, 52.89%, 0.1286, 0.0348, 0.6046, 413,378 / 88,581 / 88,581 rows, 3,083 fraud rows, 1,510 / 1,117 / 1,573 alarms, 87.92%, 25.27% | Copied from the `real-ieee-*` lines of `experiments/runs.jsonl` (runs of gbm-ieee-v1, gbm-ieee-v2 and gbm-ieee-v3b; gbm-ieee-v3 is the same model as v3b and gave identical test numbers; the main model is gbm-ieee-v3b, chosen by validation PR-AUC; the test slice was scored four times), rounded to the digits shown, in `docs/real_data.md` and `docs/final_report.md` section 6.8. No other IEEE-CIS number is written in any document. Every number in that page's method is a constant in `src/shubha/ai/real_data.py`, `gbm.py`, `ranking_metrics.py` or `train_real.py`: split 70/15/15; 30 most frequent categories; 64-character cap on a category value; 5 amount bands; V rule 90% missing and 0.95 correlation on the first 50,000 training rows; 20,000-row read chunks; 64 bins (62 split points, one bin for missing); trees of depth 6 at most, 3,000 trees, 127 nodes, 2,000 features and a 64 MB file at most; defaults 400 trees, learning rate 0.08, depth 6, L2 5, 50 rows per leaf, row sampling 0.7, column sampling 0.5, early stopping after 30 trees, seed 42; minimum split gain 1e-9 and a 1e-12 floor on the hessian and on L2; edges from at most 200,000 values; a progress line every 10 trees; top 1% of scores; bounds 1e6 on scores and 1e15 on thresholds; names at most 100 characters (a version 90); floats rounded to 9 digits in the golden test; 95% Wilson intervals; advice of 8 GB of free RAM. The memory figures measured on synthetic tables are in the task report only, not in a document |
| Requirement counts | `grep -c '^\| FR' docs/requirements.md` and the same for `NFR` and `UC` | 13, 8, 9 |
| Scoring time, nb-v3 | `python -m shubha.web.benchmark --model models/nb_v3.json --n 2000 --runs <scratch file>` (Linux sandbox, in-process; the repository's `runs.jsonl` was not touched) | n 2000, mean 0.0016917 s (1.69 ms), median 0.0015883 s, p95 0.002268 s (2.27 ms), max 0.0073955 s (7.40 ms), meets NFR4: True |
| Commits at `db14e3e` | `git log db14e3e --oneline \| wc -l`, `git shortlog -sne db14e3e` | 109 commits, 66 without merges; per identity as in `docs/contributions.md` |
| Commits at the base of this branch (`e4ccb33`) | `git log e4ccb33 --oneline \| wc -l`, same with `--no-merges` | 122 and 79 |
| Merged pull requests | `git log db14e3e --grep='Merge pull request' --oneline \| wc -l` | 40 |
| Abstract length | script: words of the text between the headings "2 Abstract" and "3 Introduction" (`len(text.split())`, also enforced by `tests/test_final_docs.py`) | 150 |
| Report pages | `pdfinfo build/final_report.pdf` and `pdftotext` per page to find the page that starts with "12 Appendices" | 22 pages in all; the main text (sections 1 to 11) is pages 1 to 18 = 18 pages; the appendices are pages 19 to 22 = 4 pages (built on 2026-12-12 with the commands of the README) |
| Data files in git | `git ls-files \| grep -E '\.(csv\|db)$' \| wc -l` | 0 |
| Never-fraud accuracy | `python3 -c "print(round(100*(1-8213/6362620),2))"` | 99.87 |
| Figure sizes | `ls -l docs/figures` | each below 600 KB (checked by `tests/test_final_docs.py`) |

Demo-data screenshots: the numbers visible in `docs/figures/console_queue.png`, `console_dashboard.png` (a screenshot of the removed PaySim Performance page, kept in `docs/figures` but no longer used in the report), `console_try.png`, `console_threshold.png` (the removed What-if page, also kept but unused), `console_overview.png` (a screenshot of the removed Overview page, kept in `docs/figures` but no longer used in the report), `console_casefile.png` come from the invented demo data set (5,000 rows, seed 7) and are **not** used in any text of the report. `console_statistics_2.png` shows the real-data aggregates of `src/shubha/console/data/statistics.json`.

Dashboard and Evidence pages: every figure is produced by the page code at request time from a saved file. The Dashboard (`dashboard.py`) prints only numbers of `data/processed/real_dashboard.json`, written by `python -m shubha.ai.real_dashboard` from the model report and the data analysis of the real IEEE-CIS tables; it counts and divides nothing itself, it only formats them (percent, counts with separators) and picks one saved row of the threshold curve. The file does not exist in the repository, so no Dashboard number is written in any document (the PaySim performance figures of the earlier Performance page are the ones in Section 6 and 7 of the report). The "What the data says" cards and the forest plot of the Evidence page print values of `src/shubha/console/data/statistics.json` only (the same file as `docs/statistics_tables.md`), formatted with fixed digits by `evidence.py`; the page text itself contains no digit (a test checks it). The pipeline diagram on the About page has no number.

## Numbers of the report

| Group | Number | Used in section | Source | Check |
| --- | --- | --- | --- | --- |
| Data | 6,362,620 | Abstract, 4, 5 | `CLAUDE.md` | found in the file |
| Data | 8,213 | Abstract, 4 | `CLAUDE.md` | found in the file |
| Data | 0.129% | 3, 4 | `CLAUDE.md` | found in the file |
| Data | 1,272,524 | 4 | `CLAUDE.md` | found in the file |
| Data | 1,643 | 4 | `CLAUDE.md` | found in the file |
| Data | 106,570 | 4 | `CLAUDE.md` | found in the file |
| Data | 6.165% | 4, 9 | `docs/results.md` | found in the file |
| Data | 6,570 | 4, 6.3 | `docs/rules.md` | found in the file |
| Data | 5,090,096 | 6.3 | `docs/rules.md` | found in the file |
| Data | 100,000 | 4 | `CLAUDE.md` | found in the file |
| Data | 649,903 | 4 | `docs/data_split.md` | found in the file |
| Data | 621,544 | 4, 6.6 | `docs/data_split.md` | found in the file |
| Data | 1,077 | 4, 6.6 | `docs/data_split.md` | found in the file |
| Data | 566 | 4 | `docs/data_split.md` | found in the file |
| Data | 470 MB | 4 | `data/README.md` | found in the file |
| Data | 4,097 | 4, 5.3 | `data/README.md` | found in the file |
| Data | 532,909 | 4, 5.3 | `data/README.md` | found in the file |
| Data | 4,116 | 4, 5.3 | `data/README.md` | found in the file |
| Data | 2,237,500 | 4, 5.3 | `data/README.md` | found in the file |
| Data | 0.7688% | 4, 5.3 | `docs/statistics_tables.md` | found in the file |
| Data | 0.1840% | 4, 5.3 | `docs/statistics_tables.md` | found in the file |
| Data | 16 rows | 4 (amount 0, all fraud) | `data/README.md` | found in the file |
| Data | 0 duplicates removed | 4 | `docs/progress_log.md` | found in the file |
| Data | 6.36 million | 5.8, 3 (rounded 6,362,620) | rounding of 6,362,620 | recomputed from the source |
| Data | 99.87% | 4 (accuracy of never fraud) | python3: round(100*(1-8213/6362620),2) printed 99.87 | recomputed from the source |
| Statistics | 8,197 | 5.1 | `docs/statistics_tables.md` | found in the file |
| Statistics | 6,354,407 | 5.1 | `docs/statistics_tables.md` | found in the file |
| Statistics | 5.6098 | 5.1 | `docs/statistics_tables.md` | found in the file |
| Statistics | 4.7069 | 5.1 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.8074 | 5.1 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.7877 | 5.1 | `docs/statistics_tables.md` | found in the file |
| Statistics | 442290.23 | 5.1 (written 442,290.23) | `docs/statistics_tables.md` | found in the file |
| Statistics | 74684.72 | 5.1 (written 74,684.72) | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.0426 | 5.2 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.0248 | 5.2 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.0906 | 5.2 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.0438 | 5.2 | `docs/statistics_tables.md` | found in the file |
| Statistics | 19758.6 | 5.2 | `docs/statistics_tables.md` | found in the file |
| Statistics | 19425.8 | 5.2 | `docs/statistics_tables.md` | found in the file |
| Statistics | 14999563.0 | 5.2 | `docs/statistics_tables.md` | found in the file |
| Statistics | 14496284.4 | 5.2 | `docs/statistics_tables.md` | found in the file |
| Statistics | -2.129 | 5.2 | `docs/statistics_tables.md` | found in the file |
| Statistics | -3.309 | 5.2 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.000275% | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.178426% | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.189656% | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.745701% | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.792607% | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.009271% | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.000179% | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.126322% | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.131902% | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.1291% | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.9030 | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.8855 | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.9205 | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 7.9978 | 5.3, 5.4 | `docs/statistics_tables.md` | found in the file |
| Statistics | 7.6821 | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 8.3265 | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 101.1867 | 5.4 | `docs/statistics_tables.md` | found in the file |
| Statistics | 8216.13 | 5.4 (8,216.13) | `docs/statistics_tables.md` | found in the file |
| Statistics | 103.7214 | 5.4 | `docs/statistics_tables.md` | found in the file |
| Statistics | 41224999611.0 | 5.4 (41,224,999,611.0) | `docs/statistics_tables.md` | found in the file |
| Statistics | 1.1464 | 5.4 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.7915 | 5.4 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.5829 | 5.4 | `docs/statistics_tables.md` | found in the file |
| Statistics | 1.0251 | 5.4 | `docs/statistics_tables.md` | found in the file |
| Statistics | 22082.5357 | 5.5 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.0589 | 5.5 | `docs/statistics_tables.md` | found in the file |
| Statistics | 53.48 | 5.5 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.0411 | 5.6 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.0403 | 5.6 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.0419 | 5.6 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.0362 | 5.6 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.0354 | 5.6 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.0370 | 5.6 | `docs/statistics_tables.md` | found in the file |
| Statistics | 8,012 | 5.7 | `docs/statistics_tables.md` | found in the file |
| Statistics | 1,180,062 | 5.7 | `docs/statistics_tables.md` | found in the file |
| Statistics | 1,582,134 | 5.7 | `docs/statistics_tables.md` | found in the file |
| Statistics | 4.533 | 5.7 | `docs/statistics_tables.md` | found in the file |
| Statistics | 4.339 | 5.7 | `docs/statistics_tables.md` | found in the file |
| Statistics | 4.735 | 5.7 | `docs/statistics_tables.md` | found in the file |
| Statistics | 48.667 | 5.7 | `docs/statistics_tables.md` | found in the file |
| Statistics | 42.064 | 5.7 | `docs/statistics_tables.md` | found in the file |
| Statistics | 56.306 | 5.7 | `docs/statistics_tables.md` | found in the file |
| Statistics | 4.060 | 5.7 | `docs/statistics_tables.md` | found in the file |
| Statistics | 3.881 | 5.7 | `docs/statistics_tables.md` | found in the file |
| Statistics | 4.247 | 5.7 | `docs/statistics_tables.md` | found in the file |
| Statistics | 1.0365 | 5.7 (VIF 1.04) | `docs/statistics_tables.md` | found in the file |
| Statistics | 2,770,393 | 5.7 | `docs/statistics_tables.md` | found in the file |
| Statistics | 6f4328676fd2 | Section 5 intro (fingerprint) | `docs/statistics_tables.md` | found in the file |
| Statistics | 1,399,284 | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 2,151,495 | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 41,432 | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 185 | 5.7 (fraud rows not emptied) | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.0000% | 5.3 | `docs/statistics_tables.md` | found in the file |
| Statistics | 0.561 | 5.7 (linearity R squared) | `docs/statistics.md` | found in the file |
| Statistics | 1.15 | 5.7 (largest gap) | `docs/statistics.md` | found in the file |
| Statistics | 6,362,604 | 5.6 | `docs/statistics.md` | found in the file |
| Statistics | 13 iterations | 5.7 | `src/shubha/console/data/statistics.json` | found in the file |
| AI | 97.7% | 6.3, 6.4, 9 | `docs/rules.md` | found in the file |
| AI | 79.9% | 6.3 | `docs/rules.md` | found in the file |
| AI | 48.3% | 6.3 | `docs/rules.md` | found in the file |
| AI | 6.2% | 6.3 | `docs/rules.md` | found in the file |
| AI | 12.1% | 6.3 | `docs/rules.md` | found in the file |
| AI | 50.8% | 6.3 | `docs/rules.md` | found in the file |
| AI | 943,438 | 6.3 | `docs/rules.md` | found in the file |
| AI | 240 | 6.4 (input combinations) | `docs/experiments.md` | found in the file |
| AI | 99.01% to 99.86% | 6.4, 6.7 | `docs/feature_search.md` | found in the file |
| AI | 21,314 | 6.5, 6.7 | `docs/experiments.md` | found in the file |
| AI | 1,310 | 6.5 | `docs/experiments.md` | found in the file |
| AI | 1,292 | 6.5, 6.7, 9 | `docs/feature_search.md` | found in the file |
| AI | 98.33% | 6.5 | `docs/feature_search.md` | found in the file |
| AI | 1,314 | 6.7, 9 | `docs/feature_search.md` | found in the file |
| AI | 1,265,882 | 6.7 | `docs/feature_search.md` | found in the file |
| AI | 401 | 6.7 | `docs/feature_search.md` | found in the file |
| AI | 97,541 | 6.2, 9 | `docs/experiments.md` | found in the file |
| AI | 0.1504 | 9 | `docs/experiments.md` | found in the file |
| AI | 432 | 6.6 | `docs/results.md` | found in the file |
| AI | 79.03% | 6.6 | `docs/results.md` | found in the file |
| AI | 99.09% | 6.6 | `docs/results.md` | found in the file |
| AI | 87.93% | 6.6 | `docs/results.md` | found in the file |
| AI | 11.35% | 6.6 | `docs/results.md` | found in the file |
| AI | 20.37% | 6.6 | `docs/results.md` | found in the file |
| AI | 14 false alarms per simulated day | 6.6 | docs/results.md says 432/31 = about 14 (copied) | recomputed from the source |
| AI held-out | nb-v1 TP = 1,071 | 6.6 table | experiments/runs.jsonl run final-test-nb-v1 (range 251-743) | recomputed from the source |
| AI held-out | nb-v1 FP = 206 | 6.6 table | experiments/runs.jsonl run final-test-nb-v1 (range 251-743) | recomputed from the source |
| AI held-out | nb-v1 FN = 6 | 6.6 table | experiments/runs.jsonl run final-test-nb-v1 (range 251-743) | recomputed from the source |
| AI held-out | nb-v1 precision = 83.87% | 6.6 table, Abstract | experiments/runs.jsonl run final-test-nb-v1, precision x 100, 2 decimals | recomputed from the source |
| AI held-out | nb-v1 recall = 99.44% | 6.6 table, Abstract | experiments/runs.jsonl run final-test-nb-v1, recall x 100, 2 decimals | recomputed from the source |
| AI held-out | nb-v1 f1 = 90.99% | 6.6 table, Abstract | experiments/runs.jsonl run final-test-nb-v1, f1 x 100, 2 decimals | recomputed from the source |
| AI held-out | nb-v3 TP = 1,046 | 6.6 table | experiments/runs.jsonl run final-test-nb-v3 (range 251-743) | recomputed from the source |
| AI held-out | nb-v3 FP = 0 | 6.6 table | experiments/runs.jsonl run final-test-nb-v3 (range 251-743) | recomputed from the source |
| AI held-out | nb-v3 FN = 31 | 6.6 table | experiments/runs.jsonl run final-test-nb-v3 (range 251-743) | recomputed from the source |
| AI held-out | nb-v3 precision = 100.00% | 6.6 table, Abstract | experiments/runs.jsonl run final-test-nb-v3, precision x 100, 2 decimals | recomputed from the source |
| AI held-out | nb-v3 recall = 97.12% | 6.6 table, Abstract | experiments/runs.jsonl run final-test-nb-v3, recall x 100, 2 decimals | recomputed from the source |
| AI held-out | nb-v3 f1 = 98.54% | 6.6 table, Abstract | experiments/runs.jsonl run final-test-nb-v3, f1 x 100, 2 decimals | recomputed from the source |
| AI held-out | rules only TP = 1,074 | 6.6 table | experiments/runs.jsonl run final-test-nb-v3, key rules_only | recomputed from the source |
| AI held-out | rules only FP = 6,411 | 6.6 table | experiments/runs.jsonl run final-test-nb-v3, key rules_only | recomputed from the source |
| AI held-out | rules only FN = 3 | 6.6 table | experiments/runs.jsonl run final-test-nb-v3, key rules_only | recomputed from the source |
| AI held-out | rules only precision = 14.35% | 6.6 table, Abstract | experiments/runs.jsonl run final-test-nb-v3, rules_only.precision | recomputed from the source |
| AI held-out | rules only recall = 99.72% | 6.6 table, Abstract | experiments/runs.jsonl run final-test-nb-v3, rules_only.recall | recomputed from the source |
| AI held-out | rules only f1 = 25.09% | 6.6 table, Abstract | experiments/runs.jsonl run final-test-nb-v3, rules_only.f1 | recomputed from the source |
| AI held-out | never fraud: TP 0, FP 0, FN 1,077 | 6.6 table | derived: FN = the 1,077 fraud rows of the held-out range (TP + FN of nb-v3 = 1,046 + 31) | recomputed from the source |
| Error analysis | 96.91% | 6.7 | `docs/error_analysis_tables.md` | found in the file |
| Error analysis | 99.70% | 6.7 | `docs/error_analysis_tables.md` | found in the file |
| Error analysis | 95.72% | 6.7 | `docs/error_analysis_tables.md` | found in the file |
| Error analysis | 81.82% | 6.7 | `docs/error_analysis_tables.md` | found in the file |
| Error analysis | 225 | 6.7 | `docs/error_analysis_tables.md` | found in the file |
| Error analysis | 207 | 6.7 | `docs/error_analysis_tables.md` | found in the file |
| Error analysis | misses by type 20 / 2; by state 13 / 7 / 2; no rule fired 4; very_high 18 | 6.7 | docs/error_analysis_tables.md slice tables (FN columns) | recomputed from the source |
| System | 92 test files | 8.3 | ls tests/test_*.py | wc -l | command run on 2026-12-12 |
| System | 13 FR, 8 NFR, 9 UC | 7.1, 7.2 | grep -c '^| FR' / '^| NFR' / '^| UC' docs/requirements.md gave 13, 8, 9 | command run on 2026-12-11 |
| System | 0.006565 | 8.3 (6.57 ms, nb-v2, Windows laptop) | `docs/experiments.md` | found in the file |
| System | 5,000 rows | 8.2 | `README.md` | found in the file |
| System | 3% | 8.2 | `README.md` | found in the file |
| Contributions | 109 | Appendix A | `docs/contributions.md` | found in the file |
| Contributions | 66 | Appendix A | `docs/contributions.md` | found in the file |
| Contributions | 40 merge | Appendix A | `docs/contributions.md` | found in the file |
| Contributions | 97 / 55 | Appendix A | `docs/contributions.md` | found in the file |
| Contributions | 2 / 2 | Appendix A | `docs/contributions.md` | found in the file |
| Contributions | 3 / 3 | Appendix A | `docs/contributions.md` | found in the file |
| Contributions | 7 / 6 | Appendix A | `docs/contributions.md` | found in the file |
| Contributions | 2026-12-01 | Appendix A | `docs/contributions.md` | found in the file |
| Contributions | 2026-11-30 | Appendix A | `docs/contributions.md` | found in the file |
| Contributions | 2026-11-28 | Appendix A | `docs/contributions.md` | found in the file |

## How often accounts repeat in the console range (case file wording)

The case file says "In PaySim most sending accounts appear once; receiving accounts repeat much more often". The numbers behind that sentence were measured with SQLite on the console database built from the real `console_range.csv` (steps 1 to 250), on 2026-12-11. The measurement was made by the project coordinator on the project owner's computer, not by the agent that wrote this page: the agent had no access to that database and did not run the queries on real data. The queries are in [`queries/console_range_repeats.sql`](queries/console_range_repeats.sql) (read-only, only `transactions` and `transaction_types`; a test checks that the file parses and runs on a tiny invented database). Re-run it to confirm before you quote the numbers elsewhere.

| What | Query in the file | Result |
| --- | --- | --- |
| TRANSFER and CASH_OUT rows | 1 | 284,986 |
| Distinct receivers among them | 2 | 143,514 |
| Receivers that receive more than once | 3 | 68,376 (47.6% of 143,514: `python3 -c "print(round(100*68376/143514,1))"`) |
| Distinct senders among those rows | 4 | 284,971 of the 284,986 rows |
| Senders that send more than once (all types, steps 1 to 250) | 5 | 96 |

The sentence on the page uses only these figures; the page itself prints none of them. The earlier wording (99,624 repeating receivers, "about 650,000" rows) was not measured and was removed.

## Key numbers of README.md and CLAUDE.md

The "Key numbers" of `CLAUDE.md` (6,362,620 rows; 8,213 fraud; test set 1,272,524 rows with 1,643 fraud; train sample 106,570 rows with 6.165% fraud; precision 79.03%, recall 99.09%, F1 87.93% and rules only precision 11.35% for nb-v1 on the whole test set; amounts about 8.0x larger with 95% interval 7.68 to 8.33 and Cohen's d 1.15) were each found in `docs/results.md`, `docs/statistics.md`, `docs/statistics_tables.md` or `data/README.md` (the same files as above) and agree with `experiments/runs.jsonl` (run `final-test-nb-v1`). They were copied, not recomputed, because the raw data files are not in this repository: re-running `python -m shubha.stats_report --check` and the notebooks needs `data/processed/clean.csv`.

## What was not recomputed

The data, cleaning, sampling and training numbers (for example the 6,570 fraud rows of the train pool, the 106,570 training rows, the validation counts) need the real PaySim files, which are not in the repository and were not available where this report was written. They were copied from the generated files named above. The team should re-run the commands in `README.md` on the real data and compare, as part of the clean-machine check (report, Appendix C).
