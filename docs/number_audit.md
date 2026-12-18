# Number audit

Date: 2026-12-18. Rule 9 of `CLAUDE.md`: every number written in a document must come from running the project's code. This page lists the numbers of [`final_report.md`](final_report.md) and the key numbers of `README.md` (and `docs/features.md`, `docs/statistics.md`), where each is used, and which file or command produced it.

**Method.** (1) Numbers copied from a file that project code generated (`docs/statistics_tables.md` from `python -m shubha.stats_report`, `docs/error_analysis_tables.md` from `python -m shubha.ai.error_analysis`, `experiments/runs.jsonl` from `shubha.tracking.log_run`) were only copied. (2) Counts of the data files were made with pandas on the files that `python -m shubha.sim.generator` and `python -m shubha.sim.prepare` wrote. A script then formatted each number from its source (the run, the JSON file or the table) and searched the written form in `final_report.md`; the column "Check" says whether it was found and equal to its source. The script is a few dozen lines and is not kept in the repository; it only reads files. `tests/test_final_docs.py` repeats the main checks (the held-out numbers, the counts and the test count) on every run. (3) Numbers that are constants of the specification (600,000 rows, 720 steps, 40,000 customers, 2,000 merchants, 500 agents, the per-type fraud rates, the mechanism shares 55%, 30% and 15%, the seed 2026) are in [`sim_spec.md`](sim_spec.md) and are only quoted.

## Commands run on 2026-12-18

The suite has 76 test files.

| What | Command | Result |
| --- | --- | --- |
| Full test suite | `PYTHONPATH=src:. python -m pytest -q -p no:cacheprovider` (Python 3.12, Linux) | `5,775 passed, 5 skipped, 4 xfailed in 234s` (`pytest --collect-only -q` lists 5,784 tests = 5,775 + 5 + 4) |
| Test files | `ls tests/test_*.py \| wc -l` | 76 |
| Data | `python -m shubha.sim.generator --out data/raw/shubha_sim.csv` then `python -m shubha.sim.prepare --input data/raw/shubha_sim.csv --out data/processed/sim` | the four files of `data/processed/sim/`; counts below |
| Training | `python -m shubha.ai.train --train data/processed/sim/train_sample.csv --out models/nb_v4.json --version nb-v4 --features v3` | runs `validation-nb-v4` and `train-nb-v4` in `experiments/runs.jsonl` (logged 2026-12-18 17:08 UTC by the coordinator before this audit; this audit read them and did not re-run training) |
| Final evaluation | `python -m shubha.ai.final_eval --test data/processed/sim/test_natural.csv --model models/nb_v4.json` | the two `final-test-nb-v4` runs of the log (all steps and the held-out range, logged 17:14 UTC; not re-run: a second look is refused) |
| Timing | `python -m shubha.web.benchmark --model models/nb_v4.json --n 2000` | run `nfr4-timing` (logged 17:14 UTC; in-process, Linux, without network) |
| Statistics | `python -m shubha.stats_report --input data/processed/sim/train_sample.csv --out <scratch file> --markdown <scratch file>` | every block of the result equals `src/shubha/console/data/statistics.json` (the tables were then copied to `docs/statistics_tables.md`; the date line differs) |
| Error analysis | `python -m shubha.ai.error_analysis --train data/processed/sim/train_sample.csv --out docs/error_analysis_tables.md --features v3` | `docs/error_analysis_tables.md` (about 30 s) |
| Requirement counts | `grep -c '^\| FR' docs/requirements.md` and the same for `NFR` and `UC` | 15, 8, 9 |
| Abstract length | script: words of the text between the headings "2 Abstract" and "3 Introduction" (`len(text.split())`, also enforced by `tests/test_final_docs.py`) | 150 |
| Data files in git | `git ls-files \| grep -E '\.(csv\|db)$' \| wc -l` | 0 |
| Figure sizes | `ls -l docs/figures` | each below 600 KB (checked by `tests/test_final_docs.py`) |

Screenshots: the files in `docs/figures/` were taken before the move to Shubha-Sim (on an invented demo data set and on the earlier data) and are to be re-taken on the Shubha-Sim console; no number of a screenshot is used in any text. `docs/queries/console_range_repeats.sql` is kept (a test parses it) but no number measured with it is used in any document.

## Numbers of the report

| Group | Number | Used in section | Source | Check |
| --- | --- | --- | --- | --- |
| Data | 600,000 | 4, abstract | line count of `data/raw/shubha_sim.csv` minus the header | ok |
| Data | training sample: 480,000 rows, 186,097 fraud | 4 | `python -c` count of rows and of `isFraud` in the file (pandas), `data/processed/sim/train_sample.csv` | ok |
| Data | test set: 120,000 rows, 46,524 fraud | 4 | `python -c` count of rows and of `isFraud` in the file (pandas), `data/processed/sim/test_natural.csv` | ok |
| Data | console range: 39,934 rows, 15,438 fraud | 4 | `python -c` count of rows and of `isFraud` in the file (pandas), `data/processed/sim/console_range.csv` | ok |
| Data | held-out range: 80,066 rows, 31,086 fraud | 4 | `python -c` count of rows and of `isFraud` in the file (pandas), `data/processed/sim/held_out.csv` | ok |
| Data | 600,000 = 480,000 + 120,000 | 4 | sum of the train and test rows | ok |
| Data | 38.77% | abstract, 4, 5 | train fraud / train rows (also `train-nb-v4`: train_fraud_share) | ok |
| Data | 38.77% | 4 | test fraud / test rows | ok |
| AI | validation rows 96,000, fraud 37,219 | 6.3, 6.5 | run `validation-nb-v4` (tp+fp+fn+tn, tp+fn) | ok |
| AI | fit rows 384,000 | 6.5 | `docs/error_analysis_tables.md`, setup table | ok |
| AI | threshold 0.1: precision 79.90%, recall 94.22%, F1 86.47% | 6.5 | run `validation-nb-v4`, key `table` | ok |
| AI | threshold 0.2: precision 84.97%, recall 92.38%, F1 88.52% | 6.5 | run `validation-nb-v4`, key `table` | ok |
| AI | threshold 0.3: precision 89.35%, recall 90.58%, F1 89.96% | 6.5 | run `validation-nb-v4`, key `table` | ok |
| AI | threshold 0.4: precision 91.35%, recall 89.38%, F1 90.35% | 6.5 | run `validation-nb-v4`, key `table` | ok |
| AI | threshold 0.5: precision 93.08%, recall 88.23%, F1 90.59% | 6.5 | run `validation-nb-v4`, key `table` | ok |
| AI | threshold 0.6: precision 94.41%, recall 87.18%, F1 90.65% | 6.5 | run `validation-nb-v4`, key `table` | ok |
| AI | threshold 0.7: precision 95.53%, recall 85.77%, F1 90.39% | 6.5 | run `validation-nb-v4`, key `table` | ok |
| AI | threshold 0.8: precision 97.22%, recall 83.64%, F1 89.92% | 6.5 | run `validation-nb-v4`, key `table` | ok |
| AI | threshold 0.9: precision 98.28%, recall 80.67%, F1 88.61% | 6.5 | run `validation-nb-v4`, key `table` | ok |
| AI | 0.9: TP 30,024, FP 526, FN 7,195 | 6.5, 6.7 | run `validation-nb-v4` | ok |
| AI | best validation F1 90.65% at 0.6 | 6.5 | run `validation-nb-v4`, max F1 of the table | ok |
| AI | held-out 241-720, nb-v4: TP 24,953, FP 419, FN 6,133, precision 98.35%, recall 80.27%, F1 88.39% | 6.6, abstract, README | run `final-test-nb-v4` (held-out (241-720)) | ok |
| AI | held-out 241-720, rules only: TP 15,058, FP 97, FN 16,028, precision 99.36%, recall 48.44%, F1 65.13% | 6.6, abstract, README | run `final-test-nb-v4` (held-out (241-720)), key `rules_only` | ok |
| AI | held-out 241-720, NB or rules: TP 25,011, FP 496, FN 6,075, precision 98.06%, recall 80.46%, F1 88.39% | 6.6, abstract, README | run `final-test-nb-v4` (held-out (241-720)), key `nb_or_rules` | ok |
| AI | all steps 1-720, nb-v4: TP 37,611, FP 680, FN 8,913, precision 98.22%, recall 80.84%, F1 88.69% | 6.6 | run `final-test-nb-v4` (all steps (1-720)) | ok |
| AI | all steps 1-720, rules only: TP 22,536, FP 153, FN 23,988, precision 99.33%, recall 48.44%, F1 65.12% | 6.6 | run `final-test-nb-v4` (all steps (1-720)), key `rules_only` | ok |
| AI | held-out rows 80,066, fraud 31,086 | 4, 6.6 | run `final-test-nb-v4` (held-out): tp+fp+fn+tn, tp+fn | ok |
| AI | never fraud: FN 31,086, recall 0.00%, F1 0.00% | 6.6 | derived: FN = fraud rows of the held-out range; nothing is ever flagged | ok |
| AI | never fraud accuracy 61.17% (not in a document) | - | `python -c "print(round(100*(1-31086/80066),2))"` | ok |
| Error analysis | 7,118 | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 7,195 | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 6,378 | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 73.25% | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 96.52% | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 92.17% | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 90.33% | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 66.58% | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 70.61% | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 83.68% | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 436 | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 82.89% | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 233 | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 44.30% | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 12,748 | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 12,247 | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 501 | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 165 | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 99.37% | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 47.97% | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 64.70% | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 7,145 | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 7,055 | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 7,545 | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 4,983 | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 4,960 | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 99.08% | 6.3, 6.7, 9 | `docs/error_analysis_tables.md` (made by `python -m shubha.ai.error_analysis`) | ok |
| Error analysis | 37,219 | 6.3, 6.7, 9 | validation TP+FN: 30,024 + 7,195 | ok |
| Statistics | 186,097 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 293,903 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.3421 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.3503 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.0103 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.2302 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 2.17 | 4, 5, abstract | `statistics.json`, `groups.fraud.median_ratio`, `groups.legit.median_ratio` (rounded to 2 decimals) | ok |
| Statistics | 1.01 | 4, 5, abstract | `statistics.json`, `groups.fraud.median_ratio`, `groups.legit.median_ratio` (rounded to 2 decimals) | ok |
| Statistics | 0.3317 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.3299 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.3335 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 2.1465 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 2.1376 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 2.1554 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 362.0100 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 288,093.52 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 43,050,924,143.0 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 1.1727 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.7871 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.5742 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 1.5221 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 57,463.1688 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 14,833.48 | 4, 5, abstract | `statistics.json` (`association.chi_square.min_expected`, `regression.fit.mcfadden_r2`, `regression.fit.aic`) | ok |
| Statistics | 0.3460 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 94,028.1304 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.4426 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 51,646.6747 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.3280 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.4163 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.4140 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.4187 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.4846 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.4823 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.4869 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 4.558 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 4.421 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 4.700 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 22.263 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 21.743 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 22.796 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 19.018 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 18.402 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 19.655 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 7.731 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 7.489 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 7.981 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 2.960 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 2.923 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 2.997 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 6.584 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 6.352 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 6.826 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 0.6673 | 4, 5, abstract | `statistics.json` (`association.chi_square.min_expected`, `regression.fit.mcfadden_r2`, `regression.fit.aic`) | ok |
| Statistics | 213,279.4639 | 4, 5, abstract | `statistics.json` (`association.chi_square.min_expected`, `regression.fit.mcfadden_r2`, `regression.fit.aic`) | ok |
| Statistics | 1.3106 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 1.6422 | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 80.23% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 27.55% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 80.62% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 64.47% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 30.97% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 54.64% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 36.98% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 37.22% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 25.28% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 24.85% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 25.72% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 29.92% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 29.55% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 30.30% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 9.89% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 9.67% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 10.12% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 54.93% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 54.57% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 55.28% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 34.94% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 34.68% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 35.19% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 59.88% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 59.58% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 60.17% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 38.63% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | 38.91% | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| Statistics | e6a50a7e222c | 4, 5, abstract | `docs/statistics_tables.md` (made by `python -m shubha.stats_report`) | ok |
| System | 2.07 ms | 8.3 | run `nfr4-timing` (mean_s, p95_s, max_s x 1000) | ok |
| System | 2.85 ms | 8.3 | run `nfr4-timing` (mean_s, p95_s, max_s x 1000) | ok |
| System | 9.71 ms | 8.3 | run `nfr4-timing` (mean_s, p95_s, max_s x 1000) | ok |
| System | 2,000 requests | 8.3 | run `nfr4-timing`, n | ok |

## Numbers of the other documents

- `docs/features.md`: the row count, fraud rate and share of fraud of every bin were counted by running `extract_features_v3` on every row of `data/processed/sim/train_sample.csv` (480,000 rows); the table is the printed result, rounded to one decimal. `tests/test_final_docs.py` recounts the type and `new_device` bins and compares them with `docs/statistics_tables.md`.
- `docs/statistics.md`: every number is in `docs/statistics_tables.md` or in `statistics.json` (min expected count, McFadden R squared, AIC) and was formatted from it.
- `docs/requirements.md` and `docs/traceability.md`: the counts 14, 8 and 9 and the test-file and test counts above.
- `docs/contributions.md` and `docs/progress_log.md`: the commit and pull-request counts are historical (produced by `git shortlog` and `git log` on 2026-12-11, commands in `contributions.md`) and were not recomputed.
- `docs/ai_use_statement.md`: the test count of the final run, as above.

## What was not recomputed

The recall per fraud mechanism was not computed (the report says so). The commit counts of the contributions table are from 2026-12-11. The earlier PaySim and IEEE-CIS numbers are not in any current document; they are in git history only.
