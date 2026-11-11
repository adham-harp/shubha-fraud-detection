# Weekly progress log

| Week | Done this week (by member) | Planned next week | Blockers | Supervisor comment |
| --- | --- | --- | --- | --- |
| 1 (3-9 Nov) | **Adham:** repository, issues, project board, CI workflow, CONTRIBUTING, ROADMAP; sample builder with tests (PR #5); requirements and design diagrams (PR #11); README update (PR #12); database loader with 4 tests (PR #10).<br>**Abdelrahman:** schema design started (issue #2).<br>**Fathy:** data cleaning started (issue #1).<br>**Nasr:** AI skeleton started (issue #3). | Merge the schema; run the loader on the real PaySim sample; finish cleaning, data dictionary, EDA notebook and the Naive Bayes skeleton. | None. | |
| 2 (10-16 Nov) | **Abdelrahman:** SQLite schema (5 tables, 3NF), ER diagram source and 3NF explanation merged (PR #13).<br>**Fathy:** cleaning script `src/shubha/cleaning.py` with 10 tests, full data dictionary in `data/README.md`, inspection notebook and first EDA notebook merged (PR #16, issue #1 closed). Findings: 6,362,620 rows, no missing values, no duplicates, no negative amounts; overall fraud rate 0.129%, fraud only in TRANSFER (0.77%) and CASH_OUT (0.18%).<br>**Adham:** follow-up pull request that fixes the empty schema test file and adds the ER diagram image (PR #14); issue #9 closed; reviewed and approved PR #16 and PR #18 (after PR #18: `pytest` 27 passed); re-ran the full pipeline on `clean.csv`: `pytest` 23 passed; cleaning kept 6,362,620 rows (0 duplicates removed); sampling built `train_sample` with 106,570 rows (6,570 fraud, fraud rate 6.165%) and `test_natural` with 1,272,524 rows (fraud rate 0.1291%); loader stored 5 transaction types, 205,415 accounts, 106,570 transactions and 106,570 fraud labels.<br>**Nasr:** Naive Bayes classifier written from scratch with `save`/`load` and 4 tests, features and bins in `docs/features.md`, first 3 fraud rules in `docs/rules.md` merged (PR #18, issue #3 closed). Rule 1 (account emptied) catches 97.7% of train-pool fraud with 79.9% precision. | Submit M2 (due Sun 15 Nov); start M3 (due 29 Nov): statistics on `clean.csv`, train Naive Bayes on `train_sample`, code the 3 rules and compare rules vs Naive Bayes vs "never fraud" on `test_natural`. | None for M2. | |
| 3 | | | | |
| 4 | | | | |
| 5 | | | | |
| 6 | | | | |
| 7 | | | | |
| 8 | | | | |
