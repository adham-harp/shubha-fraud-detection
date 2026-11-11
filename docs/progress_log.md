# Weekly progress log

| Week | Done this week (by member) | Planned next week | Blockers | Supervisor comment |
| --- | --- | --- | --- | --- |
| 1 (3-9 Nov) | **Adham:** repository, issues, project board, CI workflow, CONTRIBUTING, ROADMAP; sample builder with tests (PR #5); requirements and design diagrams (PR #11); README update (PR #12); database loader with 4 tests (PR #10).<br>**Abdelrahman:** schema design started (issue #2).<br>**Fathy:** data cleaning started (issue #1).<br>**Nasr:** AI skeleton started (issue #3). | Merge the schema; run the loader on the real PaySim sample; finish cleaning, data dictionary, EDA notebook and the Naive Bayes skeleton. | None. | |
| 2 (10-16 Nov) | **Abdelrahman:** SQLite schema (5 tables, 3NF), ER diagram source and 3NF explanation merged (PR #13).<br>**Fathy:** cleaning script `src/shubha/cleaning.py` with 10 tests, full data dictionary in `data/README.md`, inspection notebook and first EDA notebook merged (PR #16, issue #1 closed). Findings: 6,362,620 rows, no missing values, no duplicates, no negative amounts; overall fraud rate 0.129%, fraud only in TRANSFER (0.77%) and CASH_OUT (0.18%).<br>**Adham:** follow-up pull request that fixes the empty schema test file and adds the ER diagram image (PR #14); issue #9 closed; reviewed and approved PR #16; re-ran the full pipeline on `clean.csv`: `pytest` 23 passed; cleaning kept 6,362,620 rows (0 duplicates removed); sampling built `train_sample` with 106,570 rows (6,570 fraud, fraud rate 6.165%) and `test_natural` with 1,272,524 rows (fraud rate 0.1291%); loader stored 5 transaction types, 205,415 accounts, 106,570 transactions and 106,570 fraud labels.<br>**Nasr:** *in progress* (Naive Bayes skeleton, tests, first rules; issue #3 open, no pull request yet). | Nasr opens the pull request for issue #3; submit M2 (due Sun 15 Nov); start M3 (due 29 Nov): statistics on `clean.csv`, Naive Bayes and rules prototype evaluated against the "never fraud" baseline. | None for M2. | |
| 3 | | | | |
| 4 | | | | |
| 5 | | | | |
| 6 | | | | |
| 7 | | | | |
| 8 | | | | |
