# Presentation outline (demo day, Wed 23 Dec 2026)

Date: 2026-12-11. Status: draft for the team to discuss and edit.

Format from the course guidelines: a 15-minute presentation and live demo, then 10 minutes of questions and an individual viva. The rubric (C5) rewards "within 15 minutes, clear story, demo runs smoothly". This outline treats the live demo as part of the 15 minutes. Plan: 14:30, which leaves 30 seconds of margin.

## Who presents what: suggested split, the team decides

Nobody has agreed to this split yet. It is a starting point based on the lead roles in `README.md`. The team must discuss it, change it, and write the final version here.

| Part | Slides | Suggested speaker |
| --- | --- | --- |
| Opening, honesty slide, conclusion | 1, 7, 8 | Adham (project manager, quality and documentation) |
| Data and statistics | 2, 3 | Fathy Ahmed (data and statistics lead) |
| AI and baselines | 4 | Nasr Yousef (AI lead) |
| System design, database, live demo driver | 5, 6 | Abdelrahman Ahmed (database and web lead) |

Rules that do not depend on the split:

- Every member must be able to answer questions on any slide. The viva is individual and lasts 10 minutes together with the questions; a member who cannot explain work claimed as their own is referred to the project committee (rubric, C6). See `docs/viva_guide.md`.
- No AI tool may be used during the viva (course rule A6). Rehearse without one.
- Each speaker writes the words for their own slides. This outline only says what each slide must show.

## Slide by slide

| # | Slide | Time | What it shows and says | Source in the repository |
| --- | --- | --- | --- | --- |
| 1 | Problem and users | 1:00 | A fraud analyst at a mobile-wallet company cannot read every transaction. Shubha scores each one, ranks the alerts, explains each in plain words and stores the analyst's decision. It flags for review and never blocks a payment. Objectives: rank alerts, explain them, keep decisions. | `docs/requirements.md` sections 1, 2 |
| 2 | Data | 1:15 | PaySim, simulated mobile money, Kaggle `ealaxi/paysim1`, cited (Lopez-Rojas, Elmir and Axelsson, 2016). 6,362,620 rows and 11 variables, 8,213 fraud (0.129%), fraud only in TRANSFER and CASH_OUT. Cleaning keeps all rows (0 duplicates removed) and keeps the 16 rows with amount 0 because all are fraud. The test set is cut first (20%, stratified, seed 42): 1,272,524 rows and 1,643 fraud; the training sample has 106,570 rows (6.165% fraud). Test range split: steps 1 to 250 are for the console, steps 251 to 743 are held out. | `data/README.md`, `CLAUDE.md` (key numbers), `docs/data_split.md`, `src/shubha/cleaning.py`, `src/shubha/sampling.py` |
| 3 | Statistics | 1:45 | Question 1: are fraud amounts larger? On log10 of the amount, Welch's t-test (groups have unequal spread) and Mann-Whitney U (no normality assumed): fraud amounts are about 8 times larger, 95% confidence interval 7.68 to 8.33 times, Cohen's d 1.15. Question 2: is type associated with fraud? Chi-square on the 5 by 2 table, Cramer's V 0.059 (small because fraud is very rare overall); Wilson intervals for the fraud rate per type (exact zero counts still get an upper bound). Distribution fit: normal and skew-normal fitted to log10 amounts, compared by KS distance and AIC. Correlation: point-biserial r = 0.0411 (small, because fraud is rare). Logistic regression on TRANSFER and CASH_OUT rows: odds ratio 4.533 per tenfold larger amount and 48.667 for an emptied sender account, intervals 4.339 to 4.735 and 42.064 to 56.306 (the straight-line assumption is not well met; rows are not independent). Limits: rows are not independent, p-values are optimistic with millions of rows, so effect sizes and intervals matter more. | `docs/statistics.md`, `docs/statistics_tables.md`, `notebooks/02_statistics.ipynb`, `src/shubha/stats.py` |
| 4 | AI and baselines | 2:15 | Task: from type, amount band and how the sender's balance changed, predict fraud. Technique: Bayesian reasoning, Naive Bayes written from scratch (counts, Laplace smoothing, log scores), plus three readable rules. Baselines: "never fraud" and "rules only". Threshold and balancing strategy are chosen on a validation split of the training sample only. Results (say the range each time): on the whole test set, steps 1 to 743, nb-v1 had precision 79.03%, recall 99.09%, F1 87.93%; rules only had precision 11.35%, recall 99.33%; never fraud had 0% recall. The final model nb-v3 on the held-out range, steps 251 to 743: precision 100.00%, recall 97.12%, F1 98.54%, 0 false alarms, 31 missed fraud (see slide 7 before saying this aloud). Error analysis: the 7 validation false alarms of the first feature set all sent 99.01% to 99.86% of the balance, which led to the `orig_state` feature. | `docs/results.md`, `docs/experiments.md`, `docs/feature_search.md`, `src/shubha/ai/` |
| 5 | System design | 1:30 | Three layers kept apart: model (`src/shubha/ai`), scoring API (`src/shubha/web`: `POST /score`, `POST /decisions`, API key), analyst console (`src/shubha/console`: reads the database read-only, never imports the model, saves decisions only through the API). SQLite in third normal form with 5 tables: `transaction_types`, `accounts`, `transactions`, `fraud_labels`, `predictions_log`. Every prediction is logged with model version; the analyst decision is stored next to it. Engineering: pull requests with CI, review agents, three test levels. | `README.md` (Architecture), `docs/er_diagram.mmd`, `docs/3nf_explanation.md`, `docs/design.md`, `docs/testing.md` |
| 6 | Live demo | 4:00 | Steps below. | `docs/demo_script.md` |
| 7 | Honesty: what these results do not show | 2:00 | See the next section. | `docs/data_split.md`, `docs/feature_search.md`, `docs/experiments.md` |
| 8 | Conclusion and future work | 0:45 | What works: ranked and explained alerts, stored decisions, tested layers. What it is not: a proof of performance at a real company. Next: retrain from analyst decisions, stronger models, real data, alerts in more languages (`ROADMAP.md`). | `ROADMAP.md`, `docs/requirements.md` section 7 |

Time check: 60 + 75 + 105 + 135 + 90 + 240 + 120 + 45 = 870 seconds = 14:30.

Before the talk, re-check every number on the slides against the document named in the last column, and do not add a number that is not in a document. If a number on a slide changes in the repository before demo day, change the slide.

## Live demo steps (slide 6, 4:00)

The demo uses the analyst console and the scoring API running on the speaker's laptop. It needs no internet. Prepare it exactly as in "Before you press record" in `docs/demo_script.md` (database loaded, replay scored, API and console started with the README commands). Pages that do not exist in `main` on demo day are cut from this list, and nothing is said about them.

1. (0:15) Show the two terminals (API and console running) and `GET /health`.
2. (0:15) Log in to the console. It opens on Review: point at the one open alert, its reasons and the progress count.
3. (1:00) Alerts (the alert queue): read the reasons of the top alert (`Rule:` and `Model:` lines), confirm one as fraud and mark one legitimate. Say that the decision goes through the API and is stored once.
4. (0:40) Dashboard, "What-if threshold" card (real IEEE-CIS data): move the range input, press Show and read what changes. Say that it does not change the model's threshold.
5. (0:30) Dashboard, top and data charts: the finding sentence, the models compared (never fraud, Naive Bayes, gradient boosting) and the fraud rate by group.
6. (0:50) "Try the AI": a transfer that empties the sender's account (FRAUD with reasons), then a normal payment (NOT_FRAUD).
7. (0:30) Statistics page and the limits in the README, only if the time allows.

Total: 4:00. If the demo runs long, drop step 7 first, then step 5.

## Live-demo fallback plan

Decide the order of these fallbacks before demo day and rehearse each once.

| What goes wrong | Fallback |
| --- | --- |
| API or console does not start | Read the start-up message (it names the missing or weak setting), fix it. If it is not fixed in 60 seconds, switch to the pre-recorded 5-minute demo video (M5 deliverable) on the same laptop and narrate over it. |
| The projector or the laptop fails | Use a second laptop that has the same clone, the same `data/console.db` copy and the same start commands, already running. The team agrees before demo day who carries it. |
| A page is empty or a decision is refused | Do not debug in front of the panel. Say what the correct behaviour is (for example a second decision on the same alert gets "409" from the API) and move to the next step. |
| The database is changed by earlier practice | Keep a clean copy of `data/console.db` after scoring (see `docs/demo_script.md`) and copy it back before the talk. |
| Everything fails | Show `python -m pytest` and `python -m shubha.web.smoke` output from a saved terminal window, and the screenshots saved for each page. Say plainly that the live demo failed and what the panel would have seen. Do not pretend. |

Also prepare: the video file on the laptop and on a USB drive, screenshots of every page, the slides as a PDF, and a charged laptop with the charger. Do not rely on Wi-Fi.

## Slide 7 in detail: honesty

This slide is not optional. Each line is a limit that the repository already documents; the panel can find it, so say it first.

1. **PaySim is synthetic.** The data is simulated and not Egyptian. Fraud in PaySim almost always empties the sender's account exactly, so one feature separates nearly all fraud. The good scores describe the simulator, not a real wallet provider (`docs/feature_search.md`, "What this means").
2. **Probabilities are inflated.** The model was trained on a sample with 6.165% fraud, while the real rate is 0.129%. Use the ranking and the threshold, not the probability as a real-world risk. An optional correction exists (`shubha.ai.calibration`, `docs/experiments.md` section 3) and is off by default.
3. **The held-out range was scored three times.** Steps 251 to 743 were scored for nb-v1 and nb-v2 in Phase 1 and for nb-v3 after the feature search. No further model may be scored on it (`docs/data_split.md`).
4. **nb-v3's features were chosen after nb-v1's test results were known.** The nb-v3 features were chosen on training data only, but after the nb-v1 test results (432 false alarms) were known, so the held-out range is not fully untouched for nb-v3 (`docs/data_split.md`, `docs/feature_search.md`). The 100.00% precision with 0 false alarms must be read with this in mind. Zero false alarms in 1.27 million legitimate rows means a false-alarm rate below about 3 in 1.27 million (rule of three), not exactly zero.
5. **The nb-v3 threshold 0.9 is a tie-break.** Seven thresholds tied on validation, and the rule picked the higher one, the edge of the grid (`docs/experiments.md` section 6).
6. **Results on different ranges.** The baseline numbers (rules only, never fraud) are on the whole test set (steps 1 to 743) and were computed before the range split; the nb-v3 numbers are on the held-out range. Say the range every time and do not compare numbers from different ranges as if they were the same experiment (`docs/results.md`).
7. **The 100:1 cost ratio is an assumption**, used only for the comparison threshold, not a measured cost.
8. **Console limits.** One shared password and no analyst name; the console reads no fraud label, but the decisions are made on rows of the test split, so they are not independent training labels (`README.md`, "Analyst console").
9. **AI tools.** The team used AI tools and says so in `docs/ai_use_statement.md`: which tool, for what, and how the output was checked. Every member is responsible for every line they submit and must be able to explain their own parts.

## After the talk

The 10-minute question and viva block follows. Use `docs/viva_guide.md` to rehearse. Agree beforehand that nobody answers for a teammate during that block.
