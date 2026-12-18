# Presentation outline (demo day, Wed 23 Dec 2026)

Date: 2026-12-18. Status: draft for the team to discuss and edit. Rewritten for Shubha-Sim, the data set that the team generated; an earlier draft (2026-12-11) was written for another data set.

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
| 2 | Data | 1:15 | Shubha-Sim: made by the team from a written specification, 600,000 everyday wallet transactions in 30 days, six types, three fraud mechanisms and legitimate look-alikes, 38.77% fraud (balanced on purpose). Say why we generate it and that it is synthetic. The test set is cut first (20%, stratified, seed 42): 120,000 rows; the training sample has 480,000. Console range: steps 1 to 240; held-out range: steps 241 to 720. | `docs/sim_spec.md`, `docs/data_split.md`, `docs/final_report.md` section 4 |
| 3 | Statistics | 1:45 | Question 1: is a fraud amount larger than usual? Welch's t-test and Mann-Whitney U on log10 of the amount against the customer's usual amount: about 2.15 times, 95% interval 2.14 to 2.16, Cohen's d 1.17. Question 2: is the type associated with fraud? Chi-square, Cramer's V 0.346; Wilson intervals per type. Logistic regression: a new recipient multiplies the odds by 22. Say that the statistics recover what the specification wrote. | `docs/statistics.md`, `docs/statistics_tables.md` |
| 4 | AI and baselines | 2:15 | Task: from 13 features (no balance) predict fraud. Technique: Bayesian reasoning, Naive Bayes written from scratch (counts, Laplace smoothing, log scores), plus three readable rules written before any model result. Baselines: "never fraud" and "rules only". The threshold is chosen on a validation split of the training sample only. Results on the held-out range (say the range): nb-v4 precision 98.35%, recall 80.27%, F1 88.39%; rules only 99.36%, 48.44%, 65.13%; never fraud 0.00% F1. | `docs/final_report.md` section 6, `experiments/runs.jsonl` |
| 5 | System design | 1:30 | Three layers kept apart: model (`src/shubha/ai`), scoring API (`src/shubha/web`: `POST /score`, `POST /decisions`, API key), analyst console (`src/shubha/console`: reads the database read-only, never imports the model, saves decisions only through the API). SQLite in third normal form with 5 tables. Every prediction is logged with model version; the analyst decision is stored next to it. | `docs/design.md`, `docs/er_diagram.mmd`, `docs/3nf_explanation.md` |
| 6 | Live demo | 4:00 | Steps below. | `docs/demo_script.md` |
| 7 | Honesty: what these results do not show | 2:00 | See the next section. | `docs/sim_spec.md`, `docs/data_split.md`, `docs/final_report.md` section 9 |
| 8 | Conclusion and future work | 0:45 | What works: ranked and explained alerts, stored decisions, tested layers. What it is not: a proof of performance at a real company. Next: retrain from analyst decisions, stronger models, real consented data, alerts in more languages (`ROADMAP.md`). | `ROADMAP.md`, `docs/requirements.md` section 7 |

Time check: 60 + 75 + 105 + 135 + 90 + 240 + 120 + 45 = 870 seconds = 14:30.

Before the talk, re-check every number on the slides against the document named in the last column, and do not add a number that is not in a document. If a number on a slide changes in the repository before demo day, change the slide.

## Live demo steps (slide 6, 4:00)

The demo uses the analyst console and the scoring API running on the speaker's laptop. It needs no internet. Prepare it exactly as in "Before you press record" in `docs/demo_script.md` (database loaded, replay scored, API and console started with the README commands). Pages that do not exist in `main` on demo day are cut from this list, and nothing is said about them.

1. (0:15) Show the two terminals (API and console running) and `GET /health`.
2. (0:15) Log in to the console. It opens on Review: point at the one open alert, its reasons and the progress count.
3. (1:00) Alerts (the alert queue): read the reasons of the top alert (`Rule:` and `Model:` lines), confirm one as fraud and mark one legitimate. Say that the decision goes through the API and is stored once.
4. (0:40) Dashboard, "What-if threshold" card: move the range input, press Show and read what changes. Say that it does not change the model's threshold and that the numbers come from the validation split.
5. (0:30) Dashboard, top and data charts: the finding sentence, the models compared (never fraud, rules only, Naive Bayes on the held-out range) and the fraud rate by group.
6. (0:50) "Try the AI": the takeover example (FRAUD with reasons), then the normal example (NOT_FRAUD).
7. (0:30) Evidence page and the limits in the README, only if the time allows.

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

1. **The data is synthetic and made by us.** Shubha-Sim follows a specification that we wrote before training. A good result means the model recovers those patterns under overlap between classes; it does not mean it detects real fraud (`docs/sim_spec.md`, "What this data cannot show").
2. **The fraud share is about 39%.** A real operator sees far less fraud, so precision here is much higher than it would be in production, and the probabilities are not calibrated for a rarer fraud rate. Use the ranking and the threshold, not the probability as a real-world risk.
3. **One change after first results.** On 2026-12-18 the per-type fraud rates were raised to balance the data. A model trained at the old rates (validation only) was discarded; no test or held-out file had been scored (`docs/sim_spec.md`, last section).
4. **The threshold 0.9 follows from a recall floor.** It is the last threshold of the grid and recall is only just above 80% on validation (`docs/final_report.md` section 6.5).
5. **Quiet fraud.** 15% of fraud looks like everyday traffic and has no rule; recall stops near 80%. We did not measure recall per mechanism.
6. **One final evaluation.** The held-out range was scored once for nb-v4; no other model version has been scored on it (`docs/data_split.md`).
7. **Console limits.** One shared password and no analyst name; the console reads no fraud label, but the decisions are made on rows of the test split, so they are not independent training labels (`README.md`, "Honest limits").
8. **AI tools.** The team used AI tools and says so in `docs/ai_use_statement.md`: which tool, for what, and how the output was checked. Every member is responsible for every line they submit and must be able to explain their own parts.

## After the talk

The 10-minute question and viva block follows. Use `docs/viva_guide.md` to rehearse. Agree beforehand that nobody answers for a teammate during that block.
