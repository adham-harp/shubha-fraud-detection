# Demo video script (M5, 5 minutes)

Date: 2026-12-11. Status: draft for the team to rehearse and edit. Nothing here has been recorded yet.

The course asks for a 5-minute demo video at M5 (due 20 Dec 2026). This page is the plan for it: what is on screen, what is said, which commands and pages are used, and what to do if something fails.

Rules for this video (same rules as everywhere else in the project):

- Say only what the screen shows. Do not name a page or a number that is not on screen in the version you record.
- Every number said aloud must be one that the page shows or one written in a project document (the source is given in the table). Do not round it up and do not invent one.
- Say that PaySim is synthetic, near the start and again at the end. The data is simulated, so the video shows how the method behaves, not how it would perform at a real wallet provider.
- The narration below is a draft. Whoever speaks must read it, change it into their own words and understand every sentence (course rule A6). Sentences should stay short.
- The video must be 5:00 or shorter. The plan below adds up to 4:45, which leaves 15 seconds of margin.

## Check before recording

The analyst console on the final branch (12 Dec 2026) has the login page, the Overview (pulse strip and counts), the alert queue (nav label "Alerts": one card per alert with an "Open case file" link) with the decision buttons, the case file of one alert, live updates while rows are scored, the threshold page, the dashboard, "Try the AI", the statistics page and the about page (requirements FR6 to FR12 in `docs/requirements.md`). If the branch is not merged into `main` yet, record from the branch that holds them. Tick each line only after you have opened the page in the exact version you will record.

| Page or item | Requirement | Tick when it exists and works in the recorded version |
| --- | --- | --- |
| Login page (shared password) | FR8 (access to the queue) | [ ] |
| Review (Work group, first item: one alert, drain strip, keys F, L, S, O) - show it first in the analyst part | FR8, FR9 | [ ] |
| Overview (pulse strip, four counts, decisions collected) | FR8 (home page of the queue) | [ ] |
| Alert queue ("Alerts" in the menu) with reasons and the buttons "Confirm fraud" and "Mark legitimate" | FR8, FR9 | [ ] |
| Case file of one alert ("Open case file" on a card: balances, reasons, receiver history) | FR8 | [ ] |
| Optional: live replay (a slow replay runs in a second terminal; the Overview strip moves and the Alerts page offers "N new alerts"). No extra time: it fits inside shots 5 and 6 | FR8 | [ ] |
| Threshold page ("What-if" in the menu; slider) | FR10 | [ ] |
| Dashboard ("Performance" in the menu; workload funnel, precision, recall and F1 against the baselines, alerts over time, fraud rate by transaction type, probabilities) | FR6 | [ ] |
| "Try the AI" page ("Try it" in the menu; enter a transaction, see verdict, probability, reasons) | FR7 | [ ] |
| Statistics page ("Evidence" in the menu; distribution fit, confidence intervals, tests, interpretation) | FR11 | [ ] |
| About page ("How it works" in the menu; how the model works, limits, data is synthetic) | FR12 | [ ] |
| Every number on the dashboard and statistics pages matches the project documents (`docs/results.md`, `docs/feature_search.md`, `docs/statistics.md`) | rule 9 in `CLAUDE.md` | [ ] |

If a page is missing in the version you record, do not show a mock-up. Cut its shot, say nothing about it, and use the time for a longer look at the queue or a second "Try the AI" example (see "If something fails" below). Do not claim a requirement that the video does not show.

## Shot list

Total: 4:45 (285 seconds). At a calm speaking pace, 20 seconds is about 40 words.

| # | Time | On screen | What is said (draft) | Commands and pages |
| --- | --- | --- | --- | --- |
| 1 | 0:00 to 0:20 (20 s) | Title card, then the top of `README.md` ("Shubha: Mobile-Wallet Fraud Detection") | "This is Shubha. A fraud analyst at a mobile-wallet company cannot read every transaction. Shubha scores each one, explains every alert in plain words, and keeps the analyst's decision. It only flags; it never blocks a payment." | Title card with the team and course names. README is open in the browser or editor. |
| 2 | 0:20 to 0:35 (15 s) | `data/README.md`, the line that says the data is PaySim | "We use PaySim, a simulated mobile-money data set from Kaggle. It is synthetic, so what you see shows how the method behaves, not how it would perform in a real company." | `data/README.md` |
| 3 | 0:35 to 1:00 (25 s) | The "Architecture" diagram in `README.md` | "Three layers, kept apart. The model is Naive Bayes written from scratch, plus three readable rules. The API scores a transaction and saves the answer. The analyst console reads the database and saves decisions only by calling the API. The console never imports the model." | README section "Architecture" |
| 4 | 1:00 to 1:15 (15 s) | Two terminals: the API log and the console log, both already running | "Both parts are running. The API answers on port 5000 and the console on port 5001. Each needs a secret key from its environment, so nothing secret is in the code." | Already started before recording (see "Before you press record"). Show `GET /health` in the browser or `curl.exe http://127.0.0.1:5000/health` returning `{"status": "ok"}`. Do not show the key. |
| 5 | 1:15 to 1:30 (15 s) | Console login page, then the Overview that opens after login (pulse strip and counts); open Alerts next | "The analyst logs in with a shared password. A wrong password waits one second before it answers. The session is a signed cookie that ends after 8 hours." | Page `/login`. Type a wrong password once, then the right one. Do not show the password on screen: type it off-screen or paste it. |
| 6 | 1:30 to 2:25 (55 s) | Alert queue: scroll the first alerts, open the reasons of the top alert, click one decision, show the message and the changed count | "These are the open alerts, riskiest first. Every alert has reasons. A line that starts with Rule is a rule that fired. A line that starts with Model is a feature value that raised the Naive Bayes score. The analyst decides without seeing the true label. Now I confirm this alert as fraud. The console sends the decision to the API, and the API stores it once. The alert leaves the queue." | Page `/queue`. Optional, no extra time: if a slow replay is running (setup step 4, with `--steps 101-250 --pace 0.2`), the "N new alerts" link appears at the top while you talk. To show the case file, click "Open case file" on the top alert for a few seconds and go back. Click "Confirm fraud" on one alert and "Mark legitimate" on another. Expected message: "Decision saved." Make all decisions in this shot before the threshold page (see the note below the table). |
| 7 | 2:25 to 3:00 (35 s) | Threshold page: drag the slider, show the table of alerts, true alerts, missed fraud, precision, recall, F1 | "On the threshold page the analyst can move the alert threshold and see how many alerts it gives and how many are real fraud. This only explores. It does not change the model's own threshold, which was chosen on a validation split of the training data. This page shows label counts, so decisions made after looking at it are no longer blind." | Page `/threshold`, steps 1 to 250 only. Say only the numbers the page shows. |
| 8 | 3:00 to 3:25 (25 s) | Performance page (menu "Performance"): the workload funnel, the fraud-rate chart and the model-against-baselines chart | "The performance page reads from the database. The funnel shows how many transactions needed a person. Fraud happens only in TRANSFER and CASH_OUT. The Naive Bayes model is compared with two baselines: never say fraud, and the rules alone." | Dashboard page (FR6), if it exists in the recorded version. Fraud only in TRANSFER and CASH_OUT is in `docs/statistics.md` section 3. |
| 9 | 3:25 to 4:00 (35 s) | "Try the AI" page: first a transfer that empties the sender's account, then a normal payment | "Anyone can try the model. I enter a TRANSFER where the sender sends their whole balance. The verdict is FRAUD, with a probability and reasons in plain words. Now a normal PAYMENT. The verdict is NOT_FRAUD. Both are saved in the prediction log with the model version." | "Try the AI" page (FR7). Example 1 (from the README example): step 1, TRANSFER, amount 181, sender balance before 181 and after 0, receiver balance 0 and 0. Example 2: step 1, PAYMENT, amount 50, sender balance before 5,000 and after 4,950. Check before recording that example 2 gives NOT_FRAUD. |
| 10 | 4:00 to 4:20 (20 s) | Evidence page (menu "Evidence"): the "What the data says" cards, the forest plot and the regression table (odds ratios) | "On the statistics page: fraud amounts are about 8 times larger than legitimate ones, with a 95 percent interval of 7.68 to 8.33 times. In the regression, an emptied sender account multiplies the odds of fraud by about 49, and a tenfold larger amount by about 4.5." | Statistics page (FR11). Numbers from `docs/statistics.md`, sections 2 and 5.4 and `docs/statistics_tables.md` (the page must show the same ones: odds ratio 48.667 for an emptied sender account, 4.533 per tenfold amount). Time the narration with a stopwatch: it must fit 20 seconds. |
| 11 | 4:20 to 4:35 (15 s) | About page, or the "Limits" part of `README.md` if the about page is missing | "Limits. PaySim is synthetic, and its fraud almost always empties the sender's account. On this data the final model makes no false alarms, but that is a property of the simulator, not a promise for a real company. Probabilities are inflated because training used about 6 percent fraud." | About page (FR12). Source of the statements: `docs/feature_search.md`, "What this means (limits, honestly)", and `docs/experiments.md`, section 3. |
| 12 | 4:35 to 4:45 (10 s) | Title card with team names and the repository name | "Shubha: every alert explained, every decision kept. Thank you." | Title card. |

Note on shots 6 and 7: `docs/data_split.md` says that decisions made after an analyst has looked at the threshold page are not independent of the labels, because that page shows label counts. The order above (decide first, then open the threshold page) keeps the recorded decisions clean. Do not reverse it. The Performance page (shot 8) shows label counts too (the fraud rate by transaction type), so it also comes after the decisions.

## Before you press record

Do the slow work first. Scoring the console range takes minutes and must never happen on camera.

1. Clean machine. Use a fresh clone (`git clone`, then follow `README.md` from the top) in a new virtual environment, so the video proves that the repository runs from the README (course rule A5). Close mail, chat and anything with notifications. Turn on "Do not disturb".
2. Data loaded. Run the README steps in order from the project root (Windows PowerShell):
   ```powershell
   python -m shubha.cleaning
   python -m shubha.sampling --input data/processed/clean.csv --out data/processed
   python -m shubha.db.load --input data/processed/train_sample.csv --db data/shubha.db
   python -m shubha.console_range --out data/processed/console_range.csv
   python -m shubha.db.load --input data/processed/console_range.csv --db data/console.db
   ```
   The raw PaySim CSV must already be in `data/raw/` (not committed, see `data/README.md`).
3. Start the scoring API on the console database. Use a long random key of your own (at least 16 characters) and do not show it on screen:
   ```powershell
   $env:SHUBHA_MODEL="models/nb_v3.json"; $env:SHUBHA_DB="data/console.db"; $env:SHUBHA_API_KEY="your-long-random-key-here"
   flask --app shubha.web.wsgi run
   ```
4. Score the console range through the API, in a second terminal with the same `SHUBHA_API_KEY`:
   ```powershell
   python -m shubha.replay_score --db data/console.db --api-url http://127.0.0.1:5000 --model-version nb-v3 --steps 1-24
   ```
   For a live moment in shots 5 and 6, run a second, slow replay of the later steps in a third terminal just before shot 5 (the scored rows then keep arriving while you record): `python -m shubha.replay_score --db data/console.db --api-url http://127.0.0.1:5000 --model-version nb-v3 --steps 101-250 --pace 0.2`. Skip it if the first run already scored steps 101-250. The page polls only its own `/live.json` (the CSP allows `connect-src 'self'` and nothing else for this); if the pages do not move, record without it.
   Time estimate: `docs/data_split.md` gives 114,702 transactions for steps 1 to 24 and 5.2 ms per transaction on the machine that was measured, which is 9.9 minutes (`python3 -c "print(114702*5.2/1000/60)"`). Your machine will differ: time it yourself and do not guess. The tool prints at the end how many alerts it raised and how many fraud labels the scored rows hold. Write the alert count down and check that it is not zero, or the queue will be empty.
5. Keep a clean copy. The database is git-ignored (`*.db`). After scoring, stop the API and copy the file (`Copy-Item data/console.db data/console_ready.db`). Every take then starts from the same state; copy it back over `data/console.db` between takes. Do not use `--rebuild` between takes: it deletes the predictions, and scoring again takes minutes.
6. Start the console in a third terminal:
   ```powershell
   $env:SHUBHA_DB="data/console.db"; $env:SHUBHA_API_KEY="the-same-key-as-the-api"
   $env:SHUBHA_CONSOLE_SECRET="a-different-random-text-of-32-or-more-characters"; $env:SHUBHA_CONSOLE_PASSWORD="the-analysts-shared-password"
   $env:SHUBHA_CONSOLE_INSECURE_COOKIE="1"
   flask --app shubha.console.wsgi run --port 5001
   ```
   Open `http://127.0.0.1:5001`. The console refuses to start with a missing or weak setting and says which one.
7. Screen. Record at 1920 x 1080 (or 1280 x 720 if the machine is slow), browser zoom at 125 percent so that small text is readable on a phone, one monitor, the browser in full screen with no bookmarks bar. The console follows the operating-system colour theme (`prefers-color-scheme` in `static/console.css`): pick light or dark once, check that every page is readable in it (reasons, slider labels, charts), and do not switch during the recording. Light mode usually survives video compression better.
8. Sound. A quiet room, a headset microphone, a 10-second test recording that you listen to with headphones. Record the voice and the screen in one take per shot if you can; short takes are easier to redo than one long one.
9. Do a full dry run with a stopwatch. If any shot is longer than its time in the table, cut words, not the honesty statements (shots 2 and 11).
10. After recording, watch the whole video once with the sound on and once with the sound off. Check that no key, password or personal data is visible, that the length is 5:00 or less, and that the file opens on another computer. Upload it as the course requires, and keep the original file.

## If something fails

| What fails | What to do |
| --- | --- |
| A page from the "Check before recording" list does not exist in the recorded version | Cut its shot. Do not mention it. Give its time to shot 6 (a second decision, a second alert's reasons) or to a second example in shot 9. The honesty shots (2 and 11) stay. |
| The API does not start | Read the message: it names the missing setting (key shorter than 16 characters, model file missing, database file missing). Fix the setting. Do not start it with `SHUBHA_ALLOW_NO_AUTH=1`, because the console must be shown with a key. |
| The console starts but a decision says "The decision could not be saved." | The API is down or the key differs. Check `GET /health` and that `SHUBHA_API_KEY` is the same in both terminals. The queue still works without the API, and the message is the correct behaviour: it may be shown once on purpose as a short "what if the API is down" moment, but only if the team agrees. |
| The queue is empty | The replay did not score any `FRAUD` verdict or used another model version. Check the replay summary and open the queue with `?version=nb-v3`. |
| The threshold page shows "n/a" or very few fraud rows | The scored slice has too few fraud labels (README, "Console data"). Score more steps (for example `--steps 1-72`, about three times longer) before recording. |
| Scoring the slice takes too long | Use fewer steps, and say in the video only what is on screen. Never score steps 251 to 743 and never set `SHUBHA_ALLOW_TEST_SCORING` (see `docs/data_split.md`). |
| A live step fails during a take | Stop, fix it, and record that shot again. The video is edited from shots, so do not try to talk through a failure. |
| Everything fails | Record the shots from the tests instead: run `python -m shubha.web.smoke --url http://127.0.0.1:5000 --db data/shubha.db` against the running API (it prints PASS or FAIL for each scenario) and show `python -m pytest` output, then narrate the architecture from `README.md`. Say clearly that the console pages are not shown. A shorter honest video is better than a faked one. |

## What the video must not do

- It must not show a number that the project did not produce by running its own code.
- It must not call the model "accurate" or "ready for a bank" without the sentence that PaySim is synthetic.
- It must not show the API key, the console password or the console secret.
- It must not use the held-out test range (steps 251 to 743) for anything. The queue and the threshold page use steps 1 to 250 only.
