# Demo video script (M5, 5 minutes)

Date: 2026-12-18. Status: draft for the team to rehearse and edit. Nothing here has been recorded yet. Rewritten for Shubha-Sim; an earlier draft (2026-12-11) was written for other data and pages.

The course asks for a 5-minute demo video at M5 (due 20 Dec 2026). This page is the plan for it: what is on screen, what is said, which commands and pages are used, and what to do if something fails.

Rules for this video (same rules as everywhere else in the project):

- Say only what the screen shows. Do not name a page or a number that is not on screen in the version you record.
- Every number said aloud must be one that the page shows or one written in a project document (the source is given in the table). Do not round it up and do not invent one.
- Say that the data is synthetic and made by the team, near the start and again at the end. The video shows how the method behaves, not how it would perform at a real wallet provider.
- The narration below is a draft. Whoever speaks must read it, change it into their own words and understand every sentence (course rule A6). Sentences should stay short.
- The video must be 5:00 or shorter. The plan below adds up to 4:45, which leaves 15 seconds of margin.

## Check before recording

The analyst console has the login page, Review (one alert at a time), the Alerts workbench (a filterable list beside the selected alert, with the decision buttons, the "Ask about this alert" panel and an "Open case file" link), the case file of one alert, live updates while rows are scored, the Dashboard (the models compared, the what-if threshold card and the fraud rate by group), "Try the AI", the Evidence page and About. Tick each page in the version you record.

| Page or item | Requirement | Tick when it exists and works in the recorded version |
| --- | --- | --- |
| Login page (shared password) | FR8 (access to the queue) | [ ] |
| Review (Work group, first item: one alert, keys F, L, S, O) - show it first in the analyst part | FR8, FR9 | [ ] |
| Alert queue ("Alerts" in the menu) with reasons and the buttons "Confirm fraud" and "Mark legitimate" | FR8, FR9 | [ ] |
| Case file of one alert ("Open case file" on a card: reasons, receiver history) | FR8 | [ ] |
| Optional: live replay (a slow replay runs in a second terminal; the sidebar strip moves and the Alerts page offers "N new alerts"). No extra time: it fits inside shots 5 and 6 | FR8 | [ ] |
| Dashboard (finding sentence, models compared, what-if threshold card, fraud rate by group; needs `experiments/runs.jsonl` and `statistics.json`) | FR6, FR10 | [ ] |
| "Try the AI" page ("Try it" in the menu; choose an example, see verdict, probability, reasons) | FR7 | [ ] |
| Evidence page ("Evidence" in the menu; the finding cards, the forest plot, the tests and intervals) | FR11 | [ ] |
| Every number on the Dashboard and Evidence pages matches the project documents (`docs/final_report.md`, `docs/statistics_tables.md`, `experiments/runs.jsonl`) | rule 9 in `CLAUDE.md` | [ ] |

If a page is missing in the version you record, do not show a mock-up. Cut its shot, say nothing about it, and use the time for a longer look at the queue or a second "Try the AI" example (see "If something fails" below). Do not claim a requirement that the video does not show.

## Shot list

Total: 4:45 (285 seconds). At a calm speaking pace, 20 seconds is about 40 words.

| # | Time | On screen | What is said (draft) | Commands and pages |
| --- | --- | --- | --- | --- |
| 1 | 0:00 to 0:20 (20 s) | Title card, then the top of `README.md` ("Shubha") | "This is Shubha. A fraud analyst at a mobile-wallet company cannot read every transaction. Shubha scores each one, explains every alert in plain words, and keeps the analyst's decision. It only flags; it never blocks a payment." | Title card with the team and course names. README is open in the browser |
| 2 | 0:20 to 0:35 (15 s) | `README.md`, the section "The data: Shubha-Sim" | "Our data is Shubha-Sim. We generated it ourselves from a written specification: everyday wallet transactions, with three kinds of fraud. It is synthetic, so what you see shows how the method behaves, not how it would perform in a real company." | `README.md` |
| 3 | 0:35 to 1:00 (25 s) | The "Architecture" diagram in `README.md` | "Three layers, kept apart. The model is Naive Bayes written from scratch, plus three readable rules. The API scores a transaction and saves the answer. The analyst console reads the database and saves decisions only by calling the API. The console never imports the model." | README section "Architecture" |
| 4 | 1:00 to 1:15 (15 s) | Two terminals: the API log and the console log, both already running | "Both parts are running. The API answers on port 5000 and the console on port 5001. Each needs a secret key from its environment, so nothing secret is in the code." | Already started before recording (see "Before you press record"). Show `GET /health` in the browser or `curl.exe http://127.0.0.1:5000/health` |
| 5 | 1:15 to 1:30 (15 s) | Console login page, then the Review page that opens after login (one alert at a time); open Alerts next | "The analyst logs in with a shared password. A wrong password waits one second before it answers. The session is a signed cookie that ends after 8 hours." | Page `/login`. Type a wrong password once, then the right one. Do not show the password on screen: type it off-camera or blur the field |
| 6 | 1:30 to 2:25 (55 s) | Alert queue: scroll the first alerts, open the reasons of the top alert, click one decision, show the message and the changed count | "These are the open alerts, riskiest first. Every alert has reasons. A line that starts with Rule is a rule that fired. A line that starts with Model is a feature value that raised the Naive Bayes score. The analyst decides without seeing the answer key. The decision goes through the API and is stored once, with the model version." | Page `/queue`, then `/alerts/<id>` if time allows |
| 7 | 2:25 to 3:00 (35 s) | Dashboard, "What-if threshold" card: move the range input, press Show, read the alerts, true alarms, false alarms, missed fraud, precision, recall and F1 and point at the marked point of the precision-recall chart | "The Dashboard has a what-if card. The analyst can move the threshold and see how many alerts it gives, how many are real fraud and how much fraud is missed. These numbers come from the validation split of the training data. It only explores; it does not change the model." | Page `/dashboard` |
| 8 | 3:00 to 3:25 (25 s) | Dashboard, top and "Fraud rate by group": the finding sentence, the models compared and one fraud-rate chart | "The top of the Dashboard states the finding in one sentence. The models compared are never fraud, the rules only and Naive Bayes, on the held-out part of the test set. Below, the fraud rate by group is drawn against the overall rate." | Dashboard page (the numbers come from `experiments/runs.jsonl` and `statistics.json`) |
| 9 | 3:25 to 4:00 (35 s) | "Try the AI" page: first the takeover example, then the normal example | "Anyone can try the model. I fill in the takeover example: a transfer from a new device, abroad, to a receiver with reports. The verdict is FRAUD, with a probability and reasons in plain words. Now the normal example, a payment from a known device. The verdict is NOT_FRAUD. Both are saved in the prediction log with the model version." | "Try it" in the menu, `/try` |
| 10 | 4:00 to 4:20 (20 s) | Evidence page: the "What the data says" cards, the forest plot and the table of odds ratios | "On the Evidence page: a fraud amount is about twice the customer's usual amount, and in the regression a new recipient multiplies the odds of fraud by about 22. This is what we wrote into the data, so the statistics give it back; they do not show real-world fraud." | "Evidence" in the menu, `/statistics`; numbers are in `docs/statistics_tables.md` |
| 11 | 4:20 to 4:35 (15 s) | The "Honest limits" part of `README.md` (the console's short About page says the same) | "Limits. The data is synthetic and made by us. About 39 percent of the rows are fraud, far more than a real provider sees, so precision here is higher than it would be in production. Probabilities are not calibrated for a rarer fraud rate." | `README.md` |
| 12 | 4:35 to 4:45 (10 s) | Title card with team names and the repository name | "Shubha: every alert explained, every decision kept. Thank you." | Title card |

Note on shots 6 and 7: the console reads no fraud label. The decisions made in shot 6 are made on rows of the test split (`docs/data_split.md`).

## Before you press record

Do the slow work first. Scoring the console range takes minutes and must never happen on camera.

1. Clean machine. Use a fresh clone (`git clone`, then follow `README.md` from the top) in a new virtual environment, so the video proves that the repository runs from the README (course rule A5). Close mail, chat and anything with notifications. Turn on "Do not disturb".
2. Data loaded. Run the README steps in order from the project root (Windows PowerShell):
   ```powershell
   python -m shubha.sim.generator --out data/raw/shubha_sim.csv
   python -m shubha.sim.prepare --input data/raw/shubha_sim.csv --out data/processed/sim
   python -m shubha.db.load --input data/processed/sim/console_range.csv --db data/console.db
   ```
   Nothing is downloaded: the data is generated by the project's own code (see `data/README.md`).
3. Start the scoring API on the console database. Use a long random key of your own (at least 16 characters) and do not show it on screen:
   ```powershell
   $env:SHUBHA_MODEL="models/nb_v4.json"; $env:SHUBHA_DB="data/console.db"; $env:SHUBHA_API_KEY="your-long-random-key-here"
   flask --app shubha.web.wsgi run
   ```
4. Score the console range through the API, in a second terminal with the same `SHUBHA_API_KEY`:
   ```powershell
   python -m shubha.replay_score --db data/console.db --api-url http://127.0.0.1:5000 --model-version nb-v4 --steps 1-24
   ```
   For a live moment in shots 5 and 6, run a second, slow replay of the later steps in a third terminal just before shot 5 (the scored rows then keep arriving while you record): `python -m shubha.replay_score --db data/console.db --api-url http://127.0.0.1:5000 --model-version nb-v4 --steps 101-110 --pace 0.2`. Skip it if the first run already scored those steps. The page polls only its own `/live.json`. Time estimate: the tool prints at the end how many alerts it raised and how long it took; time it yourself and do not guess. Write the alert count down and check it against the queue.
5. Keep a clean copy. The database is git-ignored (`*.db`). After scoring, stop the API and copy the file (`Copy-Item data/console.db data/console_ready.db`). Every take then starts from the same state; copy it back over `data/console.db` between takes. Do not use `--rebuild` between takes: it deletes the predictions, and scoring again takes time.
6. Start the console in a third terminal:
   ```powershell
   $env:SHUBHA_DB="data/console.db"; $env:SHUBHA_API_KEY="the-same-key-as-the-api"
   $env:SHUBHA_CONSOLE_SECRET="a-different-random-text-of-32-or-more-characters"; $env:SHUBHA_CONSOLE_PASSWORD="the-analysts-shared-password"
   $env:SHUBHA_CONSOLE_INSECURE_COOKIE="1"
   flask --app shubha.console.wsgi run --port 5001
   ```
   Open `http://127.0.0.1:5001`. The console refuses to start with a missing or weak setting and says which one.
7. Screen. Record at 1920 x 1080 (or 1280 x 720 if the machine is slow), browser zoom at 125 percent so that small text is readable on a phone, one monitor, the browser in full screen with no bookmarks bar. The console follows the operating-system colour theme (`prefers-color-scheme` in `static/console.css`): pick light or dark once and check that every page is readable in it.
8. Sound. A quiet room, a headset microphone, a 10-second test recording that you listen to with headphones. Record the voice and the screen in one take per shot if you can; short takes are easier to redo than one long one.
9. Do a full dry run with a stopwatch. If any shot is longer than its time in the table, cut words, not the honesty statements (shots 2 and 11).
10. After recording, watch the whole video once with the sound on and once with the sound off. Check that no key, password or personal data is visible, that the length is 5:00 or less, and that the file opens on another computer. Upload it as the course requires, and keep the original file.

## If something fails

| What fails | What to do |
| --- | --- |
| A page from the "Check before recording" list does not exist in the recorded version | Cut its shot. Do not mention it. Give its time to shot 6 (a second decision, a second alert's reasons) or to a second example in shot 9. The honesty shots (2 and 11) stay. |
| The API does not start | Read the message: it names the missing setting (key shorter than 16 characters, model file missing, database file missing). Fix the setting. Do not start it with `SHUBHA_ALLOW_NO_AUTH=1`, because the console must be shown with a key. |
| The console starts but a decision says "The decision could not be saved." | The API is down or the key differs. Check `GET /health` and that `SHUBHA_API_KEY` is the same in both terminals. The queue still works without the API, and the message is the correct behaviour: it may be shown once on purpose as a short "what if the API is down" moment, but only if the team agrees. |
| The queue is empty | The replay did not score any `FRAUD` verdict or used another model version. Check the replay summary and open the queue with `?version=nb-v4`. |
| The Dashboard or the Evidence page shows "Not generated yet" | The file it reads is missing or damaged. Create it with the command printed on the page (for `statistics.json`: `python -m shubha.stats_report ...`, see `docs/user_guide.md`). The models-compared part needs the `final-test-nb-v4` runs in `experiments/runs.jsonl`. |
| Scoring the slice takes too long | Use fewer steps, and say in the video only what is on screen. Never score steps 241 to 720 and never set `SHUBHA_ALLOW_TEST_SCORING` (see `docs/data_split.md`). |
| A live step fails during a take | Stop, fix it, and record that shot again. The video is edited from shots, so do not try to talk through a failure. |
| Everything fails | Record the shots from the tests instead: run `python -m shubha.web.smoke --url http://127.0.0.1:5000 --db data/console.db` against the running API (it prints PASS or FAIL for each scenario) and show `python -m pytest` output, then narrate the architecture from `README.md`. Say clearly that the console pages are not shown. A shorter honest video is better than a faked one. |

## What the video must not do

- It must not show a number that the project did not produce by running its own code.
- It must not call the model "accurate" or "ready for a bank" without the sentence that the data is synthetic.
- It must not show the API key, the console password or the console secret.
- It must not use the held-out test range (steps 241 to 720) for anything. The queue and the other console pages use steps 1 to 240 only.
