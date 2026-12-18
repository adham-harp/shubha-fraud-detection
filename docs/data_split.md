# How the test set is used: console range and held-out range (Shubha-Sim)

Status: written for Shubha-Sim (stage 3 of the move from PaySim). The PaySim split (steps 1 to 250 and 251 to 743) no longer applies. The cut is by `step` (1 step = 1 hour, 720 steps, see [`sim_spec.md`](sim_spec.md)). The files are in `data/processed/sim/` (git-ignored; regenerate them with `python -m shubha.sim.generator` and `python -m shubha.sim.prepare`). Row and fraud counts are not written here because the data set can be regenerated; count them from the files with code when a document needs them.

## Why the test set is split

`data/processed/sim/test_natural.csv` is the 20% test set that `shubha.sim.prepare` cuts before anything else (stratified on `isFraud`, seed 42, natural rate). The analyst console needs transactions to show, and the final evaluation needs transactions the system has never seen. If both used the same rows, the analysts' decisions would leak into the final evaluation. So the test set is split once more, by time:

| Range | Steps | File | Used for |
| --- | --- | --- | --- |
| Console / replay range | 1 to 240 (10 days) | `console_range.csv` | The alert queue and replay mode show these rows. The analysts' decisions on them are stored in `predictions_log` and may later be used to retrain the model (`python -m shubha.export_decisions` writes them to a CSV). The rows of this range belong to the test split, so if their decisions are used for training, those rows are no longer unseen: use a fresh split, or keep them out of any later final evaluation. |
| Held-out range | 241 to 720 (20 days) | `held_out.csv` | Final evaluation only. These rows are not shown in the console, not replayed and not used for training, tuning or choosing a threshold. |
| Whole test set | 1 to 720 | `test_natural.csv` | The two ranges together. |
| Training sample | 1 to 720 | `train_sample.csv` | Built from the other 80% of the data (see `sim_spec.md`, "Data use"). Split 80/20 into a fit part and a validation part; the threshold is chosen on the validation part only. |

The cut is by time, so the held-out range is "the future" for anything learned from the console range, as it would be for a real wallet operator.

## Rules

1. The threshold is chosen only on the validation split of the training sample (`shubha.ai.train`), never from test rows in either range.
2. Nothing is re-balanced and no synthetic rows are added: the data set itself is balanced by design (see [`sim_spec.md`](sim_spec.md)), so the training sample, the test set and both test ranges all have about the same fraud share.
3. Rows from the held-out range are only scored for the final evaluation report, once per model version (`shubha.ai.final_eval` refuses a second look at the same file with the same model version unless `allow_repeat` is passed on purpose).
4. `python -m shubha.console_range` writes a copy of steps 1 to 240 only; it refuses `train_sample.csv`, `clean.csv` and `held_out.csv` as input, refuses to write a file with any other step, and never overwrites. The console database is loaded from that file, never from `test_natural.csv`.
5. `python -m shubha.replay_score` only sends steps 1 to 240 and refuses a database that holds any other step. Scoring console-range rows with a model through the API is allowed. Do not score the held-out range with it.
6. `notebooks/03_model_results.ipynb` scores the whole test set in one cell and refuses to run unless `SHUBHA_ALLOW_TEST_SCORING=1` is set. Leave the variable unset: it must never be used to score the held-out range again.

## Effect on reported results

The final evaluation is reported on the held-out range (steps 241 to 720), with the whole test set (steps 1 to 720) next to it; `final_report.md` (section 6.6) says which range each number comes from. The numbers come from `python -m shubha.ai.final_eval` and are logged in `experiments/runs.jsonl`. Results on the data sets used before 2026-12-18 are in git history only; they are not comparable with Shubha-Sim.

The held-out range is scored once per model version. The whole-test run (steps 1 to 720) necessarily includes steps 241 to 720, so it is logged as part of that one look. The features were fixed in `docs/sim_spec.md` before any model was trained, and the threshold came from the training validation split, so the held-out range is not used to choose anything. No further model may be scored on it without a new split.
