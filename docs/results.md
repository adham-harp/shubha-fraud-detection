# M3 model results

## Setup and threshold

The training sample contains 106,570 rows (6.165% fraud). We split it into stratified 80% fit and 20% validation subsets with seed 42. The validation table is saved in `notebooks/03_model_results.ipynb`. Among thresholds 0.1–0.9, threshold **0.5** gives the best precision while meeting the 80% recall goal; validation precision is **99.47%**, recall **99.70%**, and F1 **99.58%**. Ties are resolved by F1 and then the higher threshold. The final model is then refit on the full training sample.

## Held-out comparison

> **Range:** the numbers in this section are for the whole test set (steps 1 to 743), computed before the split in [`data_split.md`](data_split.md) was decided. The Phase 1 numbers for the held-out range (steps 251 to 743) and for nb-v2 are in [`experiments.md`](experiments.md), section 2.

The natural-prevalence test set contains 1,272,524 rows and 1,643 fraud cases. Results below were computed in chunks with the project's own metric functions. The model threshold was fixed before test scoring.

| System | TP | FP | FN | TN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Never fraud | 0 | 0 | 1,643 | 1,270,881 | 0.00% | 0.00% | 0.00% |
| Rules only | 1,632 | 12,751 | 11 | 1,258,130 | 11.35% | 99.33% | 20.37% |
| Naive Bayes (threshold 0.5) | 1,628 | 432 | 15 | 1,270,449 | 79.03% | 99.09% | 87.93% |
| Naive Bayes OR rules | 1,632 | 12,758 | 11 | 1,258,123 | 11.34% | 99.33% | 20.36% |

Naive Bayes has the highest F1 (87.93%) and meets the 80% recall target with 99.09% recall. The rules catch four more fraud cases than Naive Bayes but create many more false alarms. The 743 simulated hours are about 31 days. On this test set (a 20% sample of PaySim) Naive Bayes produces about **14 false alarms per simulated day** (432 false positives divided by 31). At the full PaySim volume, which is five times larger, that is about **70 false alarms per day**. The model was trained on a sample with 6.165% fraud, but real prevalence is 0.129%, so its probabilities are higher than the true chance of fraud. The threshold and the ranking of alerts are what we use; the probabilities should not be read as real-world risk.

The never-fraud baseline appears strong only if accuracy is used: it misses all 1,643 fraud cases. PaySim is synthetic, so these numbers describe behavior on this dataset and do not establish performance at a real wallet provider.

## Reproduction

Training and saving the model:

```bash
python -m shubha.ai.train --train data/processed/train_sample.csv --out models/nb_v4.json --version nb-v4
```

(The trainer never overwrites a model file, so always use a new name. This page's numbers are those of `nb_v1.json`, which was retired from the repository on 2026-12-11; the file can be recovered from git history, commit a441247 or `git log --all -- models/nb_v1.json`. The only model kept in the repository is `models/nb_v3.json`, see [`feature_search.md`](feature_search.md).)

The seed defaults to 42. The threshold is selected using the training sample only: use the threshold with the best precision among those reaching at least 80% validation recall; if none reaches the goal, use the threshold with the best validation F1. The final model is fit on the complete training sample. The saved nb-v1 JSON was 1,503 bytes and recorded model version `nb-v1`.

Run the notebook from the project root:

```bash
jupyter notebook notebooks/03_model_results.ipynb
```

If the data is outside the repository, set `SHUBHA_DATA_DIR` to the folder containing the two processed CSVs. The notebook cross-checks the hand-computed metric example against `sklearn.metrics`; scikit-learn is not used to train or score the project model. Scoring the full test file took about **20 seconds** in the recorded run. CSV files were read only and must not be committed.
