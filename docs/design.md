# Shubha: design diagrams

The sources below are Mermaid, which GitHub draws automatically. The same sources are kept as `docs/diagrams/use_cases.mmd` and `docs/diagrams/class_diagram.mmd`, and the pictures `docs/diagrams/use_cases.png` and `docs/diagrams/class_diagram.png` were rendered from them with the Mermaid CLI (`mmdc -i docs/diagrams/class_diagram.mmd -o docs/diagrams/class_diagram.png -w 1400 -s 2 -b white`). When the code changes, update the diagram in the same pull request.

## Use-case diagram

Status at M5 (final): all nine use cases exist. UC8 and UC9 are command-line steps (see the README). UC2 is the `POST /score` API and the console's "Try the AI" page (`/try`, FR7). UC4 is the `POST /decisions` API and the decision buttons of the alert queue (and of the case file); UC3 is the queue (`/queue`: one card per alert with its reasons, sortable newest first) and the case file of one alert (`/alerts/<id>`: the transaction in full, the history of the receiver and of the sender, console range only). The Alerts page updates while rows are being scored: `static/live.js` polls `GET /live.json` (a fixed small answer, same cache and same slice rules as the other pages). `python -m shubha.export_decisions` is the offline step that turns the stored decisions of one model version into a CSV for the next training run; the console never imports it. UC5 is the threshold page (`/threshold`, exploratory: it does not change the model's threshold). UC7 (reading about the model) was the fixed-text About page (`/about`, FR12); that page was removed on 2026-12-17 and the limits are in the README. UC1 is the dashboard (`/dashboard`, FR6): the Performance analysis page with a workload funnel, the model against the rules, scored transactions and alerts per step, the fraud rate by type with intervals and the probability histogram, linked to the threshold page by a tab strip. UC6 is the Statistics page (`/statistics`, FR11), which opens with four plain-language findings and a forest plot of the odds ratios and reads a JSON file of aggregates that `python -m shubha.stats_report` writes from the full cleaned data. Every analyst page needs the shared-password login. The console opens on Review (`/review`) inside a sidebar shell with the groups Work, Analysis and Try; the nav labels are Review, Alerts, Performance, What-if, Real data, Evidence and Try it (the earlier Overview and How it works pages were removed on 2026-12-17; Review: `/review`, one open alert at a time with the keys F, L, S and O, built on the same decision code as the queue; `console/review.py`), and every other route and page title is unchanged. The look uses an indigo and cool grey palette (indigo for actions and focus, red only for fraud and the drain strip), Schibsted Grotesk and Figtree self-hosted, and one memorable element: the drain strip on the review card.

Slice rules of the console (design decision): every console page counts one prediction per stored transaction, its latest, in steps 1 to 250 only; the alert queue, the case file, the Review page, the live answer and the Performance page all use that same slice (the queue and the counts join the same tables). The default model version is the one of the newest scored prediction; a typed prediction from the Try it page never sets it. Because of the latest-prediction rule, a re-score can lower the alert and decided counts of Review and Performance, while `python -m shubha.export_decisions` exports the decision on the latest decided prediction of every transaction, so after a re-score the file can hold more decisions than those pages show. This is intended: an analyst's decision is never thrown away.

```mermaid
flowchart LR
    analyst([Fraud analyst])
    maint([Team / maintainer])
    subgraph Shubha["Shubha system (every analyst page needs the shared-password login)"]
        UC1("UC1 View dashboard")
        UC2("UC2 Try the AI on a transaction")
        UC3("UC3 Review alert queue")
        UC4("UC4 Record decision: fraud or legitimate")
        UC5("UC5 Explore alert thresholds")
        UC6("UC6 Read statistics")
        UC7("UC7 Read about the model")
        UC8("UC8 Build sample and load database")
        UC9("UC9 Train and save model")
    end
    analyst --> UC1
    analyst --> UC2
    analyst --> UC3
    analyst --> UC5
    analyst --> UC6
    analyst --> UC7
    maint --> UC8
    maint --> UC9
    UC3 -. includes .-> UC4
```

## Class diagram (as built)

Boxes marked `module` are Python modules with functions, not classes; `NaiveBayes` and `ScoringModel` are real classes. The API receives the scoring model as a parameter (`create_app(db_path, model)`). The console never imports the model: it reads the database read-only and talks to the API over HTTP. Only `metrics.py` may read label counts (two columns of `fraud_labels`).

```mermaid
classDiagram
    direction TB
    class Cleaning {
        <<module cleaning.py>>
        +clean(df) DataFrame
    }
    class Sampling {
        <<module sampling.py>>
        +stratified_split(df, test_fraction, seed)
        +undersample(pool, n_legit, seed)
        +build_sample(df, n_legit, test_fraction, seed)
    }
    class DatabaseLoader {
        <<module db/load.py>>
        +create_database(db_path)
        +load_csv(csv_path, db_path)
    }
    class NaiveBayes {
        +model_version
        +threshold
        +feature_set
        +fit(X, y)
        +predict_proba(X)
        +predict(X, threshold)
        +log_likelihood_ratios(row)
        +save(path)
        +load(path)
    }
    class Rules {
        <<module ai/rules.py>>
        +rule_hits(transaction)
        +apply_rules(transaction)
    }
    class FeatureSets {
        <<module ai/feature_sets.py>>
        +extractor_for(model)
        +extract_features(tx) v1
        +extract_features_v2(tx) v2
    }
    class Explain {
        <<module ai/explain.py>>
        +explain_reasons(model, row)
    }
    class ScoringModel {
        +model_version
        +threshold
        +score_transaction(tx)
    }
    class ScoringApi {
        <<Flask app web/app.py>>
        +GET /health
        +POST /score
        +POST /decisions
        +validate(body)
        +save_prediction(...)
        +save_decision(...)
    }
    class ConsoleApp {
        <<Flask app console/app.py>>
        +/login /logout
        +/queue
        +/alerts/id
        +/live.json
        +decision()
    }
    class PageModules {
        <<console pages>>
        +/dashboard (analysis page)
        +/threshold
        +/statistics
        +/try
    }
    class Queries {
        <<console/queries.py, read-only>>
        +alerts(db_path, version)
        +probability_histogram(...)
    }
    class Metrics {
        <<console/metrics.py>>
        +counts(db_path, version, thresholds)
        +type_counts(db_path, version)
    }
    class SQLiteDatabase {
        <<5 tables, 3NF>>
        transaction_types
        accounts
        transactions
        fraud_labels
        predictions_log
    }
    Cleaning --> Sampling : clean.csv
    Sampling --> DatabaseLoader : sample CSV
    DatabaseLoader --> SQLiteDatabase : fills
    ScoringModel --> NaiveBayes : uses
    ScoringModel --> Rules : uses
    ScoringModel --> FeatureSets : uses
    ScoringModel --> Explain : uses
    ScoringApi --> ScoringModel : receives as a parameter
    ScoringApi --> SQLiteDatabase : writes predictions and decisions
    ConsoleApp --> PageModules : registers
    ConsoleApp --> Queries : reads
    PageModules --> Metrics : label counts
    Queries --> SQLiteDatabase : read-only
    Metrics --> SQLiteDatabase : read-only, two columns
    ConsoleApp ..> ScoringApi : HTTP only (POST /decisions)
    PageModules ..> ScoringApi : HTTP only (POST /score from Try the AI)
```

## How the parts connect

1. `cleaning.py` and `sampling.py` prepare the data (CSV files, not committed): the clean file, the natural-rate test set (cut first) and the training sample.
2. `db/load.py` fills the SQLite tables from a CSV; it never overwrites an existing database.
3. `NaiveBayes` is trained on the training sample (`ai/train.py`) and saved as JSON together with its feature set and threshold; `ai/rules.py` holds the three rules.
4. `ScoringModel` (`web/scorer.py`) combines the model, the rules and the plain-words reasons and returns the probability and the reasons for one transaction; the API turns the probability into a verdict with the model's threshold.
5. The scoring API (`web/app.py`) validates the request, calls the `ScoringModel` it was given, and writes the prediction log and the analyst decisions to the database.
6. The console (`console/`) shows the pages. It reads the database read-only and saves a decision, or scores a typed transaction, only by calling the API.

## Model registry (one model per dataset)

`ai/registry.py` has `load_model(path)`. It reads the saved JSON and returns a `NaiveBayes` for a file without a `model_type` key (every file so far, including `models/nb_v3.json` and the old formats) or a `GradientBoosting` (`ai/gbm.py`) for `"model_type": "gbm"`; any other file gets a fixed error sentence. The registry is additive: `NaiveBayes.save` is unchanged. The API does not use the registry. `web/settings.py` still loads Naive Bayes only and refuses a gradient boosting file with a fixed message, so `ScoringModel`, the explanations and the console are unchanged. The gradient boosting model is trained and evaluated offline on IEEE-CIS (`ai/real_data.py`, `ai/train_real.py`; see `docs/real_data.md`).
