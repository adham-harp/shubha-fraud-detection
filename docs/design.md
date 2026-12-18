# Shubha: design diagrams

The sources below are Mermaid, which GitHub draws automatically. The same sources are kept as `docs/diagrams/use_cases.mmd` and `docs/diagrams/class_diagram.mmd`, and the pictures `docs/diagrams/use_cases.png` and `docs/diagrams/class_diagram.png` were rendered from them with the Mermaid CLI (`mmdc -i docs/diagrams/class_diagram.mmd -o docs/diagrams/class_diagram.png -w 1400 -s 2 -b white`). When the code changes, update the diagram in the same pull request.

## Use-case diagram

UC8 and UC9 are command-line steps (see the README). UC2 is the `POST /score` API and the console's "Try the AI" page (`/try`, FR7). UC4 is the `POST /decisions` API and the decision buttons of the alert queue, of Review and of the case file; UC3 is the queue (`/queue`) and the case file of one alert (`/alerts/<id>`). UC5 is the "What-if threshold" card of the Dashboard (`/dashboard`, FR10): it moves through the validation threshold table that training logged and does not change the model's threshold. UC1 is the Dashboard (FR6). UC6 is the Statistics page (`/statistics`, FR11), which reads the file that `python -m shubha.stats_report` writes from the training sample. UC7 is the About page (`/about`, FR12). Every analyst page needs the shared-password login. The console opens on Review (`/review`) inside a sidebar shell with the groups Work (Review, Alerts), Analysis (Dashboard, Evidence) and Learn (Try it, About).

Slice rules of the console (design decision): every console page counts one prediction per stored transaction, its latest, in steps 1 to 240 only (the console range, `docs/data_split.md`); the alert queue, the case file, Review and the live answer all use that same slice. The default model version is the one of the newest scored prediction; a typed prediction from the Try it page never sets it. `python -m shubha.export_decisions` exports the decision on the latest decided prediction of every transaction, so after a re-score the file can hold more decisions than the pages show. This is intended: an analyst's decision is never thrown away.

```mermaid
flowchart LR
    analyst([Fraud analyst])
    maint([Team / maintainer])
    subgraph Shubha["Shubha system (every analyst page needs the shared-password login)"]
        UC1("UC1 View the dashboard")
        UC2("UC2 Try the AI on a transaction")
        UC3("UC3 Review alert queue")
        UC4("UC4 Record decision: fraud or legitimate")
        UC5("UC5 Explore alert thresholds (what-if card)")
        UC6("UC6 Read statistics")
        UC7("UC7 Read about the model and its limits")
        UC8("UC8 Generate the data and load the database")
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

Boxes marked `module` are Python modules with functions, not classes; `NaiveBayes` and `ScoringModel` are real classes. The API receives the scoring model as a parameter (`create_app(db_path, model)`). The console never imports the model or `shubha.ai`: it reads the database read-only and talks to the API over HTTP. No console file reads fraud labels.

```mermaid
classDiagram
    direction TB
    class Generator {
        <<module sim/generator.py>>
        +generate(rows, seed) DataFrame
    }
    class Prepare {
        <<module sim/prepare.py>>
        +check_and_clean(df)
        +stratified_split(df, test_fraction, seed)
        +prepare(df) train, test, console, held-out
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
        <<module ai/feature_sets.py, features_v3.py>>
        +extractor_for(model)
        +extract_features_v3(tx) 13 categories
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
        +decision()
    }
    class PageModules {
        <<console pages>>
        +/dashboard
        +/review
        +/about
        +/statistics
        +/try
    }
    class Queries {
        <<console/queries.py, read-only>>
        +alerts(db_path, version)
    }
    class SQLiteDatabase {
        <<5 tables, 3NF>>
        transaction_types
        accounts
        transactions
        fraud_labels
        predictions_log
    }
    Generator --> Prepare : shubha_sim.csv
    Prepare --> DatabaseLoader : console_range.csv
    DatabaseLoader --> SQLiteDatabase : fills
    ScoringModel --> NaiveBayes : uses
    ScoringModel --> Rules : uses
    ScoringModel --> FeatureSets : uses
    ScoringModel --> Explain : uses
    ScoringApi --> ScoringModel : receives as a parameter
    ScoringApi --> SQLiteDatabase : writes predictions and decisions
    ConsoleApp --> PageModules : registers
    ConsoleApp --> Queries : reads
    Queries --> SQLiteDatabase : read-only
    ConsoleApp ..> ScoringApi : HTTP only (POST /decisions)
    PageModules ..> ScoringApi : HTTP only (POST /score from Try the AI)
```

## How the parts connect

1. `sim/generator.py` writes the Shubha-Sim CSV (`docs/sim_spec.md`); `sim/prepare.py` checks and cleans it, cuts the test set first, and writes the training sample, the test set, the console range and the held-out range (CSV files, not committed).
2. `db/load.py` fills the SQLite tables from a CSV; it never overwrites an existing database.
3. `NaiveBayes` is trained on the training sample (`ai/train.py`) and saved as JSON together with its feature set and threshold; `ai/rules.py` holds the three rules of `docs/sim_rules.md`.
4. `ScoringModel` (`web/scorer.py`) combines the model, the rules and the plain-words reasons and returns the probability and the reasons for one transaction; the API turns the probability into a verdict with the model's threshold.
5. The scoring API (`web/app.py`) validates the request, calls the `ScoringModel` it was given, and writes the prediction log and the analyst decisions to the database.
6. The console (`console/`) shows the pages. It reads the database read-only and saves a decision, or scores a typed transaction, only by calling the API. The case file and the investigation page also carry the "Ask about this alert" panel (`console/chat.py`): fixed templates over stored signals, no language model, nothing stored.
