# Shubha: design diagrams

The sources below are Mermaid, which GitHub draws automatically. When the code changes, update the diagram in the same pull request.

**Note on the PNG files:** `docs/diagrams/use_cases.png` and `docs/diagrams/class_diagram.png` show the original M1 plan. They were not regenerated after the M3 update below, because no Mermaid CLI is installed. The Mermaid sources on this page are the current version.

## Use-case diagram

Status at M3: UC8 and UC9 exist as command-line steps (see the README). UC2 exists as the `POST /score` API and as the console's "Try the AI" page (`/try`, FR7: a plain-words form that calls the API; each check is logged without a transaction link, so it never reaches the queue). UC4 exists as the `POST /decisions` API (one decision per prediction) and, with UC3, as the analyst console pages (`src/shubha/console/`: login, alert queue, decision buttons, threshold slider (UC5, exploratory: it does not change the model's threshold); the console reads the database read-only and saves decisions by calling the API). UC7 exists as the console's fixed-text "About" page (`/about`, FR12). UC1 exists as the dashboard page (`/dashboard`: fraud rate by transaction type, a histogram of the logged probabilities, and the logged precision, recall and F1 of nb-v3 against the baselines, each as a server-drawn SVG with a table). UC6 is built as the console's Statistics page (`/statistics`): it reads a JSON file of aggregates that `python -m shubha.stats_report` writes from the full cleaned data, and shows a "Not generated yet" state until that file exists.

```mermaid
flowchart LR
    analyst([Fraud analyst])
    admin([Team / maintainer])
    subgraph Shubha
        UC1("View dashboard (built: console page /dashboard)")
        UC2("Try the AI on a transaction (built: console page /try and POST /score)")
        UC3("Review alert queue (built: console page)")
        UC4("Record decision: fraud or legitimate (built: console page and POST /decisions)")
        UC5("Explore alert thresholds (built: console page, read-only)")
        UC6("Read statistics (built: console page, reads a generated file)")
        UC7("Read about the model (built: console page /about)")
        UC8("Build sample and load database (built: CLI)")
        UC9("Train and save model (built: CLI)")
    end
    analyst --> UC1
    analyst --> UC2
    analyst --> UC3
    analyst --> UC4
    analyst --> UC5
    analyst --> UC6
    analyst --> UC7
    admin --> UC8
    admin --> UC9
    UC3 -. includes .-> UC4
    UC5 -. updates .-> UC1
```

## Class diagram (planned design)

This is the planned structure. Update it if the final code differs.

```mermaid
classDiagram
    class Sampler {
        +build_sample(df, n_legit, test_fraction, seed)
        +stratified_split(df, test_fraction, seed)
        +undersample(pool, n_legit, seed)
    }
    class Cleaner {
        +clean(df) DataFrame
    }
    class DatabaseLoader {
        +load_csv(csv_path, db_path)
        +create_database(db_path)
    }
    class Repository {
        +fraud_rate_by_type()
        +top_alerts(limit)
        +log_prediction(result)
        +save_decision(prediction_id, decision)
    }
    class NaiveBayes {
        +model_version
        +fit(X, y)
        +predict_proba(X)
        +predict(X, threshold)
        +save(path)
        +load(path)
    }
    class RuleEngine {
        +check(transaction) list
    }
    class Scorer {
        +score(transaction) ScoreResult
    }
    class ScoreResult {
        +probability
        +verdict
        +reasons
        +model_version
    }
    class FlaskApp {
        +dashboard()
        +try_ai()
        +statistics()
        +about()
        +score_api()
    }
    Cleaner --> Sampler : cleaned data
    Sampler --> DatabaseLoader : sample CSV
    DatabaseLoader --> Repository : fills tables
    Scorer --> NaiveBayes : uses
    Scorer --> RuleEngine : uses
    Scorer --> ScoreResult : returns
    FlaskApp --> Scorer : calls
    FlaskApp --> Repository : reads and writes
```

## How the parts connect

1. `Cleaner` and `Sampler` prepare the data (CSV files, not committed).
2. `DatabaseLoader` fills the SQLite tables from the sample.
3. `NaiveBayes` is trained on the training sample and saved; `RuleEngine` holds the rules.
4. `Scorer` combines the model and the rules and returns a `ScoreResult` (probability, verdict, reasons, model version).
5. `FlaskApp` shows the pages and calls `Scorer`; `Repository` reads and writes the database, including the prediction log and the analyst decisions.
