# Shubha: design diagrams

PNG versions are in `docs/diagrams/`. The sources below are Mermaid, which GitHub draws automatically. When the code changes, update the diagram in the same pull request.

## Use-case diagram

```mermaid
flowchart LR
    analyst([Fraud analyst])
    admin([Team / maintainer])
    subgraph Shubha
        UC1(View dashboard)
        UC2(Try the AI on a transaction)
        UC3(Review alert queue)
        UC4(Record decision: fraud or legitimate)
        UC5(Change alert threshold)
        UC6(Read statistics)
        UC7(Read about the model)
        UC8(Build sample and load database)
        UC9(Train and save model)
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
