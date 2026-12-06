import pandas as pd
import pytest

from shubha.ai.explain import explain_reasons
from shubha.ai.feature_sets import extractor_for, get_extractor
from shubha.ai.naive_bayes import NaiveBayes
from shubha.ai.train import train_model
from shubha.web.scorer import ScoringModel


def make_frame(n=300):
    rows = []
    for i in range(n):
        fraud = i % 3 == 0
        amount = 1000.0 + i
        if fraud:
            rows.append(dict(step=1 + i % 50, type="TRANSFER", amount=amount, nameOrig=f"C{i}", oldbalanceOrg=amount,
                             newbalanceOrig=0.0, nameDest=f"C9{i}", oldbalanceDest=0.0, newbalanceDest=0.0,
                             isFraud=1, isFlaggedFraud=0))
        else:
            rows.append(dict(step=1 + i % 50, type="PAYMENT", amount=amount / 10, nameOrig=f"C{i}",
                             oldbalanceOrg=5000.0, newbalanceOrig=5000.0 - amount / 10, nameDest=f"M{i}",
                             oldbalanceDest=0.0, newbalanceDest=0.0, isFraud=0, isFlaggedFraud=0))
    return pd.DataFrame(rows)


def test_unknown_feature_set_is_an_error():
    with pytest.raises(ValueError):
        get_extractor("v9")


def test_v1_is_default_for_old_models(tmp_path):
    model = NaiveBayes().fit([["a"], ["b"]], [0, 1])
    model.save(tmp_path / "m.json")
    assert "feature_set" not in (tmp_path / "m.json").read_text()   # nb-v1 files stay unchanged
    assert NaiveBayes.load(tmp_path / "m.json").feature_set == "v1"


def test_v2_model_round_trip_and_scoring(tmp_path):
    train_csv = tmp_path / "train.csv"
    make_frame().to_csv(train_csv, index=False)
    model, selected, _ = train_model(train_csv, tmp_path / "nb_v3.json", version="nb-v3",
                                     strategies=["natural"], runs_path=None, feature_set="v2")
    loaded = NaiveBayes.load(tmp_path / "nb_v3.json")
    assert loaded.feature_set == "v2" and loaded.model_version == "nb-v3"
    assert loaded.n_features_ == 3
    scorer = ScoringModel(loaded, loaded.threshold)
    fraud_tx = dict(type="TRANSFER", amount=1500.0, oldbalanceOrg=1500.0, newbalanceOrig=0.0,
                    oldbalanceDest=0.0, newbalanceDest=0.0, step=1, nameOrig="C1", nameDest="C2")
    probability, reasons = scorer.score_transaction(fraud_tx)
    assert probability > loaded.threshold
    assert any("exactly their whole balance" in r for r in reasons)
    legit_tx = dict(fraud_tx, type="PAYMENT", amount=100.0, oldbalanceOrg=5000.0, newbalanceOrig=4900.0)
    assert scorer.score_transaction(legit_tx)[0] < probability


def test_explanations_use_the_models_feature_names():
    model = NaiveBayes().fit([["TRANSFER", "low", "exact_empty"], ["PAYMENT", "low", "kept"]] * 5,
                             [1, 0] * 5)
    model.feature_set = "v2"
    text = " ".join(explain_reasons(model, ["TRANSFER", "low", "exact_empty"]))
    assert "exactly their whole balance" in text


def test_extractor_follows_the_model():
    model = NaiveBayes()
    assert extractor_for(model) is get_extractor("v1")
    model.feature_set = "v2"
    assert extractor_for(model) is get_extractor("v2")
