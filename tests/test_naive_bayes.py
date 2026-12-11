from shubha.ai.naive_bayes import NaiveBayes

# Tiny hand-made data: [type, amount_band]. TRANSFER or CASH_OUT with a high amount is fraud.
X_TOY = [
    ["TRANSFER", "high"],
    ["TRANSFER", "high"],
    ["CASH_OUT", "high"],
    ["TRANSFER", "very_high"],
    ["PAYMENT", "low"],
    ["PAYMENT", "low"],
    ["PAYMENT", "medium"],
    ["CASH_IN", "medium"],
    ["CASH_IN", "low"],
    ["CASH_OUT", "low"],
]
Y_TOY = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]


def test_probabilities_are_between_0_and_1():
    model = NaiveBayes().fit(X_TOY, Y_TOY)
    assert all(0 <= p <= 1 for p in model.predict_proba(X_TOY))


def test_predict_obvious_fraud_and_obvious_legit():
    model = NaiveBayes().fit(X_TOY, Y_TOY)
    assert model.predict([["TRANSFER", "high"], ["PAYMENT", "low"]]) == [1, 0]


def test_unseen_value_does_not_crash_or_give_0_or_1():
    model = NaiveBayes().fit(X_TOY, Y_TOY)
    p = model.predict_proba([["NEW_TYPE", "huge"]])[0]  # both values never seen in training
    assert 0 < p < 1  # Laplace smoothing keeps it away from exactly 0 or 1


def test_save_then_load_gives_same_probabilities(tmp_path):
    model = NaiveBayes(model_version="nb-test").fit(X_TOY, Y_TOY)
    path = tmp_path / "model.json"
    model.save(path)
    loaded = NaiveBayes.load(path)
    assert loaded.model_version == "nb-test"
    assert loaded.predict_proba(X_TOY) == model.predict_proba(X_TOY)


def test_threshold_is_saved_inside_the_model_file(tmp_path):
    import pytest

    model = NaiveBayes(model_version="nb-t").fit(X_TOY, Y_TOY)
    assert model.threshold is None
    model.threshold = 0.7
    model.save(tmp_path / "m.json")
    assert NaiveBayes.load(tmp_path / "m.json").threshold == 0.7
    model.threshold = 1.5
    with pytest.raises(ValueError):
        model.save(tmp_path / "bad.json")


def test_model_file_without_a_threshold_still_loads(tmp_path):
    """The retired nb-v1 file had no threshold and no feature_set key; files in that format must still load."""
    import json

    from tests.old_models import write_v1_model

    path = write_v1_model(tmp_path / "old_model.json")  # same format as the retired models/nb_v1.json
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert "threshold" not in saved and "feature_set" not in saved
    old = NaiveBayes.load(path)
    assert old.model_version == "nb-v1" and old.threshold is None and old.feature_set == "v1"
    assert old.n_features_ == 4
