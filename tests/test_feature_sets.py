import pytest

from shubha.ai.explain import explain_reasons
from shubha.ai.feature_sets import FEATURE_SETS, extractor_for, get_extractor
from shubha.ai.naive_bayes import NaiveBayes


def test_v3_is_the_only_feature_set():
    assert list(FEATURE_SETS) == ["v3"]
    for old in ("v1", "v2", "v9"):
        with pytest.raises(ValueError):
            get_extractor(old)


def test_a_new_model_uses_v3_and_the_file_records_it(tmp_path):
    model = NaiveBayes().fit([["a"], ["b"]], [0, 1])
    assert extractor_for(model) is get_extractor("v3")
    model.save(tmp_path / "m.json")
    assert NaiveBayes.load(tmp_path / "m.json").feature_set == "v3"


def test_explanations_use_the_models_feature_names():
    row = ["TRANSFER", "high", "new", "young", "yes", "foreign", "burst", "yes", "several", "several", "ussd",
           "basic", "night"]
    other = ["PAYMENT", "normal", "old", "old", "no", "same_city", "none", "no", "none", "none", "app", "verified",
             "afternoon"]
    model = NaiveBayes().fit([row, other] * 5, [1, 0] * 5)
    text = " ".join(explain_reasons(model, row))
    assert "TRANSFER to another account" in text
