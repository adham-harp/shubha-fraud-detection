import hashlib
import subprocess
from pathlib import Path

import pytest

from shubha.ai.explain import describe_feature, explain_reasons
from shubha.ai.feature_sets import get_extractor
from shubha.ai.features_v3 import FEATURE_NAMES_V3, extract_features_v3
from shubha.ai.naive_bayes import NaiveBayes

ROOT = Path(__file__).resolve().parents[1]
NB_V3_SHA256 = "595af56f9118553b9027e2b9227265b99756bac9b9b290b85fbbd830c5026eb9"

ROW = {"step": 1, "type": "TRANSFER", "amount_vs_avg": 2.0, "sender_account_age_days": 10,
       "recipient_account_age_days": 400, "new_device": 1, "location_change": "foreign", "tx_count_1h": 3,
       "new_recipient": 0, "recipient_reports": 2, "failed_logins_24h": 1, "channel": "ussd",
       "kyc_level": "basic"}


def test_has_at_least_eight_features_and_no_balance():
    assert len(FEATURE_NAMES_V3) >= 8
    assert not any("balance" in n.lower() or n.lower().startswith(("old", "new_bal")) for n in FEATURE_NAMES_V3)
    assert len(extract_features_v3(ROW)) == len(FEATURE_NAMES_V3)


def test_values_and_determinism():
    assert extract_features_v3(ROW) == ["TRANSFER", "high", "new", "established", "yes", "foreign", "burst", "no",
                                        "several", "one", "ussd", "basic", "night"]
    assert extract_features_v3(ROW) == extract_features_v3(dict(ROW))


@pytest.mark.parametrize("key,value,index,expected", [
    ("amount_vs_avg", 0.49, 1, "much_lower"), ("amount_vs_avg", 0.5, 1, "normal"), ("amount_vs_avg", 3, 1, "very_high"),
    ("sender_account_age_days", 29, 2, "new"), ("sender_account_age_days", 180, 2, "established"),
    ("sender_account_age_days", 720, 2, "old"), ("tx_count_1h", 0, 6, "none"), ("tx_count_1h", 2, 6, "few"),
    ("recipient_reports", 0, 8, "none"), ("failed_logins_24h", 5, 9, "several"),
    ("step", 25, 12, "night"), ("step", 7, 12, "morning"), ("step", 13, 12, "afternoon"), ("step", 19, 12, "evening"),
    ("step", 24, 12, "evening"),
])
def test_bands(key, value, index, expected):
    assert extract_features_v3({**ROW, key: value})[index] == expected


@pytest.mark.parametrize("key,bad", [
    ("amount_vs_avg", float("nan")), ("amount_vs_avg", -1), ("amount_vs_avg", None), ("amount_vs_avg", "x"),
    ("sender_account_age_days", float("nan")), ("tx_count_1h", -2), ("tx_count_1h", 1.5), ("new_device", 7),
    ("location_change", "mars"), ("location_change", None), ("channel", "fax"), ("kyc_level", float("nan")),
    ("step", 0), ("step", float("nan")), ("type", "NOPE"), ("recipient_reports", float("inf")),
])
def test_unknown_never_crashes(key, bad):
    values = extract_features_v3({**ROW, key: bad})
    assert "unknown" in values


def test_empty_row_is_all_unknown_except_nothing_crashes():
    assert set(extract_features_v3({"type": "TRANSFER"})[1:]) == {"unknown"}


def test_balance_columns_are_ignored():
    with_balance = {**ROW, "oldbalanceOrg": 5.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0}
    assert extract_features_v3(with_balance) == extract_features_v3(ROW)


def test_registry_keeps_old_sets():
    assert get_extractor("v1") and get_extractor("v2") and get_extractor("v3") is extract_features_v3
    with pytest.raises(ValueError):
        get_extractor("v9")


def test_v3_model_round_trips_and_records_feature_set(tmp_path):
    rows = [extract_features_v3(ROW), extract_features_v3({**ROW, "new_device": 0, "tx_count_1h": 0})]
    model = NaiveBayes(model_version="nb-test").fit(rows, [1, 0])
    model.feature_set = "v3"
    model.threshold = 0.7
    path = tmp_path / "m.json"
    model.save(path)
    loaded = NaiveBayes.load(path)
    assert loaded.feature_set == "v3" and loaded.threshold == 0.7
    assert loaded.predict_proba(rows) == model.predict_proba(rows)


def test_explain_words_every_v3_value():
    from shubha.ai.explain import _TEXT
    for name in FEATURE_NAMES_V3:
        assert name in _TEXT
    model = NaiveBayes().fit([extract_features_v3(ROW), extract_features_v3({**ROW, "new_device": 0})], [1, 0])
    model.feature_set = "v3"
    reasons = explain_reasons(model, extract_features_v3(ROW))
    assert reasons and all(r.startswith("The ") for r in reasons)
    assert describe_feature(4, "yes", "v3") == "The sender used a device never seen on this account."
    assert describe_feature(0, "TRANSFER", "v1") == "The transaction is a TRANSFER to another account."


def test_nb_v3_model_file_is_unchanged():
    assert hashlib.sha256((ROOT / "models" / "nb_v3.json").read_bytes()).hexdigest() == NB_V3_SHA256


def test_data_files_are_not_tracked_by_git():
    out = subprocess.run(["git", "ls-files", "data"], cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        pytest.skip("not a git checkout")
    tracked = [f for f in out.stdout.split() if not f.endswith((".gitkeep", ".md"))]
    assert tracked == []
