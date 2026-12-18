import math

import pandas as pd

from shubha.ai.rules import (
    RULE_ACCOUNT_TAKEOVER,
    RULE_BURST_LARGE,
    RULE_NAMES,
    RULE_REPORTED_RECIPIENT,
    apply_rules,
    predict_rules,
    rule_hits,
)


def transaction(**updates):
    row = {"step": 1, "type": "TRANSFER", "amount": 500, "new_device": 0, "location_change": "same_city",
           "failed_logins_24h": 0, "recipient_reports": 0, "new_recipient": 0, "tx_count_1h": 0,
           "amount_vs_avg": 1.0}
    row.update(updates)
    return row


def test_normal_row_fires_nothing():
    assert rule_hits(transaction()) == []
    assert apply_rules(transaction()) == (0, [])


def test_account_takeover_needs_all_three_conditions():
    base = transaction(new_device=1, location_change="other_city", failed_logins_24h=1)
    assert rule_hits(base) == [RULE_ACCOUNT_TAKEOVER]
    assert rule_hits({**base, "location_change": "foreign"}) == [RULE_ACCOUNT_TAKEOVER]
    assert rule_hits({**base, "location_change": "same_city"}) == []
    assert rule_hits({**base, "new_device": 0}) == []
    assert rule_hits({**base, "failed_logins_24h": 0}) == []
    assert rule_hits({**base, "failed_logins_24h": 5}) == [RULE_ACCOUNT_TAKEOVER]


def test_reported_new_recipient_boundaries():
    base = transaction(recipient_reports=2, new_recipient=1)
    assert rule_hits(base) == [RULE_REPORTED_RECIPIENT]
    assert rule_hits({**base, "recipient_reports": 1}) == []
    assert rule_hits({**base, "new_recipient": 0}) == []
    assert rule_hits({**base, "recipient_reports": 9}) == [RULE_REPORTED_RECIPIENT]


def test_burst_large_amount_boundaries():
    base = transaction(tx_count_1h=3, amount_vs_avg=2)
    assert rule_hits(base) == [RULE_BURST_LARGE]
    assert rule_hits({**base, "tx_count_1h": 2}) == []
    assert rule_hits({**base, "amount_vs_avg": 1.99}) == []


def test_multiple_hits_and_binary_predictions():
    row = transaction(new_device=1, location_change="foreign", failed_logins_24h=2, recipient_reports=3,
                      new_recipient=1, tx_count_1h=4, amount_vs_avg=3.5)
    assert set(rule_hits(row)) == set(RULE_NAMES)
    assert predict_rules([row, transaction()]) == [1, 0]
    flag, reasons = apply_rules(row)
    assert flag == 1 and len(reasons) == 3


def test_reasons_are_plain_words_and_never_mention_a_balance():
    _, reasons = apply_rules(transaction(new_device=1, location_change="foreign", failed_logins_24h=1))
    assert len(reasons) == 1 and "new device" in reasons[0]
    for name in RULE_NAMES:
        _, texts = apply_rules(transaction(recipient_reports=2, new_recipient=1, new_device=1,
                                           location_change="foreign", failed_logins_24h=1,
                                           tx_count_1h=3, amount_vs_avg=2))
        assert all("balance" not in text for text in texts)


def test_missing_nan_and_wrong_typed_fields_never_crash_and_do_not_fire():
    assert rule_hits({}) == []
    assert rule_hits({"step": 1}) == []
    bad = transaction(new_device=float("nan"), recipient_reports=None, tx_count_1h="many",
                      amount_vs_avg=math.inf, location_change=None)
    assert rule_hits(bad) == []
    assert rule_hits(transaction(new_device=True, location_change="foreign", failed_logins_24h=1)) == []
    assert rule_hits(transaction(tx_count_1h=3, amount_vs_avg=float("nan"))) == []
    assert rule_hits(None) == []


def test_text_numbers_and_pandas_rows_work():
    row = pd.Series(transaction(new_device="1", location_change=" Foreign ", failed_logins_24h="2"))
    assert rule_hits(row) == [RULE_ACCOUNT_TAKEOVER]
    assert rule_hits(transaction(location_change=7, new_device=1, failed_logins_24h=1)) == []
