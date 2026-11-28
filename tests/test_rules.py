from shubha.ai.rules import (
    RULE_ACCOUNT_EMPTIED,
    RULE_EMPTY_DESTINATION,
    RULE_NIGHT_TRANSFER,
    apply_rules,
    predict_rules,
    rule_hits,
)


def transaction(**updates):
    row = {"step": 1, "type": "PAYMENT", "amount": 500,
           "oldbalanceOrg": 1000, "oldbalanceDest": 100}
    row.update(updates)
    return row


def test_account_emptied_rule_has_both_inclusive_boundaries():
    assert rule_hits(transaction(type="TRANSFER", amount=99, oldbalanceOrg=100)) == [RULE_ACCOUNT_EMPTIED]
    assert rule_hits(transaction(type="CASH_OUT", amount=100, oldbalanceOrg=100)) == [RULE_ACCOUNT_EMPTIED]
    assert RULE_ACCOUNT_EMPTIED not in rule_hits(transaction(type="TRANSFER", amount=101, oldbalanceOrg=100))


def test_empty_destination_rule_requires_transfer_and_amount_over_10000():
    row = transaction(type="TRANSFER", amount=10_001, oldbalanceDest=0)
    assert rule_hits(row) == [RULE_EMPTY_DESTINATION]
    assert RULE_EMPTY_DESTINATION not in rule_hits({**row, "amount": 10_000})
    assert RULE_EMPTY_DESTINATION not in rule_hits({**row, "type": "CASH_OUT"})


def test_night_rule_uses_step_mod_24_hours_3_to_5():
    assert rule_hits(transaction(type="TRANSFER", step=27)) == [RULE_NIGHT_TRANSFER]
    assert RULE_NIGHT_TRANSFER not in rule_hits(transaction(type="TRANSFER", step=26))


def test_multiple_rule_hits_and_binary_predictions():
    row = transaction(type="TRANSFER", amount=20_000, oldbalanceOrg=20_000,
                      oldbalanceDest=0, step=27)
    assert set(rule_hits(row)) == {RULE_ACCOUNT_EMPTIED, RULE_EMPTY_DESTINATION, RULE_NIGHT_TRANSFER}
    assert predict_rules([row, transaction()]) == [1, 0]


def test_rule_result_includes_human_readable_reason():
    flag, reasons = apply_rules(transaction(type="TRANSFER", amount=99, oldbalanceOrg=100))
    assert flag == 1
    assert len(reasons) == 1
    assert "balance" in reasons[0]
    assert apply_rules(transaction()) == (0, [])
