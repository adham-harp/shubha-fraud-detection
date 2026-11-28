from shubha.ai.features import extract_features


def row(**updates):
    result = {"type": "TRANSFER", "amount": 20_000,
              "oldbalanceOrg": 100_000, "oldbalanceDest": 1}
    result.update(updates)
    return result


def test_features_follow_the_documented_order_and_bins():
    assert extract_features(row()) == ["TRANSFER", "medium", "0-25", "no"]
    assert extract_features(row(amount=100_000, oldbalanceOrg=100_000,
                                oldbalanceDest=0)) == ["TRANSFER", "high", "100", "yes"]
    assert extract_features(row(amount=101, oldbalanceOrg=100)) [2] == "over_100"
    assert extract_features(row(oldbalanceOrg=0))[2] == "no_balance"
