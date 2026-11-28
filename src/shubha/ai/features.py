"""Turn PaySim transactions into the four categories used by Naive Bayes."""


def extract_features(transaction) -> list:
    """Return ``[type, amount_band, balance_share, dest_was_zero]`` for one row."""
    amount = float(transaction["amount"])
    sender_balance = float(transaction["oldbalanceOrg"])
    receiver_balance = float(transaction["oldbalanceDest"])

    if amount < 10_000:
        amount_band = "low"
    elif amount < 100_000:
        amount_band = "medium"
    elif amount < 1_000_000:
        amount_band = "high"
    else:
        amount_band = "very_high"

    if sender_balance == 0:
        balance_share = "no_balance"
    else:
        share = amount / sender_balance
        if share < 0.25:
            balance_share = "0-25"
        elif share < 0.75:
            balance_share = "25-75"
        elif share < 0.99:
            balance_share = "75-99"
        elif share <= 1.0:
            balance_share = "100"
        else:
            balance_share = "over_100"

    return [str(transaction["type"]), amount_band, balance_share,
            "yes" if receiver_balance == 0 else "no"]
