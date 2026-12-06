"""Plain-words reasons for a Naive Bayes score, taken from the feature values that raised it most.

Naive Bayes adds one number per feature to the log odds of fraud:
    log P(value | fraud) - log P(value | legit)
A positive number means the value is more common among fraud than among legitimate rows,
and exp(number) says how many times more common. The biggest positive numbers are the
best plain-words reasons for an alert.
"""

import math

from shubha.ai.features_v2 import FEATURE_NAMES_V2

FEATURE_NAMES = ("type", "amount_band", "balance_share", "dest_was_zero")
_NAMES_BY_SET = {"v1": FEATURE_NAMES, "v2": tuple(FEATURE_NAMES_V2)}

_TEXT = {
    "type": {
        "TRANSFER": "The transaction is a TRANSFER to another account.",
        "CASH_OUT": "The transaction is a CASH_OUT (money taken out of the wallet).",
        "PAYMENT": "The transaction is a PAYMENT to a merchant.",
        "CASH_IN": "The transaction is a CASH_IN (money put into the wallet).",
        "DEBIT": "The transaction is a DEBIT to a bank account.",
    },
    "amount_band": {
        "low": "The amount is under 10,000.",
        "medium": "The amount is between 10,000 and 100,000.",
        "high": "The amount is between 100,000 and 1,000,000.",
        "very_high": "The amount is 1,000,000 or more.",
    },
    "balance_share": {
        "0-25": "The sender moved less than 25% of their balance.",
        "25-75": "The sender moved 25% to 75% of their balance.",
        "75-99": "The sender moved 75% to 99% of their balance.",
        "100": "The sender moved 99% to 100% of their balance, emptying the account.",
        "no_balance": "The sender's balance before the transaction was zero.",
        "over_100": "The amount is larger than the sender's balance before the transaction.",
    },
    "orig_state": {
        "exact_empty": "The sender sent exactly their whole balance, emptying the account.",
        "near_empty": "The sender sent almost all of their balance, leaving under 2%.",
        "mostly_spent": "The sender spent more than half of their balance.",
        "kept": "The sender kept at least half of their balance.",
        "no_balance": "The sender's balance before the transaction was zero.",
    },
    "dest_was_zero": {
        "yes": "The receiver's balance before the transaction was zero.",
        "no": "The receiver already had money before the transaction.",
    },
}


def describe_feature(index: int, value, feature_set: str = "v1") -> str:
    """Return one plain sentence for feature `index` having `value`."""
    value = str(value)
    try:
        names = _NAMES_BY_SET[feature_set]
    except KeyError:
        raise ValueError(f"unknown feature set {feature_set!r}; choose from {sorted(_NAMES_BY_SET)}") from None
    if 0 <= index < len(names):
        text = _TEXT[names[index]].get(value)
        if text:
            return text
        return f"{names[index]} is {value}."
    return f"feature {index} is {value}."


def _times(log_ratio: float) -> str:
    """Turn a log ratio into readable text such as '1,220', '5.9' or '1.03'."""
    ratio = math.exp(log_ratio)
    if ratio >= 10:
        return f"{ratio:,.0f}"
    return f"{ratio:.1f}" if ratio >= 1.5 else f"{ratio:.2f}"


def explain_reasons(model, row, max_reasons: int = 3, at_least_one: bool = True) -> list:
    """Return up to `max_reasons` sentences for the values that pushed the score towards fraud.

    The values with the largest positive contribution come first. If no value looks more like
    fraud and `at_least_one` is True (an alert must never come back without a reason), the one
    value closest to fraud is named instead.
    """
    if max_reasons < 1:
        raise ValueError("max_reasons must be at least 1")
    feature_set = getattr(model, "feature_set", "v1")
    values = [str(value) for value in row]
    ratios = model.log_likelihood_ratios(values)
    order = sorted(range(len(ratios)), key=lambda i: ratios[i], reverse=True)
    reasons = [
        f"{describe_feature(i, values[i], feature_set)} This value is about {_times(ratios[i])} times more common "
        "among fraud than among legitimate transactions."
        for i in order if ratios[i] > 0
    ][:max_reasons]
    if not reasons and at_least_one and order:
        top = order[0]
        reasons = [f"{describe_feature(top, values[top], feature_set)} No value looks more like fraud than legitimate; "
                   "this is the closest one."]
    return reasons
