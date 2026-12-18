"""Plain-words reasons for a Naive Bayes score, taken from the feature values that raised it most.

Naive Bayes adds one number per feature to the log odds of fraud:
    log P(value | fraud) - log P(value | legit)
A positive number means the value is more common among fraud than among legitimate rows,
and exp(number) says how many times more common. The biggest positive numbers are the
best plain-words reasons for an alert.
"""

import math

from shubha.ai.features_v2 import FEATURE_NAMES_V2
from shubha.ai.features_v3 import FEATURE_NAMES_V3

FEATURE_NAMES = ("type", "amount_band", "balance_share", "dest_was_zero")
_NAMES_BY_SET = {"v1": FEATURE_NAMES, "v2": tuple(FEATURE_NAMES_V2),
                 "v3": tuple(FEATURE_NAMES_V3)}

_TEXT = {
    "type": {
        "TRANSFER": "The transaction is a TRANSFER to another account.",
        "CASH_OUT": "The transaction is a CASH_OUT (money taken out of the wallet).",
        "PAYMENT": "The transaction is a PAYMENT to a merchant.",
        "CASH_IN": "The transaction is a CASH_IN (money put into the wallet).",
        "DEBIT": "The transaction is a DEBIT to a bank account.",
        "BILL_PAY": "The transaction is a BILL_PAY (a bill payment).",
        "AIRTIME": "The transaction is an AIRTIME top-up.",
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
    "amount_rel_band": {
        "much_lower": "The amount is less than half of what this customer usually sends.",
        "normal": "The amount is close to what this customer usually sends.",
        "high": "The amount is 1.5 to 3 times what this customer usually sends.",
        "very_high": "The amount is more than 3 times what this customer usually sends.",
    },
    "sender_age_band": {
        "new": "The sender account is less than 30 days old.",
        "young": "The sender account is 30 to 180 days old.",
        "established": "The sender account is 180 days to 2 years old.",
        "old": "The sender account is more than 2 years old.",
    },
    "recipient_age_band": {
        "new": "The receiver account is less than 30 days old.",
        "young": "The receiver account is 30 to 180 days old.",
        "established": "The receiver account is 180 days to 2 years old.",
        "old": "The receiver account is more than 2 years old.",
    },
    "new_device": {
        "yes": "The sender used a device never seen on this account.",
        "no": "The sender used a device already known on this account.",
    },
    "location_change": {
        "same_city": "The transaction came from the account's usual city.",
        "other_city": "The transaction came from a different city than usual.",
        "foreign": "The transaction came from another country.",
    },
    "velocity_band": {
        "none": "The sender made no other transaction in the previous hour.",
        "one": "The sender made one other transaction in the previous hour.",
        "few": "The sender made two other transactions in the previous hour.",
        "burst": "The sender made three or more transactions in the previous hour.",
    },
    "new_recipient": {
        "yes": "The sender never paid this receiver before.",
        "no": "The sender has paid this receiver before.",
    },
    "recipient_reports_band": {
        "none": "The receiver account has no earlier fraud report.",
        "one": "The receiver account has one earlier fraud report.",
        "several": "The receiver account has two or more earlier fraud reports.",
    },
    "failed_logins_band": {
        "none": "There were no failed sign-ins on the sender account in the last 24 hours.",
        "one": "There was one failed sign-in on the sender account in the last 24 hours.",
        "several": "There were two or more failed sign-ins on the sender account in the last 24 hours.",
    },
    "channel": {
        "app": "The transaction was made in the mobile app.",
        "ussd": "The transaction was made over USSD.",
        "agent": "The transaction was made at an agent.",
    },
    "kyc_level": {
        "basic": "The sender account has only basic identity verification.",
        "verified": "The sender account is fully identity-verified.",
    },
    "hour_band": {
        "night": "The transaction happened at night (00:00 to 05:59).",
        "morning": "The transaction happened in the morning (06:00 to 11:59).",
        "afternoon": "The transaction happened in the afternoon (12:00 to 17:59).",
        "evening": "The transaction happened in the evening (18:00 to 23:59).",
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
