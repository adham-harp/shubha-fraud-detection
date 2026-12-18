"""Third feature set: the 13 causal features of Shubha-Sim (docs/sim_spec.md). No balance is used.

Every feature is a category computed from one row (a mapping). A missing, NaN or out-of-range value
becomes 'unknown'; the function never raises for a bad value.
"""
import math

FEATURE_NAMES_V3 = ["type", "amount_rel_band", "sender_age_band", "recipient_age_band", "new_device",
                    "location_change", "velocity_band", "new_recipient", "recipient_reports_band",
                    "failed_logins_band", "channel", "kyc_level", "hour_band"]

UNKNOWN = "unknown"
_TYPES = ("PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "BILL_PAY", "AIRTIME")


def _num(row, key):
    """Return the value as a finite float, or None if it is missing, NaN or not a number."""
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    return value if math.isfinite(value) else None


def _text(row, key):
    try:
        value = row[key]
    except (KeyError, TypeError, IndexError):
        return None
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return str(value).strip().lower()


def _rel(value):
    if value is None or value < 0:
        return UNKNOWN
    if value < 0.5:
        return "much_lower"
    if value < 1.5:
        return "normal"
    if value < 3:
        return "high"
    return "very_high"


def _age(value):
    if value is None or value < 0:
        return UNKNOWN
    if value < 30:
        return "new"
    if value < 180:
        return "young"
    if value < 720:
        return "established"
    return "old"


def _yes_no(value):
    if value is None or value not in (0, 1):
        return UNKNOWN
    return "yes" if value == 1 else "no"


def _count_band(value, labels):
    """labels: names for 0, 1 and 'more'. Counts must be whole numbers >= 0."""
    if value is None or value < 0 or value != int(value):
        return UNKNOWN
    return labels[min(int(value), len(labels) - 1)]


def _hour_band(step):
    if step is None or step < 1 or step != int(step):
        return UNKNOWN
    hour = (int(step) - 1) % 24
    if hour < 6:
        return "night"
    if hour < 12:
        return "morning"
    if hour < 18:
        return "afternoon"
    return "evening"


def _choice(text, allowed):
    return text if text in allowed else UNKNOWN


def extract_features_v3(transaction) -> list:
    """Return the 13 category values (order of FEATURE_NAMES_V3) for one row."""
    kind = str(transaction["type"]) if _text(transaction, "type") is not None else UNKNOWN
    kind = kind if kind in _TYPES else UNKNOWN
    return [
        kind,
        _rel(_num(transaction, "amount_vs_avg")),
        _age(_num(transaction, "sender_account_age_days")),
        _age(_num(transaction, "recipient_account_age_days")),
        _yes_no(_num(transaction, "new_device")),
        _choice(_text(transaction, "location_change"), ("same_city", "other_city", "foreign")),
        _count_band(_num(transaction, "tx_count_1h"), ("none", "one", "few", "burst")),
        _yes_no(_num(transaction, "new_recipient")),
        _count_band(_num(transaction, "recipient_reports"), ("none", "one", "several")),
        _count_band(_num(transaction, "failed_logins_24h"), ("none", "one", "several")),
        _choice(_text(transaction, "channel"), ("app", "ussd", "agent")),
        _choice(_text(transaction, "kyc_level"), ("basic", "verified")),
        _hour_band(_num(transaction, "step")),
    ]
