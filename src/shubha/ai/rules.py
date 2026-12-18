"""The three explainable screening rules of Shubha-Sim, documented in ``docs/sim_rules.md``.

The rules read only causal features (no balance). A missing or invalid field never raises: the rule that
needs it does not fire.
"""
import math

RULE_ACCOUNT_TAKEOVER = "account_takeover_signs"
RULE_REPORTED_RECIPIENT = "reported_new_recipient"
RULE_BURST_LARGE = "burst_large_amount"
RULE_NAMES = (RULE_ACCOUNT_TAKEOVER, RULE_REPORTED_RECIPIENT, RULE_BURST_LARGE)
RULE_REASONS = {
    RULE_ACCOUNT_TAKEOVER: "The sender used a new device from another city or country, after failed sign-in attempts.",
    RULE_REPORTED_RECIPIENT: "The money goes to a receiver that was reported for fraud at least twice, "
                             "and the sender never paid this receiver before.",
    RULE_BURST_LARGE: "The sender made 3 or more transactions in the last hour, and this amount is at least "
                      "twice the sender's usual amount.",
}


def _num(row, key):
    """The value as a finite float, or None when it is missing, NaN, a bool or not a number."""
    try:
        value = row[key]
    except (KeyError, TypeError, IndexError):
        return None
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _text(row, key):
    try:
        value = row[key]
    except (KeyError, TypeError, IndexError):
        return None
    if not isinstance(value, str):
        return None
    return value.strip().lower()


def rule_hits(transaction) -> list:
    """Return the names of all rules that match one mapping-like transaction."""
    new_device = _num(transaction, "new_device")
    location = _text(transaction, "location_change")
    failed = _num(transaction, "failed_logins_24h")
    reports = _num(transaction, "recipient_reports")
    new_recipient = _num(transaction, "new_recipient")
    count = _num(transaction, "tx_count_1h")
    relative = _num(transaction, "amount_vs_avg")
    hits = []
    if new_device == 1 and location in ("other_city", "foreign") and failed is not None and failed >= 1:
        hits.append(RULE_ACCOUNT_TAKEOVER)
    if reports is not None and reports >= 2 and new_recipient == 1:
        hits.append(RULE_REPORTED_RECIPIENT)
    if count is not None and count >= 3 and relative is not None and relative >= 2:
        hits.append(RULE_BURST_LARGE)
    return hits


def predict_rules(rows) -> list:
    """Return binary predictions for a sequence of mapping-like rows."""
    return [apply_rules(row)[0] for row in rows]


def apply_rules(transaction) -> tuple:
    """Return ``(flag, reasons)`` with short explanations for the analyst."""
    hits = rule_hits(transaction)
    return int(bool(hits)), [RULE_REASONS[hit] for hit in hits]
