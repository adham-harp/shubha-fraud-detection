"""The three explainable screening rules documented in ``docs/rules.md``."""


RULE_ACCOUNT_EMPTIED = "account_emptied"
RULE_EMPTY_DESTINATION = "empty_destination_transfer"
RULE_NIGHT_TRANSFER = "night_transfer_or_cash_out"
RULE_NAMES = (RULE_ACCOUNT_EMPTIED, RULE_EMPTY_DESTINATION, RULE_NIGHT_TRANSFER)
RULE_REASONS = {
    RULE_ACCOUNT_EMPTIED: "The sender moved 99% to 100% of their balance in a transfer or cash-out.",
    RULE_EMPTY_DESTINATION: "The transfer sent more than 10,000 to a receiver with a zero prior balance.",
    RULE_NIGHT_TRANSFER: "The transfer or cash-out happened during the night (hour 3, 4, or 5).",
}


def rule_hits(transaction) -> list:
    """Return the names of all rules that match one mapping-like transaction."""
    kind = str(transaction["type"])
    amount = float(transaction["amount"])
    sender_balance = float(transaction["oldbalanceOrg"])
    receiver_balance = float(transaction["oldbalanceDest"])
    step = int(transaction["step"])
    hits = []

    if kind in ("TRANSFER", "CASH_OUT") and sender_balance > 0:
        share = amount / sender_balance
        if 0.99 <= share <= 1.0:
            hits.append(RULE_ACCOUNT_EMPTIED)
    if kind == "TRANSFER" and receiver_balance == 0 and amount > 10_000:
        hits.append(RULE_EMPTY_DESTINATION)
    if kind in ("TRANSFER", "CASH_OUT") and step % 24 in (3, 4, 5):
        hits.append(RULE_NIGHT_TRANSFER)
    return hits


def predict_rules(rows) -> list:
    """Return binary predictions for a sequence of mapping-like rows."""
    return [apply_rules(row)[0] for row in rows]


def apply_rules(transaction) -> tuple:
    """Return ``(flag, reasons)`` with short explanations for the analyst."""
    hits = rule_hits(transaction)
    return int(bool(hits)), [RULE_REASONS[hit] for hit in hits]
