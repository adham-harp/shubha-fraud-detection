"""Second feature set: how the sender's account was left after the transaction.

Found by the search in ``experiments/feature_search`` (training data only, see
``docs/feature_search.md``). The first feature set (``features.py``) is unchanged.
"""

FEATURE_NAMES_V2 = ["type", "amount_band", "orig_state"]

_TOLERANCE = 0.01  # PaySim amounts have two decimals


def _amount_band(amount: float) -> str:
    if amount < 10_000:
        return "low"
    if amount < 100_000:
        return "medium"
    if amount < 1_000_000:
        return "high"
    return "very_high"


def orig_state(amount: float, old_balance: float, new_balance: float) -> str:
    """How the sender's balance changed: exactly emptied, nearly emptied, mostly spent, kept."""
    if old_balance == 0:
        return "no_balance"
    if abs(old_balance - amount) < _TOLERANCE and new_balance == 0:
        return "exact_empty"
    remaining = new_balance / old_balance
    if new_balance > 0 and remaining < 0.02:
        return "near_empty"
    if remaining < 0.5:
        return "mostly_spent"
    return "kept"


def extract_features_v2(transaction) -> list:
    """Return ``[type, amount_band, orig_state]`` for one row."""
    amount = float(transaction["amount"])
    return [
        str(transaction["type"]),
        _amount_band(amount),
        orig_state(amount, float(transaction["oldbalanceOrg"]), float(transaction["newbalanceOrig"])),
    ]
