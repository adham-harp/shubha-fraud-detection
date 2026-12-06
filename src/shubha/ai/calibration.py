"""Optional prior correction: move probabilities from the training fraud rate to the real one.

The model is trained on a sample with far more fraud than real life (6.165% instead of about
0.129%), so its probabilities are too high. Bayes' rule fixes this without retraining:

    a = true_prior / train_prior
    b = (1 - true_prior) / (1 - train_prior)
    corrected = p * a / (p * a + (1 - p) * b)

This is the same as multiplying the odds p / (1 - p) by a constant, so it is strictly increasing:
the ranking of transactions never changes, and a threshold mapped through the same formula gives
exactly the same alerts. 0 and 1 stay 0 and 1.
"""

# Fraud rows / all rows in the training pool (the 80% left after the test set is cut):
# 8,213 - 1,643 = 6,570 fraud among 6,362,620 - 1,272,524 = 5,090,096 rows.
TRAIN_POOL_PRIOR = 6_570 / 5_090_096


def _check_prior(name: str, value: float) -> float:
    if not 0 < value < 1:
        raise ValueError(f"{name} must be strictly between 0 and 1")
    return float(value)


def correct_prior(p: float, train_prior: float, true_prior: float = TRAIN_POOL_PRIOR) -> float:
    """Return probability p re-weighted from the training fraud rate to the true fraud rate."""
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")
    train_prior = _check_prior("train_prior", train_prior)
    true_prior = _check_prior("true_prior", true_prior)
    a = true_prior / train_prior
    b = (1 - true_prior) / (1 - train_prior)
    fraud, legit = p * a, (1 - p) * b
    return fraud / (fraud + legit)
