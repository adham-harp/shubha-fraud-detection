"""Tiny models in the OLD file format, built with the project's own code.

models/nb_v1.json and models/nb_v2.json were retired from the repository (they stay in git history); the
repository keeps only the latest model. The code must still read old-format files: the 4-feature set
(`features.py`) and a file without a saved threshold. These helpers build such files in a test's tmp_path.
"""

import random
from pathlib import Path

from shubha.ai.features import extract_features
from shubha.ai.naive_bayes import NaiveBayes

_LEGIT_TYPES = ["PAYMENT", "PAYMENT", "CASH_OUT", "CASH_IN", "TRANSFER", "DEBIT"]


def _rows(seed: int = 7, legit: int = 1_000, fraud: int = 100):
    """Fraud empties the sender's account (amount == old balance) in TRANSFER or CASH_OUT, big amounts;
    legitimate rows are ordinary mixed payments. Same shape as PaySim, only much smaller."""
    rng = random.Random(seed)
    rows, labels = [], []
    for _ in range(legit):
        amount = 10 ** rng.uniform(1, 6)
        rows.append({"type": rng.choice(_LEGIT_TYPES), "amount": amount,
                     "oldbalanceOrg": amount * rng.uniform(1.5, 40), "oldbalanceDest": rng.choice([0.0, 0.0, 5e3,
                     1e6])})
        labels.append(0)
    for _ in range(fraud):
        amount = 10 ** rng.uniform(4.2, 7)
        rows.append({"type": rng.choice(["TRANSFER", "CASH_OUT"]), "amount": amount, "oldbalanceOrg": amount,
                     "oldbalanceDest": rng.choice([0.0, 0.0, 0.0, 1e6])})
        labels.append(1)
    return rows, labels


def build_v1_model(version: str = "nb-v1", threshold=None) -> NaiveBayes:
    """A 4-feature model (feature set v1). threshold=None gives an old-style file with no threshold key."""
    rows, labels = _rows()
    model = NaiveBayes(model_version=version).fit([extract_features(row) for row in rows], labels)
    model.threshold = threshold
    return model


def write_v1_model(path, version: str = "nb-v1", threshold=None) -> Path:
    """Save build_v1_model(...) to path and return it. The file has no `threshold` key when threshold is None
    and no `feature_set` key (it means "v1"), exactly like the retired nb_v1.json."""
    path = Path(path)
    build_v1_model(version, threshold).save(path)
    return path


def write_sim_model(path, version: str = "nb-test", threshold=None) -> Path:
    """A tiny Shubha-Sim model (feature set v3, 13 features) built from the project's generator, for tests that
    need a model that can score API requests. threshold=None gives a file with no saved threshold."""
    from shubha.ai.features_v3 import extract_features_v3
    from shubha.sim.generator import generate

    frame = generate(3000, 5)
    rows = frame.to_dict("records")
    model = NaiveBayes(model_version=version).fit([extract_features_v3(row) for row in rows],
                                                  frame["isFraud"].astype(int).tolist())
    model.feature_set = "v3"
    model.threshold = threshold
    path = Path(path)
    model.save(path)
    return path
