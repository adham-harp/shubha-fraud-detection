"""A tiny Shubha-Sim model for tests that need a model which can score API requests."""

from pathlib import Path

from shubha.ai.naive_bayes import NaiveBayes


def write_sim_model(path, version: str = "nb-test", threshold=None) -> Path:
    """A tiny Shubha-Sim model (feature set v3, 13 features) built from the project's generator.
    threshold=None gives a file with no saved threshold."""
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
