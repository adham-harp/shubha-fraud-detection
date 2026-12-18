"""The feature sets a model can be trained on. A model file records its set name ("v1" if absent)."""

from shubha.ai.features import extract_features
from shubha.ai.features_v2 import extract_features_v2
from shubha.ai.features_v3 import extract_features_v3

FEATURE_SETS = {"v1": extract_features, "v2": extract_features_v2, "v3": extract_features_v3}
DEFAULT_SET = "v1"


def get_extractor(name: str):
    """Return the feature extractor recorded for a feature-set name (raises ValueError for an unknown name)."""
    try:
        return FEATURE_SETS[name]
    except KeyError:
        raise ValueError(f"unknown feature set {name!r}; choose from {sorted(FEATURE_SETS)}") from None


def extractor_for(model):
    """The feature function that matches a trained model."""
    return get_extractor(getattr(model, "feature_set", DEFAULT_SET))
