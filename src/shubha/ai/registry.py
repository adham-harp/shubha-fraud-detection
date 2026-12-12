"""Load a saved model of any kind this project knows: one model per dataset, one loader for all of them.

Files without a `model_type` key (every NaiveBayes file written so far, including nb_v3 and the old formats) load as
NaiveBayes, exactly as before. A file saying "gbm" loads as GradientBoosting. Anything else is refused with a fixed
sentence. The API does not use this: it serves NaiveBayes only (see web/settings.py).
"""
import json

from shubha.ai.gbm import MAX_BYTES, GradientBoosting
from shubha.ai.naive_bayes import NaiveBayes

UNKNOWN = "The file is not a saved model of a known type."


def model_type_of(path) -> str:
    """The model type named in the file: "naive_bayes" when the file has no model_type key."""
    with open(path, "rb") as fh:
        raw = fh.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError(UNKNOWN)
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        raise ValueError(UNKNOWN) from None
    if not isinstance(data, dict):
        raise ValueError(UNKNOWN)
    kind = data.get("model_type", "naive_bayes")
    if kind not in ("naive_bayes", "gbm"):
        raise ValueError(UNKNOWN)
    return kind


def load_model(path):
    """Return a NaiveBayes or GradientBoosting model read from a saved JSON file."""
    if model_type_of(path) == "gbm":
        return GradientBoosting.load(path)
    try:
        return NaiveBayes.load(path)
    except (KeyError, TypeError, AttributeError, IndexError, RecursionError):
        raise ValueError(UNKNOWN) from None
