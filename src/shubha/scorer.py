"""Adapter: turns Nasr's NaiveBayes + the rules into the one method the web app needs.

Nasr's classes are used as they are (predict_proba, apply_rules); nothing in them is changed.
"""

from shubha.ai.features import extract_features
from shubha.ai.rules import apply_rules


class ScoringModel:
    def __init__(self, classifier, threshold, model_name="naive_bayes"):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        self.classifier = classifier
        self.threshold = float(threshold)
        self.model_name = model_name

    @property
    def model_version(self):
        return self.classifier.model_version

    def score_transaction(self, tx):
        """Return (probability of fraud, list of reasons) for one transaction dict."""
        probability = self.classifier.predict_proba([extract_features(tx)])[0]
        _, reasons = apply_rules(tx)  # the rules explain; the model gives the probability
        return probability, list(reasons)
