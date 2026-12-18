"""Adapter: turns the NaiveBayes model + the rules into the one method the web app needs.

Reasons are labelled by source: "Rule: ..." for each rule that fired (always listed), then
"Model: ..." for the feature values that raised the Naive Bayes score most (only when the model
flags the transaction), so a flagged transaction never comes back without a reason.
"""

from shubha.ai.explain import explain_reasons
from shubha.ai.feature_sets import extractor_for
from shubha.ai.rules import apply_rules

RULE_PREFIX = "Rule: "
MODEL_PREFIX = "Model: "


class ScoringModel:
    """Adapts a classifier to the API: scores one transaction and applies the threshold, rules and reasons."""
    def __init__(self, classifier, threshold, model_name="naive_bayes"):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        self.classifier = classifier
        self.model_name = model_name
        self.threshold = float(threshold)

    @property
    def model_version(self):
        """The version name recorded inside the classifier."""
        return self.classifier.model_version

    def score_transaction(self, tx):
        """Return (probability of fraud, list of labelled reasons) for one transaction dict."""
        features = extractor_for(self.classifier)(tx)
        probability = self.classifier.predict_proba([features])[0]
        _, rule_reasons = apply_rules(tx)
        reasons = [RULE_PREFIX + text for text in rule_reasons]
        # same comparison as the API's verdict, so a FRAUD verdict always comes with model reasons
        if probability >= self.threshold and set(self.classifier.classes_) == {0, 1}:
            reasons += [MODEL_PREFIX + text for text in explain_reasons(self.classifier, features)]
        return probability, reasons
