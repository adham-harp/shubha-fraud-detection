"""Adapter: turns the NaiveBayes model + the rules into the one method the web app needs.

Reasons are labelled by source: "Rule: ..." for each rule that fired (always listed), then
"Model: ..." for the feature values that raised the Naive Bayes score most (only when the model
flags the transaction), so a flagged transaction never comes back without a reason.
"""

from shubha.ai.calibration import correct_prior
from shubha.ai.explain import explain_reasons
from shubha.ai.feature_sets import extractor_for
from shubha.ai.rules import apply_rules

RULE_PREFIX = "Rule: "
MODEL_PREFIX = "Model: "


class ScoringModel:
    """Adapts a classifier to the API: scores one transaction and applies the threshold, rules and reasons."""
    def __init__(self, classifier, threshold, model_name="naive_bayes", true_prior=None):
        """threshold is on the model's own scale; with true_prior both the probabilities and the
        threshold are moved to that fraud rate (see shubha.ai.calibration), so alerts do not change."""
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        self.classifier = classifier
        self.model_name = model_name
        self.raw_threshold = float(threshold)
        self.true_prior = None
        self.train_prior = None
        self.threshold = float(threshold)
        if true_prior is not None:
            counts = classifier.class_counts_
            if not counts.get(1) or not counts.get(0):
                raise ValueError("prior correction needs a model trained on both classes")
            self.train_prior = counts[1] / sum(counts.values())
            self.threshold = correct_prior(self.raw_threshold, self.train_prior, true_prior)
            self.true_prior = float(true_prior)

    @property
    def model_version(self):
        """The version name recorded inside the classifier."""
        return self.classifier.model_version

    def score_transaction(self, tx):
        """Return (probability of fraud, list of labelled reasons) for one transaction dict."""
        features = extractor_for(self.classifier)(tx)
        raw = self.classifier.predict_proba([features])[0]
        _, rule_reasons = apply_rules(tx)
        reasons = [RULE_PREFIX + text for text in rule_reasons]
        probability = raw if self.true_prior is None else correct_prior(raw, self.train_prior, self.true_prior)
        # same comparison as the API's verdict, so a FRAUD verdict always comes with model reasons
        if probability >= self.threshold and set(self.classifier.classes_) == {0, 1}:
            reasons += [MODEL_PREFIX + text for text in explain_reasons(self.classifier, features)]
        return probability, reasons
