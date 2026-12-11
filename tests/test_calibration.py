"""Optional prior correction of probabilities (src/shubha/ai/calibration.py)."""

import random
from pathlib import Path

import pytest

from shubha.ai.calibration import TRAIN_POOL_PRIOR, correct_prior
from shubha.ai.naive_bayes import NaiveBayes
from shubha.web.scorer import ScoringModel

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "nb_v3.json"
TRAIN_PRIOR = 6_570 / 106_570


def test_train_pool_prior_is_the_documented_fraction():
    assert TRAIN_POOL_PRIOR == 6_570 / 5_090_096


def test_ranking_does_not_change():
    rng = random.Random(0)
    probabilities = [rng.random() for _ in range(2_000)] + [0.0, 1.0, 1e-9, 0.5, 0.5]
    corrected = [correct_prior(p, TRAIN_PRIOR) for p in probabilities]
    order = sorted(range(len(probabilities)), key=lambda i: (probabilities[i], i))
    assert order == sorted(range(len(probabilities)), key=lambda i: (corrected[i], i))
    assert all(a <= b for a, b in zip(sorted(corrected), sorted(corrected)[1:]))


def test_an_uninformative_score_becomes_the_true_prior():
    assert correct_prior(TRAIN_PRIOR, TRAIN_PRIOR) == pytest.approx(TRAIN_POOL_PRIOR)


def test_ends_stay_fixed_and_probabilities_shrink_when_fraud_is_rarer():
    assert correct_prior(0.0, TRAIN_PRIOR) == 0.0
    assert correct_prior(1.0, TRAIN_PRIOR) == 1.0
    assert correct_prior(0.5, TRAIN_PRIOR) < 0.5  # real fraud (0.129%) is rarer than in the sample (6.165%)


def test_formula_matches_bayes_rule_by_hand():
    p, pi_train, pi_true = 0.9, 0.5, 0.01
    expected = (p * pi_true / pi_train) / (p * pi_true / pi_train + (1 - p) * (1 - pi_true) / (1 - pi_train))
    assert correct_prior(p, pi_train, pi_true) == pytest.approx(expected)


@pytest.mark.parametrize("p, train, true", [(-0.1, 0.5, 0.1), (1.1, 0.5, 0.1), (0.5, 0.0, 0.1), (0.5, 0.5, 1.0)])
def test_inputs_are_validated(p, train, true):
    with pytest.raises(ValueError):
        correct_prior(p, train, true)


def test_scoring_model_verdicts_and_ranking_are_unchanged_by_the_correction():
    classifier = NaiveBayes.load(MODEL_PATH)
    plain = ScoringModel(classifier, 0.5)
    corrected = ScoringModel(classifier, 0.5, true_prior=TRAIN_POOL_PRIOR)
    assert corrected.threshold < plain.threshold == 0.5
    rng = random.Random(1)
    rows = [{"step": rng.randint(1, 743), "type": rng.choice(["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN"]),
             "amount": 10 ** rng.uniform(1, 7), "oldbalanceOrg": rng.choice([0.0, 100.0, 5e4, 1e6]),
             "oldbalanceDest": rng.choice([0.0, 1e3, 1e6])} for _ in range(400)]
    for row in rows:  # nb-v3 (feature set v2) also looks at how the sender's account was left
        row["newbalanceOrig"] = rng.choice([0.0, row["oldbalanceOrg"], row["oldbalanceOrg"] * 0.3])
    raw = [plain.score_transaction(r)[0] for r in rows]
    fixed = [corrected.score_transaction(r)[0] for r in rows]
    assert [p >= plain.threshold for p in raw] == [p >= corrected.threshold for p in fixed]
    assert sorted(range(400), key=lambda i: (raw[i], i)) == sorted(range(400), key=lambda i: (fixed[i], i))
    assert all(f <= p + 1e-15 for f, p in zip(fixed, raw))


def test_scoring_model_needs_a_fraud_class_for_the_correction():
    with pytest.raises(ValueError):
        ScoringModel(NaiveBayes().fit([["a"]], [0]), 0.5, true_prior=0.01)
