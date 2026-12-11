"""Unit tests for statistical helper functions in shubha.stats."""

import math

import numpy as np
import pytest
from scipy import stats as sps
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.weightstats import CompareMeans, DescrStatsW

from shubha.stats import (
    cohens_d,
    common_language_effect_size,
    cramers_v,
    rank_biserial,
    welch_mean_diff_ci,
    wilson_interval,
)


def test_wilson_interval_zero_successes():
    """Verify Wilson interval when successes=0 has lower bound 0 and a small positive upper bound."""
    # For successes = 0 and n = 100, z ≈ 1.95996
    # Exact upper bound = z^2 / (n + z^2) = 1.95996^2 / (100 + 1.95996^2) ≈ 0.036993
    lower, upper = wilson_interval(0, 100, confidence=0.95)
    assert lower == 0.0
    assert 0.036 < upper < 0.038
    assert math.isclose(upper, 0.036993, rel_tol=1e-3)


def test_cohens_d_identical_groups():
    """Verify Cohen's d of two identical lists is exactly zero."""
    group1 = [10.0, 20.0, 30.0, 40.0, 50.0]
    group2 = [10.0, 20.0, 30.0, 40.0, 50.0]
    d = cohens_d(group1, group2)
    assert d == 0.0


def test_cohens_d_swapped_groups_changes_sign():
    """Verify Cohen's d reverses sign when the groups are swapped."""
    group_a = [12.0, 15.0, 18.0, 21.0, 24.0]
    group_b = [5.0, 8.0, 11.0, 14.0, 17.0]
    d_ab = cohens_d(group_a, group_b)
    d_ba = cohens_d(group_b, group_a)
    assert d_ab > 0
    assert d_ba < 0
    assert math.isclose(d_ab, -d_ba, rel_tol=1e-7)


def test_wilson_interval_validation():
    """Verify input validation for wilson_interval."""
    with pytest.raises(ValueError, match="Sample size n must be positive"):
        wilson_interval(0, 0)
    with pytest.raises(ValueError, match="Successes must be between 0 and n"):
        wilson_interval(10, 5)


def test_cohens_d_validation():
    """Verify input validation for cohens_d."""
    with pytest.raises(ValueError, match="at least 2 observations"):
        cohens_d([1.0], [2.0, 3.0])


# ---- reference checks and the statistics moved out of notebooks/02_statistics.ipynb ----


@pytest.mark.parametrize("successes, n", [(0, 100), (100, 100), (1, 7), (4116, 2237500), (8213, 6362620), (50, 100)])
def test_wilson_interval_matches_statsmodels(successes, n):
    """The hand-written Wilson interval equals statsmodels' Wilson interval."""
    lower, upper = wilson_interval(successes, n, confidence=0.95)
    ref_lower, ref_upper = proportion_confint(successes, n, alpha=0.05, method="wilson")
    assert lower == pytest.approx(ref_lower, abs=1e-12)
    assert upper == pytest.approx(ref_upper, abs=1e-12)


def test_welch_mean_diff_ci_matches_statsmodels():
    """The Welch confidence interval for a difference in means equals statsmodels' unequal-variance interval."""
    rng = np.random.default_rng(1)
    a = rng.normal(5.6, 0.8, 40)
    b = rng.normal(4.7, 0.3, 300)
    result = welch_mean_diff_ci(a, b, confidence=0.95)
    ref_lower, ref_upper = CompareMeans(DescrStatsW(a), DescrStatsW(b)).tconfint_diff(alpha=0.05, usevar="unequal")
    assert result["diff"] == pytest.approx(a.mean() - b.mean())
    assert result["lower"] == pytest.approx(ref_lower, rel=1e-10)
    assert result["upper"] == pytest.approx(ref_upper, rel=1e-10)
    assert result["df"] == pytest.approx(sps.ttest_ind(a, b, equal_var=False).df, rel=1e-10)


def test_welch_mean_diff_ci_validation():
    """Welch interval needs two observations per group and a confidence strictly between 0 and 1."""
    with pytest.raises(ValueError, match="at least 2 observations"):
        welch_mean_diff_ci([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="confidence"):
        welch_mean_diff_ci([1.0, 2.0], [1.0, 2.0], confidence=1.0)


def test_cles_matches_brute_force_pair_count():
    """CLES from the Mann-Whitney U equals P(a > b) + 0.5 * P(a == b), counted over every pair."""
    a = [3.0, 5.0, 5.0, 9.0]
    b = [1.0, 5.0, 4.0]
    u = sps.mannwhitneyu(a, b, alternative="two-sided").statistic
    pairs = [(x, y) for x in a for y in b]
    brute = (sum(x > y for x, y in pairs) + 0.5 * sum(x == y for x, y in pairs)) / len(pairs)
    assert common_language_effect_size(u, len(a), len(b)) == pytest.approx(brute)


def test_rank_biserial_hand_example():
    """Rank-biserial r = 2 * CLES - 1: complete separation gives 1, U = n_a*n_b/2 gives 0."""
    assert rank_biserial(12, 3, 4) == pytest.approx(1.0)
    assert rank_biserial(6, 3, 4) == pytest.approx(0.0)
    assert rank_biserial(0, 3, 4) == pytest.approx(-1.0)


def test_effect_sizes_from_u_validation():
    """U must lie between 0 and n_a * n_b, and both group sizes must be positive."""
    with pytest.raises(ValueError):
        common_language_effect_size(13, 3, 4)
    with pytest.raises(ValueError):
        rank_biserial(1, 0, 4)


def test_cramers_v_matches_scipy():
    """Cramer's V from the chi-square statistic equals scipy's association(method='cramer')."""
    observed = np.array([[1399, 0], [2233, 41], [414, 0], [2151, 0], [528, 40]])
    chi2 = sps.chi2_contingency(observed)[0]
    expected = sps.contingency.association(observed, method="cramer", correction=True)
    assert cramers_v(chi2, int(observed.sum()), observed.shape) == pytest.approx(expected, rel=1e-10)


def test_cramers_v_validation():
    """A table needs at least 2 rows and 2 columns, and n must be positive."""
    with pytest.raises(ValueError):
        cramers_v(1.0, 10, (1, 2))
    with pytest.raises(ValueError):
        cramers_v(1.0, 0, (2, 2))


@pytest.mark.parametrize("confidence", [0.0, 1.0, 95, -0.5])
def test_wilson_interval_rejects_confidence_outside_0_1(confidence):
    """A percent such as 95 instead of 0.95 must raise, not return NaN."""
    with pytest.raises(ValueError, match="confidence"):
        wilson_interval(5, 10, confidence=confidence)


def test_cohens_d_works_on_small_values():
    """Tiny values (such as fraud rates) have a tiny variance that is still not zero."""
    a, b = [1e-5, 2e-5], [3e-5, 4e-5]
    assert cohens_d(a, b) == pytest.approx(cohens_d([1, 2], [3, 4]))  # d is scale-free: about -2.83


def test_welch_mean_diff_ci_rejects_two_constant_groups():
    """With zero variance in both groups the Welch degrees of freedom are undefined."""
    with pytest.raises(ValueError, match="variance"):
        welch_mean_diff_ci([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])


# ---- distribution fit (FR11) ----

def test_fit_distributions_recovers_a_normal_sample():
    import numpy as np

    from shubha.stats import fit_distributions

    values = np.random.default_rng(42).normal(loc=5.0, scale=0.8, size=20_000)
    fits = fit_distributions(values)
    assert list(fits) == ["norm", "skewnorm"]
    normal = fits["norm"]
    assert normal["params"]["loc"] == pytest.approx(5.0, abs=0.02)
    assert normal["params"]["scale"] == pytest.approx(0.8, abs=0.02)
    assert normal["ks_d"] < 0.01 and normal["ks_p"] > 0.01
    assert normal["n"] == 20_000
    # AIC = 2k - 2 log L; skew-normal has one extra parameter, so it cannot be much better here
    assert fits["skewnorm"]["aic"] > normal["aic"] - 5


def test_fit_distributions_shows_a_poor_fit_with_a_large_ks_d():
    import numpy as np

    from shubha.stats import fit_distributions

    rng = np.random.default_rng(0)
    two_peaks = np.concatenate([rng.normal(2, 0.3, 5_000), rng.normal(6, 0.3, 5_000)])
    assert fit_distributions(two_peaks, candidates=("norm",))["norm"]["ks_d"] > 0.1


@pytest.mark.parametrize("values, candidates", [([1.0], ("norm",)), ([1.0, float("nan"), 2.0], ("norm",)),
                                                ([1.0, 2.0, 3.0], ("nope",)), ([], ("norm",))])
def test_fit_distributions_validates_input(values, candidates):
    from shubha.stats import fit_distributions

    with pytest.raises(ValueError):
        fit_distributions(values, candidates=candidates)
