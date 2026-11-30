"""Unit tests for statistical helper functions in shubha.stats."""

import math
import pytest
from shubha.stats import wilson_interval, cohens_d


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
