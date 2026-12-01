"""Statistical functions for hypothesis testing, confidence intervals, and effect sizes."""

import math
from typing import Sequence
import numpy as np
from scipy import stats


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Calculate the Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        raise ValueError(f"Sample size n must be positive, got {n}")
    if not (0 <= successes <= n):
        raise ValueError(f"Successes must be between 0 and n ({n}), got {successes}")
    if successes == 0:
        z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
        upper = (z**2) / (n + z**2)
        return (0.0, float(upper))
    if successes == n:
        z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
        lower = n / (n + z**2)
        return (float(lower), 1.0)

    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    p_hat = successes / n
    denominator = 1.0 + (z**2) / n
    center = (p_hat + (z**2) / (2.0 * n)) / denominator
    spread = (z / denominator) * math.sqrt(
        (p_hat * (1.0 - p_hat) / n) + (z**2) / (4.0 * (n**2))
    )
    lower = max(0.0, center - spread)
    upper = min(1.0, center + spread)
    return (float(lower), float(upper))


def cohens_d(group_a: Sequence[float] | np.ndarray, group_b: Sequence[float] | np.ndarray) -> float:
    """Calculate Cohen's d effect size for the difference between two independent group means."""
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    n_a, n_b = len(a), len(b)
    if n_a < 2 or n_b < 2:
        raise ValueError("Each group must contain at least 2 observations")
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    pooled_var = ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
    if pooled_var == 0.0 or np.isclose(pooled_var, 0.0):
        if np.isclose(float(np.mean(a)), float(np.mean(b))):
            return 0.0
        raise ValueError("Pooled variance is zero but group means differ")
    return float((np.mean(a) - np.mean(b)) / math.sqrt(pooled_var))
