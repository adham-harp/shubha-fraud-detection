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
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")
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
    # compare with exactly 0: a fixed tolerance would wrongly treat tiny values (e.g. rates of 1e-5) as constant
    if pooled_var == 0.0:
        if float(np.mean(a)) == float(np.mean(b)):
            return 0.0
        raise ValueError("Pooled variance is zero but group means differ")
    return float((np.mean(a) - np.mean(b)) / math.sqrt(pooled_var))


def welch_mean_diff_ci(group_a, group_b, confidence: float = 0.95) -> dict:
    """Return the Welch confidence interval for mean(a) - mean(b): diff, se, df, lower, upper.

    Welch does not assume equal variances; its degrees of freedom come from the
    Welch-Satterthwaite equation. Same formula as notebooks/02_statistics.ipynb.
    """
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    n_a, n_b = len(a), len(b)
    if n_a < 2 or n_b < 2:
        raise ValueError("Each group must contain at least 2 observations")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")
    var_a_n = float(np.var(a, ddof=1)) / n_a
    var_b_n = float(np.var(b, ddof=1)) / n_b
    diff = float(np.mean(a) - np.mean(b))
    if var_a_n + var_b_n == 0.0:
        raise ValueError("Both groups have zero variance, so the Welch interval is undefined")
    se = math.sqrt(var_a_n + var_b_n)
    df = (var_a_n + var_b_n) ** 2 / (var_a_n ** 2 / (n_a - 1) + var_b_n ** 2 / (n_b - 1))
    t_crit = float(stats.t.ppf(1.0 - (1.0 - confidence) / 2.0, df=df))
    return {"diff": diff, "se": se, "df": df, "lower": diff - t_crit * se, "upper": diff + t_crit * se}


def _check_u(u_statistic: float, n_a: int, n_b: int) -> None:
    """Raise ValueError unless both group sizes are positive and 0 <= U <= n_a * n_b."""
    if n_a < 1 or n_b < 1:
        raise ValueError("Both group sizes must be positive")
    if not 0 <= u_statistic <= n_a * n_b:
        raise ValueError(f"U must be between 0 and n_a * n_b ({n_a * n_b}), got {u_statistic}")


def common_language_effect_size(u_statistic: float, n_a: int, n_b: int) -> float:
    """Return CLES = U / (n_a * n_b): the chance a random value of group a is larger than one of b (ties count half)."""
    _check_u(u_statistic, n_a, n_b)
    return float(u_statistic / (n_a * n_b))


def rank_biserial(u_statistic: float, n_a: int, n_b: int) -> float:
    """Return the rank-biserial correlation 2 * CLES - 1 (from -1 to 1; 0 means no difference)."""
    return 2.0 * common_language_effect_size(u_statistic, n_a, n_b) - 1.0


def cramers_v(chi2_statistic: float, n: int, shape) -> float:
    """Return Cramer's V = sqrt(chi2 / (n * (min(rows, columns) - 1))) for a contingency table."""
    n_rows, n_cols = shape
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if min(n_rows, n_cols) < 2:
        raise ValueError("The table needs at least 2 rows and 2 columns")
    if chi2_statistic < 0:
        raise ValueError("chi2_statistic must not be negative")
    return math.sqrt(chi2_statistic / (n * (min(n_rows, n_cols) - 1)))


FIT_CANDIDATES = {"norm": stats.norm, "skewnorm": stats.skewnorm}


def fit_distributions(values, candidates=("norm", "skewnorm")) -> dict:
    """Fit each candidate distribution by maximum likelihood and report how well it fits.

    For each candidate: the fitted params, the Kolmogorov-Smirnov distance D (largest gap between
    the data's cumulative curve and the fitted one; 0 = perfect, the main measure of fit), the KS
    p-value (on millions of rows it is ~0 even for tiny gaps, so D matters more), the log-likelihood
    and the AIC (2k - 2 log L, lower is better) to compare candidates.
    """
    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or len(data) < 2 or not np.all(np.isfinite(data)):
        raise ValueError("values must be at least 2 finite numbers")
    unknown = [name for name in candidates if name not in FIT_CANDIDATES]
    if unknown or not candidates:
        raise ValueError(f"candidates must be chosen from {tuple(FIT_CANDIDATES)}")
    results = {}
    for name in candidates:
        dist = FIT_CANDIDATES[name]
        fitted = dist.fit(data)
        names = ([s.strip() for s in dist.shapes.split(",")] if dist.shapes else []) + ["loc", "scale"]
        ks = stats.kstest(data, dist.cdf, args=fitted)
        log_l = float(np.sum(dist.logpdf(data, *fitted)))
        results[name] = {"n": int(len(data)), "params": dict(zip(names, map(float, fitted))),
                         "ks_d": float(ks.statistic), "ks_p": float(ks.pvalue),
                         "log_likelihood": log_l, "aic": 2 * len(fitted) - 2 * log_l}
    return results
