"""Statistical functions for hypothesis testing, confidence intervals, and effect sizes."""

import math
import warnings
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


# ---------------------------------------------------------------------------------------------------------
# Correlation and regression (FR11: "a correlation or regression analysis")
# ---------------------------------------------------------------------------------------------------------

REGRESSION_TYPES = ("TRANSFER", "CASH_OUT")  # the only types with fraud in PaySim; the other three have zero
MIN_ROWS_FOR_FIT = 10
LARGE_COEFFICIENT = 15.0   # |log-odds| above this (odds ratio above about 3 million) is a sign of separation
LARGE_STANDARD_ERROR = 10.0
FIRTH_MAX_STEP = 5.0
SMALL_CELL = 10            # a 2x2 cell below this makes the odds ratio of a 0/1 predictor unstable


def _z_critical(confidence: float) -> float:
    """Two-sided normal critical value, e.g. 1.96 for 0.95."""
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")
    return float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))


def _finite_array(values, name: str) -> np.ndarray:
    """Return values as a 1-D float array, or raise ValueError when it is not 1-D or holds NaN / infinity."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite numbers (no NaN or infinity)")
    return array


def fisher_z_interval(r: float, n: int, confidence: float = 0.95, spearman: bool = False) -> tuple[float, float]:
    """Return the Fisher z confidence interval for a correlation coefficient r measured on n pairs.

    z = arctanh(r) is close to normal with standard error 1 / sqrt(n - 3) for Pearson's r. For Spearman's rho the
    same transformation is only an approximation; this function then uses the Bonett-Wright standard error
    sqrt((1 + r^2 / 2) / (n - 3)). For |r| = 1 the interval is the single point (r, r).
    """
    if n < 4:
        raise ValueError(f"n must be at least 4 for a Fisher interval, got {n}")
    if not -1.0 <= r <= 1.0 or not math.isfinite(r):
        raise ValueError(f"r must be between -1 and 1, got {r}")
    if abs(r) == 1.0:
        return (float(r), float(r))
    z_crit = _z_critical(confidence)
    se = math.sqrt((1.0 + r * r / 2.0) / (n - 3)) if spearman else 1.0 / math.sqrt(n - 3)
    z = math.atanh(r)
    return (float(math.tanh(z - z_crit * se)), float(math.tanh(z + z_crit * se)))


def correlation_with_ci(x, y, method: str = "pearson", confidence: float = 0.95) -> dict:
    """Correlation of x and y with a Fisher z confidence interval: method, r, n, lower, upper, p_value, ci_method.

    method "pearson" is Pearson's r; when y holds only 0 and 1 it is the point-biserial correlation (the same
    number, see point_biserial). method "spearman" is the rank correlation (ties get their average rank). The p-value
    tests "no correlation"; with millions of rows it is ~0 even for a tiny r, so read r and its interval first.
    Raises ValueError for unequal lengths, fewer than 4 pairs, NaN or infinity, or a constant column.
    """
    if method not in ("pearson", "spearman"):
        raise ValueError("method must be 'pearson' or 'spearman'")
    a, b = _finite_array(x, "x"), _finite_array(y, "y")
    if len(a) != len(b):
        raise ValueError("x and y must have the same length")
    if len(a) < 4:
        raise ValueError("at least 4 pairs are needed")
    if float(np.ptp(a)) == 0.0 or float(np.ptp(b)) == 0.0:
        raise ValueError("a constant column has no correlation")
    if method == "pearson":
        r, p_value = stats.pearsonr(a, b)
    else:
        r, p_value = stats.spearmanr(a, b)
    r = float(np.clip(r, -1.0, 1.0))
    lower, upper = fisher_z_interval(r, len(a), confidence, spearman=(method == "spearman"))
    ci_method = "Fisher z" if method == "pearson" else "Fisher z with the Bonett-Wright standard error (approximate)"
    return {"method": method, "r": r, "n": int(len(a)), "lower": lower, "upper": upper,
            "p_value": float(p_value), "ci_method": ci_method, "confidence": float(confidence)}


def point_biserial(values, flag, confidence: float = 0.95) -> dict:
    """Point-biserial correlation between a numeric variable and a 0/1 flag, with a Fisher z interval.

    It is Pearson's r with one binary variable. It equals t / sqrt(t^2 + df) for the pooled-variance t-test of the
    two groups, so it measures the same difference as the t-test, on a scale from -1 to 1. Both flag values must occur.
    """
    f = _finite_array(flag, "flag")
    if not np.all((f == 0.0) | (f == 1.0)):
        raise ValueError("flag must contain only 0 and 1")
    if f.min() == f.max():
        raise ValueError("flag must contain both 0 and 1")
    result = correlation_with_ci(values, f, "pearson", confidence)
    result["method"] = "point-biserial"
    return result


def variance_inflation(columns, names=None) -> dict:
    """Return {name: VIF} for the columns of a predictor table (no intercept column).

    VIF_j = 1 / (1 - R_j^2), where R_j^2 comes from regressing predictor j on the other predictors. It is the
    j-th diagonal value of the inverse correlation matrix. A VIF near 1 means no overlap; above about 5 is a warning.
    One predictor gives VIF 1. Perfectly collinear predictors give infinity. A constant column raises ValueError.
    """
    x = np.asarray(columns, dtype=float)
    if x.ndim != 2 or x.shape[0] < 3:
        raise ValueError("columns must be a table with at least 3 rows")
    if not np.all(np.isfinite(x)):
        raise ValueError("columns must contain only finite numbers")
    k = x.shape[1]
    names = list(names) if names is not None else [f"x{i}" for i in range(k)]
    if len(names) != k:
        raise ValueError("names must match the number of columns")
    if np.any(np.ptp(x, axis=0) == 0.0):
        raise ValueError("a constant column has no VIF")
    if k == 1:
        return {names[0]: 1.0}
    corr = np.corrcoef(x, rowvar=False)
    try:
        if np.linalg.matrix_rank(corr) < k:
            return {name: float("inf") for name in names}
        inverse = np.linalg.inv(corr)
    except np.linalg.LinAlgError:
        return {name: float("inf") for name in names}
    return {name: float(inverse[i, i]) for i, name in enumerate(names)}


def binned_logit(x, y, n_bins: int = 10) -> dict:
    """Check that the log-odds of y = 1 are a straight line in x, by cutting x into bins of (about) equal size.

    Per bin: n rows, events, mean x, and the empirical log-odds ln((events + 0.5) / (n - events + 0.5)) (the 0.5
    keeps a bin with no event finite). Then a straight line is fitted through the bins (weights = the inverse
    variance of each bin's log-odds) and the summary gives its slope, R^2 and the largest gap between a bin and the
    line. Bins with the same edges are merged. A small gap and R^2 near 1 support a linear term; a curved pattern
    in the bins means the log-odds are not linear in x. The check is marginal (it ignores the other predictors).
    """
    a, b = _finite_array(x, "x"), _finite_array(y, "y")
    if len(a) != len(b):
        raise ValueError("x and y must have the same length")
    if not np.all((b == 0.0) | (b == 1.0)):
        raise ValueError("y must contain only 0 and 1")
    if n_bins < 3:
        raise ValueError("n_bins must be at least 3")
    if len(a) < 3 * n_bins:
        raise ValueError("too few rows for this number of bins")
    edges = np.unique(np.quantile(a, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 4:
        raise ValueError("x has too few distinct values for a binned check")
    index = np.clip(np.searchsorted(edges, a, side="right") - 1, 0, len(edges) - 2)
    bins = []
    for j in range(len(edges) - 1):
        in_bin = index == j
        n = int(in_bin.sum())
        if n == 0:
            continue
        events = int(b[in_bin].sum())
        bins.append({"lower_edge": float(edges[j]), "upper_edge": float(edges[j + 1]), "n": n, "events": events,
                     "mean_x": float(a[in_bin].mean()),
                     "log_odds": math.log((events + 0.5) / (n - events + 0.5)),
                     "weight": (events + 0.5) * (n - events + 0.5) / (n + 1.0)})
    mean_x = np.array([row["mean_x"] for row in bins])
    log_odds = np.array([row["log_odds"] for row in bins])
    weight = np.array([row["weight"] for row in bins])
    slope, intercept = np.polyfit(mean_x, log_odds, 1, w=np.sqrt(weight))
    line = intercept + slope * mean_x
    mean_lo = float(np.average(log_odds, weights=weight))
    ss_total = float(np.sum(weight * (log_odds - mean_lo) ** 2))
    ss_resid = float(np.sum(weight * (log_odds - line) ** 2))
    r2 = 1.0 - ss_resid / ss_total if ss_total > 0 else float("nan")
    for row, fitted in zip(bins, line):
        row.pop("weight")
        row["line_log_odds"] = float(fitted)
    return {"bins": bins, "slope": float(slope), "intercept": float(intercept), "r_squared": float(r2),
            "max_abs_gap": float(np.max(np.abs(log_odds - line)))}


def _fit_summary(status: str, n: int, events: int, **extra) -> dict:
    """The common shape of a logistic fit result; terms stay empty unless the caller fills them."""
    result = {"status": status, "n": int(n), "events": int(events), "converged": False, "iterations": None,
              "terms": [], "log_likelihood": None, "null_log_likelihood": None, "mcfadden_r2": None, "aic": None,
              "warnings": [], "binary_tables": {}}
    result.update(extra)
    return result


def _terms(names, coef, cov, confidence: float) -> list:
    """Wald table rows from a coefficient vector and its covariance matrix (odds ratios are exp of the log-odds)."""
    z_crit = _z_critical(confidence)
    rows = []
    with np.errstate(all="ignore"):
        se = np.sqrt(np.diag(cov))
        for name, b, s in zip(names, coef, se):
            z = b / s if s > 0 else float("nan")
            rows.append({"name": name, "coef": float(b), "se": float(s), "z": float(z),
                         "p_value": float(2.0 * stats.norm.sf(abs(z))) if np.isfinite(z) else float("nan"),
                         "odds_ratio": float(np.exp(b)), "or_lower": float(np.exp(b - z_crit * s)),
                         "or_upper": float(np.exp(b + z_crit * s))})
    return rows


def _precheck(x, y, names):
    """Validate a logistic design. Return (X, y, names, early, tables).

    early is a result dict when no fit is possible, else None.
    """
    table = np.asarray(x, dtype=float)
    if table.ndim == 1:
        table = table.reshape(-1, 1)
    target = np.asarray(y, dtype=float)
    if table.ndim != 2 or target.ndim != 1 or table.shape[0] != target.shape[0]:
        raise ValueError("x must be a table and y a column with the same number of rows")
    if table.shape[1] == 0:
        raise ValueError("x needs at least one column")
    if not (np.all(np.isfinite(table)) and np.all(np.isfinite(target))):
        raise ValueError("x and y must contain only finite numbers (drop NaN and infinity first)")
    if not np.all((target == 0.0) | (target == 1.0)):
        raise ValueError("y must contain only 0 and 1")
    names = list(names) if names is not None else [f"x{i}" for i in range(table.shape[1])]
    if len(names) != table.shape[1]:
        raise ValueError("names must match the number of columns of x")
    n, events = table.shape[0], int(target.sum())
    tables = {}
    for j, name in enumerate(names):
        column = table[:, j]
        if n and np.all((column == 0.0) | (column == 1.0)):
            tables[name] = {"events_0": int(np.sum((column == 0) & (target == 1))),
                            "non_events_0": int(np.sum((column == 0) & (target == 0))),
                            "events_1": int(np.sum((column == 1) & (target == 1))),
                            "non_events_1": int(np.sum((column == 1) & (target == 0)))}
    early = None
    if n < MIN_ROWS_FOR_FIT:
        early = _fit_summary("too_few_rows", n, events)
    elif events == 0 or events == n:
        early = _fit_summary("single_class", n, events)
    else:
        design = np.column_stack([np.ones(n), table])
        if np.linalg.matrix_rank(design) < design.shape[1]:
            early = _fit_summary("singular_design", n, events)
    if early is not None:
        early["binary_tables"] = tables
    return table, target, names, early, tables


def _zero_cell_columns(tables: dict) -> list:
    """Names of 0/1 predictors for which one of the four cells (predictor value x outcome) is empty."""
    return [name for name, cell in tables.items() if min(cell.values()) == 0]


def logistic_fit(x, y, names=None, confidence: float = 0.95, max_iter: int = 100) -> dict:
    """Fit a logistic regression of y (0/1) on the columns of x by maximum likelihood (statsmodels, Newton steps).

    Returns a dict with status, n, events, converged, iterations, terms (one row for the intercept and one per
    column: coef, se, z, p_value, odds_ratio, or_lower, or_upper; Wald intervals), log_likelihood,
    null_log_likelihood, mcfadden_r2, aic, warnings and binary_tables (the 2x2 counts of every 0/1 predictor).

    status says whether the numbers can be trusted:
      ok                 converged with finite estimates
      too_few_rows       fewer than 10 rows
      single_class       y has only one value
      singular_design    a constant or duplicated column
      quasi_separation   a 0/1 predictor has an empty cell (its odds ratio would be infinite) or an estimate or
                         standard error is huge or not finite; maximum likelihood is not reported, use firth_fit
      perfect_separation the fit does not converge and classifies every row correctly: the estimates run to infinity
      not_converged      the fit stopped without converging for another reason
    Raises ValueError for NaN or infinity, a y that is not 0/1, or a shape mismatch.
    """
    table, target, names, early, tables = _precheck(x, y, names)
    n, events = len(target), int(target.sum())
    if early is not None:
        return early
    if _zero_cell_columns(tables):
        return _fit_summary("quasi_separation", n, events, binary_tables=tables,
                            warnings=["zero_cell:" + ",".join(_zero_cell_columns(tables))])
    import statsmodels.api as sm

    design = np.column_stack([np.ones(n), table])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            fitted = sm.Logit(target, design).fit(disp=0, maxiter=max_iter, method="newton")
        except np.linalg.LinAlgError:
            return _fit_summary("singular_design", n, events, binary_tables=tables)
        except Exception as error:  # statsmodels raises PerfectSeparationError and, rarely, other fit errors
            name = type(error).__name__
            status = "perfect_separation" if "Separation" in name else "not_converged"
            return _fit_summary(status, n, events, binary_tables=tables, warnings=[name])
    codes = sorted({type(item.message).__name__ for item in caught})
    converged = bool(fitted.mle_retvals.get("converged", False))
    coef = np.asarray(fitted.params, dtype=float)
    cov = np.asarray(fitted.cov_params(), dtype=float)
    finite = bool(np.all(np.isfinite(coef)) and np.all(np.isfinite(cov)))
    se = np.sqrt(np.clip(np.diag(cov), 0, None)) if finite else np.full(len(coef), np.nan)
    # The intercept is left out of the size check: with a predictor such as log10(amount) (about 5 on average) the
    # intercept is large (about -17 on the real data) without any separation. Only the slopes can show separation.
    unstable = ((not finite) or bool(np.max(np.abs(coef[1:])) > LARGE_COEFFICIENT)
                or bool(np.max(se[1:]) > LARGE_STANDARD_ERROR))
    if not converged:
        with np.errstate(all="ignore"):
            probability = 1.0 / (1.0 + np.exp(-(design @ coef)))
        status = "perfect_separation" if np.all((probability > 0.5) == (target == 1.0)) else "not_converged"
        return _fit_summary(status, n, events, binary_tables=tables, warnings=codes,
                            iterations=int(fitted.mle_retvals.get("iterations", 0)))
    if unstable:
        return _fit_summary("quasi_separation", n, events, binary_tables=tables, warnings=codes,
                            iterations=int(fitted.mle_retvals.get("iterations", 0)))
    small = [name for name, cell in tables.items() if min(cell.values()) < SMALL_CELL]
    if small:
        codes = codes + ["small_cell:" + ",".join(small)]
    return _fit_summary("ok", n, events, converged=True, iterations=int(fitted.mle_retvals.get("iterations", 0)),
                        terms=_terms(["intercept"] + names, coef, cov, confidence),
                        log_likelihood=float(fitted.llf), null_log_likelihood=float(fitted.llnull),
                        mcfadden_r2=float(fitted.prsquared), aic=float(fitted.aic), warnings=codes,
                        binary_tables=tables)


def firth_fit(x, y, names=None, confidence: float = 0.95, max_iter: int = 300, tolerance: float = 1e-8) -> dict:
    """Penalised (Firth) logistic regression: finite estimates even when the data are (quasi-)separated.

    Firth's method adds a Jeffreys-prior penalty to the likelihood. It keeps the odds ratio of a predictor
    finite when one cell of the table is empty. For a single 0/1 predictor it equals the crude odds ratio after
    adding 0.5 to each of the four counts. The reported intervals are Wald intervals computed from the
    unpenalised information matrix at the penalised estimate; they are approximate (profile-likelihood intervals
    are preferred under separation and are not computed here). Same result shape and statuses as logistic_fit
    (without the quasi_separation and perfect_separation statuses: those are what this fit is for).
    """
    table, target, names, early, tables = _precheck(x, y, names)
    n, events = len(target), int(target.sum())
    if early is not None:
        return early
    design = np.column_stack([np.ones(n), table])

    def information_of(beta_):
        """Return (p, X'WX) at beta_."""
        eta_ = design @ beta_
        p_ = 1.0 / (1.0 + np.exp(-eta_))
        w_ = p_ * (1.0 - p_)
        return p_, w_, design.T @ (design * w_[:, None])

    def penalised_log_likelihood(beta_):
        """Log-likelihood plus 0.5 * log det(information): the quantity Firth's method maximises."""
        eta_ = design @ beta_
        _, _, info_ = information_of(beta_)
        sign, logdet = np.linalg.slogdet(info_)
        if sign <= 0 or not np.isfinite(logdet):
            return -np.inf
        return float(np.sum(target * eta_ - np.logaddexp(0.0, eta_)) + 0.5 * logdet)

    beta = np.zeros(design.shape[1])
    converged, iterations = False, 0
    with np.errstate(all="ignore"):
        current = penalised_log_likelihood(beta)
        for iterations in range(1, max_iter + 1):
            probability, weight, information = information_of(beta)
            try:
                inverse = np.linalg.inv(information)
            except np.linalg.LinAlgError:
                return _fit_summary("singular_design", n, events, binary_tables=tables)
            leverage = weight * np.einsum("ij,ij->i", design @ inverse, design)
            step = inverse @ (design.T @ (target - probability + leverage * (0.5 - probability)))
            biggest = float(np.max(np.abs(step)))
            if not np.isfinite(biggest):
                return _fit_summary("not_converged", n, events, binary_tables=tables, iterations=iterations)
            if biggest < tolerance:
                converged = True
                break
            if biggest > FIRTH_MAX_STEP:
                step = step * (FIRTH_MAX_STEP / biggest)
            for _ in range(30):                     # step halving: never accept a step that lowers the objective
                candidate = penalised_log_likelihood(beta + step)
                if candidate >= current:
                    break
                step = step / 2.0
            else:
                return _fit_summary("not_converged", n, events, binary_tables=tables, iterations=iterations)
            beta, current = beta + step, candidate
            if float(np.max(np.abs(step))) < tolerance:
                converged = True
                break
        cov = np.linalg.inv(information_of(beta)[2])
    if not converged or not np.all(np.isfinite(beta)):
        return _fit_summary("not_converged", n, events, binary_tables=tables, iterations=iterations)
    return _fit_summary("ok", n, events, converged=True, iterations=iterations,
                        terms=_terms(["intercept"] + names, beta, cov, confidence), binary_tables=tables)


def prepare_fraud_regression_data(types, amount, old_balance_orig, new_balance_orig, is_fraud) -> dict:
    """Select and transform the rows for the fraud regression.

    Keeps only the types in REGRESSION_TYPES (TRANSFER, CASH_OUT): the other three types have no fraud at all, which
    is complete separation by type. From those rows it drops any row with NaN or infinity in a number, then rows
    with amount <= 0 (log10 of 0 is undefined; PaySim has 16 such rows). Returns log10_amount, emptied (1 when
    oldbalanceOrg > 0 and newbalanceOrig == 0, i.e. the sender's account was emptied), fraud (0/1) and the counts of
    every kind of dropped row. Raises ValueError for unequal lengths or a label that is not 0/1.
    """
    kind = np.asarray(types).astype(str)
    columns = [np.asarray(c, dtype=float) for c in (amount, old_balance_orig, new_balance_orig, is_fraud)]
    if any(c.ndim != 1 or len(c) != len(kind) for c in columns):
        raise ValueError("types, amount, balances and labels must be 1-D and have the same length")
    amt, old, new, fraud = columns
    keep = np.isin(kind, REGRESSION_TYPES)
    other_types = int((~keep).sum())
    finite = np.isfinite(amt) & np.isfinite(old) & np.isfinite(new) & np.isfinite(fraud)
    dropped_non_finite = int((keep & ~finite).sum())
    keep &= finite
    if not np.all((fraud[keep] == 0.0) | (fraud[keep] == 1.0)):
        raise ValueError("the fraud label must contain only 0 and 1")
    nonpositive = keep & (amt <= 0)
    dropped_nonpositive = int(nonpositive.sum())
    keep &= ~nonpositive
    return {"log10_amount": np.log10(amt[keep]), "emptied": ((old[keep] > 0) & (new[keep] == 0)).astype(float),
            "fraud": fraud[keep], "rows_other_types": other_types, "rows_dropped_non_finite": dropped_non_finite,
            "rows_dropped_nonpositive_amount": dropped_nonpositive}


def fraud_regression_analysis(prepared: dict, confidence: float = 0.95, n_bins: int = 10) -> dict:
    """Run the whole fraud regression on the output of prepare_fraud_regression_data.

    Model: logit P(fraud) = b0 + b1 * log10(amount) + b2 * emptied. Returns the population counts, the 2x2 table of
    emptied against fraud, the maximum-likelihood fit (ml), the penalised fit (penalised; only when ml is not ok),
    a fit of log10(amount) alone among rows that emptied the account (within_emptied: the one place where the
    amount effect is estimable when "emptied" nearly separates the classes), the VIF of the two predictors, the
    binned linearity check, and notes (codes the page turns into sentences).
    Rows are not independent (accounts repeat; PaySim fraud comes in transfer + cash-out pairs), so intervals are
    too narrow; this is stated, not corrected.
    """
    x = np.column_stack([prepared["log10_amount"], prepared["emptied"]])
    y = prepared["fraud"]
    names = ["log10_amount", "account_emptied"]
    n, events = len(y), int(y.sum())
    emptied = prepared["emptied"] == 1.0
    result = {"population": {"rows_other_types": int(prepared["rows_other_types"]),
                             "rows_dropped_non_finite": int(prepared["rows_dropped_non_finite"]),
                             "rows_dropped_nonpositive_amount": int(prepared["rows_dropped_nonpositive_amount"]),
                             "n": int(n), "fraud": events, "legit": int(n - events)},
              "emptied_table": {"emptied_fraud": int(np.sum(emptied & (y == 1))),
                                "emptied_legit": int(np.sum(emptied & (y == 0))),
                                "not_emptied_fraud": int(np.sum(~emptied & (y == 1))),
                                "not_emptied_legit": int(np.sum(~emptied & (y == 0)))},
              "confidence": float(confidence), "notes": []}
    ml = logistic_fit(x, y, names, confidence)
    result["ml"] = ml
    result["penalised"] = None
    if ml["status"] in ("quasi_separation", "perfect_separation", "not_converged"):
        result["penalised"] = firth_fit(x, y, names, confidence)
        result["notes"].append("ml_not_reliable")
    if emptied.sum():
        result["within_emptied"] = logistic_fit(x[emptied][:, :1], y[emptied], names[:1], confidence)
    else:
        result["within_emptied"] = _fit_summary("single_class", 0, 0)
    try:
        result["vif"] = variance_inflation(x, names)
    except ValueError:
        result["vif"] = None
        result["notes"].append("vif_undefined")
    try:
        result["linearity"] = binned_logit(x[:, 0], y, n_bins)
    except ValueError:
        result["linearity"] = None
        result["notes"].append("linearity_not_checked")
    result["notes"].append("rows_not_independent")
    return result
