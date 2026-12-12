"""Tests for the correlation and regression functions of shubha.stats (checked against scipy, statsmodels, hand
computations and seeded simulations with a known answer)."""
import math

import numpy as np
import pytest
from scipy import stats as sp

from shubha import stats as S


def simulate_logit(n, coefficients, seed, binary_second=True):
    """Draw y from a logistic model with an intercept, one normal predictor and one 0/1 predictor."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = (rng.random(n) < 0.3).astype(float) if binary_second else rng.normal(size=n)
    log_odds = coefficients[0] + coefficients[1] * x1 + coefficients[2] * x2
    y = (rng.random(n) < 1 / (1 + np.exp(-log_odds))).astype(float)
    return np.column_stack([x1, x2]), y


# ---------- Fisher z interval and correlation ----------

def test_fisher_interval_by_hand():
    z, se = math.atanh(0.5), 1 / math.sqrt(100)
    expected = (math.tanh(z - 1.959964 * se), math.tanh(z + 1.959964 * se))
    low, high = S.fisher_z_interval(0.5, 103)
    assert low == pytest.approx(expected[0], abs=1e-6) and high == pytest.approx(expected[1], abs=1e-6)
    assert low < 0.5 < high


def test_fisher_interval_matches_scipy_pearson_confidence_interval():
    rng = np.random.default_rng(1)
    x = rng.normal(size=500)
    y = 0.4 * x + rng.normal(size=500)
    result = S.correlation_with_ci(x, y, "pearson")
    reference = sp.pearsonr(x, y)
    interval = reference.confidence_interval(0.95)
    assert result["r"] == pytest.approx(reference.statistic, abs=1e-12)
    assert result["lower"] == pytest.approx(interval.low, abs=1e-9)
    assert result["upper"] == pytest.approx(interval.high, abs=1e-9)
    assert result["p_value"] == pytest.approx(reference.pvalue, rel=1e-9)


def test_spearman_uses_the_bonett_wright_standard_error_and_says_it_is_approximate():
    rng = np.random.default_rng(2)
    x = rng.normal(size=300)
    y = x ** 3 + rng.normal(size=300)
    result = S.correlation_with_ci(x, y, "spearman")
    rho = sp.spearmanr(x, y).statistic
    se = math.sqrt((1 + rho ** 2 / 2) / (300 - 3))
    assert result["r"] == pytest.approx(rho, abs=1e-12)
    assert result["lower"] == pytest.approx(math.tanh(math.atanh(rho) - 1.959964 * se), abs=1e-6)
    assert "approximate" in result["ci_method"].lower()
    assert "approximate" not in S.correlation_with_ci(x, y, "pearson")["ci_method"].lower()


def test_wider_confidence_gives_a_wider_interval():
    low95, high95 = S.fisher_z_interval(0.3, 200, 0.95)
    low99, high99 = S.fisher_z_interval(0.3, 200, 0.99)
    assert low99 < low95 < 0.3 < high95 < high99


@pytest.mark.parametrize("r", [1.0, -1.0])
def test_perfect_correlation_gives_a_point_interval(r):
    assert S.fisher_z_interval(r, 50) == (r, r)


@pytest.mark.parametrize("r,n,confidence", [(0.5, 3, 0.95), (1.5, 50, 0.95), (float("nan"), 50, 0.95),
                                           (0.5, 50, 0.0), (0.5, 50, 1.0)])
def test_fisher_interval_rejects_bad_input(r, n, confidence):
    with pytest.raises(ValueError):
        S.fisher_z_interval(r, n, confidence)


def test_point_biserial_is_pearson_with_a_binary_variable_and_matches_the_pooled_t_test():
    rng = np.random.default_rng(3)
    flag = (rng.random(400) < 0.2).astype(float)
    values = rng.normal(size=400) + 0.8 * flag
    result = S.point_biserial(values, flag)
    t = sp.ttest_ind(values[flag == 1], values[flag == 0], equal_var=True)
    assert result["method"] == "point-biserial"
    assert result["r"] == pytest.approx(t.statistic / math.sqrt(t.statistic ** 2 + 398), abs=1e-10)
    assert result["r"] == pytest.approx(np.corrcoef(values, flag)[0, 1], abs=1e-12)
    assert result["p_value"] == pytest.approx(t.pvalue, rel=1e-6)


def test_point_biserial_changes_sign_when_the_flag_is_reversed():
    rng = np.random.default_rng(4)
    flag = (rng.random(100) < 0.5).astype(float)
    values = rng.normal(size=100) + flag
    assert S.point_biserial(values, flag)["r"] == pytest.approx(-S.point_biserial(values, 1 - flag)["r"])


def test_correlation_is_unchanged_by_a_positive_linear_rescaling():
    rng = np.random.default_rng(5)
    x = rng.normal(size=100)
    y = x + rng.normal(size=100)
    assert S.correlation_with_ci(10 * x + 3, y)["r"] == pytest.approx(S.correlation_with_ci(x, y)["r"])


def test_fisher_interval_covers_the_true_correlation_in_about_95_percent_of_draws():
    rng = np.random.default_rng(6)
    rho, hits, runs = 0.3, 0, 400
    for _ in range(runs):
        x = rng.normal(size=150)
        y = rho * x + math.sqrt(1 - rho ** 2) * rng.normal(size=150)
        result = S.correlation_with_ci(x, y)
        hits += result["lower"] <= rho <= result["upper"]
    assert 0.92 <= hits / runs <= 0.99


@pytest.mark.parametrize("x,y,message", [
    ([1, 2, 3], [1, 2, 3], "at least 4"),
    ([1, 2, 3, 4], [1, 2, 3], "same length"),
    ([1, 1, 1, 1], [1, 2, 3, 4], "constant"),
    ([1, 2, 3, 4], [5, 5, 5, 5], "constant"),
    ([1, 2, float("nan"), 4], [1, 2, 3, 4], "finite"),
    ([1, 2, float("inf"), 4], [1, 2, 3, 4], "finite"),
    ([[1, 2], [3, 4]], [1, 2], "one-dimensional"),
])
def test_correlation_rejects_bad_input(x, y, message):
    with pytest.raises(ValueError, match=message):
        S.correlation_with_ci(x, y)


def test_correlation_rejects_an_unknown_method_and_bad_flags():
    with pytest.raises(ValueError, match="method"):
        S.correlation_with_ci([1, 2, 3, 4], [1, 2, 3, 5], "kendall")
    with pytest.raises(ValueError, match="only 0 and 1"):
        S.point_biserial([1, 2, 3, 4], [0, 1, 2, 1])
    with pytest.raises(ValueError, match="both 0 and 1"):
        S.point_biserial([1, 2, 3, 4], [1, 1, 1, 1])


# ---------- variance inflation ----------

def test_vif_of_two_predictors_is_one_over_one_minus_r_squared():
    rng = np.random.default_rng(7)
    a = rng.normal(size=5000)
    b = 0.8 * a + 0.6 * rng.normal(size=5000)
    r = np.corrcoef(a, b)[0, 1]
    result = S.variance_inflation(np.column_stack([a, b]), ["a", "b"])
    assert result["a"] == pytest.approx(1 / (1 - r ** 2), rel=1e-9) == pytest.approx(result["b"])


def test_vif_matches_statsmodels():
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    rng = np.random.default_rng(8)
    a = rng.normal(size=500)
    b = a + rng.normal(size=500)
    c = rng.normal(size=500)
    table = np.column_stack([a, b, c])
    ours = S.variance_inflation(table)
    design = np.column_stack([np.ones(500), table])
    for i, name in enumerate(["x0", "x1", "x2"]):
        assert ours[name] == pytest.approx(variance_inflation_factor(design, i + 1), rel=1e-8)


def test_vif_edge_cases():
    assert S.variance_inflation(np.arange(10.0).reshape(-1, 1), ["only"]) == {"only": 1.0}
    a = np.arange(20.0)
    assert math.isinf(S.variance_inflation(np.column_stack([a, 2 * a + 1]))["x0"])      # perfectly collinear
    with pytest.raises(ValueError, match="constant"):
        S.variance_inflation(np.column_stack([a, np.ones(20)]))
    with pytest.raises(ValueError, match="finite"):
        S.variance_inflation(np.column_stack([a, np.where(a == 3, np.nan, a)]))
    with pytest.raises(ValueError, match="names"):
        S.variance_inflation(np.column_stack([a, a ** 2]), ["only one"])
    with pytest.raises(ValueError, match="3 rows"):
        S.variance_inflation(np.array([[1.0, 2.0], [2.0, 1.0]]))


# ---------- binned linearity check ----------

def test_binned_logit_supports_a_linear_log_odds_and_flags_a_curved_one():
    rng = np.random.default_rng(9)
    x = rng.normal(size=60000)
    straight = (rng.random(60000) < 1 / (1 + np.exp(-(-3 + 0.9 * x)))).astype(float)
    curved = (rng.random(60000) < 1 / (1 + np.exp(-(-3 + 1.2 * x ** 2)))).astype(float)
    good, bad = S.binned_logit(x, straight), S.binned_logit(x, curved)
    assert good["r_squared"] > 0.95 and good["slope"] == pytest.approx(0.9, abs=0.15)
    assert bad["r_squared"] < good["r_squared"] and bad["max_abs_gap"] > good["max_abs_gap"]


def test_binned_logit_bins_cover_every_row_once_and_use_the_half_count_rule():
    rng = np.random.default_rng(10)
    x = rng.normal(size=1000)
    y = (rng.random(1000) < 0.1).astype(float)
    result = S.binned_logit(x, y, n_bins=8)
    assert sum(b["n"] for b in result["bins"]) == 1000 and sum(b["events"] for b in result["bins"]) == int(y.sum())
    first = result["bins"][0]
    assert first["log_odds"] == pytest.approx(math.log((first["events"] + 0.5) / (first["n"] - first["events"] + 0.5)))
    assert all(math.isfinite(b["log_odds"]) for b in result["bins"])


def test_binned_logit_with_a_bin_without_events_stays_finite():
    x = np.arange(300.0)
    y = np.zeros(300)
    y[-20:] = 1
    result = S.binned_logit(x, y)
    assert all(math.isfinite(b["log_odds"]) for b in result["bins"]) and result["bins"][0]["events"] == 0


@pytest.mark.parametrize("x,y,n_bins,message", [
    (np.arange(10.0), np.zeros(10), 10, "too few rows"),
    (np.ones(100), np.zeros(100), 5, "too few distinct"),
    (np.arange(100.0), np.arange(100.0), 5, "0 and 1"),
    (np.arange(100.0), np.zeros(99), 5, "same length"),
    (np.arange(100.0), np.zeros(100), 2, "n_bins"),
    (np.append(np.arange(99.0), np.nan), np.zeros(100), 5, "finite"),
])
def test_binned_logit_rejects_bad_input(x, y, n_bins, message):
    with pytest.raises(ValueError, match=message):
        S.binned_logit(x, y, n_bins)


# ---------- maximum-likelihood logistic fit ----------

def test_logistic_fit_matches_a_direct_statsmodels_fit():
    import statsmodels.api as sm

    x, y = simulate_logit(5000, (-1.0, 0.7, 1.1), seed=11)
    ours = S.logistic_fit(x, y, ["x1", "x2"])
    direct = sm.Logit(y, sm.add_constant(x)).fit(disp=0)
    assert ours["status"] == "ok" and ours["converged"]
    for term, b, se, p, (lo, hi) in zip(ours["terms"], direct.params, direct.bse, direct.pvalues, direct.conf_int()):
        assert term["coef"] == pytest.approx(b, abs=1e-8) and term["se"] == pytest.approx(se, rel=1e-6)
        assert term["p_value"] == pytest.approx(p, rel=1e-5, abs=1e-300)
        assert term["or_lower"] == pytest.approx(math.exp(lo), rel=1e-6)
        assert term["or_upper"] == pytest.approx(math.exp(hi), rel=1e-6)
        assert term["odds_ratio"] == pytest.approx(math.exp(b), rel=1e-8)
    assert ours["log_likelihood"] == pytest.approx(direct.llf) and ours["aic"] == pytest.approx(direct.aic)
    assert [t["name"] for t in ours["terms"]] == ["intercept", "x1", "x2"]


def test_single_binary_predictor_gives_the_cross_product_odds_ratio_and_the_woolf_interval():
    a, b, c, d = 40, 60, 10, 90        # exposed: 40 events, 60 non-events; unexposed: 10 and 90
    exposure = np.array([1.0] * (a + b) + [0.0] * (c + d))
    y = np.array([1.0] * a + [0.0] * b + [1.0] * c + [0.0] * d)
    term = S.logistic_fit(exposure, y, ["exposed"])["terms"][2 - 1]
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    assert term["odds_ratio"] == pytest.approx(a * d / (b * c), rel=1e-6)
    assert term["or_lower"] == pytest.approx(math.exp(math.log(a * d / (b * c)) - 1.959964 * se), rel=1e-4)
    assert term["or_upper"] == pytest.approx(math.exp(math.log(a * d / (b * c)) + 1.959964 * se), rel=1e-4)


def test_simulation_recovers_known_coefficients_inside_their_intervals():
    x, y = simulate_logit(40000, (-2.0, 0.8, 1.5), seed=12)
    result = S.logistic_fit(x, y, ["x1", "x2"])
    assert result["status"] == "ok"
    for term, truth in zip(result["terms"], (-2.0, 0.8, 1.5)):
        assert math.log(term["or_lower"]) <= truth <= math.log(term["or_upper"])
        assert term["se"] < 0.1


def test_wald_intervals_cover_the_truth_in_about_95_percent_of_draws():
    hits, runs = 0, 150
    for seed in range(runs):
        x, y = simulate_logit(1500, (-1.0, 0.5, 0.8), seed=100 + seed)
        term = S.logistic_fit(x, y, ["x1", "x2"])["terms"][1]
        hits += math.log(term["or_lower"]) <= 0.5 <= math.log(term["or_upper"])
    assert 0.90 <= hits / runs <= 1.0


def test_wider_confidence_widens_the_odds_ratio_interval():
    x, y = simulate_logit(3000, (-1.0, 0.5, 0.8), seed=13)
    narrow = S.logistic_fit(x, y, ["x1", "x2"], confidence=0.90)["terms"][1]
    wide = S.logistic_fit(x, y, ["x1", "x2"], confidence=0.99)["terms"][1]
    assert wide["or_lower"] < narrow["or_lower"] < narrow["odds_ratio"] < narrow["or_upper"] < wide["or_upper"]


def test_a_small_cell_is_reported_as_a_warning_not_hidden():
    rng = np.random.default_rng(14)
    exposed = (rng.random(4000) < 0.3).astype(float)
    y = np.where(exposed == 1, rng.random(4000) < 0.2, rng.random(4000) < 0.0015).astype(float)
    result = S.logistic_fit(exposed, y, ["exposed"])
    cell = result["binary_tables"]["exposed"]
    if min(cell.values()) == 0:
        pytest.skip("this seed produced an empty cell")
    assert result["status"] == "ok" and any(w.startswith("small_cell") for w in result["warnings"])


def test_zero_cell_is_quasi_separation_and_no_maximum_likelihood_numbers_are_returned():
    x, y = simulate_logit(3000, (-3.0, 0.5, 1.0), seed=15)
    y = np.where(x[:, 1] == 1, y, 0.0)          # nobody without the flag has an event
    result = S.logistic_fit(x, y, ["x1", "flag"])
    assert result["status"] == "quasi_separation" and result["terms"] == []
    assert result["binary_tables"]["flag"]["events_0"] == 0
    assert result["warnings"] == ["zero_cell:flag"]


def test_perfect_separation_is_a_status_not_a_crash():
    rng = np.random.default_rng(16)
    x = rng.normal(size=500)
    result = S.logistic_fit(x, (x > 0).astype(float), ["x"])
    assert result["status"] == "perfect_separation" and result["terms"] == []


@pytest.mark.parametrize("n", [0, 1, 5, 9])
def test_tiny_samples_give_too_few_rows(n):
    result = S.logistic_fit(np.arange(float(n)), np.arange(n) % 2.0, ["x"])
    assert result["status"] == "too_few_rows" and result["terms"] == []


def test_a_single_class_gives_a_status():
    x = np.arange(50.0)
    assert S.logistic_fit(x, np.zeros(50), ["x"])["status"] == "single_class"
    assert S.logistic_fit(x, np.ones(50), ["x"])["status"] == "single_class"
    assert S.firth_fit(x, np.zeros(50), ["x"])["status"] == "single_class"


def test_a_constant_or_duplicated_column_is_singular():
    rng = np.random.default_rng(17)
    x = rng.normal(size=200)
    y = (rng.random(200) < 0.3).astype(float)
    assert S.logistic_fit(np.column_stack([x, np.ones(200)]), y, ["x", "const"])["status"] == "singular_design"
    assert S.logistic_fit(np.column_stack([x, x]), y, ["x", "copy"])["status"] == "singular_design"
    assert S.firth_fit(np.column_stack([x, 2 * x]), y, ["x", "double"])["status"] == "singular_design"


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_values_raise_instead_of_producing_numbers(bad):
    x = np.arange(50.0)
    x[3] = bad
    y = np.arange(50) % 2.0
    with pytest.raises(ValueError, match="finite"):
        S.logistic_fit(x, y, ["x"])
    with pytest.raises(ValueError, match="finite"):
        S.firth_fit(x, y, ["x"])
    y2 = y.copy()
    y2[2] = bad
    with pytest.raises(ValueError, match="finite"):
        S.logistic_fit(np.arange(50.0), y2, ["x"])


@pytest.mark.parametrize("fit", [S.logistic_fit, S.firth_fit])
def test_bad_shapes_labels_and_names_raise(fit):
    x = np.arange(50.0)
    with pytest.raises(ValueError, match="0 and 1"):
        fit(x, np.arange(50.0), ["x"])
    with pytest.raises(ValueError, match="same number of rows"):
        fit(x, np.zeros(49), ["x"])
    with pytest.raises(ValueError, match="names"):
        fit(x, np.arange(50) % 2.0, ["x", "extra"])


# ---------- Firth penalised fit ----------

def test_firth_for_one_binary_predictor_equals_adding_one_half_to_every_cell():
    a, b, c, d = 3, 7, 0, 10                      # an empty cell: maximum likelihood has no answer
    exposure = np.array([1.0] * (a + b) + [0.0] * (c + d))
    y = np.array([1.0] * a + [0.0] * b + [1.0] * c + [0.0] * d)
    assert S.logistic_fit(exposure, y, ["e"])["status"] == "quasi_separation"
    result = S.firth_fit(exposure, y, ["e"])
    assert result["status"] == "ok"
    intercept, term = result["terms"]
    assert term["coef"] == pytest.approx(math.log((a + .5) * (d + .5) / ((b + .5) * (c + .5))), abs=1e-6)
    assert intercept["coef"] == pytest.approx(math.log((c + .5) / (d + .5)), abs=1e-6)
    assert all(math.isfinite(v) for v in (term["se"], term["or_lower"], term["or_upper"]))


def test_firth_is_close_to_maximum_likelihood_when_there_is_no_separation():
    x, y = simulate_logit(20000, (-2.0, 0.6, 1.0), seed=18)
    ml = S.logistic_fit(x, y, ["x1", "x2"])["terms"]
    firth = S.firth_fit(x, y, ["x1", "x2"])["terms"]
    for a, b in zip(ml, firth):
        assert a["coef"] == pytest.approx(b["coef"], abs=0.02) and a["se"] == pytest.approx(b["se"], rel=0.02)


def test_firth_gives_finite_estimates_when_a_zero_cell_breaks_maximum_likelihood():
    x, y = simulate_logit(5000, (-3.0, 0.5, 1.0), seed=19)
    y = np.where(x[:, 1] == 1, y, 0.0)
    assert S.logistic_fit(x, y, ["x1", "flag"])["status"] == "quasi_separation"
    result = S.firth_fit(x, y, ["x1", "flag"])
    assert result["status"] == "ok" and result["converged"]
    assert all(math.isfinite(t[k]) for t in result["terms"] for k in ("coef", "se", "or_lower", "or_upper"))
    assert result["terms"][1]["coef"] == pytest.approx(0.5, abs=0.15)      # the amount-like effect is still found


def test_firth_gives_a_finite_answer_for_small_perfectly_separated_data():
    x = np.array([-3.0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0])
    result = S.firth_fit(x, (x > 0).astype(float), ["x"])
    assert result["status"] == "ok" and 0 < result["terms"][1]["coef"] < 20


def test_firth_never_raises_on_large_perfect_separation():
    x = np.random.default_rng(20).normal(size=20000)
    assert S.firth_fit(x, (x > 0).astype(float), ["x"])["status"] in ("ok", "not_converged")


# ---------- data preparation ----------

def frame(**kw):
    base = {"types": ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT", "TRANSFER", "CASH_OUT"],
            "amount": [100.0, 1000.0, 50.0, 70.0, 20.0, 0.0, 500.0],
            "old": [100.0, 5000.0, 60.0, 0.0, 30.0, 0.0, 0.0],
            "new": [0.0, 4000.0, 10.0, 70.0, 10.0, 0.0, 0.0],
            "fraud": [1, 0, 0, 0, 0, 1, 0]}
    base.update(kw)
    return base


def test_prepare_keeps_only_transfer_and_cash_out_and_drops_zero_amounts():
    f = frame()
    p = S.prepare_fraud_regression_data(f["types"], f["amount"], f["old"], f["new"], f["fraud"])
    assert p["rows_other_types"] == 3 and p["rows_dropped_nonpositive_amount"] == 1
    assert p["rows_dropped_non_finite"] == 0
    assert list(p["log10_amount"]) == pytest.approx([2.0, 3.0, math.log10(500)])
    # emptied means oldbalanceOrg > 0 and newbalanceOrig == 0: row 3 has old = 0 and new = 0, so it is NOT emptied
    assert list(p["emptied"]) == [1.0, 0.0, 0.0] and list(p["fraud"]) == [1.0, 0.0, 0.0]


def test_prepare_drops_rows_with_nan_or_infinity_and_counts_them():
    f = frame(amount=[100.0, float("nan"), 50.0, 70.0, 20.0, float("inf"), 500.0])
    p = S.prepare_fraud_regression_data(f["types"], f["amount"], f["old"], f["new"], f["fraud"])
    assert p["rows_dropped_non_finite"] == 2 and len(p["log10_amount"]) == 2
    assert np.all(np.isfinite(p["log10_amount"]))


def test_prepare_does_not_count_a_dropped_other_type_row_as_non_finite():
    f = frame(old=[100.0, 5000.0, float("nan"), 0.0, 30.0, 0.0, 0.0])
    p = S.prepare_fraud_regression_data(f["types"], f["amount"], f["old"], f["new"], f["fraud"])
    assert p["rows_dropped_non_finite"] == 0 and p["rows_other_types"] == 3


def test_prepare_rejects_bad_labels_and_lengths():
    f = frame(fraud=[1, 0, 0, 0, 0, 1, 2])
    with pytest.raises(ValueError, match="0 and 1"):
        S.prepare_fraud_regression_data(f["types"], f["amount"], f["old"], f["new"], f["fraud"])
    f = frame()
    with pytest.raises(ValueError, match="same length"):
        S.prepare_fraud_regression_data(f["types"], f["amount"][:-1], f["old"], f["new"], f["fraud"])


def test_prepare_with_no_matching_rows_is_empty_not_an_error():
    p = S.prepare_fraud_regression_data(["PAYMENT"], [5.0], [10.0], [5.0], [0])
    assert len(p["fraud"]) == 0 and p["rows_other_types"] == 1


# ---------- the whole analysis ----------

def synthetic_prepared(n=30000, seed=21, leak=True):
    rng = np.random.default_rng(seed)
    kind = rng.choice(["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"], n, p=[.2, .3, .3, .15, .05])
    risky = np.isin(kind, ["TRANSFER", "CASH_OUT"])
    amount = 10 ** rng.normal(5.0, 0.8, n)
    emptied = rng.random(n) < 0.3
    log_odds = -7.0 + 0.9 * np.log10(amount) + (2.0 if leak else 3.0) * emptied
    fraud = (risky & (rng.random(n) < 1 / (1 + np.exp(-log_odds)))).astype(float)
    if not leak:
        fraud[~emptied] = 0.0
    old = np.where(emptied, amount, amount * 2)
    new = np.where(emptied, 0.0, amount)
    return S.prepare_fraud_regression_data(kind, amount, old, new, fraud)


def test_analysis_with_all_five_types_excludes_the_zero_fraud_types():
    prepared = synthetic_prepared()
    assert prepared["rows_other_types"] > 0
    result = S.fraud_regression_analysis(prepared)
    assert result["ml"]["status"] == "ok" and result["penalised"] is None
    assert result["population"]["n"] + result["population"]["rows_other_types"] == 30000
    assert result["population"]["fraud"] + result["population"]["legit"] == result["population"]["n"]
    table = result["emptied_table"]
    assert sum(table.values()) == result["population"]["n"]
    assert [t["name"] for t in result["ml"]["terms"]] == ["intercept", "log10_amount", "account_emptied"]
    assert math.log(result["ml"]["terms"][1]["or_lower"]) <= 0.9 <= math.log(result["ml"]["terms"][1]["or_upper"])
    assert set(result["vif"]) == {"log10_amount", "account_emptied"}
    assert result["linearity"]["r_squared"] > 0.9 and "rows_not_independent" in result["notes"]
    assert result["within_emptied"]["status"] == "ok"


def test_analysis_flags_a_nearly_separating_flag_and_adds_the_penalised_fit():
    result = S.fraud_regression_analysis(synthetic_prepared(leak=False))
    assert result["emptied_table"]["not_emptied_fraud"] == 0
    assert result["ml"]["status"] == "quasi_separation" and result["ml"]["terms"] == []
    assert result["penalised"]["status"] == "ok" and result["penalised"]["terms"][2]["coef"] > 3
    assert "ml_not_reliable" in result["notes"]
    assert result["within_emptied"]["status"] == "ok"      # the amount effect is still estimable among emptied rows


def test_analysis_amount_effect_among_emptied_rows_matches_the_full_model():
    result = S.fraud_regression_analysis(synthetic_prepared(n=60000))
    full = result["ml"]["terms"][1]["coef"]
    within = result["within_emptied"]["terms"][1]["coef"]
    assert within == pytest.approx(full, abs=0.15)


def test_analysis_on_tiny_or_degenerate_data_returns_statuses_not_exceptions():
    empty = S.prepare_fraud_regression_data(["PAYMENT"], [5.0], [10.0], [5.0], [0])
    result = S.fraud_regression_analysis(empty)
    assert result["ml"]["status"] == "too_few_rows" and result["linearity"] is None and result["vif"] is None
    assert result["within_emptied"]["status"] == "single_class"
    assert "vif_undefined" in result["notes"] and "linearity_not_checked" in result["notes"]
    one = S.prepare_fraud_regression_data(["TRANSFER"] * 40, np.arange(1.0, 41), np.arange(1.0, 41), np.zeros(40),
                                          np.arange(40) % 2)
    result = S.fraud_regression_analysis(one)          # every row is emptied: the flag is constant
    assert result["ml"]["status"] == "singular_design" and result["vif"] is None


def test_analysis_with_no_fraud_in_the_used_rows_reports_a_single_class():
    prepared = S.prepare_fraud_regression_data(["TRANSFER"] * 60, 10 ** np.linspace(2, 5, 60), np.full(60, 1e6),
                                               np.full(60, 5e5), np.zeros(60))
    assert S.fraud_regression_analysis(prepared)["ml"]["status"] == "single_class"


def test_the_analysis_result_has_no_per_row_data():
    result = S.fraud_regression_analysis(synthetic_prepared())
    def walk(value):
        if isinstance(value, dict):
            for v in value.values():
                yield from walk(v)
        elif isinstance(value, (list, tuple)):
            if len(value) > 50:
                raise AssertionError("a long list means row data leaked")
            for v in value:
                yield from walk(v)
        else:
            yield value
    assert all(not isinstance(v, np.ndarray) for v in walk(result))


def test_analysis_when_every_emptied_row_is_fraud_still_returns_statuses_and_a_finite_penalised_fit():
    kind = np.array(["TRANSFER"] * 400)
    rng = np.random.default_rng(22)
    amount = 10 ** rng.normal(4, 0.5, 400)
    emptied = rng.random(400) < 0.25
    fraud = emptied.astype(float)                       # the flag decides the label completely
    prepared = S.prepare_fraud_regression_data(kind, amount, np.where(emptied, amount, 2 * amount),
                                               np.where(emptied, 0.0, amount), fraud)
    result = S.fraud_regression_analysis(prepared)
    assert result["ml"]["status"] in ("quasi_separation", "perfect_separation")
    assert result["within_emptied"]["status"] == "single_class"
    assert result["penalised"]["status"] in ("ok", "not_converged")


def test_a_large_intercept_alone_is_not_separation():
    """With log10(amount) around 5 the intercept is far from zero; that is not a sign of separation
    (real PaySim: about -17)."""
    rng = np.random.default_rng(5)
    n = 200_000
    amount_log = rng.normal(5.0, 0.8, n)
    emptied = (rng.random(n) < 0.4).astype(float)
    logit = -17.0 + 1.5 * amount_log + 3.5 * emptied
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    assert 100 < y.sum() < n / 5
    fit = S.logistic_fit(np.column_stack([amount_log, emptied]), y, ["log10_amount", "account_emptied"])
    assert fit["status"] == "ok" and fit["converged"]
    assert abs(fit["terms"][0]["coef"]) > S.LARGE_COEFFICIENT
    assert fit["terms"][1]["coef"] == pytest.approx(1.5, abs=0.25)
    assert fit["terms"][2]["coef"] == pytest.approx(3.5, abs=0.4)


def test_a_nearly_separated_predictor_is_quasi_separation_by_the_size_check_alone():
    """No empty cell and a converged fit: only the slope-size check can notice this (1 to 3 labels flipped)."""
    rng = np.random.default_rng(3)
    for flipped in (1, 2, 3):
        x = rng.normal(size=4000)
        y = (x > 0).astype(float)
        y[np.flatnonzero(x > 2)[:flipped]] = 0.0
        fit = S.logistic_fit(x, y, ["x"])
        assert fit["status"] == "quasi_separation", flipped
        assert fit["warnings"] == [] and fit["terms"] == []


def test_a_zero_column_design_is_rejected_by_both_fits():
    for fit in (S.logistic_fit, S.firth_fit):
        with pytest.raises(ValueError, match="at least one column"):
            fit(np.zeros((20, 0)), np.array([0.0, 1.0] * 10))
