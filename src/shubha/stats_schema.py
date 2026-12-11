"""The layout of the statistics file (statistics.json), shared by the writer and the Statistics page.

`python -m shubha.stats_report` writes the file and the console page reads it. Both sides use this module, which
holds only plain Python (no pandas, no scipy), so the console can import it without loading the analysis code.

SCHEMA is a whitelist: a leaf is one of the tags "num", "int", "str" or "bool"; a dict is a group of keys; a list
holding one item describes a list of such items. The file holds only aggregates (counts, estimates, intervals,
p-values): never a row, an account name or a transaction id.
"""
import math

SCHEMA_VERSION = 1
MAX_LIST_ITEMS = 100
MAX_TEXT = 300

_CORRELATION = {"method": "str", "r": "num", "n": "int", "lower": "num", "upper": "num", "p_value": "num",
                "ci_method": "str", "confidence": "num"}
_FIT = {"n": "int", "params": {"a": "num", "loc": "num", "scale": "num"}, "ks_d": "num", "ks_p": "num",
        "log_likelihood": "num", "aic": "num"}
_TERM = {"name": "str", "coef": "num", "se": "num", "z": "num", "p_value": "num", "odds_ratio": "num",
         "or_lower": "num", "or_upper": "num"}
_LOGISTIC = {"status": "str", "n": "int", "events": "int", "converged": "bool", "iterations": "int",
             "terms": [_TERM], "log_likelihood": "num", "null_log_likelihood": "num", "mcfadden_r2": "num",
             "aic": "num", "warnings": ["str"]}
_GROUP = {"mean": "num", "sd": "num", "median": "num", "median_amount": "num"}

SCHEMA = {
    "schema_version": "int",
    "meta": {"input_file": "str", "rows": "int", "sha256": "str", "date": "str", "git_commit": "str",
             "python": "str", "packages": {"numpy": "str", "pandas": "str", "scipy": "str", "statsmodels": "str"}},
    "groups": {"rows": "int", "zero_amount_rows": "int", "zero_amount_fraud": "int", "analysed_rows": "int",
               "fraud_n": "int", "legit_n": "int", "fraud_rate": "num", "fraud": _GROUP, "legit": _GROUP},
    "fits": {"fraud": {"norm": _FIT, "skewnorm": _FIT}, "legit": {"norm": _FIT, "skewnorm": _FIT}},
    "intervals": {"confidence": "num",
                  "wilson": [{"type": "str", "n": "int", "fraud": "int", "rate": "num", "lower": "num",
                              "upper": "num"}]},
    "difference": {
        "confidence": "num",
        "welch": {"t": "num", "df": "num", "p_value": "num", "diff": "num", "se": "num", "lower": "num",
                  "upper": "num", "ratio": "num", "ratio_lower": "num", "ratio_upper": "num"},
        "student": {"t": "num", "df": "num", "p_value": "num"},
        "sd_ratio": "num",
        "mann_whitney": {"u": "num", "p_value": "num"},
        "effect_sizes": {"cohens_d": "num", "cles": "num", "rank_biserial": "num"}},
    "association": {
        "chi_square": {"statistic": "num", "df": "int", "p_value": "num", "n": "int", "min_expected": "num",
                       "cells_below_five": "int"},
        "cramers_v": "num",
        "table": [{"type": "str", "legit": "int", "fraud": "int"}]},
    "correlation": {"rows": "int", "fraud": "int", "point_biserial": _CORRELATION, "spearman": _CORRELATION},
    "regression": {
        "confidence": "num",
        "population": {"rows_other_types": "int", "rows_dropped_non_finite": "int",
                       "rows_dropped_nonpositive_amount": "int", "n": "int", "fraud": "int", "legit": "int"},
        "emptied_table": {"emptied_fraud": "int", "emptied_legit": "int", "not_emptied_fraud": "int",
                          "not_emptied_legit": "int"},
        "ml": _LOGISTIC, "penalised": _LOGISTIC, "within_emptied": _LOGISTIC,
        "vif": {"log10_amount": "num", "account_emptied": "num"},
        "linearity": {"slope": "num", "intercept": "num", "r_squared": "num", "max_abs_gap": "num",
                      "bins": [{"lower_edge": "num", "upper_edge": "num", "n": "int", "events": "int",
                                "mean_x": "num", "log_odds": "num", "line_log_odds": "num"}]},
        "notes": ["str"]},
}


def _leaf(value, tag):
    """Return value when it is a valid leaf of this tag (finite numbers only), else None."""
    if tag == "bool":
        return value if isinstance(value, bool) else None
    if tag == "str":
        return value if isinstance(value, str) and len(value) <= MAX_TEXT else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if tag == "int":
        if isinstance(value, float):
            return int(value) if value.is_integer() else None
        return value
    return float(value) if isinstance(value, float) else value


def normalise(data, schema=SCHEMA):
    """Return data reshaped to the schema: unknown keys dropped, bad leaves None, missing groups filled with None.

    The result always has every key of the schema, so a template can read it without a key error. A leaf that is
    not a finite number, not a short text or not a bool (whatever the tag asks for) becomes None. Lists keep at most
    MAX_LIST_ITEMS valid items.
    """
    if isinstance(schema, str):
        return _leaf(data, schema)
    if isinstance(schema, list):
        items = data if isinstance(data, list) else []
        item_schema = schema[0]
        kept = []
        for item in items[:MAX_LIST_ITEMS]:
            if isinstance(item_schema, dict) and not isinstance(item, dict):
                continue
            value = normalise(item, item_schema)
            if value is not None:
                kept.append(value)
        return kept
    source = data if isinstance(data, dict) else {}
    return {key: normalise(source.get(key), sub) for key, sub in schema.items()}


def unexpected_keys(data, schema=SCHEMA, path="") -> list:
    """Return the paths of keys in data that the schema does not list (an empty list means the file is clean)."""
    found = []
    if isinstance(schema, dict) and isinstance(data, dict):
        for key, value in data.items():
            if key not in schema:
                found.append(f"{path}{key}")
            else:
                found.extend(unexpected_keys(value, schema[key], f"{path}{key}."))
    elif isinstance(schema, list) and isinstance(data, list):
        for number, item in enumerate(data):
            found.extend(unexpected_keys(item, schema[0], f"{path}[{number}]."))
    return found


def format_number(value, digits: int = 4) -> str:
    """Text for a number with a fixed count of decimals; 'n/a' for None or a value that is not a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def format_count(value) -> str:
    """Text for a whole number with thousands separators; 'n/a' when it is not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "n/a"
    return f"{int(round(value)):,}"


def format_percent(value, digits: int = 2) -> str:
    """Text for a share (0 to 1) as a percentage; 'n/a' when it is not a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def format_p(value) -> str:
    """Text for a p-value: 'below 1e-300' when it is 0 (the computer cannot store a smaller number), else scientific."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "n/a"
    if value <= 0:
        return "below 1e-300"
    if value >= 0.001:
        return f"{value:.4f}"
    return f"{value:.2e}"


def format_ratio(value) -> str:
    """Text for an odds ratio or a ratio: three decimals, or scientific notation when it is tiny or huge."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "n/a"
    if value != 0 and (abs(value) < 0.001 or abs(value) >= 1e6):
        return f"{value:.3e}"
    return f"{value:.3f}"
