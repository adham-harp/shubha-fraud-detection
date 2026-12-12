"""The Statistics page (FR11, UC6): distribution fit, confidence intervals, tests, correlation and regression.

The page shows numbers that `python -m shubha.stats_report` computed once from the full cleaned data and saved in
src/shubha/console/data/statistics.json. This module only reads that file: it never imports the analysis code, never
reads the database and never computes a statistic. The file is read defensively: a missing, too big, unreadable or
malformed file (including NaN or infinity), a wrong version or a file without its main blocks gives a fixed
"not generated yet" page, never an error page; unknown keys are ignored and a value that is not a finite number is
shown as "n/a". Text from the file is only ever put into the page through Jinja's escaping.
"""
import json
import math
import stat
from pathlib import Path

from flask import render_template

from shubha.console import evidence
from shubha.stats_schema import (
    SCHEMA_VERSION,
    format_count,
    format_number,
    format_p,
    format_percent,
    format_ratio,
    normalise,
)

DEFAULT_PATH = Path(__file__).resolve().parent / "data" / "statistics.json"
MAX_BYTES = 1_000_000
STRAIGHT_LINE_R2 = 0.95   # rule of thumb for "the binned log-odds follow a straight line"
COMMAND = ("python -m shubha.stats_report --input data/processed/clean.csv "
           "--out src/shubha/console/data/statistics.json")
EMPTY_TEXT = {
    "missing": "The statistics file has not been generated yet.",
    "too_big": "The statistics file is too big to be the file the report writes.",
    "unreadable": "The statistics file could not be read.",
    "malformed": "The statistics file is not valid: it is not a JSON object or it holds a value that is not a number.",
    "version": "The statistics file has a different layout version than this page.",
    "incomplete": "The statistics file is missing its main blocks.",
}
FIT_STATUS_TEXT = {
    "ok": "The fit converged and every estimate and interval is finite.",
    "too_few_rows": "There were too few rows to fit the model.",
    "single_class": "Only one outcome occurs in these rows, so no model can be fitted.",
    "singular_design": "A predictor is constant or repeats another one, so the model cannot be fitted.",
    "quasi_separation": ("Quasi-separation: one predictor almost (or completely) decides the outcome, so maximum "
                         "likelihood has no finite answer for it. The maximum-likelihood odds ratios are "
                         "not reported."),
    "perfect_separation": ("Perfect separation: the predictors decide the outcome for every row, so maximum "
                           "likelihood has no finite answer."),
    "not_converged": "The fit did not converge, so its numbers are not reported.",
}
NOTE_TEXT = {
    "ml_not_reliable": "Maximum likelihood was not reliable here; the penalised fit is shown instead.",
    "rows_not_independent": ("Rows are not independent: the same accounts appear in many rows and PaySim fraud comes "
                             "as a transfer followed by a cash-out. Intervals and p-values are therefore too narrow."),
    "vif_undefined": "The overlap between the two predictors could not be computed.",
    "linearity_not_checked": "The linearity check could not be run on these rows.",
}
TERM_LABEL = {"intercept": "Intercept (baseline odds)", "log10_amount": "Amount, per tenfold increase",
              "account_emptied": "Sender account emptied (against not emptied)"}


def _reject_constant(_name):
    """json.loads hook: NaN, Infinity and -Infinity are not valid JSON numbers for this file."""
    raise ValueError("not a finite number")


def _finite_float(text):
    """json.loads hook: a number written like 1e999 is refused instead of becoming infinity."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("not a finite number")
    return value


def load_statistics(path):
    """Return (view, None) for a usable file or (None, reason) with reason a key of EMPTY_TEXT. Never raises."""
    path = Path(path)
    try:
        info = path.stat()
    except OSError:
        return None, "missing"
    if not stat.S_ISREG(info.st_mode):               # a directory, a device (/dev/zero) or a pipe is never read
        return None, "unreadable"
    if info.st_size > MAX_BYTES:
        return None, "too_big"
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_BYTES + 1)         # never more than the limit, whatever the file turns into
        if len(raw) > MAX_BYTES:
            return None, "too_big"
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None, "unreadable"
    try:
        data = json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float)
    except (ValueError, RecursionError):
        return None, "malformed"
    if not isinstance(data, dict):
        return None, "malformed"
    version = data.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        return None, "malformed"
    if version != SCHEMA_VERSION:
        return None, "version"
    view = normalise(data)
    needed = (view["meta"]["rows"], view["meta"]["sha256"], view["groups"]["fraud_n"], view["groups"]["legit_n"])
    if any(value is None for value in needed):
        return None, "incomplete"
    return view, None


def _size_label(value, cuts, names):
    """The word for |value| given increasing cut points; 'unknown' when the value is not a number."""
    if value is None:
        return "unknown"
    for cut, name in zip(cuts, names):
        if abs(value) < cut:
            return name
    return names[-1]


def effect_label(d):
    """Cohen's conventional words for |d|: negligible, small, medium, large."""
    return _size_label(d, (0.2, 0.5, 0.8, math.inf), ("negligible", "small", "medium", "large"))


def correlation_label(r):
    """Words for |r|: negligible, weak, moderate, strong (a rule of thumb, not a test)."""
    return _size_label(r, (0.1, 0.3, 0.5, math.inf), ("negligible", "weak", "moderate", "strong"))


def vif_label(vif):
    """Words for a variance inflation factor: low (below five), moderate (below ten) or high."""
    return _size_label(vif, (5.0, 10.0, math.inf), ("low", "moderate", "high"))


def derive(view):
    """Small words and numbers computed from the file's values for the text (no statistic is computed here)."""
    diff, corr = view["difference"], view["correlation"]
    reg = view["regression"]
    r = corr["point_biserial"]["r"]
    line = reg["linearity"]["r_squared"]
    return {
        "d_label": effect_label(diff["effect_sizes"]["cohens_d"]),
        "r_label": correlation_label(r), "rho_label": correlation_label(corr["spearman"]["r"]),
        "r_squared": None if r is None else r * r,
        "larger": None if diff["welch"]["diff"] is None else ("larger" if diff["welch"]["diff"] > 0 else "smaller"),
        "vif_label": {name: vif_label(value) for name, value in reg["vif"].items()},
        "chi_ok": view["association"]["chi_square"]["cells_below_five"] == 0
                  and view["association"]["chi_square"]["min_expected"] is not None,
        "fraud_types": [row["type"] for row in view["intervals"]["wilson"]
                        if row["fraud"] and row["type"] and row["type"] != "OVERALL"],
        "straight": None if line is None else line >= STRAIGHT_LINE_R2, "straight_cut": STRAIGHT_LINE_R2,
        "within_amount": next((t for t in reg["within_emptied"]["terms"] if t["name"] == "log10_amount"), None),
    }


def register(app, needs_login):
    """Add the /statistics route. app.config["STATISTICS_PATH"] (tests) overrides the default file location."""
    app.add_template_filter(format_number, "num")
    app.add_template_filter(format_count, "count")
    app.add_template_filter(format_percent, "pct")
    app.add_template_filter(format_p, "pval")
    app.add_template_filter(format_ratio, "ratio")
    app.add_template_filter(lambda name: TERM_LABEL.get(name, name if isinstance(name, str) else "n/a"), "term_label")
    app.add_template_filter(lambda status: FIT_STATUS_TEXT.get(status, "The fit status is not recognised."),
                            "fit_status_text")
    app.add_template_filter(lambda code: NOTE_TEXT.get(code), "note_text")

    @app.route("/statistics")
    @needs_login
    def statistics():
        view, reason = load_statistics(app.config.get("STATISTICS_PATH") or DEFAULT_PATH)
        if view is None:
            return render_template("statistics.html", view=None, empty_text=EMPTY_TEXT[reason], command=COMMAND)
        derived = derive(view)
        cards = evidence.findings(
            view, derived, lambda status: FIT_STATUS_TEXT.get(status, "The fit status is not recognised."))
        return render_template("statistics.html", view=view, derived=derived, command=COMMAND, cards=cards,
                               forest=evidence.forest_chart(view))
