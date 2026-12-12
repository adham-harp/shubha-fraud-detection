"""What the Evidence page says in plain words: four finding cards and a forest plot of the odds ratios.

Everything here is worked out from the saved statistics file only (statistics_page.load_statistics and derive):
no statistic is computed, no database is read and no number is invented. A value that is missing or not finite
is shown as the fixed text n/a and gets no mark. The forest plot is inline SVG with a logarithmic axis; every number
put into an attribute is finite.
"""
import math

from shubha.console.charts import num, short
from shubha.stats_schema import format_count, format_number, format_percent, format_ratio, is_finite_number

NOT_AVAILABLE = "n/a"
RATIO_MIN, RATIO_MAX = 1e-12, 1e12           # an odds ratio outside this range is shown as n/a and gets no mark
BIG_NUMBER = 1e6                              # from here on a figure is written with three significant digits
FOREST_VIEW_W, FOREST_LABEL_X, FOREST_LEFT, FOREST_WIDTH = 640, 190, 200, 240
FOREST_ROW, FOREST_TOP = 44, 34
FOREST_VALUE_X = 452
MAX_TICKS = 8
FIT_NAMES = (("ml", "maximum likelihood"), ("penalised", "penalised (Firth)"),
             ("within_emptied", "emptied accounts only"))
SHORT_TERM = {"log10_amount": "Amount, tenfold increase", "account_emptied": "Account emptied"}
LINE_HOLDS = "consistent with a straight line, by the rule of thumb of R-squared at least {cut}"
LINE_FAILS = "the log-odds look curved, so a straight-line term is a rough summary"
LINE_UNKNOWN = "The linearity check could not be run on these rows."


def positive(value):
    """True for a finite number from RATIO_MIN to RATIO_MAX (the values a log axis can show without overflow)."""
    return is_finite_number(value) and RATIO_MIN <= value <= RATIO_MAX


def fmt(value, digits):
    """format_number, but a figure of a million or more is written as three significant digits (never 300 digits)."""
    if is_finite_number(value) and abs(value) >= BIG_NUMBER:
        return f"{value:.3g}"
    return format_number(value, digits)


def fmt_count(value):
    """format_count, but a count of a million million or more is written as three significant digits."""
    if is_finite_number(value) and abs(value) >= 1e15:
        return f"{value:.3g}"
    return format_count(value)


def usable_ratio(ratio, low, high):
    """True when the odds ratio and its interval can be drawn: all positive and finite, low <= ratio <= high."""
    return positive(ratio) and positive(low) and positive(high) and low <= ratio <= high


def log_axis(rows):
    """(low exponent, high exponent) of a base-ten axis that holds every drawn interval and the value 1."""
    values = [1.0]
    for row in rows:
        if row["drawn"]:
            values += [row["low"], row["high"]]
    low_exp, high_exp = math.floor(math.log10(min(values))), math.ceil(math.log10(max(values)))
    if low_exp == 0:
        low_exp = -1                    # the line at one never sits on the edge: the empty side shows the direction
    if high_exp == 0:
        high_exp = 1
    return low_exp, high_exp


def tick_text(exponent):
    """The label of the tick 10**exponent: plain digits for a small power, 1eN for a large one."""
    return f"{10.0 ** exponent:g}" if -3 <= exponent <= 4 else f"1e{exponent}"


def forest_rows(view):
    """One row per odds ratio of the fits that converged (the intercept is a baseline, not an effect)."""
    rows = []
    for key, fit_name in FIT_NAMES:
        fit = view["regression"][key]
        if fit["status"] != "ok":
            continue
        for term in fit["terms"] or []:
            if term["name"] == "intercept":
                continue
            ratio, low, high = term["odds_ratio"], term["or_lower"], term["or_upper"]
            drawn = usable_ratio(ratio, low, high)
            label = SHORT_TERM.get(term["name"], term["name"] if isinstance(term["name"], str) else NOT_AVAILABLE)
            rows.append({
                "label": label, "label_short": short(label),
                "fit": fit_name, "drawn": drawn, "ratio": ratio, "low": low, "high": high,
                "ratio_text": format_ratio(ratio), "low_text": format_ratio(low), "high_text": format_ratio(high),
                "crosses_one": bool(drawn and low <= 1 <= high)})
    return rows


def forest_chart(view):
    """Rows, axis and shapes of the forest plot from the statistics view; rows is empty when no fit converged."""
    rows = forest_rows(view)
    if not rows:
        return {"empty": True, "rows": []}
    low_exp, high_exp = log_axis(rows)
    span = high_exp - low_exp

    def at_exponent(exponent):
        position = (exponent - low_exp) / span
        return FOREST_LEFT + min(1.0, max(0.0, position)) * FOREST_WIDTH

    def x(value):
        return at_exponent(math.log10(value))

    for index, row in enumerate(rows):
        top = FOREST_TOP + index * FOREST_ROW
        row.update({"label_y": num(top + 18), "fit_y": num(top + 34), "mid": num(top + 22), "cap_top": num(top + 15),
                    "cap_bottom": num(top + 29), "value_y": num(top + 26)})
        if row["drawn"]:
            row.update({"cx": num(x(row["ratio"])), "lo": num(x(row["low"])), "hi": num(x(row["high"])),
                        "cls": "s3" if row["crosses_one"] else "s1",
                        "value": f"{row['ratio']:.3g} ({row['low']:.3g} to {row['high']:.3g})"})
        else:
            row.update({"value": NOT_AVAILABLE})
    step = max(1, math.ceil(span / MAX_TICKS))
    axis_y = FOREST_TOP + len(rows) * FOREST_ROW
    ticks = [{"x": num(at_exponent(k)), "text": tick_text(k)} for k in range(low_exp, high_exp + 1, step)]
    one = num(x(1.0))
    return {"empty": False, "rows": rows, "ticks": ticks, "axis_y": num(axis_y), "tick_y": num(axis_y + 18),
            "dir_y": num(axis_y + 40), "one_x": one, "one_label_y": num(FOREST_TOP - 14),
            "ref_top": num(FOREST_TOP - 8),
            "height": num(axis_y + 50), "width": FOREST_VIEW_W, "left": FOREST_LEFT,
            "right": num(FOREST_LEFT + FOREST_WIDTH), "label_x": FOREST_LABEL_X, "value_x": FOREST_VALUE_X,
            "drawn": sum(1 for r in rows if r["drawn"]),
            "summary": "; ".join(f"{r['label_short']} ({r['fit']}) {r['value']}" for r in rows)}


def _fit_for_emptied(view):
    """(fit name, its account_emptied term) from the first converged fit that has one, else (None, None)."""
    for key, name in FIT_NAMES[:2]:
        fit = view["regression"][key]
        if fit["status"] == "ok":
            for term in fit["terms"] or []:
                if term["name"] == "account_emptied":
                    return name, term
    return None, None


def _direction(ratio):
    """'higher', 'lower' or 'the same' for an odds ratio above, below or equal to one."""
    return "higher" if ratio > 1 else "lower" if ratio < 1 else "the same"


def findings(view, derived, fit_status_text):
    """The four finding cards: dicts of key, title, figure, text and an optional caveat, all fixed wording."""
    conf = format_percent(view["intervals"]["confidence"], 0)
    welch, eff = view["difference"]["welch"], view["difference"]["effect_sizes"]
    cards = []
    # 1. are fraud amounts larger
    if welch["ratio"] is None:
        cards.append({"key": "amount", "title": "Fraud amounts compared with legitimate ones",
                      "figure": NOT_AVAILABLE, "text": "The comparison is not in the statistics file.", "caveat": None})
    else:
        cards.append({
            "key": "amount", "title": f"Fraud amounts are {derived['larger'] or 'different'}",
            "figure": f"{fmt(welch['ratio'], 1)} times",
            "text": (f"A typical fraud amount is about {fmt(welch['ratio'], 1)} times a typical legitimate "
                     f"one ({conf} interval {fmt(welch['ratio_lower'], 2)} to "
                     f"{fmt(welch['ratio_upper'], 2)}). Cohen's d is {fmt(eff['cohens_d'], 2)}, "
                     f"a {derived['d_label']} effect."),
            "caveat": None})
    # 2. the emptied account
    fit_name, term = _fit_for_emptied(view)
    pop, table = view["regression"]["population"], view["regression"]["emptied_table"]
    if term is None or not usable_ratio(term["odds_ratio"], term["or_lower"], term["or_upper"]):
        cards.append({"key": "emptied", "title": "An emptied sender account",
                      "figure": NOT_AVAILABLE,
                      "text": fit_status_text(view["regression"]["ml"]["status"]), "caveat": None})
    else:
        cards.append({
            "key": "emptied", "title": f"An emptied sender account goes with {_direction(term['odds_ratio'])} odds",
            "figure": f"{fmt(term['odds_ratio'], 1)} times the odds",
            "text": (f"Among transfers and cash-outs, fraud has about {fmt(term['odds_ratio'], 1)} times the "
                     f"odds when the sender's account is emptied ({conf} interval "
                     f"{fmt(term['or_lower'], 1)} to {fmt(term['or_upper'], 1)}, {fit_name} fit), "
                     f"with the amount held fixed. Of the {fmt_count(pop['fraud'])} fraud rows used, "
                     f"{fmt_count(table['emptied_fraud'])} emptied the account."),
            "caveat": "PaySim fraud almost always empties the sender's account: this describes the simulator's "
                      "rules, not real wallets."})
    # 3. the size of the correlation
    point = view["correlation"]["point_biserial"]
    if point["r"] is None:
        cards.append({"key": "correlation", "title": "Amount and the fraud flag", "figure": NOT_AVAILABLE,
                      "text": "The correlation is not in the statistics file.", "caveat": None})
    else:
        cards.append({
            "key": "correlation", "title": f"The straight correlation with the amount is {derived['r_label']}",
            "figure": f"r = {fmt(point['r'], 3)}",
            "text": (f"The point-biserial correlation is {fmt(point['r'], 4)} ({conf} interval "
                     f"{fmt(point['lower'], 4)} to {fmt(point['upper'], 4)}); the amount explains "
                     f"about {format_percent(derived['r_squared'], 2)} of the variation of the fraud flag."),
            "caveat": "A rare yes-or-no flag limits how large any correlation can be, so a small value does not mean "
                      "the amount is unimportant: compare it with the first card."})
    # 4. does the straight-line assumption hold
    line = view["regression"]["linearity"]
    if derived["straight"] is None:
        title, figure, text = ("The straight-line assumption was not checked", NOT_AVAILABLE, LINE_UNKNOWN)
    else:
        title = ("The straight-line assumption holds" if derived["straight"]
                 else "The straight-line assumption looks doubtful")
        figure = f"R-squared {fmt(line['r_squared'], 2)}"
        words = LINE_HOLDS.format(cut=fmt(derived["straight_cut"], 2)) if derived["straight"] else LINE_FAILS
        text = (f"The log-odds of fraud against the logarithm of the amount, in {len(line['bins'] or [])} groups: "
                f"the largest gap between a group and the straight line is {fmt(line['max_abs_gap'], 2)} "
                f"log-odds units ({words}). {fit_status_text(view['regression']['ml']['status'])}")
    cards.append({"key": "line", "title": title, "figure": figure, "text": text, "caveat": None})
    return cards
