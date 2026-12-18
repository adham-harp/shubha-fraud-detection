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
TERM_LABEL = {"new_device": "New device", "location_change": "Location change", "new_recipient": "New recipient",
              "recipient_reports_1plus": "Recipient reported (1 or more)",
              "failed_logins_1plus": "Failed sign-ins (1 or more)",
              "log2_amount_vs_avg": "Amount vs usual, per doubling",
              "tx_count_1h_2plus": "2 or more transactions in the last hour"}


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
    """One row per odds ratio of the fit when it converged (the intercept is a baseline, not an effect)."""
    fit = view["regression"]["fit"]
    rows = []
    if fit["status"] != "ok":
        return rows
    for term in fit["terms"] or []:
        if term["name"] == "intercept":
            continue
        ratio, low, high = term["odds_ratio"], term["or_lower"], term["or_upper"]
        drawn = usable_ratio(ratio, low, high)
        label = TERM_LABEL.get(term["name"], term["name"] if isinstance(term["name"], str) else NOT_AVAILABLE)
        rows.append({
            "label": label, "label_short": short(label), "drawn": drawn, "ratio": ratio, "low": low, "high": high,
            "ratio_text": format_ratio(ratio), "low_text": format_ratio(low), "high_text": format_ratio(high),
            "crosses_one": bool(drawn and low <= 1 <= high)})
    return rows


def forest_chart(view):
    """Rows, axis and shapes of the forest plot from the statistics view;
    rows is empty when the fit did not converge."""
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
        row.update({"label_y": num(top + 22), "mid": num(top + 22), "cap_top": num(top + 15),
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
            "summary": "; ".join(f"{r['label_short']} {r['value']}" for r in rows)}


def _term(view, name):
    """The odds-ratio term of this name from the fit, or None when the fit did not converge or it is not drawable."""
    fit = view["regression"]["fit"]
    if fit["status"] != "ok":
        return None
    for term in fit["terms"] or []:
        if term["name"] == name and usable_ratio(term["odds_ratio"], term["or_lower"], term["or_upper"]):
            return term
    return None


def _rate(view, variable, value):
    return next((r["rate"] for r in view["rates"] if r["variable"] == variable and r["value"] == value), None)


def _other(view, name):
    return next((o for o in view["association"]["others"] if o["name"] == name), None)


def _odds_card(view, key, title, name, subject, conf, extra=""):
    term = _term(view, name)
    if term is None:
        return {"key": key, "title": title, "figure": NOT_AVAILABLE,
                "text": "The odds ratio is not available: the fit did not converge or is not in the statistics file.",
                "caveat": None}
    return {"key": key, "title": title, "figure": f"{fmt(term['odds_ratio'], 1)} times the odds",
            "text": (f"With the other five signs held fixed, {subject} goes with about {fmt(term['odds_ratio'], 1)} "
                     f"times the odds of fraud ({conf} interval {fmt(term['or_lower'], 1)} to "
                     f"{fmt(term['or_upper'], 1)}).{extra}"),
            "caveat": "The sample is about 39% fraud by design and the patterns are the ones written in the data "
                      "specification, so this shows the model can recover them, not that real fraud looks like this."}


def findings(view, derived):
    """The four finding cards: dicts of key, title, figure, text and an optional caveat, all fixed wording."""
    conf = format_percent(view["intervals"]["confidence"], 0)
    welch, eff = view["difference"]["welch"], view["difference"]["effect_sizes"]
    groups = view["groups"]
    cards = []
    if welch["ratio"] is None:
        cards.append({"key": "amount", "title": "Amount compared with the usual amount", "figure": NOT_AVAILABLE,
                      "text": "The comparison is not in the statistics file.", "caveat": None})
    else:
        cards.append({
            "key": "amount", "title": "Fraud amounts are larger than the customer's usual amount",
            "figure": f"{fmt(groups['fraud']['median_ratio'], 2)} times usual",
            "text": (f"The typical fraud is {fmt(groups['fraud']['median_ratio'], 2)} times the customer's usual "
                     f"amount, the typical legitimate payment {fmt(groups['legit']['median_ratio'], 2)} times. On the "
                     f"log scale the ratio of the two is {fmt(welch['ratio'], 2)} ({conf} interval "
                     f"{fmt(welch['ratio_lower'], 2)} to {fmt(welch['ratio_upper'], 2)}); Cohen's d is "
                     f"{fmt(eff['cohens_d'], 2)}, a {derived['d_label']} effect."),
            "caveat": None})
    device = _other(view, "new_device")
    new_rate, known_rate = _rate(view, "new_device", "new device"), _rate(view, "new_device", "known device")
    card = _odds_card(view, "device", "A new device goes with fraud", "new_device", "a new device", conf)
    if device and new_rate is not None and known_rate is not None:
        card["text"] = (f"Fraud is {format_percent(new_rate, 1)} of the payments from a new device and "
                        f"{format_percent(known_rate, 1)} of those from a known device (Cramer's V "
                        f"{fmt(device['cramers_v'], 2)}). " + card["text"])
    cards.append(card)
    cards.append(_odds_card(view, "recipient", "A reported recipient goes with fraud", "recipient_reports_1plus",
                            "a recipient with at least one earlier fraud report", conf))
    rows = sorted((r for r in view["intervals"]["wilson"] if r["type"] != "OVERALL" and r["rate"] is not None),
                  key=lambda r: r["rate"])
    if rows:
        low, high = rows[0], rows[-1]
        cards.append({
            "key": "type", "title": "Fraud rates differ by transaction type",
            "figure": f"{format_percent(low['rate'], 0)} to {format_percent(high['rate'], 0)}",
            "text": (f"{high['type']} has the highest fraud rate ({format_percent(high['rate'], 1)}) and "
                     f"{low['type']} the lowest ({format_percent(low['rate'], 1)}); Cramer's V is "
                     f"{fmt(view['association']['cramers_v'], 2)}."),
            "caveat": "The rates per type were chosen by the team when it wrote the data specification."})
    else:
        cards.append({"key": "type", "title": "Fraud rates by transaction type", "figure": NOT_AVAILABLE,
                      "text": "The rates are not in the statistics file.", "caveat": None})
    return cards
