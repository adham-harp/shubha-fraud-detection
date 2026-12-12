"""Small helpers shared by the chart code of the console pages (dashboard.py, performance.py, evidence.py).

Every function returns plain text or numbers that are safe to put into an SVG attribute: finite, one decimal, never
NaN or infinity. Nothing here reads a database or a file.
"""
import math

NICE_RATES = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
MAX_LABEL_CHARS = 24


def num(value):
    """A number for an SVG attribute: finite, one decimal; anything else is drawn as 0.0 (never NaN)."""
    return f"{value:.1f}" if isinstance(value, (int, float)) and math.isfinite(value) else "0.0"


def unit(value):
    """A ratio that is drawn: clamped to 0..1, never NaN."""
    return min(1.0, max(0.0, value)) if isinstance(value, (int, float)) and math.isfinite(value) else 0.0


def percent(ratio, digits=2):
    """A ratio as text such as '12.34%'; 'n/a' when it is not a finite number."""
    if not isinstance(ratio, (int, float)) or isinstance(ratio, bool) or not math.isfinite(ratio):
        return "n/a"
    return f"{ratio * 100:.{digits}f}%"


def count_text(value):
    """A whole number with thousands separators."""
    return f"{int(value):,}"


def short(text):
    """A label that fits the chart: the first MAX_LABEL_CHARS characters (the table keeps the full text)."""
    return text if len(text) <= MAX_LABEL_CHARS else text[:MAX_LABEL_CHARS - 3] + "..."


def nice_rate_max(top):
    """The smallest axis end from NICE_RATES that is at least top."""
    return next((v for v in NICE_RATES if v >= top), 1.0)


def nice_count_max(top):
    """The smallest 1, 2, 5 times a power of ten that is at least top (and at least 1)."""
    top = max(1, top)
    base = 10 ** (len(str(top)) - 1)
    return next(m * base for m in (1, 2, 5, 10) if m * base >= top)
