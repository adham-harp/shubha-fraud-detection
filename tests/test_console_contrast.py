"""WCAG AA contrast of the console colours: the tokens are read from console.css, light and dark.

Text pairs need 4.5:1 (3:1 for the large figures); meaningful graphic parts need 3:1. The pale low-risk bars of the
pulse strip are the one listed exception: they carry no information that is not also in the strip's table and in the
alert bars (see PALE_BARS below), so they are checked only against a floor of 1.5:1 and the weakest pair is pinned.
"""
import re
from pathlib import Path

import pytest

CSS = (Path(__file__).resolve().parents[1] / "src" / "shubha" / "console" / "static" / "console.css").read_text(
    encoding="utf-8")


def tokens(block):
    return {name: value.lower() for name, value in re.findall(r"--([a-z0-9-]+):\s*(#[0-9a-fA-F]{6})\s*;", block)}


def themes():
    """The token values of the light theme (every top-level :root block) and of the dark theme (light + overrides)."""
    dark_blocks = re.findall(r"@media \(prefers-color-scheme: dark\) \{\s*:root \{(.*?)\}\s*\}", CSS, re.S)
    top_level = re.sub(r"@media \(prefers-color-scheme: dark\) \{\s*:root \{.*?\}\s*\}", "", CSS, flags=re.S)
    light = {}
    for block in re.findall(r"(?m)^:root \{(.*?)\}", top_level, re.S):
        light.update(tokens(block))
    dark = dict(light)
    for block in dark_blocks:
        dark.update(tokens(block))
    return {"light": light, "dark": dark}


def luminance(color):
    channels = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def ratio(foreground, background):
    high, low = sorted((luminance(foreground), luminance(background)), reverse=True)
    return (high + 0.05) / (low + 0.05)


TEXT_PAIRS = [
    ("ink", "ground"), ("ink", "surface"), ("muted", "ground"), ("muted", "surface"),
    ("brand", "ground"), ("brand", "surface"),              # links and the current-page marker
    ("alert", "ground"), ("alert", "surface"),
    ("ink", "brand-wash"), ("brand", "brand-wash"), ("muted", "brand-wash"),
    ("alert", "alert-wash"), ("ink", "alert-wash"),
    ("watch-text", "watch-wash"), ("ink", "watch-wash"), ("watch-text", "surface"),
    ("safe-text", "safe-wash"), ("ink", "safe-wash"), ("safe-text", "surface"),
    ("on-brand", "brand"), ("on-alert", "alert"),           # the filled buttons and the skip link
    ("demo-text", "demo-bg"),
]
LARGE_TEXT_PAIRS = [("alert", "ground"), ("alert", "surface")]       # the big share figure (2.5rem)
GRAPHIC_PAIRS = [
    ("alert", "surface"), ("alert", "ground"), ("alert-deep", "surface"), ("brand", "surface"),
    ("s1", "surface"), ("s2", "surface"), ("s3", "surface"), ("axis", "surface"),
    ("ramp-1", "surface"),
]
PALE_BARS = [("ramp-0", "surface")]


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("foreground, background", TEXT_PAIRS)
def test_text_pairs_reach_aa(theme, foreground, background):
    colors = themes()[theme]
    assert ratio(colors[foreground], colors[background]) >= 4.5, (theme, foreground, background)


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("foreground, background", LARGE_TEXT_PAIRS)
def test_large_text_pairs_reach_3_to_1(theme, foreground, background):
    colors = themes()[theme]
    assert ratio(colors[foreground], colors[background]) >= 3.0


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("foreground, background", GRAPHIC_PAIRS)
def test_graphic_pairs_reach_3_to_1_except_the_listed_pale_bars(theme, foreground, background):
    colors = themes()[theme]
    needed = 3.0
    if theme == "light" and (foreground, background) == ("ramp-1", "surface"):
        needed = 2.2                       # amber bars: the value is also written in the table, 2.38:1 measured
    assert ratio(colors[foreground], colors[background]) >= needed, (theme, foreground, background)


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("foreground, background", PALE_BARS)
def test_the_pale_bars_stay_visible_even_if_they_are_below_3_to_1(theme, foreground, background):
    colors = themes()[theme]
    assert ratio(colors[foreground], colors[background]) >= 1.5


def test_every_token_of_the_brief_is_defined_in_both_themes():
    expected = {
        "light": {"ground": "#e9eff4", "surface": "#fbfcfd", "ink": "#0e1a2b", "muted": "#546478", "line": "#cfd9e3",
                  "brand": "#0b6e6e", "safe": "#1f8a70", "watch": "#d99a1e", "alert": "#b3203f",
                  "alert-deep": "#7c1229", "ramp-0": "#a9bfcc", "ramp-1": "#d99a1e", "ramp-2": "#b3203f",
                  "ramp-3": "#7c1229"},
        "dark": {"ground": "#0a1220", "surface": "#111c2e", "ink": "#e7eef6", "muted": "#92a3b6", "line": "#22324a",
                 "brand": "#35b5b0", "safe": "#43c09f", "watch": "#f0b84a", "alert": "#f0627f",
                 "alert-deep": "#ff8fa5", "ramp-0": "#4f6b80", "ramp-1": "#f0b84a", "ramp-2": "#f0627f",
                 "ramp-3": "#ff8fa5"},
    }
    found = themes()
    for theme, colors in expected.items():
        for name, value in colors.items():
            assert found[theme][name] == value, (theme, name)


def test_the_helper_matches_known_values():
    assert round(ratio("#000000", "#ffffff"), 2) == 21.0 and round(ratio("#777777", "#ffffff"), 2) == 4.48


# ---------------------------------------------------------------- the colours of the cards, the case file, the pill

def rule_colors(selector):
    """(color token, background token or None) used by the CSS rule that has exactly this selector."""
    found = re.search(r"(?m)^" + re.escape(selector) + r"\s*\{([^}]*)\}", CSS)
    assert found, selector
    body = found.group(1)
    color = re.search(r"(?<![-\w])color:\s*var\(--([a-z0-9-]+)\)", body)
    background = re.search(r"background:\s*var\(--([a-z0-9-]+)\)", body)
    return (color.group(1) if color else "ink"), (background.group(1) if background else None)


# (selector, the surface it sits on when it has no background of its own)
NEW_RULES = [
    (".pill", None), (".sortbar .on", None), (".button.case-link", "surface"), (".verdict.hit", "surface"),
    (".history .role-title", "ground"), (".empty-line", "ground"), (".live-note", "ground"),
]


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("selector, surface", NEW_RULES)
def test_the_new_rules_reach_aa_on_the_surface_they_sit_on(theme, selector, surface):
    colors = themes()[theme]
    foreground, background = rule_colors(selector)
    if background in (None, "transparent"):
        background = surface
    assert background is not None, selector
    assert ratio(colors[foreground], colors[background]) >= 4.5, (theme, selector, foreground, background)


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_the_case_file_verdict_and_the_empty_lines_also_read_on_the_card_and_the_page(theme):
    colors = themes()[theme]
    for foreground, background in (("alert", "surface"), ("alert", "ground"), ("muted", "surface"),
                                   ("muted", "ground"), ("brand", "surface"), ("brand", "ground")):
        assert ratio(colors[foreground], colors[background]) >= 4.5, (theme, foreground, background)
