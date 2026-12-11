"""Layout rules that keep the pages usable on a phone (found with a real browser at 320 to 1280 px)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "src" / "shubha" / "console" / "templates"
CSS = (ROOT / "src" / "shubha" / "console" / "static" / "console.css").read_text(encoding="utf-8")


def test_every_table_sits_in_a_focusable_scroll_region():
    """A wide table must scroll inside its own box and never make the whole page wider than the screen."""
    for path in sorted(TEMPLATES.glob("*.html")):
        text = path.read_text(encoding="utf-8")
        tables = len(re.findall(r"<table\b", text))
        region = r'<div class="scroll" tabindex="0" role="region" aria-label="[^"]+">\s*<table\b'
        wrapped = len(re.findall(region, text))
        assert tables == wrapped, f"{path.name}: {tables} tables, {wrapped} inside a scroll region"


def test_the_navigation_wraps_instead_of_running_off_the_screen():
    assert re.search(r"\.side-inner \{[^}]*flex-wrap: wrap", CSS)
    assert re.search(r"@media \(max-width: 56rem\) \{\s*\.shell \{ grid-template-columns: minmax\(0, 1fr\)", CSS)
    assert ".scroll { overflow-x: auto" in CSS


# ---------------------------------------------------------------- the sidebar shell, the menu and the scroll regions

def block(selector):
    """The declarations of the first rule that starts with this exact selector."""
    found = re.search(re.escape(selector) + r" \{([^}]*)\}", CSS)
    assert found, selector
    return found.group(1)


def test_the_page_is_one_column_below_56rem_and_a_sidebar_above():
    assert "grid-template-columns: var(--side-width) minmax(0, 1fr)" in block(".shell")
    assert re.search(r"@media \(max-width: 56rem\) \{\s*\.shell \{ grid-template-columns: minmax\(0, 1fr\)", CSS)
    assert "--side-width: 15rem" in CSS                                     # the sidebar is 240 px
    assert re.search(r"\.content \{[^}]*max-width: 68\.75rem", CSS)           # the content is at most 1100 px


def test_the_open_menu_is_a_panel_under_the_bar_that_can_scroll_and_never_widens_the_page():
    panel = re.search(r"\.menu\[open\] > \.menu-panel \{([^}]*)\}", CSS).group(1)
    for rule in ("position: absolute", "left: 0", "right: 0", "top: 100%", "overflow-y: auto", "max-height"):
        assert rule in panel, rule


def test_on_wide_screens_the_menu_content_is_always_shown_and_the_summary_is_hidden_only_where_supported():
    pattern = r"@media \(min-width: 56\.01rem\) \{\s*@supports selector\(::details-content\) \{(.*?)\}\s*\}\s*\}"
    wide = re.search(pattern, CSS, re.S).group(1)
    assert ".menu > summary { display: none; }" in wide and "content-visibility: visible" in wide


def test_the_menu_is_a_details_element_without_script_and_closed_at_first():
    base = (TEMPLATES / "base.html").read_text(encoding="utf-8")
    assert re.search(r'<details class="menu">\s*<summary>', base) and "<details class=\"menu\" open" not in base
    assert "<script" not in base and 'id="content"' in base and 'href="#content"' in base
    assert base.index('class="skip-link"') < base.index('<header class="side">')


def test_touch_targets_are_at_least_44_px_high():
    for selector in (".nav a", "button, .button", "button.quiet"):
        found = [m for m in re.findall(re.escape(selector) + r" \{([^}]*)\}", CSS) if "min-height" in m]
        assert found and all(float(re.search(r"min-height: ([\d.]+)rem", m).group(1)) >= 2.5 for m in found), selector
    assert re.search(r"@media \(max-width: 56rem\) \{[^@]*\.nav a \{ min-height: 2\.75rem", CSS)
    assert "min-height: 2.75rem" in block(".menu > summary")


def test_long_words_and_wide_content_cannot_push_the_page_wider_than_the_screen():
    assert "min-width: 0" in block(".facts div") and "overflow-wrap: anywhere" in block(".facts div")
    assert "overflow-x: auto" in block(".scroll")
    assert "grid-template-columns: minmax(0, 1fr)" in block(".shell.bare")
    assert re.search(r"\.pulse-svg \{[^}]*width: 100%", CSS) and re.search(r"svg\.chart \{[^}]*width: 100%", CSS)


def test_the_pulse_strip_animation_only_runs_when_motion_is_welcome_and_is_not_the_only_state():
    motion = re.search(r"@media \(prefers-reduced-motion: no-preference\) \{(.*?)\n\}\n@keyframes", CSS, re.S).group(1)
    for name in (".pulse-svg", ".figures > div", "animation: draw 700ms", "animation: rise 500ms"):
        assert name in motion, name
    assert "animation" not in CSS.split("@media (prefers-reduced-motion: no-preference)")[0].replace("@keyframes", "")


def test_the_overview_table_of_the_strip_sits_in_a_focusable_scroll_region():
    text = (TEMPLATES / "overview.html").read_text(encoding="utf-8")
    assert re.search(r'<div class="scroll" tabindex="0" role="region" aria-label="[^"]+">\s*<table>', text)
    assert "<details class=\"table-toggle\">" in text


def test_charts_use_text_of_at_least_12_px():
    sizes = [float(v) for v in re.findall(r"font: (\d+)px", block("svg.chart text"))]
    assert sizes and min(sizes) >= 12
    assert float(re.search(r"font-size: ([\d.]+)rem", block(".scale")).group(1)) >= 0.75    # the strip's 0, 50, 100%
