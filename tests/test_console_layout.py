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
