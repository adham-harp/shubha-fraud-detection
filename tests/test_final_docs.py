"""Checks on the final-submission documents: every relative link and image resolves, the abstract has the required
length, and every path named in the traceability table exists."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOC_FILES = sorted((ROOT / "docs").glob("*.md")) + [ROOT / "README.md"]
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
FENCE = re.compile(r"^```.*?^```", re.S | re.M)
INLINE_CODE = re.compile(r"`[^`\n]*`")


def relative_targets(path):
    """The relative link and image targets of a markdown file (code blocks and inline code are ignored)."""
    text = INLINE_CODE.sub("", FENCE.sub("", path.read_text(encoding="utf-8")))
    for target in LINK.findall(text):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        yield target.split("#")[0].split("?")[0]


@pytest.mark.parametrize("doc", DOC_FILES, ids=lambda p: p.name)
def test_every_relative_link_and_image_resolves(doc):
    missing = [t for t in relative_targets(doc) if t and not (doc.parent / t).exists()]
    assert not missing, f"{doc.name} links to files that do not exist: {missing}"


def test_the_abstract_has_exactly_150_words():
    text = (ROOT / "docs" / "final_report.md").read_text(encoding="utf-8")
    abstract = text.split("## 2 Abstract")[1].split("## 3 Introduction")[0].strip()
    assert len(abstract.split()) == 150


def test_the_report_marks_what_the_team_must_fill_in():
    text = (ROOT / "docs" / "final_report.md").read_text(encoding="utf-8")
    assert "[to be filled by the team]" in text


def test_every_path_in_the_traceability_table_exists():
    doc = ROOT / "docs" / "traceability.md"
    targets = [t for t in relative_targets(doc) if t]
    assert len(targets) > 40
    assert all((doc.parent / t).exists() for t in targets)


def test_the_report_stylesheet_and_figures_are_small_and_present():
    assert (ROOT / "docs" / "report.css").exists()
    figures = sorted((ROOT / "docs" / "figures").glob("*.png"))
    assert figures
    assert all(f.stat().st_size < 600_000 for f in figures)
