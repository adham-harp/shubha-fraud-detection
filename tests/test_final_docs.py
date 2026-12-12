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


# ---------- the test counts written in the documents must agree with each other ----------

SUMMARY = re.compile(r"(\d[\d,]*) passed, (\d+) skipped, (\d+) xfailed")
STALE_COUNTS = ("3,926", "3926")                      # the count of the first final run: it must not survive anywhere


def doc_text(name):
    return (ROOT / "docs" / name).read_text(encoding="utf-8")


def stated_runs(name):
    """The (passed, skipped, xfailed) triples that a document states, as integers."""
    return [tuple(int(part.replace(",", "")) for part in match) for match in SUMMARY.findall(doc_text(name))]


def test_the_number_audit_states_one_full_run():
    runs = stated_runs("number_audit.md")
    assert len(runs) == 1 and runs[0][0] > 1000


@pytest.mark.parametrize("name", ["final_report.md", "traceability.md", "ai_use_statement.md"])
def test_every_document_states_the_passed_count_of_the_number_audit(name):
    audited = stated_runs("number_audit.md")[0]
    stated = stated_runs(name)
    assert stated, f"{name} does not state the result of the full run"
    assert all(run == audited for run in stated), (name, stated, audited)


def test_the_stale_test_count_appears_nowhere_in_the_documents():
    for path in sorted((ROOT / "docs").glob("*.md")) + [ROOT / "README.md", ROOT / "ROADMAP.md"]:
        text = path.read_text(encoding="utf-8")
        assert not any(stale in text for stale in STALE_COUNTS), path.name


def test_the_number_of_test_files_in_the_documents_is_the_real_one():
    real = len(list((ROOT / "tests").glob("test_*.py")))
    audit = re.search(r"(?m)^\| Test files \|.*\| (\d+) \|$", doc_text("number_audit.md"))
    assert audit and int(audit.group(1)) == real
    for name in ("final_report.md", "traceability.md", "number_audit.md"):
        counts = {int(n) for n in re.findall(r"(\d+) test files", doc_text(name))}
        assert counts == {real}, (name, counts, real)
