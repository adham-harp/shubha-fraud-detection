"""Tests for the pipeline diagram on the About page: fixed words only, no digit in the text, a text alternative,
finite numbers, nothing outside the picture, and the page rules that About already had."""
import ast
import math
import re
from pathlib import Path

import pytest

from shubha.console import about
from tests.test_console import build_db, login, make_console

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "src" / "shubha" / "console"
EXPECTED_ORDER = ["Raw CSV", "Clean", "Split", "Model and rules", "API", "Console", "Analyst decision",
                  "Next model version"]


@pytest.fixture
def page(tmp_path):
    build_db(tmp_path / "a.db", [{"step": 1}])
    client = make_console(tmp_path / "a.db")
    login(client)
    response = client.get("/about")
    assert response.status_code == 200
    return response.get_data(as_text=True)


def diagram(page):
    return re.search(r'<svg class="chart diagram".*?</svg>', page, re.S).group(0)


# ---------- the data ----------

def test_the_steps_are_in_the_pipeline_order_of_the_project():
    assert [label for label, _, _ in about.PIPELINE] == EXPECTED_ORDER
    assert [n["label"] for n in about.pipeline()["nodes"]] == EXPECTED_ORDER


def test_every_label_and_caption_is_plain_words_without_a_digit():
    for label, caption, kind in about.PIPELINE:
        assert not re.search(r"[0-9]", label + caption) and kind in {"data", "model", "human"}
        assert len(label) <= 20 and len(caption) <= 22               # short enough for the node at 12 px text


def test_exactly_one_step_is_a_human_step_and_it_is_the_analyst_decision():
    assert [label for label, _, kind in about.PIPELINE if kind == "human"] == ["Analyst decision"]


def test_the_nodes_fit_the_viewbox_and_do_not_overlap():
    data = about.pipeline()
    boxes = [(n["x"], n["y"], n["x"] + n["width"], n["y"] + n["height"]) for n in data["nodes"]]
    for x1, y1, x2, y2 in boxes:
        assert 0 <= x1 < x2 <= data["width"] and 0 <= y1 < y2 <= data["height"]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1], (a, b)


def test_the_text_sits_inside_its_node():
    for node in about.pipeline()["nodes"]:
        assert node["x"] < node["text_x"] < node["x"] + node["width"]
        assert node["y"] < node["label_y"] < node["caption_y"] < node["y"] + node["height"]


def test_there_is_an_arrow_between_every_pair_of_neighbours_in_a_row_and_one_elbow_and_one_loop():
    data = about.pipeline()
    assert len(data["arrows"]) == 2 * (about.PER_ROW - 1)
    assert data["elbow"]["d"].startswith("M") and data["loop"]["d"].startswith("M")


def test_every_path_number_is_finite_and_inside_the_picture():
    data = about.pipeline()
    paths = [a["d"] for a in data["arrows"]] + [data["elbow"]["d"], data["loop"]["d"]]
    for d in paths:
        assert re.fullmatch(r"[MHV0-9 ]+", d), d
        for number in re.findall(r"\d+", d):
            assert math.isfinite(float(number)) and 0 <= float(number) <= max(data["width"], data["height"])


# ---------- the page ----------

def test_the_diagram_is_on_the_page_with_a_title_a_description_and_a_role(page):
    svg = diagram(page)
    assert 'role="img"' in svg and 'aria-labelledby="pipe-title pipe-desc"' in svg
    assert re.search(r'<title id="pipe-title">[^<]+</title>', svg) and re.search(r'<desc id="pipe-desc">', svg)
    desc = re.search(r'<desc id="pipe-desc">(.*?)</desc>', svg, re.S).group(1)
    positions = [desc.index(label) for label in EXPECTED_ORDER]
    assert positions == sorted(positions)
    assert "feeds back into the model" in desc


def test_every_step_is_written_as_text_in_the_picture(page):
    svg = diagram(page)
    for label, caption, _ in about.PIPELINE:
        assert f">{label}</text>" in svg and f">{caption}</text>" in svg


def test_a_text_alternative_lists_the_same_steps_in_order(page):
    block = re.search(r'<details class="table-toggle">\s*<summary>The same steps as a list</summary>(.*?)</details>',
                      page, re.S).group(1)
    items = re.findall(r"<li><strong>([^<]+)</strong>: ([^<]+)\.</li>", block)
    assert [i[0] for i in items] == EXPECTED_ORDER
    assert [i[1] for i in items] == [c for _, c, _ in about.PIPELINE]
    assert "<ol>" in block


def test_the_page_still_shows_no_digit_at_all_in_its_text(page):
    inner = re.search(r"<main\b[^>]*>(.*)</main>", page, re.S).group(1)
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", inner))
    assert not re.search(r"[0-9٠-٩０-９%]", text), re.findall(r".{20}[0-9].{20}", text)


def test_the_svg_attributes_are_numeric_and_finite_and_there_is_no_namespace_or_external_address(page):
    svg = diagram(page)
    for name, value in re.findall(r'\s(x|y|x1|x2|y1|y2|cx|cy|r|rx|ry|width|height)="([^"]*)"', svg):
        assert math.isfinite(float(value)) and float(value) >= 0, (name, value)
    assert not re.search(r"https?://|xmlns|<style|\sstyle\s*=|\son[a-z]+\s*=|javascript:", svg, re.I)
    arrows = len(about.pipeline()["arrows"]) + 2                              # the straight ones, the elbow, the loop
    assert re.findall(r'url\(([^)]*)\)', svg) == ["#arrow-head"] * arrows    # only the marker of this picture


def test_the_marker_it_points_to_exists_once(page):
    assert page.count('id="arrow-head"') == 1


def test_heading_order_and_the_new_section_heading(page):
    levels = [int(n) for n in re.findall(r"<h([1-6])[ >]", page)]
    assert levels[0] == 1 and levels.count(1) == 1 and all(b - a <= 1 for a, b in zip(levels, levels[1:]))
    assert "<h2>From the raw file to the next model</h2>" in page


def test_the_diagram_sits_in_a_labelled_focusable_region_with_a_swipe_hint(page):
    assert '<div class="chart-scroll" tabindex="0" role="region" aria-label="Pipeline diagram">' in page
    assert '<p class="swipe">Swipe sideways to see the whole diagram; the list below has the same steps.</p>' in page


def test_the_page_has_one_current_nav_marker_one_main_and_no_inline_script(page):
    assert page.count('aria-current="page"') == 1 and page.count("<main") == 1
    assert not re.search(r"<script|<style", page)


def test_the_page_is_not_cached_and_needs_login(tmp_path):
    build_db(tmp_path / "a.db", [{"step": 1}])
    client = make_console(tmp_path / "a.db")
    assert client.get("/about").status_code == 302
    login(client)
    response = client.get("/about")
    assert response.headers["Cache-Control"] == "no-store" and "'self'" in response.headers["Content-Security-Policy"]


def test_the_about_module_still_reads_no_database_and_no_label():
    tree = ast.parse((CONSOLE / "about.py").read_text(encoding="utf-8"))
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {(n.module or "") + "." + a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                 for a in n.names}
    assert imported == {"flask.render_template"}
    assert not re.search(r"fraud_labels|is_fraud", (CONSOLE / "about.py").read_text(encoding="utf-8"))


def test_the_css_colours_every_node_kind_by_meaning_in_both_themes():
    css = (CONSOLE / "static" / "console.css").read_text(encoding="utf-8")
    for kind in ("data", "model", "human"):
        rule = rf"svg\.chart \.node\.{kind} \{{[^}}]*fill: var\(--[a-z-]+\);[^}}]*stroke: var\(--[a-z-]+\)"
        assert re.search(rule, css)
    assert "var(--watch-wash)" in css and css.count("prefers-color-scheme: dark") >= 2
