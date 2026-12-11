"""Rules every console page must keep whatever the design looks like (the shell, the markup rules, the CSS rules).

These tests do not name a label, a class of the shell or a layout, so they hold for the old top bar and for the
sidebar shell alike: exactly one current page, the first <nav> is the main navigation, one h1, the demo banner first
in <body>, tables inside scroll regions, numeric finite SVG attributes, no external address, no preloaded resource,
no inline style or script.
"""
import math
import re
from pathlib import Path

import pytest

from tests.test_console import build_db, login, make_console

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "src" / "shubha" / "console"
PAGES = ["/overview", "/queue", "/dashboard", "/threshold", "/statistics", "/try", "/about"]
MAIN_LINKS = ["/overview", "/queue", "/dashboard", "/threshold", "/statistics", "/try", "/about"]
SVG_NUMBER_ATTRIBUTES = ("x", "y", "x1", "x2", "y1", "y2", "cx", "cy", "r", "rx", "ry", "width", "height")


@pytest.fixture
def client(tmp_path):
    path = tmp_path / "d.db"
    build_db(path, [{"p": 0.95, "label": 1}, {"p": 0.2, "label": 0, "verdict": "NOT_FRAUD"}, {"p": 0.99, "label": 1}])
    c = make_console(path, demo=True)
    login(c)
    return c


def html_of(client, path):
    response = client.get(path)
    assert response.status_code == 200, path
    return response.get_data(as_text=True)


@pytest.mark.parametrize("path", PAGES)
def test_exactly_one_current_page_and_the_first_nav_is_the_main_navigation(client, path):
    html = html_of(client, path)
    assert html.count('aria-current="page"') == 1
    first_nav = re.search(r"<nav\b[^>]*>(.*?)</nav>", html, re.S).group(1)
    for link in MAIN_LINKS:
        assert f'href="{link}"' in first_nav, link
    assert 'aria-current="page"' in first_nav


@pytest.mark.parametrize("path", PAGES)
def test_one_h1_and_one_main_landmark(client, path):
    html = html_of(client, path)
    assert html.count("<h1") == 1, path
    assert html.count("<main") == 1 and html.count("</main>") == 1


@pytest.mark.parametrize("path", PAGES)
def test_the_demo_banner_is_the_first_thing_in_the_body_and_appears_once(client, path):
    html = html_of(client, path)
    body_end = html.index(">", html.index("<body")) + 1
    assert html[body_end:].lstrip().startswith('<div class="demo-banner"')
    assert html.count("DEMO DATA - not PaySim") == 1


@pytest.mark.parametrize("path", PAGES)
def test_no_external_address_preload_inline_style_or_script_handler(client, path):
    html = html_of(client, path)
    assert not re.search(r"https?://|<style|\sstyle\s*=|\son[a-z]+\s*=|javascript:|xmlns", html, re.I)
    assert not re.search(r"<link[^>]+rel=(?!\"stylesheet\")", html, re.I)
    assert not re.search(r"<script(?![^>]*\ssrc=\"/static/[a-z]+\.js\")[^>]*>", html)


@pytest.mark.parametrize("path", PAGES)
def test_svg_number_attributes_are_numeric_and_finite(client, path):
    html = html_of(client, path)
    for svg in re.findall(r"<svg\b.*?</svg>", html, re.S):
        for name, value in re.findall(r"\s(" + "|".join(SVG_NUMBER_ATTRIBUTES) + r')="([^"]*)"', svg):
            assert math.isfinite(float(value)), (path, name, value)


@pytest.mark.parametrize("path", PAGES)
def test_every_table_is_inside_a_focusable_scroll_region(client, path):
    html = html_of(client, path)
    region = r'<div class="scroll" tabindex="0" role="region" aria-label="[^"]+">\s*<table\b'
    assert len(re.findall(r"<table\b", html)) == len(re.findall(region, html))


def test_the_css_keeps_the_banner_tokens_and_two_dark_blocks_and_has_no_external_address():
    css = (CONSOLE / "static" / "console.css").read_text(encoding="utf-8")
    assert ".demo-banner" in css and "--demo-bg" in css and css.count("prefers-color-scheme: dark") >= 2
    assert not re.search(r"https?://|@import|javascript:", css)


def test_every_url_in_the_css_is_a_relative_path_to_an_existing_file():
    css = (CONSOLE / "static" / "console.css").read_text(encoding="utf-8")
    for target in re.findall(r"url\(\s*['\"]?([^'\")\s]+)", css):
        assert not re.match(r"([a-z]+:|//|/|\.\./)", target, re.I) and "?" not in target, target
        assert (CONSOLE / "static" / target).is_file(), target
