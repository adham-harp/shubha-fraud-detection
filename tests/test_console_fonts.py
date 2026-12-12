"""The two self-hosted font families: files, licences, the CSP word, the CSS declarations and the wheel."""
import re
import zipfile
from pathlib import Path

import pytest

from tests.test_console import build_db, login, make_console
from tests.test_statistics_page import build_wheel

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "src" / "shubha" / "console"
FONTS = CONSOLE / "static" / "fonts"
CSS = (CONSOLE / "static" / "console.css").read_text(encoding="utf-8")
WOFF2 = ("bricolage-grotesque-latin-wght-normal.woff2", "public-sans-latin-wght-normal.woff2")
LICENCES = ("OFL-bricolage-grotesque.txt", "OFL-public-sans.txt")


@pytest.fixture
def client(tmp_path):
    build_db(tmp_path / "d.db", [{"p": 0.9}])
    c = make_console(tmp_path / "d.db")
    login(c)
    return c


@pytest.mark.parametrize("name", WOFF2)
def test_the_font_files_are_real_woff2_files_of_a_sensible_size(name):
    data = (FONTS / name).read_bytes()
    assert data[:4] == b"wOF2" and 10_000 < len(data) < 120_000


@pytest.mark.parametrize("name", LICENCES)
def test_each_font_has_its_licence_text_next_to_it(name):
    text = (FONTS / name).read_text(encoding="utf-8")
    assert "SIL Open Font License, Version 1.1" in text and "Copyright" in text


def test_the_css_declares_both_families_with_swap_and_a_system_fallback():
    faces = re.findall(r"@font-face \{(.*?)\}", CSS, re.S)
    assert len(faces) == 2
    for face, family, name in zip(faces, ("Bricolage Grotesque", "Public Sans"), WOFF2):
        assert f'font-family: "{family}"' in face and "font-display: swap" in face and f"url(fonts/{name})" in face
    assert re.search(r'--display: "Bricolage Grotesque",[^;]*sans-serif;', CSS)
    assert re.search(r'--body: "Public Sans",[^;]*sans-serif;', CSS)
    assert not re.search(r"fonts\.(googleapis|gstatic)|@import", CSS)


@pytest.mark.parametrize("name", WOFF2)
def test_the_server_gives_the_font_files_and_the_csp_allows_only_its_own_fonts(client, name):
    response = client.get(f"/static/fonts/{name}")
    assert response.status_code == 200 and response.data[:4] == b"wOF2"
    assert "font" in response.mimetype
    csp = response.headers["Content-Security-Policy"]
    assert "font-src 'self'" in csp and "default-src 'none'" in csp and "script-src 'self'" in csp
    page_csp = client.get("/queue").headers["Content-Security-Policy"]
    assert page_csp.count("font-src") == 1 and "font-src 'self';" in page_csp and "data:" not in page_csp


def test_package_data_covers_the_font_folder_and_every_font_file_matches_it():
    line = next(x for x in (ROOT / "pyproject.toml").read_text(encoding="utf-8").splitlines()
                if x.startswith('"shubha.console"'))
    assert '"static/fonts/*"' in line
    assert {p.name for p in (CONSOLE / "static").glob("fonts/*")} == {*WOFF2, *LICENCES}


def test_a_built_wheel_contains_the_fonts_and_their_licences(tmp_path):
    names = set(zipfile.ZipFile(build_wheel(tmp_path)).namelist())
    for name in (*WOFF2, *LICENCES):
        assert f"shubha/console/static/fonts/{name}" in names, name
    assert "shubha/console/templates/_icons.html" in names and "shubha/console/templates/overview.html" in names


def test_the_font_type_is_registered_even_when_the_system_table_has_no_woff2_entry():
    """Windows reads its registry, which has no .woff2 entry: the app module must add the type itself."""
    import subprocess
    import sys
    script = (
        "import mimetypes\n"
        "mimetypes.init()\n"
        "mimetypes.types_map.pop('.woff2', None)           # what a system table without the entry looks like\n"
        "assert mimetypes.guess_type('a.woff2')[0] != 'font/woff2'\n"
        "import shubha.console.app\n"
        "print(mimetypes.guess_type('a.woff2')[0])\n")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
                          env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
    assert done.returncode == 0, done.stderr[-300:]
    assert done.stdout.strip() == "font/woff2"
