"""Tests for the Statistics page: login, empty states, defensive reading of the JSON, no invented numbers,
the CSP rules (no inline style or script, no external URL), XSS safety and the package data."""
import ast
import copy
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from shubha import stats_report as R
from shubha.console import statistics_page as P
from shubha.console.app import create_console
from shubha.stats_schema import normalise
from tests.stats_fixtures import write_csv

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "src" / "shubha" / "console"
PASSWORD = "analyst-password-1"
BAD = "<script>alert(1)</script>\"'&<img src=x onerror=alert(1)>"


@pytest.fixture(scope="module")
def good_doc(tmp_path_factory):
    return R.build_report(write_csv(tmp_path_factory.mktemp("page") / "clean.csv", n=8000, seed=21))


@pytest.fixture(scope="module")
def quasi_doc(tmp_path_factory):
    return R.build_report(write_csv(tmp_path_factory.mktemp("pageq") / "clean.csv", n=8000, seed=22,
                                    emptied_leak=False))


def make_app(tmp_path, stats_path):
    db = tmp_path / "console.db"
    if not db.exists():
        import sqlite3
        from contextlib import closing

        with closing(sqlite3.connect(db)) as conn:
            conn.executescript((ROOT / "src/shubha/db/schema.sql").read_text(encoding="utf-8"))
    app = create_console(str(db), "http://127.0.0.1:1", "api-key-0123456789abcdef",
                         "console-secret-0123456789abcdef0123456789",
                         PASSWORD, secure_cookie=False, login_delay=0)
    app.config["STATISTICS_PATH"] = stats_path
    return app


def logged_in_client(app):
    client = app.test_client()
    with client.session_transaction() as session:
        session["user"] = True
    return client


@pytest.fixture
def show(tmp_path):
    """show(document_or_text) writes the file, opens /statistics as a logged-in analyst and returns the response."""
    def run(content, raw=False):
        path = tmp_path / "statistics.json"
        if content is not None:
            path.write_text(content if raw else json.dumps(content), encoding="utf-8")
        client = logged_in_client(make_app(tmp_path, path))
        return client.get("/statistics")
    return run


def text_of(response):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", response.get_data(as_text=True)))


# ---------- login and navigation ----------

def test_the_page_needs_login(tmp_path):
    client = make_app(tmp_path, tmp_path / "none.json").test_client()
    response = client.get("/statistics")
    assert response.status_code == 302 and response.headers["Location"].endswith("/login")
    assert "Statistics" not in client.get("/login").get_data(as_text=True).split("<main>")[0]


def test_post_is_not_allowed(tmp_path):
    client = logged_in_client(make_app(tmp_path, tmp_path / "none.json"))
    assert client.post("/statistics").status_code == 405


def test_the_nav_has_a_statistics_link_after_the_existing_ones_and_marks_the_current_page(show):
    html = show(None).get_data(as_text=True)
    nav = re.search(r"<nav[^>]*>(.*?)</nav>", html, re.S).group(1)
    assert nav.index("Alert queue") < nav.index("Threshold") < nav.index("Statistics")
    assert 'href="/statistics" aria-current="page"' in nav


def test_the_nav_link_is_not_marked_on_other_pages(tmp_path):
    client = logged_in_client(make_app(tmp_path, tmp_path / "none.json"))
    nav = re.search(r"<nav[^>]*>(.*?)</nav>", client.get("/queue").get_data(as_text=True), re.S).group(1)
    assert 'href="/statistics"' in nav and 'href="/statistics" aria-current' not in nav


# ---------- empty states ----------

def test_missing_file_shows_the_not_generated_yet_state_with_the_command(show):
    response = show(None)
    text = text_of(response)
    assert response.status_code == 200 and "Not generated yet" in text
    assert ("python -m shubha.stats_report --input data/processed/clean.csv "
            "--out src/shubha/console/data/statistics.json") in text
    assert "Traceback" not in text


@pytest.mark.parametrize("raw,reason", [
    ("", "malformed"), ("not json", "malformed"), ("[1, 2, 3]", "malformed"), ('"text"', "malformed"), ("null",
    "malformed"),
    ('{"schema_version": 1, "x": NaN}', "malformed"), ('{"schema_version": Infinity}', "malformed"),
    ('{"schema_version": 1, "x": -Infinity}', "malformed"), ('{"schema_version": 1, "x": 1e999}', "malformed"),
    ('{"schema_version": 1', "malformed"), ('{"schema_version": true}', "malformed"),
    ('{"schema_version": "1"}', "malformed"), ("{}", "malformed"), ('{"schema_version": 2}', "version"),
    ('{"schema_version": 1}', "incomplete"), ('{"schema_version": 1, "meta": {}, "groups": {}}', "incomplete"),
    ("[" * 100000, "malformed"), ("0" * 5000, "malformed"),
])
def test_unusable_files_give_the_empty_state_never_an_error_page(show, raw, reason):
    response = show(raw, raw=True)
    assert response.status_code == 200
    text = text_of(response)
    assert "Not generated yet" in text and P.EMPTY_TEXT[reason] in text
    assert "Traceback" not in text


def test_a_file_that_is_too_big_is_not_read(tmp_path):
    path = tmp_path / "big.json"
    path.write_text(" " * (P.MAX_BYTES + 1), encoding="utf-8")
    assert P.load_statistics(path) == (None, "too_big")


def test_undecodable_bytes_and_a_directory_are_handled(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_bytes(b"\xff\xfe\x00{")
    assert P.load_statistics(bad) == (None, "unreadable")
    folder = tmp_path / "folder.json"
    folder.mkdir()
    assert P.load_statistics(folder) == (None, "unreadable")
    assert P.load_statistics(tmp_path / "nothing.json") == (None, "missing")


def test_the_default_path_is_the_packaged_data_folder_and_the_page_works_with_it(tmp_path):
    assert P.DEFAULT_PATH == CONSOLE / "data" / "statistics.json"
    app = make_app(tmp_path, None)                      # None: use the default location
    assert logged_in_client(app).get("/statistics").status_code == 200


# ---------- a good file ----------

def test_a_good_file_shows_the_meta_block_and_every_section(show, good_doc):
    response = show(good_doc)
    text = text_of(response)
    assert response.status_code == 200 and "Not generated yet" not in text
    meta = good_doc["meta"]
    assert meta["input_file"] in text and meta["date"] in text and f"{meta['rows']:,}" in text
    assert meta["sha256"][:12] in text and meta["sha256"] not in text
    for heading in ("Are fraud amounts larger?", "Is the transaction type linked to fraud?",
                    "How well does a bell curve fit",
                    "Correlation of the amount with fraud", "Regression: what predicts fraud?", "Limits",
                    "How to read the results"):
        assert heading in text
    assert "synthetic" in text.lower()


def test_the_page_shows_at_least_three_confidence_intervals_and_the_three_tests_with_assumption_lines(show, good_doc):
    text = text_of(show(good_doc))
    assert text.count("interval") >= 5 and "Wilson" in text
    for test in ("Welch t-test", "Mann-Whitney U test", "Chi-square test of independence"):
        assert test in text
    assert text.count("assumptions checked") >= 2 and "Assumptions checked" in text
    assert "Welch instead of Student" in text and "expected count" in text


def test_numbers_on_the_page_come_from_the_json_not_from_the_template(show, good_doc):
    changed = copy.deepcopy(good_doc)
    changed["meta"]["rows"] = 987654321
    changed["difference"]["welch"]["ratio"] = 4321.5
    changed["association"]["chi_square"]["statistic"] = 777777.7
    changed["correlation"]["point_biserial"]["r"] = 0.4242
    changed["regression"]["population"]["n"] = 55555555
    text = text_of(show(changed))
    for shown in ("987,654,321", "4321.5", "777777.7", "0.4242", "55,555,555"):
        assert shown in text
    assert "987,654,321" not in text_of(show(good_doc))


def test_the_page_prints_the_values_of_the_file_with_the_documented_formats(show, good_doc):
    text = text_of(show(good_doc))
    welch = good_doc["difference"]["welch"]
    assert f"{welch['ratio']:.2f}" in text and f"{welch['t']:.2f}" in text
    assert f"{good_doc['difference']['effect_sizes']['cohens_d']:.3f}" in text
    row = good_doc["intervals"]["wilson"][0]
    assert row["type"] in text and f"{row['n']:,}" in text


def test_the_template_has_no_literal_digit_in_its_text(show):
    source = (CONSOLE / "templates" / "statistics.html").read_text(encoding="utf-8")
    source = re.sub(r"\{#.*?#\}", "", source, flags=re.S)
    source = re.sub(r"\{%.*?%\}", "", source, flags=re.S)
    source = re.sub(r"\{\{.*?\}\}", "", source, flags=re.S)
    source = re.sub(r"<[^>]*>", "", source, flags=re.S)           # tags and attributes (ids, classes) may hold digits
    assert re.findall(r"[0-9]", source) == []


def test_the_python_side_has_no_hidden_statistics():
    tree = ast.parse((CONSOLE / "statistics_page.py").read_text(encoding="utf-8"))
    imported = {n.module if isinstance(n, ast.ImportFrom) else a.name
                for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                for a in (n.names if isinstance(n, ast.Import) else [None])}
    assert not any(name and name.split(".")[0] in ("numpy", "scipy", "pandas", "statsmodels", "sqlite3")
                   for name in imported)
    assert "shubha.stats_report" not in imported and "shubha.stats" not in imported


def test_the_console_package_never_imports_the_report_or_the_analysis_libraries():
    for path in CONSOLE.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
                     if isinstance(node, ast.ImportFrom) else [])
            for name in names:
                assert not name.startswith(("shubha.stats_report", "shubha.stats.", "statsmodels", "scipy",
                                            "pandas")), (path.name, name)
                assert name != "shubha.stats", (path.name, name)


def test_serving_the_page_does_not_load_the_analysis_code():
    code = ("import sys, shubha.console.app, shubha.console.statistics_page as p\n"
            "bad = [m for m in ('shubha.stats_report', 'shubha.stats', 'statsmodels', 'scipy', 'pandas') "
            "if m in sys.modules]\n"
            "print(bad)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                          env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


# ---------- the regression section ----------

def test_a_converged_fit_shows_the_maximum_likelihood_table(show, good_doc):
    text = text_of(show(good_doc))
    assert good_doc["regression"]["ml"]["status"] == "ok"
    assert "Maximum-likelihood odds ratios with Wald intervals" in text and "Quasi-separation" not in text
    assert "Amount, per tenfold increase" in text and "Sender account emptied" in text


def test_quasi_separation_is_reported_honestly_and_the_penalised_fit_is_shown(show, quasi_doc):
    text = text_of(show(quasi_doc))
    assert "Quasi-separation" in text and "maximum-likelihood odds ratios are not reported" in text
    assert "Maximum-likelihood odds ratios with Wald intervals" not in text
    assert "Penalised (Firth) odds ratios" in text and "approximate" in text
    assert "Amount alone, among the rows where the sender account was emptied" in text
    assert "Account not emptied" in text


@pytest.mark.parametrize("status", list(P.FIT_STATUS_TEXT) + ["something else"])
def test_every_fit_status_has_a_fixed_sentence(show, good_doc, status):
    doc = copy.deepcopy(good_doc)
    doc["regression"]["ml"].update(status=status, terms=[] if status != "ok" else doc["regression"]["ml"]["terms"])
    text = text_of(show(doc))
    expected = P.FIT_STATUS_TEXT.get(status, "The fit status is not recognised.")
    assert expected in text


def test_the_regression_is_described_as_secondary_without_a_correction(show, good_doc):
    text = text_of(show(good_doc))
    assert "descriptive, secondary analysis" in text and "no correction for several tests" in text


def test_a_missing_regression_block_does_not_break_the_rest_of_the_page(show, good_doc):
    doc = copy.deepcopy(good_doc)
    del doc["regression"]
    response = show(doc)
    text = text_of(response)
    assert response.status_code == 200 and "Are fraud amounts larger?" in text and "n/a" in text


# ---------- hostile and strange values ----------

def leaf_paths(value, prefix=()):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from leaf_paths(item, prefix + (key,))
    elif isinstance(value, list):
        for number, item in enumerate(value):
            yield from leaf_paths(item, prefix + (number,))
    else:
        yield prefix


def set_path(doc, path, value):
    target = doc
    for step in path[:-1]:
        target = target[step]
    target[path[-1]] = value


def test_every_value_replaced_by_a_strange_value_still_gives_a_page_without_a_traceback(tmp_path, good_doc):
    path = tmp_path / "statistics.json"
    client = logged_in_client(make_app(tmp_path, path))
    strange = [None, "text", True, [], {}, -1, 1e300, 10 ** 30, [1, 2], {"a": 1}]
    paths = [p for p in leaf_paths(good_doc) if p[0] not in ("schema_version",) and p[:2] != ("meta", "rows")
             and p[:2] != ("meta", "sha256") and p[:2] != ("groups", "fraud_n") and p[:2] != ("groups", "legit_n")]
    assert len(paths) > 150
    for number, leaf in enumerate(paths):
        doc = copy.deepcopy(good_doc)
        set_path(doc, leaf, strange[number % len(strange)])
        path.write_text(json.dumps(doc), encoding="utf-8")
        response = client.get("/statistics")
        assert response.status_code == 200, leaf
        assert "Traceback" not in response.get_data(as_text=True), leaf


def test_a_wrong_type_becomes_not_available_not_an_error(show, good_doc):
    doc = copy.deepcopy(good_doc)
    doc["difference"]["welch"]["ratio"] = "lots"
    doc["difference"]["welch"]["t"] = [1]
    doc["correlation"]["spearman"]["r"] = None
    text = text_of(show(doc))
    assert "n/a" in text and "lots" not in text


def test_a_zero_p_value_is_written_as_below_the_smallest_number(show, good_doc):
    doc = copy.deepcopy(good_doc)
    doc["difference"]["welch"]["p_value"] = 0.0
    assert "below 1e-300" in text_of(show(doc))


def test_extra_keys_are_ignored_and_never_shown(show, good_doc):
    doc = copy.deepcopy(good_doc)
    doc["unknown"] = BAD
    doc["meta"]["extra"] = BAD
    doc["intervals"]["wilson"][0]["comment"] = BAD
    doc["regression"]["ml"]["terms"][0]["extra"] = BAD
    response = show(doc)
    assert response.status_code == 200 and "alert(1)" not in response.get_data(as_text=True)


@pytest.mark.parametrize("where", [
    ("meta", "input_file"), ("meta", "date"), ("intervals", "wilson", 0, "type"), ("correlation", "spearman", "method"),
    ("correlation", "spearman", "ci_method"), ("regression", "ml", "terms", 1, "name"),
    ("regression", "ml", "status"), ("regression", "notes", 0), ("association", "table", 0, "type"),
])
def test_text_from_the_file_is_escaped(show, good_doc, where):
    doc = copy.deepcopy(good_doc)
    target = doc
    for step in where[:-1]:
        target = target[step]
    target[where[-1]] = BAD
    html = show(doc).get_data(as_text=True)
    assert "<script>alert" not in html and "<img src=x" not in html
    assert "<script" not in html and "<img" not in html and BAD not in html


def test_text_longer_than_the_limit_is_dropped(show, good_doc):
    doc = copy.deepcopy(good_doc)
    doc["meta"]["input_file"] = "x" * 5000
    html = show(doc).get_data(as_text=True)
    assert "x" * 400 not in html


def test_a_hostile_text_in_the_file_name_is_shown_only_as_text(show, good_doc):
    doc = copy.deepcopy(good_doc)
    doc["meta"]["input_file"] = "<b>bold</b>"
    html = show(doc).get_data(as_text=True)
    assert "&lt;b&gt;bold&lt;/b&gt;" in html and "<b>bold</b>" not in html


def test_lists_are_capped(show, good_doc):
    doc = copy.deepcopy(good_doc)
    doc["intervals"]["wilson"] = doc["intervals"]["wilson"] * 100
    assert len(normalise(doc)["intervals"]["wilson"]) == 100
    assert show(doc).status_code == 200


# ---------- security headers and markup rules ----------

@pytest.mark.parametrize("name", ["good_doc", "quasi_doc"])
def test_no_inline_style_or_script_no_event_handler_and_no_external_url(show, request, name):
    html = show(request.getfixturevalue(name)).get_data(as_text=True)
    for forbidden in ("<style", "<script", " style=", "javascript:", "http://", "https://", "<iframe",
                      "<link rel=\"stylesheet\" href=\"http"):
        assert forbidden not in html, forbidden
    assert not re.search(r"\son[a-z]+\s*=", html)


def test_the_empty_state_follows_the_same_markup_rules(show):
    html = show(None).get_data(as_text=True)
    assert "<style" not in html and " style=" not in html and "<script" not in html


def test_the_template_itself_has_no_inline_style_script_or_handler():
    source = (CONSOLE / "templates" / "statistics.html").read_text(encoding="utf-8")
    assert not re.search(r"<style|<script|\sstyle\s*=|\son[a-z]+\s*=|\|\s*safe|Markup|https?://", source)


def test_response_headers_keep_the_content_security_policy(show, good_doc):
    response = show(good_doc)
    csp = response.headers["Content-Security-Policy"]
    for part in ("default-src 'none'", "script-src 'self'", "style-src 'self'", "form-action 'self'",
                 "frame-ancestors 'none'", "base-uri 'none'"):
        assert part in csp
    assert response.headers["Cache-Control"] == "no-store"


def test_the_page_loads_only_the_console_stylesheet_and_has_no_script(show, good_doc):
    html = show(good_doc).get_data(as_text=True)
    assert re.findall(r'<link[^>]*href="([^"]+)"', html) == ["/static/console.css"]
    assert "<script" not in html and "<img" not in html


# ---------- the schema helper ----------

def test_normalise_turns_non_finite_numbers_and_wrong_types_into_none():
    nan = float("nan")
    out = normalise({"groups": {"fraud_n": nan, "legit_n": "5", "fraud_rate": float("inf"), "rows": True,
                                "fraud": {"mean": 1.5, "sd": [1]}}})
    assert out["groups"]["fraud_n"] is None and out["groups"]["legit_n"] is None
    assert out["groups"]["fraud_rate"] is None and out["groups"]["rows"] is None
    assert out["groups"]["fraud"]["mean"] == 1.5 and out["groups"]["fraud"]["sd"] is None


def test_normalise_accepts_whole_floats_for_integers_and_rejects_fractions():
    assert normalise({"groups": {"rows": 5.0}})["groups"]["rows"] == 5
    assert normalise({"groups": {"rows": 5.5}})["groups"]["rows"] is None


def test_effect_size_words():
    assert [P.effect_label(v) for v in (0.0, 0.3, 0.6, 1.1, -1.1, None)] == [
        "negligible", "small", "medium", "large", "large", "unknown"]
    assert [P.correlation_label(v) for v in (0.05, 0.2, 0.4, 0.9, None)] == [
        "negligible", "weak", "moderate", "strong", "unknown"]
    assert [P.vif_label(v) for v in (1.0, 6.0, 20.0, None)] == ["low", "moderate", "high", "unknown"]


# ---------- package data and the wheel ----------

def test_pyproject_lists_templates_css_js_and_the_data_json():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")       # no tomllib: the project supports Python 3.10
    line = next(line for line in text.splitlines() if line.startswith('"shubha.console"'))
    patterns = set(re.findall(r'"([^"]+)"', line.split("=", 1)[1]))
    assert {"templates/*.html", "static/*.css", "static/*.js", "data/*.json"} <= patterns
    for pattern in ("templates/*.html", "static/*.css", "static/*.js"):
        assert list(CONSOLE.glob(pattern)), pattern
    assert (CONSOLE / "templates" / "statistics.html").is_file() and (CONSOLE / "data").is_dir()


def build_wheel(tmp_path):
    """Build a wheel from a copy of the project (a bare pip needs the build tools; skip when they are missing)."""
    source = tmp_path / "src_copy"
    source.mkdir()
    shutil.copy(ROOT / "pyproject.toml", source)
    shutil.copytree(ROOT / "src", source / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    (source / "src" / "shubha" / "console" / "data").mkdir(exist_ok=True)
    (source / "src" / "shubha" / "console" / "data" / "statistics.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "wheels"
    interpreters = [sys.executable] + [p for p in (shutil.which("python3"),) if p]
    for python in interpreters:
        probe = subprocess.run([python, "-c", "import pip, setuptools"], capture_output=True)
        if probe.returncode != 0:
            continue
        done = subprocess.run([python, "-m", "pip", "wheel", ".", "--no-deps", "--no-build-isolation", "-w", str(out)],
                              cwd=source, capture_output=True, text=True, timeout=300)
        # An old setuptools cannot read pyproject.toml and builds a wheel called UNKNOWN: try the next interpreter.
        built = [w for w in out.glob("shubha-*.whl")] if out.exists() else []
        if done.returncode == 0 and built:
            return built[0]
        if out.exists():
            shutil.rmtree(out)
    pytest.skip("pip with a recent setuptools is not available to build a wheel")


def test_a_built_wheel_contains_templates_css_js_and_the_data_mapping(tmp_path):
    wheel = build_wheel(tmp_path)
    names = set(zipfile.ZipFile(wheel).namelist())
    for expected in ("shubha/console/templates/statistics.html", "shubha/console/templates/base.html",
                     "shubha/console/static/console.css", "shubha/console/static/slider.js",
                     "shubha/console/data/statistics.json", "shubha/console/statistics_page.py",
                     "shubha/stats_report.py", "shubha/stats_schema.py"):
        assert expected in names, expected


def test_a_huge_integer_is_not_a_number_for_the_page(tmp_path):
    """10**400 is an int, but math.isfinite raises OverflowError for it: it must read as n/a, never a 500."""
    from shubha import stats_schema as schema

    huge = 10 ** 400
    assert schema.is_finite_number(huge) is False and schema.is_finite_number(-huge) is False
    assert schema.is_finite_number(3) and schema.is_finite_number(2.5)
    assert (not schema.is_finite_number(True) and not schema.is_finite_number("1")
            and not schema.is_finite_number(float("nan")))
    for formatter in (schema.format_number, schema.format_count, schema.format_percent, schema.format_p,
                      schema.format_ratio):
        assert formatter(huge) == "n/a"


def test_the_shipped_real_data_file_says_the_log_odds_look_curved(tmp_path):
    """The real R-squared is 0.56 (docs/statistics.md says the straight line is not well met); the page must say so."""
    shipped = ROOT / "src/shubha/console/data/statistics.json"
    if not shipped.exists():
        pytest.skip("no shipped statistics file")
    html = logged_in_client(make_app(tmp_path, shipped)).get("/statistics").get_data(as_text=True)
    assert "look curved" in html and "consistent with a straight line" not in html


def test_the_page_says_in_demo_mode_that_its_numbers_are_the_real_run(tmp_path, good_doc):
    path = tmp_path / "statistics.json"
    path.write_text(json.dumps(good_doc), encoding="utf-8")
    app = make_app(tmp_path, path)
    app.jinja_env.globals["demo_mode"] = True
    html = logged_in_client(app).get("/statistics").get_data(as_text=True)
    assert "Demo mode: the numbers on this page come from the real PaySim run" in html
    app.jinja_env.globals["demo_mode"] = False
    assert "Demo mode:" not in logged_in_client(app).get("/statistics").get_data(as_text=True)
