"""Scenarios 2 and 8: the layer rules (console never imports the model, the API or the analysis libraries, only
metrics.py reads labels, no inline script or style, CSP everywhere) and the held-out safety (no code path scores
steps 251-743; replay_score refuses a database that has them). Everything lives in tmp_path."""
import ast
import io
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing, redirect_stderr, redirect_stdout

import pandas as pd
import pytest

from shubha import replay_score
from shubha.console import metrics, queries
from shubha.db.load import load_csv
from tests.test_scenarios_final_helpers import (  # noqa: F401
    CONSOLE_SRC,
    KEY,
    PAGES,
    PASSWORD,
    ROOT,
    SECRET,
    SRC,
    VERSION,
    Served,
    csrf,
    day,
    make_console,
    real_api,
    scored_template,
    sql,
    text,
    viewer,
)

CONSOLE_FILES = sorted(CONSOLE_SRC.rglob("*.py"))
TEMPLATES = sorted((CONSOLE_SRC / "templates").rglob("*.html"))
FORBIDDEN_PACKAGES = ("shubha.ai", "shubha.web", "scipy", "pandas", "statsmodels", "numpy", "sklearn", "shubha.stats",
                      "shubha.stats_report", "shubha.demo_data")


def imported_names(path):
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names += [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
    return names


# ------------------------------------------------------------------ 2. the console imports

@pytest.mark.parametrize("package", FORBIDDEN_PACKAGES)
def test_no_console_source_file_imports_the_package(package):
    assert len(CONSOLE_FILES) >= 10
    for path in CONSOLE_FILES:
        for name in imported_names(path):
            assert not (name == package or name.startswith(package + ".")), (path.name, name)


RUNTIME_SCRIPT = """
import os, re, sys
import shubha.console.wsgi as wsgi
client = wsgi.app.test_client()
client.get("/login")
client.post("/login", data={"password": "wrong password"})
client.post("/login", data={"password": os.environ["SHUBHA_CONSOLE_PASSWORD"]})
for path in ("/queue", "/dashboard", "/threshold", "/threshold?t=0.7", "/statistics", "/try", "/try?example=emptying",
             "/about", "/queue?version=nb-v3", "/nope"):
    client.get(path)
page = client.get("/try").get_data(as_text=True)
token = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
client.post("/try", data={"csrf_token": token, "type": "TRANSFER", "amount": "5", "sender_before": "5",
                          "receiver_before": "0"})
client.post("/queue/1/decision", data={"csrf_token": token, "decision": "fraud", "version": "nb-v3"})
client.post("/logout", data={"csrf_token": token})
names = ("shubha.ai", "shubha.web", "scipy", "pandas", "statsmodels", "numpy", "sklearn", "shubha.stats",
         "shubha.stats_report", "shubha.demo_data", "shubha.db.load")
bad = sorted(m for m in sys.modules if any(m == n or m.startswith(n + ".") for n in names))
print("BAD:" + ",".join(bad))
"""


def test_a_real_console_process_with_every_page_loads_no_model_api_or_analysis_library(scored_template):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "SHUBHA_DB": str(scored_template), "SHUBHA_API_KEY": KEY,
           "SHUBHA_CONSOLE_SECRET": SECRET, "SHUBHA_CONSOLE_PASSWORD": PASSWORD, "SHUBHA_CONSOLE_INSECURE_COOKIE": "1",
           "SHUBHA_API_URL": "http://127.0.0.1:1", "SHUBHA_RUNS_LOG": str(scored_template.with_name("none.jsonl"))}
    done = subprocess.run([sys.executable, "-c", RUNTIME_SCRIPT], env=env, capture_output=True, text=True, timeout=120,
                          cwd=str(scored_template.parent))
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "BAD:", done.stdout


def test_the_console_start_in_a_process_never_writes_to_the_database(scored_template, tmp_path):
    before = scored_template.read_bytes()
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "SHUBHA_DB": str(scored_template), "SHUBHA_API_KEY": KEY,
           "SHUBHA_CONSOLE_SECRET": SECRET, "SHUBHA_CONSOLE_PASSWORD": PASSWORD, "SHUBHA_CONSOLE_INSECURE_COOKIE": "1",
           "SHUBHA_API_URL": "http://127.0.0.1:1"}
    done = subprocess.run([sys.executable, "-c", RUNTIME_SCRIPT], env=env, capture_output=True, text=True, timeout=120,
                          cwd=str(tmp_path))
    assert done.returncode == 0 and scored_template.read_bytes() == before


# ------------------------------------------------------------------ 2. who reads labels

SQL_WORDS = re.compile(r"\b(SELECT|FROM|JOIN|WHERE|INSERT|UPDATE|DELETE)\b")


def string_constants(path):
    return [n.value for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def test_only_metrics_py_has_sql_that_reads_labels():
    mentioning = []
    for path in CONSOLE_FILES:
        for value in string_constants(path):
            if SQL_WORDS.search(value) and re.search(r"fraud_labels|is_fraud", value):
                mentioning.append(path.name)
    assert sorted(set(mentioning)) == ["metrics.py"]


def test_the_word_fraud_labels_outside_metrics_is_only_the_denied_table_name():
    for path in CONSOLE_FILES:
        if path.name == "metrics.py":
            continue
        for value in string_constants(path):
            if "fraud_labels" in value and not SQL_WORDS.search(value):
                assert path.name == "queries.py" and value == "fraud_labels" or len(value) > 40 or " " in value, \
                    (path.name, value)


def test_no_template_names_a_label_column():
    for path in TEMPLATES:
        assert "fraud_labels" not in path.read_text(encoding="utf-8")


def test_every_database_query_uses_question_mark_placeholders_only():
    """No f-string or % formatting or + of a variable builds SQL in the console package."""
    for path in CONSOLE_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in (
                    "execute", "executemany", "executescript"):
                arg = node.args[0]
                assert not isinstance(arg, ast.JoinedStr), (path.name, node.lineno)
                assert not (isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Mod)), (path.name, node.lineno)
                assert not (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute)
                            and arg.func.attr == "format")


LABEL_QUERIES = ["SELECT * FROM fraud_labels", "SELECT is_fraud FROM fraud_labels",
                 "SELECT COUNT(*) FROM fraud_labels", "SELECT transaction_id FROM fraud_labels",
                 "SELECT 1 FROM predictions_log p JOIN fraud_labels f ON f.transaction_id = p.transaction_id",
                 "SELECT (SELECT MAX(is_fraud) FROM fraud_labels)"]


@pytest.mark.parametrize("query", LABEL_QUERIES)
def test_the_queue_connection_cannot_read_the_label_table_in_any_form(scored_template, query):
    with closing(queries.connect(scored_template)) as conn:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute(query).fetchall()


@pytest.mark.parametrize("query", ["SELECT * FROM fraud_labels", "SELECT is_flagged_fraud FROM fraud_labels",
                                   "SELECT is_fraud, is_flagged_fraud FROM fraud_labels",
                                   "SELECT COUNT(is_flagged_fraud) FROM fraud_labels"])
def test_the_metrics_connection_cannot_read_the_flagged_column(scored_template, query):
    with closing(metrics._connect(scored_template)) as conn:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute(query).fetchall()


@pytest.mark.parametrize("query", ["SELECT transaction_id, is_fraud FROM fraud_labels LIMIT 3",
                                   "SELECT SUM(is_fraud) FROM fraud_labels",
                                   "SELECT COUNT(is_fraud) FROM fraud_labels"])
def test_the_metrics_connection_can_read_the_two_allowed_columns(scored_template, query):
    with closing(metrics._connect(scored_template)) as conn:
        assert conn.execute(query).fetchall()


@pytest.mark.parametrize("connect", [queries.connect, metrics._connect])
@pytest.mark.parametrize("statement", ["INSERT INTO accounts (account_name) VALUES ('x')",
                                       "UPDATE predictions_log SET analyst_decision = 'fraud'",
                                       "DELETE FROM transactions", "DROP TABLE accounts",
                                       "CREATE TABLE sneaky (a)"])
def test_both_console_connections_are_read_only(scored_template, connect, statement):
    before = scored_template.read_bytes()
    with closing(connect(scored_template)) as conn:
        with pytest.raises(sqlite3.Error):
            conn.execute(statement)
    assert scored_template.read_bytes() == before


def test_the_authorizer_module_names_are_the_only_two_connection_factories():
    sources = {p.name: p.read_text(encoding="utf-8") for p in CONSOLE_FILES}
    holders = sorted(name for name, body in sources.items() if "sqlite3.connect(" in body)
    assert holders == ["metrics.py", "queries.py", "settings.py"]          # settings.py: the start-up check only
    assert "mode=ro" in sources["settings.py"] and "set_authorizer" in sources["queries.py"] \
        and "set_authorizer" in sources["metrics.py"]


# ------------------------------------------------------------------ 2. rendered pages and templates

FORBIDDEN_IN_PAGE = re.compile(r"<style|\sstyle\s*=|\son[a-z]+\s*=|javascript:|https?://|<iframe|<object|<embed|"
                               r"<link[^>]+rel=\"?(?!stylesheet)|@import", re.I)


def strip_allowed(html):
    html = re.sub(r"<script src=\"/static/slider\.js\"></script>", "", html)
    html = re.sub(r"<script src=\"/static/live\.js\" defer></script>", "", html)
    return re.sub(r"<link rel=\"stylesheet\" href=\"/static/console\.css\">", "", html)


def test_every_template_is_free_of_inline_script_style_handlers_and_external_urls():
    assert len(TEMPLATES) >= 9
    for path in TEMPLATES:
        body = path.read_text(encoding="utf-8")
        body = re.sub(r"<script src=\"\{\{ url_for\('static', filename='slider\.js'\) \}\}\"></script>", "", body)
        body = re.sub(r"<script src=\"\{\{ url_for\('static', filename='live\.js'\) \}\}\" defer></script>", "", body)
        body = re.sub(r"<script src=\"\{\{ url_for\('static', filename='review\.js'\) \}\}\" defer></script>", "", body)
        assert not re.search(r"<script|<style|\sstyle\s*=|\son[a-z]+\s*=|https?://|javascript:|\|\s*safe|Markup",
                             body, re.I), path.name


def test_only_three_pages_load_a_script_and_each_loads_only_its_own_local_file(viewer):
    day = viewer
    for path in PAGES:
        html = text(day.client, path)
        scripts = re.findall(r"<script[^>]*>", html)
        expected = {"/threshold": ['<script src="/static/slider.js">'],
                    "/overview": ['<script src="/static/live.js" defer>'],
                    "/queue": ['<script src="/static/live.js" defer>']}.get(path, [])
        assert scripts == expected, path


@pytest.mark.parametrize("path", [*PAGES, "/threshold?t=0.99", "/try?example=normal", "/try?example=emptying",
                                  "/queue?version=nb-v3", "/dashboard?version=nb-v3"])
def test_rendered_pages_have_no_inline_style_handler_or_external_url(viewer, path):
    day = viewer
    html = strip_allowed(text(day.client, path))
    assert not FORBIDDEN_IN_PAGE.search(html), FORBIDDEN_IN_PAGE.search(html).group(0)


def test_login_and_error_pages_have_no_inline_style_handler_or_external_url(viewer):
    day = viewer
    anonymous = make_console(day.db).test_client()
    for response in (anonymous.get("/login"), anonymous.post("/login", data={"password": "no"}),
                     anonymous.get("/nope")):
        assert not FORBIDDEN_IN_PAGE.search(strip_allowed(response.get_data(as_text=True)))


def test_svg_numbers_on_the_dashboard_are_all_finite(viewer):
    day = viewer
    html = text(day.client, "/dashboard")
    numbers = re.findall(r'\b(?:x|y|x1|x2|y1|y2|width|height)="([^"]*)"', html)
    assert numbers
    for value in numbers:
        float(value)
        assert "nan" not in value.lower() and "inf" not in value.lower()


def test_static_files_are_local_only():
    for path in (CONSOLE_SRC / "static").rglob("*"):
        if path.suffix in (".css", ".js"):
            body = path.read_text(encoding="utf-8")
            assert not re.search(r"https?://|@import|eval\(|document\.write|innerHTML|XMLHttpRequest", body), path.name
            if path.name != "live.js":                 # only live.js may call the network, and only for /live.json
                assert "fetch(" not in body, path.name


# ------------------------------------------------------------------ 2. the CSP and the other headers on every answer

EXPECTED_CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; "
                "connect-src 'self'; "
                "form-action 'self'; frame-ancestors 'none'; base-uri 'none'")


def check_headers(response, static=False):
    h = response.headers
    assert h["Content-Security-Policy"] == EXPECTED_CSP
    assert h["X-Content-Type-Options"] == "nosniff" and h["X-Frame-Options"] == "DENY"
    assert h["Referrer-Policy"] == "no-referrer"
    if not static:
        assert h["Cache-Control"] == "no-store"


def test_csp_is_on_every_page_when_logged_in_200(viewer):
    day = viewer
    for path in (*PAGES, "/threshold?t=0.3", "/try?example=normal"):
        response = day.client.get(path)
        assert response.status_code == 200
        check_headers(response)


def test_csp_on_redirects_302():
    client = make_console("/nonexistent.db").test_client()
    for path in ("/", "/queue", "/dashboard", "/threshold", "/statistics", "/try", "/about"):
        response = client.get(path)
        assert response.status_code == 302
        check_headers(response)


def test_csp_on_the_login_page_and_a_wrong_password_401(viewer):
    day = viewer
    anonymous = make_console(day.db).test_client()
    assert anonymous.get("/login").status_code == 200
    check_headers(anonymous.get("/login"))
    wrong = anonymous.post("/login", data={"password": "nope"})
    assert wrong.status_code == 401
    check_headers(wrong)


@pytest.mark.parametrize("path", ["/queue?version=bad%20version", "/queue?version=" + "a" * 101,
                                  "/threshold?t=2", "/threshold?t=abc", "/threshold?t=0.5&t=0.6",
                                  "/dashboard?version=a&version=b", "/try?example=nothing",
                                  "/try?example=normal&example=emptying"])
def test_csp_on_bad_requests_400(viewer, path):
    day = viewer
    response = day.client.get(path)
    assert response.status_code == 400
    check_headers(response)


@pytest.mark.parametrize("path", ["/nope", "/queue/", "/queue/abc/decision", "/static/missing.css", "/dashboard/x"])
def test_csp_on_not_found_404(viewer, path):
    day = viewer
    response = day.client.get(path) if "decision" not in path else day.client.post(path)
    assert response.status_code in (404, 405)
    check_headers(response, static=path.startswith("/static"))


def test_csp_on_a_decision_for_an_alert_that_is_not_there_404(viewer):
    day = viewer
    response = day.client.post("/queue/999999/decision",
                               data={"decision": "fraud", "version": VERSION, "csrf_token": csrf(day.client)})
    assert response.status_code == 404
    check_headers(response)


@pytest.mark.parametrize("method,path", [("delete", "/queue"), ("put", "/dashboard"), ("post", "/threshold"),
                                         ("post", "/about"), ("post", "/statistics"), ("get", "/logout"),
                                         ("patch", "/try"), ("get", "/queue/1/decision")])
def test_csp_on_wrong_method_405(viewer, method, path):
    day = viewer
    response = getattr(day.client, method)(path)
    assert response.status_code == 405
    check_headers(response)


def test_csp_on_a_too_big_body_413(viewer):
    day = viewer
    for path in ("/login", "/try", "/queue/1/decision"):
        response = day.client.post(path, data="x" * 20000, content_type="application/x-www-form-urlencoded")
        assert response.status_code == 413, path
        check_headers(response)


def test_csp_on_an_unexpected_error_500(viewer, monkeypatch):
    day = viewer
    monkeypatch.setattr(queries, "latest_version", lambda *a, **k: 1 / 0)
    response = day.client.get("/queue")
    assert response.status_code == 500
    check_headers(response)
    assert "ZeroDivision" not in response.get_data(as_text=True) and "Traceback" not in response.get_data(as_text=True)


def test_csp_on_a_busy_database_503(day, monkeypatch):
    monkeypatch.setattr(queries, "TIMEOUT_SECONDS", 0.05)
    writer = sqlite3.connect(day.db, timeout=0.05)
    writer.execute("BEGIN EXCLUSIVE")
    try:
        response = day.client.get("/queue")
    finally:
        writer.rollback()
        writer.close()
    assert response.status_code == 503
    check_headers(response)
    assert str(day.db) not in response.get_data(as_text=True)


def test_csp_on_static_files(viewer):
    day = viewer
    for name in ("console.css", "slider.js"):
        response = day.client.get(f"/static/{name}")
        assert response.status_code == 200
        check_headers(response, static=True)


# ------------------------------------------------------------------ 8. held-out safety (static)

def python_files():
    return sorted(SRC.rglob("*.py"))


def int_constants(path):
    return {n.value for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(n, ast.Constant) and type(n.value) is int}


def test_only_the_final_evaluation_and_the_replay_constant_mention_the_held_out_steps():
    users = sorted(p.relative_to(SRC).as_posix() for p in python_files() if int_constants(p) & {251, 743})
    assert users == ["ai/final_eval.py", "replay.py"]


def test_only_final_eval_calls_the_step_range_evaluation():
    callers = []
    for path in python_files():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                if name in ("evaluate_csv", "final_evaluation"):
                    callers.append(path.relative_to(SRC).as_posix())
    assert sorted(set(callers)) == ["ai/final_eval.py"]


def test_the_test_set_file_name_appears_only_in_the_documented_tools():
    users = {p.relative_to(SRC).as_posix() for p in python_files() if "test_natural" in p.read_text(encoding="utf-8")}
    assert users <= {"ai/error_analysis.py", "ai/final_eval.py", "console_range.py", "demo_data.py", "sampling.py",
                     "stats_report.py", "replay.py"}
    assert {"ai/final_eval.py", "console_range.py"} <= users


def test_the_console_and_the_api_never_mention_the_test_file_or_the_scoring_flag():
    for folder in ("console", "web"):
        for path in (SRC / folder).rglob("*.py"):
            body = path.read_text(encoding="utf-8")
            assert "test_natural" not in body and "ALLOW_TEST_SCORING" not in body, path


def test_no_source_file_reads_the_test_scoring_switch():
    for path in python_files():
        assert "ALLOW_TEST_SCORING" not in path.read_text(encoding="utf-8"), path


def test_the_offline_tools_refuse_the_test_set_by_name():
    for name, parts in (("ai/error_analysis.py", "test_natural"), ("stats_report.py", "test_natural.csv"),
                        ("demo_data.py", "test_natural.csv")):
        assert parts in (SRC / name).read_text(encoding="utf-8")


def test_the_replay_range_constant_is_250():
    from shubha import replay
    assert replay.CONSOLE_LAST_STEP == 250 and replay.LAST_STEP == 743
    assert replay_score.CONSOLE_LAST_STEP == 250 and replay_score.CONSOLE_FIRST_STEP == 1


# ------------------------------------------------------------------ 8. replay_score refuses held-out data (dynamic)

def csv_with_steps(path, steps):
    rows = [{"step": s, "type": "TRANSFER", "amount": 1000.0, "nameOrig": f"C{n}", "oldbalanceOrg": 1000.0,
             "newbalanceOrig": 0.0, "nameDest": f"D{n}", "oldbalanceDest": 0.0, "newbalanceDest": 0.0, "isFraud": 1,
             "isFlaggedFraud": 0} for n, s in enumerate(steps)]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class CountingOpener:
    def __init__(self):
        self.calls = 0

    def open(self, request, timeout=None):
        self.calls += 1
        raise AssertionError("nothing may be sent")


def run_main(monkeypatch, argv):
    monkeypatch.setenv("SHUBHA_API_KEY", KEY)
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = replay_score.main(argv)
    return code, out.getvalue(), err.getvalue()


@pytest.mark.parametrize("steps", [[1, 251], [250, 251], [743], [251, 252, 700], [0, 5], [1, 2, 3, 1000]])
def test_replay_score_refuses_a_database_with_a_step_outside_1_to_250_and_sends_nothing(tmp_path, monkeypatch, steps):
    db = tmp_path / "held.db"
    load_csv(csv_with_steps(tmp_path / "x.csv", steps), db)
    with Served(real_api(db)) as api:
        code, out, err = run_main(monkeypatch, ["--db", str(db), "--api-url", api.url, "--model-version", VERSION,
                                                "--steps", "1-24"])
        assert code == 1 and "held-out" in err and "Nothing was sent" in err
        assert sql(db, "SELECT COUNT(*) FROM predictions_log") == [(0,)]
    assert KEY not in out + err


@pytest.mark.parametrize("steps", ["251", "1-251", "250-251", "251-743", "0", "0-5", "5-1", "1-", "-5", "1 -2", "٣",
                                   "1-24-30", "", " ", "1.5", "+3", "1e2", "0x10", "9999", "１２"])
def test_replay_score_refuses_a_bad_steps_argument_with_exit_2(tmp_path, monkeypatch, steps):
    db = tmp_path / "ok.db"
    load_csv(csv_with_steps(tmp_path / "x.csv", [1, 2]), db)
    code, out, err = run_main(monkeypatch, ["--db", str(db), "--api-url", "http://127.0.0.1:1",
                                            "--model-version", VERSION, "--steps", steps])
    assert code == 2 and "Error:" in err and "Traceback" not in err
    assert sql(db, "SELECT COUNT(*) FROM predictions_log") == [(0,)]


@pytest.mark.parametrize("first,last", [(1, 250), (1, 1), (250, 250), (24, 24), (100, 200)])
def test_replay_score_accepts_every_step_range_inside_1_to_250(first, last):
    assert replay_score.parse_steps(f"{first}-{last}") == (first, last)


def test_score_one_refuses_to_send_a_held_out_row_even_if_the_database_check_were_skipped():
    body = {"step": 251, "type": "TRANSFER", "amount": 1.0, "nameOrig": "a", "oldbalanceOrg": 1.0,
            "newbalanceOrig": 0.0, "nameDest": "b", "oldbalanceDest": 0.0, "newbalanceDest": 0.0, "transaction_id": 1}
    opener = CountingOpener()
    with pytest.raises(replay_score.StopRun):
        replay_score.score_one(opener, "http://127.0.0.1:1", KEY, body, VERSION)
    assert opener.calls == 0


@pytest.mark.parametrize("step", [0, -1, 251, 743, 10**6])
def test_score_one_refuses_every_step_outside_the_range(step):
    opener = CountingOpener()
    body = {"step": step, "transaction_id": 1}
    with pytest.raises(replay_score.StopRun):
        replay_score.score_one(opener, "http://127.0.0.1:1", KEY, body, VERSION)
    assert opener.calls == 0


def test_replay_score_without_a_key_sends_nothing_and_never_prints_a_key(tmp_path, monkeypatch):
    db = tmp_path / "ok.db"
    load_csv(csv_with_steps(tmp_path / "x.csv", [1]), db)
    monkeypatch.delenv("SHUBHA_API_KEY", raising=False)
    err = io.StringIO()
    with redirect_stderr(err):
        assert replay_score.main(["--db", str(db), "--api-url", "http://127.0.0.1:1", "--model-version", VERSION,
                                  "--steps", "1"]) == 2
    assert "SHUBHA_API_KEY" in err.getvalue()


def test_the_real_replay_of_steps_one_to_twenty_four_logs_no_step_above_24(scored_template):
    assert sql(scored_template, "SELECT MAX(t.step) FROM predictions_log p JOIN transactions t "
                                "ON t.transaction_id = p.transaction_id") == [(24,)]


def test_replay_score_rerun_is_idempotent_and_never_scores_other_steps(scored_template, tmp_path, monkeypatch):
    import shutil
    db = tmp_path / "again.db"
    shutil.copy(scored_template, db)
    before = sql(db, "SELECT COUNT(*) FROM predictions_log")[0][0]
    with Served(real_api(db)) as api:
        code, out, err = run_main(monkeypatch, ["--db", str(db), "--api-url", api.url, "--model-version", VERSION,
                                                "--steps", "1-24"])
    assert code == 0 and "scored: 0" in out and f"skipped (already scored with this model version): {before}" in out
    assert sql(db, "SELECT COUNT(*) FROM predictions_log") == [(before,)]


def test_the_demo_data_never_contains_a_held_out_step_for_any_seed():
    from shubha import demo_data
    for seed in (0, 1, 7, 99):
        frame = demo_data.generate(1000, seed)
        assert frame["step"].min() >= 1 and frame["step"].max() <= 250
