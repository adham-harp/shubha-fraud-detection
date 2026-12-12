"""SHUBHA_DEMO=1: the console shows "DEMO DATA - not PaySim" on every page (the Docker demo's data is invented)."""

import pytest

from shubha.console.app import create_console
from shubha.console.settings import ConfigError, app_from_env, read_demo
from tests.test_console import KEY, PASSWORD, SECRET, build_db, good_env, login

BANNER = 'class="demo-banner"'
TEXT = "DEMO DATA - not PaySim"


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "c.db"
    build_db(path, [{"p": 0.9}, {"p": 0.8}])
    return path


def client_for(db, demo):
    app = create_console(db, "http://127.0.0.1:1", KEY, SECRET, PASSWORD, secure_cookie=False, login_delay=0,
                         demo=demo)
    return app.test_client()


def test_banner_is_on_the_login_page_in_demo_mode(db):
    html = client_for(db, True).get("/login").get_data(as_text=True)
    assert BANNER in html and TEXT in html


def test_banner_is_on_the_app_pages_in_demo_mode(db):
    client = client_for(db, True)
    login(client)
    for path in ("/queue", "/threshold"):
        response = client.get(path)
        assert response.status_code == 200
        assert TEXT in response.get_data(as_text=True), path


def test_banner_is_on_error_pages_and_after_a_failed_login_in_demo_mode(db):
    client = client_for(db, True)
    assert TEXT in client.post("/login", data={"password": "wrong"}).get_data(as_text=True)
    login(client)
    missing = client.get("/no-such-page")
    assert missing.status_code == 404 and TEXT in missing.get_data(as_text=True)
    assert TEXT in client.get("/queue?version=bad%20version").get_data(as_text=True)


def test_banner_is_the_first_thing_in_the_body_and_appears_once(db):
    html = client_for(db, True).get("/login").get_data(as_text=True)
    assert html.count(TEXT) == 1
    body_end = html.index(">", html.index("<body")) + 1
    assert html[body_end:].lstrip().startswith("<div " + BANNER) and html.index(BANNER) < html.index("<main")


def test_no_banner_without_demo_mode(db):
    client = client_for(db, False)
    assert BANNER not in client.get("/login").get_data(as_text=True)
    login(client)
    assert TEXT not in client.get("/queue").get_data(as_text=True)


def test_demo_defaults_to_off(db):
    app = create_console(db, "http://127.0.0.1:1", KEY, SECRET, PASSWORD, secure_cookie=False)
    assert TEXT not in app.test_client().get("/login").get_data(as_text=True)


def test_banner_keeps_the_page_security_headers_and_uses_a_class_not_inline_style(db):
    response = client_for(db, True).get("/login")
    html = response.get_data(as_text=True)
    assert "style=" not in html and "<style" not in html and "<script" not in html
    assert "default-src 'none'" in response.headers["Content-Security-Policy"]
    css = client_for(db, True).get("/static/console.css").get_data(as_text=True)
    assert ".demo-banner" in css and "--demo-bg" in css and css.count("prefers-color-scheme: dark") >= 2


@pytest.mark.parametrize("value, expected", [("1", True), ("0", False), ("", False), (" 1 ", True)])
def test_setting_values(db, value, expected):
    assert read_demo({**good_env(db), "SHUBHA_DEMO": value}) is expected
    app = app_from_env({**good_env(db), "SHUBHA_DEMO": value})
    assert (TEXT in app.test_client().get("/login").get_data(as_text=True)) is expected


def test_setting_defaults_to_off(db):
    assert read_demo(good_env(db)) is False
    assert TEXT not in app_from_env(good_env(db)).test_client().get("/login").get_data(as_text=True)


@pytest.mark.parametrize("value", ["true", "yes", "2", "on", "-1", "01"])
def test_a_wrong_setting_stops_the_start_with_a_fixed_message(db, value):
    with pytest.raises(ConfigError) as error:
        app_from_env({**good_env(db), "SHUBHA_DEMO": value})
    assert "SHUBHA_DEMO must be 1 or 0" in str(error.value) and value not in str(error.value)


def test_the_dashboard_says_in_demo_mode_that_chart_three_is_the_real_evaluation(tmp_path):
    from tests.test_dashboard import GOOD_RUNS, VERSION

    log = tmp_path / "runs.jsonl"
    log.write_text(GOOD_RUNS + "\n", encoding="utf-8")
    path = tmp_path / "d.db"
    build_db(path, [{"p": 0.9}, {"p": 0.8}])
    note = ('Demo mode: the panel "How does the model compare with the simple rules?" shows the logged results '
            'of the real PaySim evaluation')
    for demo, expected in ((True, True), (False, False)):
        app = create_console(path, "http://127.0.0.1:1", KEY, SECRET, PASSWORD, secure_cookie=False, login_delay=0,
                             demo=demo, runs_log=log)
        client = app.test_client()
        login(client)
        html = client.get(f"/dashboard?version={VERSION}").get_data(as_text=True)
        assert (note in html) is expected
