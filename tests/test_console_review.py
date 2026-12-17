"""Review mode (/review): positions, decisions, CSRF, hostile input, fixed messages, the keys script, design files."""
import io
import re
import urllib.error
from pathlib import Path

import pytest

from shubha.console import overview, queries
from shubha.console.review import drain_view, parse_position
from tests.test_console import KEY, LiveApi, build_db, login, make_console, rows, token
from tests.test_console_contrast import ratio, themes

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "src" / "shubha" / "console"
JS = (CONSOLE / "static" / "review.js").read_text(encoding="utf-8")
CSS = (CONSOLE / "static" / "console.css").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    monkeypatch.setattr(overview, "CACHE_SECONDS", 0.0)
    overview.clear_cache()
    yield
    overview.clear_cache()


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "r.db"
    build_db(path, [{"p": 0.70, "sender": "CLOW"}, {"p": 0.99, "sender": "CHIGH"}, {"p": 0.80, "sender": "CMID"},
                    {"p": 0.95, "verdict": "NOT_FRAUD"}, {"p": 0.97, "decision": "fraud", "sender": "CDONE"},
                    {"p": 0.98, "version": "nb-old"}, {"p": 0.96, "step": 251, "sender": "CHELD"}])
    return path


@pytest.fixture
def client(db):
    c = make_console(db)
    login(c)
    return c


def page(client, query=""):
    return client.get("/review" + query).get_data(as_text=True)


def shown(html):
    return re.findall(r'<dt>Sender</dt><dd>([^<]+)</dd>', html)


def post(client, prediction_id, data=None, **fields):
    form = {"decision": "fraud", "version": "nb-t1", "i": "0", "csrf_token": token(client, "/review")}
    form.update(fields)
    if data is not None:
        form = data
    return client.post(f"/review/{prediction_id}/decision", data=form)


# ---------------------------------------------------------------- login and the page

def test_review_and_its_decision_need_login(db):
    c = make_console(db)
    for response in (c.get("/review"), c.post("/review/1/decision", data={})):
        assert response.status_code == 302 and response.headers["Location"].endswith("/login")


def test_the_page_has_one_h1_one_main_one_current_item_and_the_title(client):
    html = page(client)
    assert html.count("<h1") == 1 and html.count("<main") == 1
    assert "<title>Review - Shubha console</title>" in html
    assert re.findall(r'aria-current="page"[^>]*>(?:<svg\b.*?</svg>)?<span>([^<]+)</span>', html, re.S) == ["Review"]
    assert re.findall(r'aria-current="page"[^>]*><svg\b.*?</svg><span>([^<]+)</span>', page(client).replace(
        "\n", ""), re.S) == ["Review"]


def test_the_home_page_the_login_and_a_second_login_page_visit_all_go_to_review(db):
    c = make_console(db)
    answer = c.post("/login", data={"password": "analyst-password-1"})
    assert answer.status_code == 302 and answer.headers["Location"].endswith("/review")
    for path in ("/", "/login"):
        response = c.get(path)
        assert response.status_code == 302 and response.headers["Location"].endswith("/review"), path


def test_a_logged_out_visit_to_the_home_page_goes_to_the_login(db):
    response = make_console(db).get("/")
    assert response.status_code == 302 and response.headers["Location"].endswith("/login")


@pytest.mark.parametrize("path", ["/overview"])
def test_the_removed_page_is_the_normal_404_page_for_a_logged_in_analyst(client, path):
    response = client.get(path)
    html = response.get_data(as_text=True)
    assert response.status_code == 404 and "<h1>404</h1>" in html and 'href="/review"' in html
    assert "Back to review" in html and "overview" not in html.lower().replace("overview.", "")


def test_a_logged_out_visit_to_a_removed_page_is_a_404_or_the_login_never_a_page(db):
    response = make_console(db).get("/overview")
    assert response.status_code in (302, 404) and "Overview" not in response.get_data(as_text=True)


def test_the_menu_has_exactly_the_eight_pages_in_order_under_three_groups(client):
    html = page(client)
    nav = re.search(r'<nav class="nav".*?</nav>', html, re.S).group(0)
    assert re.findall(r'<p class="nav-label">([^<]+)</p>', nav) == ["Work", "Analysis", "Learn"]
    assert re.findall(r"<span>([^<]+)</span></a></li>", nav) == [
        "Review", "Alerts", "Performance", "What-if", "Real data", "Evidence", "Try it", "About"]
    assert re.findall(r'<li><a href="([^"]+)"', nav) == [
        "/review", "/queue", "/dashboard", "/threshold", "/real-data", "/statistics", "/try", "/about"]
    assert "How it works" not in html and "/overview" not in html


def test_the_sidebar_pulse_strip_still_renders_and_the_live_json_still_answers(client):
    html = page(client)
    figure = re.search(r'<figure class="spark">.*?</figure>', html, re.S).group(0)
    assert re.search(r"<figcaption>Last \d+ scored, \d+ alerts?</figcaption>", figure)
    assert figure.count('<rect class="bar ') >= 1
    answer = client.get("/live.json")
    assert answer.status_code == 200 and answer.get_json()["scored"] >= 1


def test_the_first_card_is_the_riskiest_and_skip_walks_on_then_wraps(client):
    assert shown(page(client)) == ["CHIGH"]
    assert shown(page(client, "?i=1")) == ["CMID"] and shown(page(client, "?i=2")) == ["CLOW"]
    assert 'href="/review?version=nb-t1&amp;i=1"' in page(client)
    assert shown(page(client, "?i=3")) == ["CHIGH"] and shown(page(client, "?i=999999")) == ["CHIGH"]


def test_the_held_out_step_decided_wrong_version_and_not_fraud_never_show(client):
    seen = [shown(page(client, f"?i={n}"))[0] for n in range(6)]
    assert set(seen) == {"CHIGH", "CMID", "CLOW"}
    assert "CHELD" not in page(client, "?version=nb-t1")


@pytest.mark.parametrize("value", ["", "x", "-1", "1.5", " 1", "1 ", "٣", "١", "1234567", "9" * 40, "%00", "1e3", "+1"])
def test_bad_positions_count_as_zero_and_never_fail(client, value):
    response = client.get("/review", query_string={"i": value})
    assert response.status_code == 200 and shown(response.get_data(as_text=True)) == ["CHIGH"]


def test_a_repeated_position_counts_as_zero(client):
    response = client.get("/review?i=2&i=1")
    assert response.status_code == 200 and shown(response.get_data(as_text=True)) == ["CHIGH"]


def test_the_position_parser_and_the_drain_helper():
    assert parse_position("12") == 12 and parse_position("123456") == 123456 and parse_position("1234567") == 0
    assert parse_position(None) == 0 and parse_position("٣") == 0
    assert drain_view(100, 0) == "100.0" and drain_view(100, 25) == "75.0" and drain_view(0, 0) is None
    assert drain_view(100, 150) == "0.0" and drain_view(float("nan"), 1) is None and drain_view("x", 1) is None


@pytest.mark.parametrize("bad", ["../x", "x" * 101, "café", "a b", "<script>"])
def test_a_bad_version_is_a_400_page(client, bad):
    assert client.get("/review", query_string={"version": bad}).status_code == 400


def test_an_unknown_version_shows_the_empty_state(client):
    html = page(client, "?version=nb-none")
    assert "There is no open alert to review." in html and 'href="/overview"' not in html and 'href="/queue"' in html


def test_no_predictions_at_all_shows_the_empty_state(tmp_path):
    path = tmp_path / "e.db"
    build_db(path, [])
    c = make_console(path)
    login(c)
    html = c.get("/review").get_data(as_text=True)
    assert "There is no open alert to review." in html and "<form" not in html.split("<main")[1]


def test_the_card_has_the_note_the_drain_strip_the_reasons_and_the_case_link(client):
    html = page(client)
    assert "inflated" in html and "6.2%" in html and "synthetic" in html
    assert 'class="drain-strip"' in html and "<strong>100.0%</strong> of the sender" in html
    assert "Rule: account emptied" in html and 'class="reasons rule"' in html
    assert "/alerts/2?version=nb-t1" in html
    assert "<h2" not in html.split("<main")[1]                  # the queue's "<h2>TYPE amount" markup is not reused


def test_the_receiver_zero_note_appears_when_both_receiver_balances_are_zero(client):
    assert "The receiver balances are 0 before and after" in page(client)


def test_progress_follows_the_overview_totals(client):
    html = page(client)
    assert "Alerts decided: <strong>1</strong> of 4" in html and "Open: <strong>3</strong>" in html


# ---------------------------------------------------------------- decisions

def test_a_decision_is_saved_through_the_api_and_returns_to_review(db):
    with LiveApi(db) as api:
        c = make_console(db, api.url)
        login(c)
        response = post(c, 2, i="0")
        assert response.status_code == 302 and response.headers["Location"] == "/review?version=nb-t1&i=0"
        html = c.get(response.headers["Location"]).get_data(as_text=True)
        assert "Decision saved." in html and 'role="status" aria-live="polite"' in html
        assert shown(html) == ["CMID"] and "Alerts decided: <strong>2</strong>" in html
        assert [r[1] for r in rows(db)][1] == "fraud"


def test_the_shared_counts_change_at_once(db):
    with LiveApi(db) as api:
        c = make_console(db, api.url)
        login(c)
        before = c.get("/live.json").get_data(as_text=True)
        post(c, 2)
        after = c.get("/live.json").get_data(as_text=True)
        assert before != after


def test_the_queue_decision_still_redirects_to_the_queue(db):
    with LiveApi(db) as api:
        c = make_console(db, api.url)
        login(c)
        response = c.post("/queue/2/decision", data={"decision": "fraud", "version": "nb-t1",
                                                     "csrf_token": token(c)})
        assert response.headers["Location"] == "/queue?version=nb-t1"


@pytest.mark.parametrize("i, expected", [("5", "5"), ("", "0"), ("x", "0"), ("٣", "0"), ("1234567", "0")])
def test_the_redirect_position_is_validated(db, i, expected):
    with LiveApi(db) as api:
        c = make_console(db, api.url)
        login(c)
        response = post(c, 2, i=i)
        assert response.headers["Location"] == f"/review?version=nb-t1&i={expected}"


def test_next_and_referer_are_ignored(db):
    with LiveApi(db) as api:
        c = make_console(db, api.url)
        login(c)
        response = c.post("/review/2/decision", headers={"Referer": "https://evil.example/x"},
                          data={"decision": "fraud", "version": "nb-t1", "i": "0", "next": "//evil.com",
                                "csrf_token": token(c, "/review")})
        assert response.headers["Location"] == "/review?version=nb-t1&i=0"


class Spy:
    def open(self, request, timeout=None):
        raise AssertionError("the API must not be called")


def test_csrf_and_input_errors_are_400_and_make_no_api_call(db):
    c = make_console(db, opener=Spy())
    login(c)
    good = token(c, "/review")
    base = {"decision": "fraud", "version": "nb-t1", "i": "0"}
    cases = [base, {**base, "csrf_token": "wrong"}, {**base, "csrf_token": ""},
             {**base, "csrf_token": good, "decision": "maybe"}, {**base, "csrf_token": good, "decision": ""},
             {**base, "csrf_token": good, "version": "../x"}, {**base, "csrf_token": good, "version": "v" * 101},
             {**base, "csrf_token": good, "version": "café"}, {"csrf_token": good, "decision": "fraud"}]
    for data in cases:
        assert c.post("/review/2/decision", data=data).status_code == 400, data
    assert c.get("/review/2/decision").status_code == 405
    assert rows(db)[1][1] is None


@pytest.mark.parametrize("prediction_id", ["0", "-1", str(2**63), str(10**30), "٣", "abc", "1.5"])
def test_odd_ids_are_404_and_make_no_api_call(db, prediction_id):
    c = make_console(db, opener=Spy())
    login(c)
    response = c.post(f"/review/{prediction_id}/decision",
                      data={"decision": "fraud", "version": "nb-t1", "i": "0", "csrf_token": token(c, "/review")})
    assert response.status_code == 404


@pytest.mark.parametrize("prediction_id", [4, 5, 6, 7, 999])
def test_decided_other_version_held_out_or_unknown_alerts_are_404(db, prediction_id):
    c = make_console(db, opener=Spy())
    login(c)
    assert post(c, prediction_id).status_code == 404


class Fake:
    def __init__(self, status=None, body=b"{}", error=None):
        self.status, self.body, self.error = status, body, error

    def open(self, request, timeout=None):
        if self.error:
            raise self.error
        raise urllib.error.HTTPError(request.full_url, self.status, "x", {}, io.BytesIO(self.body))


@pytest.mark.parametrize("fake, fixed", [
    (Fake(error=OSError("boom " + KEY)), "could not be saved"),
    (Fake(error=TimeoutError("slow")), "could not be saved"),
    (Fake(404, b'{"error":"secret detail"}'), "not in the queue any more"),
    (Fake(409, b'{"error":"secret detail"}'), "Someone else already decided"),
    (Fake(500, b'{"error":"secret detail"}'), "could not be saved"), (Fake(200, b"not json"), "could not be saved"),
    (Fake(502, b"x" * 100000), "could not be saved")])
def test_api_problems_show_only_fixed_messages(db, fake, fixed):
    c = make_console(db, opener=fake)
    login(c)
    response = post(c, 2)
    assert response.status_code == 302
    html = c.get(response.headers["Location"]).get_data(as_text=True)
    assert fixed in html
    assert KEY not in html and "secret detail" not in html and "boom" not in html and "slow" not in html


# ---------------------------------------------------------------- labels, CSP, script, design files

def test_the_page_is_the_same_whatever_the_fraud_labels_say_and_never_names_them(tmp_path):
    htmls = []
    for name, label in (("one.db", 1), ("zero.db", 0)):
        path = tmp_path / name
        build_db(path, [{"p": 0.9, "label": label}, {"p": 0.8, "label": label}])
        c = make_console(path)
        login(c)
        htmls.append(re.sub(r'value="[^"]{20,}"', 'value="T"', page(c)))
    assert htmls[0] == htmls[1]
    lowered = htmls[0].lower()
    assert "is_fraud" not in lowered and "fraud_labels" not in lowered


def test_the_page_never_reads_the_label_table(db, monkeypatch):
    seen = []
    original = queries.connect

    def spying(path):
        conn = original(path)
        conn.set_trace_callback(seen.append)
        return conn

    monkeypatch.setattr(queries, "connect", spying)
    c = make_console(db)
    login(c)
    assert c.get("/review").status_code == 200 and seen
    assert not any("fraud_labels" in statement for statement in seen)


def test_the_csp_is_unchanged_and_the_page_has_no_inline_script_or_style(client):
    response = client.get("/review")
    csp = response.headers["Content-Security-Policy"]
    assert csp == ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; "
                   "connect-src 'self'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'")
    html = response.get_data(as_text=True)
    assert not re.search(r"<style|\sstyle=|\son[a-z]+=|javascript:|https?://", html)
    assert re.findall(r'<script[^>]*>', html) == ['<script src="/static/review.js" defer>']
    assert "live.js" not in html and re.search(r'src="/static/[a-z]+\.js"', html)


def test_review_js_has_no_network_or_html_building_and_guards_keys_and_double_posts():
    assert not re.search(r"fetch\(|XMLHttpRequest|eval\(|innerHTML|outerHTML|document\.write|https?://|Function\(", JS)
    for needle in ("event.repeat", "isComposing", "ctrlKey", "altKey", "metaKey", "shiftKey", "isContentEditable",
                   "toLowerCase()", "button.disabled", "submit", ".click()"):
        assert needle.replace("button.disabled", "disabled = true") in JS or needle in JS, needle
    assert "disabled = true" in JS and "input|textarea|select" in JS
    assert "\r" not in JS


def test_every_key_target_exists_on_the_page(client):
    html = page(client)
    assert len(re.findall(r'[a-z]: "review-[a-z]+"', JS)) == 4
    for target in re.findall(r'[a-z]: "(review-[a-z]+)"', JS):
        assert f'id="{target}"' in html


def test_the_new_fonts_and_licences_exist_and_the_old_ones_are_gone():
    fonts = CONSOLE / "static" / "fonts"
    assert {p.name for p in fonts.iterdir()} == {
        "schibsted-grotesk-latin-wght-normal.woff2", "figtree-latin-wght-normal.woff2",
        "OFL-schibsted-grotesk.txt", "OFL-figtree.txt"}
    assert "Bricolage" not in CSS and "Public Sans" not in CSS
    assert "Schibsted Grotesk" in CSS and "Figtree" in CSS


def test_review_rules_exist_and_follow_the_design_limits():
    assert "text-transform" not in CSS and "gradient" not in CSS and "\\00B7" not in CSS
    block = re.search(r"\.review-card \{(.*?)\}", CSS, re.S).group(1)
    assert "max-width: 44rem" in block and "box-shadow" in block
    assert CSS.count("box-shadow: 0 1px 2px") == 1                       # elevation only on the review card
    assert re.search(r"prefers-reduced-motion: no-preference\) \{\s*\.drain-strip \.gone", CSS)


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("fg, bg, needed", [
    ("ink", "surface", 4.5), ("muted", "surface", 4.5), ("muted", "ground", 4.5), ("alert", "surface", 4.5),
    ("brand", "surface", 4.5), ("brand", "ground", 4.5), ("on-brand", "brand", 4.5), ("on-alert", "alert", 4.5),
    ("alert", "ground", 4.5), ("ink", "brand-wash", 4.5), ("alert", "alert-wash", 4.5), ("line", "surface", 1.0)])
def test_contrast_of_the_pairs_used_on_the_review_card(theme, fg, bg, needed):
    colors = themes()[theme]
    assert ratio(colors[fg], colors[bg]) >= needed, (theme, fg, bg)


def test_the_drain_strip_track_and_fill_are_visible_in_both_themes():
    for theme in ("light", "dark"):
        colors = themes()[theme]
        assert ratio(colors["alert"], colors["surface"]) >= 3.0 and ratio(colors["alert"], colors["line"]) >= 2.0


# ---------------------------------------------------------------- the query

def test_alerts_offset_reads_the_slice_at_a_position_and_never_a_held_out_step(tmp_path):
    path = tmp_path / "big.db"
    build_db(path, [{"p": 0.5 + n / 4000} for n in range(1000)] + [{"p": 0.999, "step": 251}])
    first, total = queries.alerts(path, "nb-t1", limit=1, offset=0)
    assert total == 1000
    second, _ = queries.alerts(path, "nb-t1", limit=1, offset=1)
    last, _ = queries.alerts(path, "nb-t1", limit=1, offset=999)
    assert first[0]["probability"] > second[0]["probability"] > last[0]["probability"]
    assert queries.alerts(path, "nb-t1", limit=1, offset=1000)[0] == []
    counts = {}
    original = queries.connect
    for position in (0, 500):
        statements = []

        def spying(db_path, statements=statements):
            conn = original(db_path)
            conn.set_trace_callback(statements.append)
            return conn

        queries.connect = spying
        try:
            c = make_console(path)
            login(c)
            statements.clear()
            assert c.get(f"/review?i={position}").status_code == 200
        finally:
            queries.connect = original
        counts[position] = len([x for x in statements if x.lstrip().upper().startswith("SELECT")])
    assert counts[0] == counts[500] <= 12                                 # a fixed number of queries, not 1,000


def test_the_short_about_page_has_the_three_sections_and_no_numbers(client):
    response = client.get("/about")
    html = response.get_data(as_text=True)
    assert response.status_code == 200
    assert re.findall(r"<h2>([^<]+)</h2>", html) == ["How it works", "What not to trust", "The data is synthetic"]
    body = re.search(r'<div class="prose">(.*?)</div>', html, re.S).group(1)
    assert not re.search(r"\d", re.sub(r"<[^>]+>", " ", body))
    assert 'href="/real-data"' in body and "<script" not in html and "<svg" not in body


def test_the_about_page_needs_the_login(db):
    response = make_console(db).get("/about")
    assert response.status_code == 302 and response.headers["Location"].endswith("/login")
