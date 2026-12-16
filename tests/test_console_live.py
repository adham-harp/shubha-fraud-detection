"""GET /live.json: schema, bounds, hostile parameters, held-out safety, cache, concurrency, and the script tags."""
import json
import re
import sqlite3
import threading
import time
from contextlib import closing
from html.parser import HTMLParser
from pathlib import Path

import pytest

from shubha.console import live, metrics, overview, queries
from shubha.console.app import create_console
from tests.test_console import BAD, KEY, PASSWORD, SECRET, LiveApi, build_db, login, make_console, token

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "src" / "shubha" / "console"
KEYS = {"latest_id", "scored", "alerts", "decided", "recent"}
ITEM_KEYS = {"id", "tx", "step", "p", "alert"}


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    """The 3 second cache has its own tests below; every other test must see its own writes at once."""
    monkeypatch.setattr(overview, "CACHE_SECONDS", 0.0)
    overview.clear_cache()
    yield
    overview.clear_cache()


def make(tmp_path, rows):
    path = tmp_path / "live.db"
    build_db(path, rows)
    client = make_console(path)
    login(client)
    return path, client


def fetch(client, query="", status=200):
    response = client.get("/live.json" + query)
    assert response.status_code == status, (query, response.status_code, response.get_data(as_text=True)[:200])
    return response, json.loads(response.get_data(as_text=True))


def mixed_rows():
    # prediction ids 1..6 in steps 1..6: three alerts (one decided), three without an alert
    return [
        {"p": 0.0204, "verdict": "NOT_FRAUD", "step": 1}, {"p": 0.10, "verdict": "NOT_FRAUD", "step": 2},
        {"p": 0.9749, "decision": "fraud", "step": 3}, {"p": 0.40, "verdict": "NOT_FRAUD", "step": 4},
        {"p": 0.99951, "step": 5}, {"p": 0.95, "step": 6},
    ]


# ---------------------------------------------------------------- the answer

def test_the_answer_has_exactly_the_fixed_schema(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    response, data = fetch(client)
    assert set(data) == KEYS and all(set(item) == ITEM_KEYS for item in data["recent"])
    assert data["scored"] == 6 and data["alerts"] == 3 and data["decided"] == 1 and data["latest_id"] == 6
    assert [i["id"] for i in data["recent"]] == [1, 2, 3, 4, 5, 6]               # oldest first
    assert [i["step"] for i in data["recent"]] == [1, 2, 3, 4, 5, 6]
    assert [i["alert"] for i in data["recent"]] == [False, False, True, False, True, True]
    assert all(type(i["alert"]) is bool and type(i["id"]) is int and type(i["step"]) is int for i in data["recent"])
    assert all(type(i["tx"]) is int for i in data["recent"])
    assert [i["tx"] for i in data["recent"]] == [1, 2, 3, 4, 5, 6]               # the stored transaction of each row
    assert all(type(data[k]) is int for k in ("latest_id", "scored", "alerts", "decided"))


def test_p_is_rounded_to_three_digits(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    _, data = fetch(client)
    assert [i["p"] for i in data["recent"]] == [0.02, 0.1, 0.975, 0.4, 1.0, 0.95]
    for item in data["recent"]:
        assert len(repr(item["p"]).split(".")[-1]) <= 3


def test_headers_login_and_content_type(tmp_path):
    path, client = make(tmp_path, mixed_rows())
    response, _ = fetch(client)
    assert response.headers["Cache-Control"] == "no-store" and response.mimetype == "application/json"
    assert "default-src 'none'" in response.headers["Content-Security-Policy"]
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    anonymous = make_console(path)
    anon = anonymous.get("/live.json")
    assert anon.status_code == 302 and anon.headers["Location"].endswith("/login")


def test_only_get_is_allowed(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    for method in ("post", "put", "delete", "patch"):
        assert getattr(client, method)("/live.json").status_code == 405


def test_the_counts_equal_the_overview_figures(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    _, data = fetch(client)
    html = client.get("/overview").get_data(as_text=True)
    found = dict(re.findall(r"<div[^>]*><dt>([^<]+)</dt><dd>([^<]+)", html))
    assert found["Transactions scored"] == str(data["scored"]) and found["Alerts raised"] == str(data["alerts"])
    assert found["Alerts decided"] == str(data["decided"])


def test_an_empty_database_and_a_version_without_rows_give_the_empty_answer(tmp_path):
    path = tmp_path / "e.db"
    build_db(path, [])
    client = make_console(path)
    login(client)
    assert fetch(client)[1] == {"latest_id": 0, "scored": 0, "alerts": 0, "decided": 0, "recent": []}
    _, other = make(tmp_path, mixed_rows())
    assert fetch(other, "?version=nb-none")[1] == {"latest_id": 0, "scored": 0, "alerts": 0, "decided": 0, "recent": []}


def test_at_most_150_items_the_newest_ones(tmp_path):
    _, client = make(tmp_path, [{"p": 0.5, "verdict": "NOT_FRAUD", "step": 1 + n % 250} for n in range(400)])
    response, data = fetch(client)
    assert len(data["recent"]) == 150 and data["scored"] == 400 and data["latest_id"] == 400
    assert [i["id"] for i in data["recent"]] == list(range(251, 401))
    assert len(response.get_data()) < 12_000


def test_the_latest_prediction_of_a_transaction_is_the_one_shown(tmp_path):
    path, client = make(tmp_path, [{"p": 0.95, "step": 1}, {"p": 0.2, "verdict": "NOT_FRAUD", "step": 2}])
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, "
                     "verdict, reasons) VALUES (1, 'f', 'nb-t1', 0.3, 'NOT_FRAUD', '[]')")
        conn.commit()
    _, data = fetch(client)
    assert [(i["id"], i["alert"]) for i in data["recent"]] == [(2, False), (3, False)]
    assert [i["tx"] for i in data["recent"]] == [2, 1]                    # one item per transaction; 1 was re-scored
    assert data["scored"] == 2 and data["alerts"] == 0 and data["latest_id"] == 3


# ---------------------------------------------------------------- after

def test_after_returns_only_newer_items_and_keeps_the_counts(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    _, data = fetch(client, "?after=4")
    assert [i["id"] for i in data["recent"]] == [5, 6] and data["scored"] == 6 and data["latest_id"] == 6
    assert fetch(client, "?after=6")[1]["recent"] == [] and fetch(client, "?after=999999999999")[1]["recent"] == []
    assert [i["id"] for i in fetch(client, "?after=0")[1]["recent"]] == [1, 2, 3, 4, 5, 6]
    assert fetch(client, "?after=000004")[1]["recent"][0]["id"] == 5


@pytest.mark.parametrize("bad", ["", "-1", "+1", "1.5", "1e3", "abc", " 1", "1 ", "1%20", "1;2", "0x10", "1" * 13,
                                 "9" * 13, "١٢٣", "%C2%B2", "%00", "<script>", "null", "NaN", "1,2"])
def test_a_bad_after_is_a_400_with_the_fixed_json_sentence(tmp_path, bad):
    _, client = make(tmp_path, mixed_rows())
    response = client.get("/live.json?after=" + bad)
    assert response.status_code == 400 and response.mimetype == "application/json"
    assert response.get_json() == {"error": live.BAD_AFTER}
    assert "<script>" not in response.get_data(as_text=True)
    assert response.headers["Cache-Control"] == "no-store"


def test_twelve_digits_are_accepted_and_the_first_of_two_values_wins(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    assert fetch(client, "?after=" + "9" * 12)[1]["recent"] == []
    assert [i["id"] for i in fetch(client, "?after=4&after=zzz")[1]["recent"]] == [5, 6]
    assert client.get("/live.json?after=zzz&after=4").status_code == 400


# ---------------------------------------------------------------- the version

@pytest.mark.parametrize("bad", ["a b", "x" * 101, "<script>", "nb;v", "nb\nv", ""])
def test_a_hostile_version_is_a_400_json_that_does_not_echo_it(tmp_path, bad):
    _, client = make(tmp_path, mixed_rows())
    response = client.get("/live.json", query_string={"version": bad})
    assert response.status_code == 400 and response.get_json() == {"error": live.BAD_VERSION}
    assert bad.strip() == "" or bad not in response.get_data(as_text=True)


def test_the_default_version_is_the_newest_and_another_version_can_be_asked_for(tmp_path):
    _, client = make(tmp_path, [{"p": 0.95, "version": "nb-old", "step": 3}, {"p": 0.2, "verdict": "NOT_FRAUD",
                                                                                "step": 4}])
    assert fetch(client)[1]["scored"] == 1 and fetch(client)[1]["alerts"] == 0
    old = fetch(client, "?version=nb-old")[1]
    assert old["scored"] == 1 and old["alerts"] == 1 and old["latest_id"] == 1
    assert fetch(client, "?version=nb-old&version=nb-t1")[1]["alerts"] == 1


def test_a_version_with_an_unusable_name_is_skipped_for_the_default(tmp_path):
    path, client = make(tmp_path, [{"p": 0.95}, {"p": 0.9, "version": "has space"}])
    assert fetch(client)[1]["scored"] == 1


# ---------------------------------------------------------------- held-out steps, typed predictions, labels

def test_a_held_out_prediction_never_appears_in_the_counts_the_list_or_the_latest_id(tmp_path):
    rows = mixed_rows() + [{"p": 0.99, "step": 251}, {"p": 0.99, "step": 743}, {"p": 0.99, "step": 1000},
                           {"p": 0.99, "transaction_id": None}]
    _, client = make(tmp_path, rows)
    _, data = fetch(client)
    assert data["scored"] == 6 and data["alerts"] == 3 and data["latest_id"] == 6
    assert max(i["id"] for i in data["recent"]) == 6
    assert all(1 <= i["step"] <= metrics.CONSOLE_STEPS[1] for i in data["recent"])
    assert fetch(client, "?after=6")[1]["recent"] == []
    text = client.get("/live.json").get_data(as_text=True)
    assert '"id":7' not in text and '"id": 7' not in text and "251" not in text and "743" not in text


def test_the_console_range_edges_are_included_and_one_step_further_is_not(tmp_path):
    _, client = make(tmp_path, [{"p": 0.5, "verdict": "NOT_FRAUD", "step": 250}, {"p": 0.5, "verdict": "NOT_FRAUD",
                                                                                  "step": 251}])
    _, data = fetch(client)
    assert [i["step"] for i in data["recent"]] == [250] and data["scored"] == 1


def test_the_answer_does_not_depend_on_the_fraud_labels_and_works_without_the_table(tmp_path):
    answers = []
    for label in (0, 1):
        path = tmp_path / f"l{label}.db"
        build_db(path, [{**r, "label": label} for r in mixed_rows()])
        client = make_console(path)
        login(client)
        answers.append(client.get("/live.json").get_data())
    assert answers[0] == answers[1]
    with closing(sqlite3.connect(tmp_path / "l0.db")) as conn:
        conn.execute("DROP TABLE fraud_labels")
        conn.commit()
    client = make_console(tmp_path / "l0.db")
    login(client)
    assert fetch(client)[1]["scored"] == 6


def test_the_module_never_names_the_label_table():
    source = (CONSOLE / "live.py").read_text(encoding="utf-8")
    assert not re.search(r"fraud_labels|is_fraud|is_flagged|import shubha\.(ai|web)|from shubha\.(ai|web)", source)


def test_a_damaged_probability_is_left_out_not_sent(tmp_path):
    path, client = make(tmp_path, mixed_rows())
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA ignore_check_constraints = ON")
        conn.execute("UPDATE predictions_log SET fraud_probability = 7.5 WHERE prediction_id = 6")
        conn.commit()
    _, data = fetch(client)
    assert [i["id"] for i in data["recent"]] == [1, 2, 3, 4, 5]
    json.dumps(data, allow_nan=False)


def test_hostile_text_in_the_database_does_not_reach_the_answer(tmp_path):
    _, client = make(tmp_path, [{"p": 0.95, "sender": BAD, "receiver": BAD, "reasons": [BAD], "version": "nb-t1"}])
    text = client.get("/live.json").get_data(as_text=True)
    assert "script" not in text and "alert(1)" not in text and "reasons" not in text


# ---------------------------------------------------------------- failure, cache, decisions

def test_a_database_that_cannot_be_read_is_a_503_json_with_a_fixed_sentence(tmp_path, monkeypatch):
    _, client = make(tmp_path, mixed_rows())

    def broken(db_path, version):
        raise sqlite3.OperationalError("database is locked: /secret/path.db")

    monkeypatch.setattr(overview, "live_view", broken)
    response = client.get("/live.json")
    assert response.status_code == 503 and response.get_json() == {"error": live.BUSY}
    assert "secret" not in response.get_data(as_text=True)


def test_the_counts_are_cached_for_three_seconds_and_a_decision_clears_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(overview, "CACHE_SECONDS", 3.0)
    path = tmp_path / "c.db"
    build_db(path, mixed_rows())
    with LiveApi(path) as api:
        client = make_console(path, api.url)
        login(client)
        assert fetch(client)[1]["decided"] == 1
        with closing(sqlite3.connect(path)) as conn:                       # a change behind the cache's back
            conn.execute("UPDATE predictions_log SET analyst_decision = 'fraud' WHERE prediction_id = 5")
            conn.commit()
        assert fetch(client)[1]["decided"] == 1                            # still the cached answer
        overview.clear_cache()
        assert fetch(client)[1]["decided"] == 2
        response = client.post("/queue/6/decision", data={"decision": "legitimate", "version": "nb-t1",
                                                          "csrf_token": token(client)})
        assert response.status_code == 302
        assert fetch(client)[1]["decided"] == 3                            # the decision cleared the cache


def test_the_live_answer_shares_the_overview_cache_entry_per_version(tmp_path, monkeypatch):
    monkeypatch.setattr(overview, "CACHE_SECONDS", 60.0)
    path, client = make(tmp_path, mixed_rows())
    calls = []
    real = overview.totals
    monkeypatch.setattr(overview, "totals", lambda *a: calls.append(a) or real(*a))
    for _ in range(5):
        fetch(client)
        fetch(client, "?after=3")
    assert len(calls) == 1


# ---------------------------------------------------------------- many readers and a writer

def test_a_writer_and_eight_pollers_never_get_a_503(tmp_path, monkeypatch):
    monkeypatch.setattr(queries, "TIMEOUT_SECONDS", 30)      # a slow machine must not turn a short lock into a 503
    path = tmp_path / "busy.db"
    build_db(path, [{"p": 0.5, "verdict": "NOT_FRAUD", "step": 1 + n % 250} for n in range(300)])
    app = create_console(str(path), "http://127.0.0.1:1", KEY, SECRET, PASSWORD, secure_cookie=False, login_delay=0)
    stop = threading.Event()
    failures, statuses = [], []

    def write():
        n = 0
        while not stop.is_set():
            with closing(sqlite3.connect(path, timeout=5)) as conn:
                tid = conn.execute("SELECT transaction_id FROM transactions WHERE transaction_id = ?",
                                   (1 + n % 300,)).fetchone()[0]
                conn.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, "
                             "fraud_probability, verdict, reasons) VALUES (?, 'f', 'nb-t1', 0.9, 'FRAUD', '[]')",
                             (tid,))
                conn.commit()
            n += 1
            time.sleep(0.02)                                 # a writer that pauses, like the scoring service does

    def poll():
        client = app.test_client()
        client.post("/login", data={"password": PASSWORD})
        after = 0
        for _ in range(25):
            response = client.get(f"/live.json?after={after}")
            statuses.append(response.status_code)
            if response.status_code != 200:
                failures.append(response.get_data(as_text=True)[:100])
                continue
            data = response.get_json()
            assert set(data) == KEYS
            after = data["latest_id"]

    writer = threading.Thread(target=write)
    pollers = [threading.Thread(target=poll) for _ in range(8)]
    writer.start()
    for t in pollers:
        t.start()
    for t in pollers:
        t.join(60)
    stop.set()
    writer.join(10)
    assert not failures and statuses.count(200) == 8 * 25 and 503 not in statuses


# ---------------------------------------------------------------- where the script is loaded

PAGES = ["/overview", "/queue", "/dashboard", "/threshold", "/statistics", "/try", "/about", "/alerts/1",
         "/nope", "/login"]
LIVE_TAG = '<script src="/static/live.js" defer>'
SLIDER_TAG = '<script src="/static/slider.js">'


def test_each_page_loads_only_its_own_script(tmp_path):
    _, client = make(tmp_path, mixed_rows() + [{"p": 0.97, "step": 7}])
    for path in PAGES:
        response = client.get(path)
        scripts = re.findall(r"<script[^>]*>", response.get_data(as_text=True))
        expected = {"/overview": [LIVE_TAG], "/queue": [LIVE_TAG], "/threshold": [SLIDER_TAG]}.get(path, [])
        assert scripts == expected, (path, response.status_code)


def test_the_empty_states_load_live_js_too_and_nothing_else(tmp_path):
    path = tmp_path / "e.db"
    build_db(path, [])
    client = make_console(path)
    login(client)
    for page in ("/overview", "/queue"):
        html = client.get(page).get_data(as_text=True)
        assert re.findall(r"<script[^>]*>", html) == [LIVE_TAG], page
        assert 'data-live-mode="empty"' in html and 'data-live-version=""' in html, page
        assert 'id="live-note"' in html, page


def test_a_version_with_rows_only_outside_the_console_range_is_an_empty_state_with_the_script(tmp_path):
    _, client = make(tmp_path, [{"p": 0.97, "step": metrics.CONSOLE_STEPS[1] + 1}])
    html = client.get("/overview").get_data(as_text=True)
    assert "has no scored transactions" in html
    assert re.findall(r"<script[^>]*>", html) == [LIVE_TAG]
    assert 'data-live-mode="empty"' in html and 'data-live-version="nb-t1"' in html


def test_the_pages_with_rows_are_not_in_empty_mode(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    for page in ("/overview", "/queue"):
        assert 'data-live-mode' not in client.get(page).get_data(as_text=True), page


def test_no_template_has_an_inline_script_or_any_script_but_the_two_files():
    for template in sorted((CONSOLE / "templates").rglob("*.html")):
        text = template.read_text(encoding="utf-8")
        for tag in re.findall(r"<script[^>]*>.*?</script>", text, re.S):
            allowed = ("<script src=\"{{ url_for('static', filename='slider.js') }}\"></script>",
                       "<script src=\"{{ url_for('static', filename='live.js') }}\" defer></script>",
                       "<script src=\"{{ url_for('static', filename='review.js') }}\" defer></script>")
            assert tag in allowed, template.name


def test_the_static_folder_holds_exactly_these_scripts():
    assert sorted(p.name for p in (CONSOLE / "static").glob("*.js")) == ["live.js", "review.js", "slider.js"]


# ---------------------------------------------------------------- live.js as text

def js():
    return (CONSOLE / "static" / "live.js").read_text(encoding="utf-8")


def test_live_js_has_no_banned_construct():
    text = js()
    for banned in ("eval(", "innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "XMLHttpRequest",
                   "Function(", "WebSocket", "sendBeacon", "import(", "localStorage", "sessionStorage",
                   "document.cookie", "window.open", "postMessage", "http://", "https://", "javascript:", "//cdn"):
        assert banned not in text, banned


def network_problems(text):
    """Every way a script text breaks the network rules; an empty list means the text follows them."""
    problems = []
    if len(re.findall(r"\bfetch\(", text)) != 1:
        problems.append("fetch( must appear exactly once")
    if re.findall(r"""["'](/[^"']*)["']""", text) != ["/live.json"]:
        problems.append("the only URL literal must be /live.json")
    for banned in ("sendBeacon", "WebSocket", "EventSource", "importScripts", "new Worker", "SharedWorker",
                   "XMLHttpRequest", "navigator.serviceWorker", "RTCPeerConnection"):
        if banned in text:
            problems.append(banned)
    if re.search(r"https?:|//[a-z0-9.-]+\.[a-z]{2,}", text.replace("// ", ""), re.I):
        problems.append("an absolute address")
    if re.findall(r"\blocation\S*", text) != ["location.reload();"]:        # window.location.reload() only
        problems.append("location may only be used to reload")
    return problems


def test_live_js_calls_fetch_once_and_only_for_the_relative_live_json_address():
    text = js()
    assert network_problems(text) == []
    assert text.count("fetch(") == 1 and re.findall(r'"(/[^"]*)"', text) == ["/live.json"]


@pytest.mark.parametrize("mutation", [
    lambda t: t + "\nfetch(address());",                                     # a second fetch
    lambda t: t.replace("function stop()", "function other() { return fetch('/live.json'); }\n  function stop()"),
    lambda t: t + '\nvar other = "/elsewhere.json";',                         # a second URL literal
    lambda t: t.replace('"/live.json"', '"/live.json?x=1" + "/other"'),
    lambda t: t + "\nnavigator.sendBeacon('/live.json', '');",
    lambda t: t + "\nvar w = new WebSocket(x);",
    lambda t: t + "\nvar e = new EventSource(x);",
    lambda t: t + "\nimportScripts(x);",
    lambda t: t + "\nvar w = new Worker(x);",
    lambda t: t + "\nvar c = 'https://example.com';",
    lambda t: t + "\nwindow.location.href = x;",
    lambda t: t + "\nwindow.location.reload();",                              # a second reload call
])
def test_the_network_rules_catch_each_mutation_of_live_js(mutation):
    original = js()
    mutated = mutation(original)
    assert mutated != original
    assert network_problems(mutated) != []


def test_live_js_builds_nodes_and_sets_text_only_with_textcontent_and_setattribute():
    text = js()
    assert "textContent" in text and "createElement(" in text and "createElementNS(svg.namespaceURI" in text
    assert "use strict" in text
    assert "visibilitychange" in text and "document.hidden" in text and "prefers-reduced-motion" in text


def test_live_js_geometry_equals_the_python_geometry():
    text = js()
    pulse = (overview.PULSE_WIDTH, overview.PULSE_BASE, overview.PULSE_PLOT, overview.PULSE_MIN, overview.PULSE_CAP)
    found = re.search(r"var WIDTH = (\d+), BASE = (\d+), PLOT = (\d+), MIN_HEIGHT = (\d+), CAP = (\d+), "
                      r"LOW = ([\d.]+), MID = ([\d.]+);", text)
    assert tuple(float(v) for v in found.groups()[:5]) == tuple(float(v) for v in pulse)
    assert (float(found.group(6)), float(found.group(7))) == (overview.LOW, overview.MID)
    assert re.search(rf"var MAX_BARS = {overview.PULSE_BARS};", text)
    assert "var POLL_MS = 4000;" in text and "var MAX_DELAY_MS = 30000;" in text


def test_live_js_is_served_with_the_page_policy(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    response = client.get("/static/live.js")
    assert response.status_code == 200 and "javascript" in response.content_type
    assert response.data == (CONSOLE / "static" / "live.js").read_bytes()
    assert "script-src 'self'" in response.headers["Content-Security-Policy"]


# ---------------------------------------------------------------- the real pages have the places live.js looks for

class Tree(HTMLParser):
    """A tiny DOM: every start tag with its attributes and the chain of tags above it."""

    def __init__(self, html):
        super().__init__()
        self.stack, self.nodes = [], []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        node = {"tag": tag, "attrs": dict(attrs), "up": list(self.stack)}
        self.nodes.append(node)
        if tag not in ("input", "br", "line", "rect", "meta", "link", "img", "hr"):
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.nodes.append({"tag": tag, "attrs": dict(attrs), "up": list(self.stack)})

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index]["tag"] == tag:
                del self.stack[index:]
                break

    def find(self, tag=None, **attrs):
        return [n for n in self.nodes if (tag is None or n["tag"] == tag)
                and all(n["attrs"].get(k.replace("_", "-")) == v for k, v in attrs.items())]


def classes(node):
    return (node["attrs"].get("class") or "").split()


def test_the_overview_has_every_place_live_js_updates(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    tree = Tree(client.get("/overview").get_data(as_text=True))
    pulse = tree.find("section", id="pulse")
    assert len(pulse) == 1 and pulse[0]["attrs"]["data-live-version"] == "nb-t1"
    for element_id in ("pulse-svg", "pulse-rows", "pulse-title", "live-note"):
        found = tree.find(id=element_id)
        assert len(found) == 1, element_id
        assert any(up["attrs"].get("id") == "pulse" for up in found[0]["up"]), element_id   # inside the section
    assert tree.find(id="pulse-svg")[0]["tag"] == "svg" and "hidden" in tree.find(id="live-note")[0]["attrs"]
    inside = [n for n in tree.nodes if any(up["attrs"].get("id") == "pulse" for up in n["up"])]
    assert any(n["tag"] == "caption" for n in inside)
    assert len([n for n in inside if n["tag"] == "span" and any("pulse-axis" in classes(u) for u in n["up"])]) == 2
    assert any(n["tag"] == "line" and "base" in classes(n) for n in tree.nodes
               if any(u["attrs"].get("id") == "pulse-svg" for u in n["up"]))


def test_each_figure_is_a_dd_inside_its_data_live_block_and_the_share_has_a_sub_line(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    tree = Tree(client.get("/overview").get_data(as_text=True))
    for name in ("scored", "alerts", "decided", "share"):
        blocks = tree.find("div", data_live=name)
        assert len(blocks) == 1, name
        dds = [n for n in tree.nodes if n["tag"] == "dd" and blocks[0] in n["up"]]
        assert [n for n in dds if "sub" not in classes(n)], name
        assert len([n for n in dds if "sub" in classes(n)]) == (1 if name == "share" else 0)
    # a figure must never sit inside #pulse by accident of nesting: live.js finds them through the document
    assert not any(any(u["attrs"].get("id") == "pulse" for u in b["up"]) for b in tree.find("div", data_live="scored"))


def test_the_alerts_page_has_the_pill_and_the_note_the_script_uses(tmp_path):
    _, client = make(tmp_path, mixed_rows())
    tree = Tree(client.get("/queue").get_data(as_text=True))
    line = tree.find(id="live-line")
    assert len(line) == 1 and line[0]["attrs"]["data-live-version"] == "nb-t1"
    pill, note = tree.find("a", id="live-pill"), tree.find("span", id="live-note")
    assert len(pill) == len(note) == 1 and "hidden" in pill[0]["attrs"] and "hidden" in note[0]["attrs"]
    assert pill[0]["attrs"]["href"] == "/queue?version=nb-t1" and line[0] in pill[0]["up"]
    assert pill[0]["attrs"].get("onclick") is None


def test_live_js_only_looks_up_ids_and_selectors_that_exist_in_the_templates():
    text = js()
    templates = "".join(p.read_text(encoding="utf-8") for p in (CONSOLE / "templates").rglob("*.html"))
    for element_id in re.findall(r'getElementById\("([^"]+)"\)', text):
        assert f'id="{element_id}"' in templates, element_id
    for name in re.findall(r"\[data-live=\" \+ name|data-live=(\w+)", text):
        if name:
            assert f'data-live="{name}"' in templates, name
    assert "data-live-version" in text and "data-live-version" in templates


# ---------------------------------------------------------------- review follow-ups

def test_a_busy_database_while_choosing_the_default_version_is_also_the_fixed_503(tmp_path, monkeypatch):
    _, client = make(tmp_path, mixed_rows())

    def broken(db_path):
        raise sqlite3.OperationalError("database is locked: /secret/path.db")

    monkeypatch.setattr(queries, "newest_version", broken)
    response = client.get("/live.json")
    assert response.status_code == 503 and response.get_json() == {"error": live.BUSY}
    assert "secret" not in response.get_data(as_text=True)
    assert client.get("/live.json?version=nb-t1").status_code == 200             # an explicit version needs no lookup


def test_a_bad_version_is_still_a_400_before_any_database_work(tmp_path, monkeypatch):
    _, client = make(tmp_path, mixed_rows())
    monkeypatch.setattr(queries, "newest_version", lambda db: (_ for _ in ()).throw(AssertionError("no lookup")))
    assert client.get("/live.json?version=a%20b").status_code == 400


def test_an_answer_without_a_scored_row_is_not_stored_so_made_up_versions_cannot_evict(tmp_path, monkeypatch):
    monkeypatch.setattr(overview, "CACHE_SECONDS", 60.0)
    monkeypatch.setattr(overview, "MAX_CACHE_ENTRIES", 3)
    overview.clear_cache()
    _, client = make(tmp_path, mixed_rows())
    fetch(client)                                                                  # the real version is stored
    stored = set(overview._cache.entries)
    assert stored
    for n in range(30):
        assert fetch(client, f"?version=nb-made-up-{n}")[1]["scored"] == 0
    assert set(overview._cache.entries) == stored
    calls = []
    real = overview.totals
    monkeypatch.setattr(overview, "totals", lambda *a: calls.append(a) or real(*a))
    fetch(client)
    assert calls == []                                                             # still answered from the cache


def test_a_version_that_gets_its_first_row_is_seen_after_the_next_request(tmp_path, monkeypatch):
    monkeypatch.setattr(overview, "CACHE_SECONDS", 60.0)
    overview.clear_cache()
    path = tmp_path / "grow.db"
    build_db(path, mixed_rows())
    client = make_console(path)
    login(client)
    assert fetch(client, "?version=nb-later")[1]["scored"] == 0
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, "
                     "verdict, reasons) VALUES (1, 'f', 'nb-later', 0.9, 'FRAUD', '[]')")
        conn.commit()
    assert fetch(client, "?version=nb-later")[1]["scored"] == 1                    # an empty answer was never cached
