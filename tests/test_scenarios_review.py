"""Scenario and hostile tests for review mode: a full session, races, scale, fuzz, CSRF, expiry, design files."""
import random
import re
import threading
import time
from pathlib import Path

import pytest

from shubha.console import overview
from tests.test_console import LiveApi, build_db, login, make_console, rows, token
from tests.test_console_contrast import CSS, tokens

CONSOLE = Path(__file__).resolve().parents[1] / "src" / "shubha" / "console"


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    monkeypatch.setattr(overview, "CACHE_SECONDS", 0.0)
    overview.clear_cache()
    yield
    overview.clear_cache()


def senders(html):
    return re.findall(r'<dt>Sender</dt><dd>([^<]+)</dd>', html)


def alert_id(html):
    m = re.search(r"Alert (\d+), transaction", html)
    return int(m.group(1)) if m else None


def decide(c, html, decision="fraud", version="nb-t1", i=0, csrf=None):
    pid = alert_id(html)
    csrf = csrf or re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)
    return c.post(f"/review/{pid}/decision", data={"decision": decision, "version": version, "i": str(i),
                                                   "csrf_token": csrf})


def many(n, **extra):
    return [{"p": 0.5 + k / (4 * n), "sender": f"S{k:05d}", **extra} for k in range(n)]


def decided_count(db):
    return sum(1 for r in rows(db) if r[1])


# ---------------------------------------------------------------- full session

def test_full_session_of_30_decisions_keeps_the_position_and_never_repeats(tmp_path):
    db = tmp_path / "s.db"
    build_db(db, many(30))
    with LiveApi(db) as api:
        c = make_console(db, api.url)
        login(c)
        seen = []
        for n in range(30):
            html = c.get("/review?version=nb-t1&i=0").get_data(as_text=True)
            assert f"Open: <strong>{30 - n}</strong>" in html
            seen.append(senders(html)[0])
            r = decide(c, html, "fraud" if n % 2 else "legitimate")
            assert r.status_code == 302 and r.headers["Location"] == "/review?version=nb-t1&i=0"
        assert len(set(seen)) == 30 and seen == sorted(seen, reverse=True)  # highest p first = S00029 first
        assert "There is no open alert" in c.get("/review?version=nb-t1").get_data(as_text=True)
        assert decided_count(db) == 30


def test_skip_then_decide_at_position_keeps_remaining_order(tmp_path):
    db = tmp_path / "s.db"
    build_db(db, many(5))
    with LiveApi(db) as api:
        c = make_console(db, api.url)
        login(c)
        html = c.get("/review?version=nb-t1&i=2").get_data(as_text=True)
        assert senders(html) == ["S00002"]
        r = decide(c, html, i=2)
        html = c.get(r.headers["Location"]).get_data(as_text=True)
        assert senders(html) == ["S00001"]          # list shifted: position 2 is now the next one


def test_decision_in_another_tab_between_load_and_post(tmp_path):
    db = tmp_path / "s.db"
    build_db(db, many(3))
    with LiveApi(db) as api:
        c1 = make_console(db, api.url)
        login(c1)
        c2 = make_console(db, api.url)
        login(c2)
        html1 = c1.get("/review?version=nb-t1").get_data(as_text=True)
        html2 = c2.get("/review?version=nb-t1").get_data(as_text=True)
        assert decide(c2, html2, "fraud").status_code == 302
        r = decide(c1, html1, "legitimate")
        assert r.status_code == 404                 # already decided: refused, no overwrite
        assert [x[1] for x in rows(db)].count("fraud") == 1 and decided_count(db) == 1


def test_deciding_the_same_alert_twice_keeps_the_first_decision(tmp_path):
    db = tmp_path / "s.db"
    build_db(db, many(2))
    with LiveApi(db) as api:
        c = make_console(db, api.url)
        login(c)
        html = c.get("/review?version=nb-t1").get_data(as_text=True)
        assert decide(c, html, "fraud").status_code == 302
        assert decide(c, html, "legitimate").status_code == 404
        assert sorted(x[1] for x in rows(db) if x[1]) == ["fraud"]


def test_queue_empties_mid_session_and_stale_positions_wrap_to_empty(tmp_path):
    db = tmp_path / "s.db"
    build_db(db, many(2))
    with LiveApi(db) as api:
        c = make_console(db, api.url)
        login(c)
        for _ in range(2):
            decide(c, c.get("/review?version=nb-t1").get_data(as_text=True))
        for i in ("0", "1", "5", "999999"):
            r = c.get(f"/review?version=nb-t1&i={i}")
            assert r.status_code == 200 and "There is no open alert" in r.get_data(as_text=True)


def test_model_version_switch_mid_session(tmp_path):
    db = tmp_path / "s.db"
    build_db(db, [{"p": 0.9, "sender": "A1"}, {"p": 0.8, "sender": "A2"},
                  {"p": 0.7, "sender": "B1", "version": "nb-t2"}])
    with LiveApi(db) as api:
        c = make_console(db, api.url)
        login(c)
        html_a = c.get("/review?version=nb-t1").get_data(as_text=True)
        html_b = c.get("/review?version=nb-t2").get_data(as_text=True)
        assert senders(html_a) == ["A1"] and senders(html_b) == ["B1"]
        # posting A's alert with B's version field must be refused
        pid = alert_id(html_a)
        r = c.post(f"/review/{pid}/decision", data={"decision": "fraud", "version": "nb-t2", "i": "0",
                                                    "csrf_token": token(c, "/review")})
        assert r.status_code == 404 and decided_count(db) == 0
        r = decide(c, html_b, version="nb-t2")
        assert r.headers["Location"] == "/review?version=nb-t2&i=0"
        assert senders(c.get("/review?version=nb-t1").get_data(as_text=True)) == ["A1"]


# ---------------------------------------------------------------- concurrency

def test_concurrent_posts_for_the_same_alert_save_exactly_one_decision(tmp_path):
    db = tmp_path / "s.db"
    build_db(db, many(2))
    with LiveApi(db) as api:
        clients = []
        for _ in range(8):
            c = make_console(db, api.url)
            login(c)
            clients.append(c)
        htmls = [c.get("/review?version=nb-t1").get_data(as_text=True) for c in clients]
        out, barrier = [], threading.Barrier(8)

        def go(k):
            barrier.wait()
            out.append(decide(clients[k], htmls[k], "fraud" if k % 2 else "legitimate").status_code)

        threads = [threading.Thread(target=go, args=(k,)) for k in range(8)]
        [t.start() for t in threads]
        [t.join(30) for t in threads]
        assert len(out) == 8 and 500 not in out
        assert decided_count(db) == 1
        assert out.count(302) >= 1


def test_concurrent_posts_for_different_alerts_all_land(tmp_path):
    db = tmp_path / "s.db"
    build_db(db, many(12))
    with LiveApi(db) as api:
        c = make_console(db, api.url)
        login(c)
        pages = [c.get(f"/review?version=nb-t1&i={k}").get_data(as_text=True) for k in range(12)]
        csrf = re.search(r'name="csrf_token" value="([^"]+)"', pages[0]).group(1)
        out = []
        threads = [threading.Thread(target=lambda h=h: out.append(
            make_console_post(db, api.url, h, csrf, c))) for h in pages]
        [t.start() for t in threads]
        [t.join(30) for t in threads]
        assert 500 not in out and decided_count(db) == 12


def make_console_post(db, url, html, csrf, c):
    # the Flask test client is not thread-safe for cookie jars: use a copy of the session per thread
    c2 = make_console(db, url)
    login(c2)
    return decide(c2, html, csrf=token(c2, "/review")).status_code


# ---------------------------------------------------------------- scale

def test_thousands_of_alerts_render_fast_at_any_position(tmp_path):
    db = tmp_path / "big.db"
    build_db(db, many(3000))
    c = make_console(db)
    login(c)
    start = time.perf_counter()
    for i in (0, 1, 1500, 2999, 3000, 123456):
        r = c.get(f"/review?version=nb-t1&i={i}")
        assert r.status_code == 200 and senders(r.get_data(as_text=True))
    assert time.perf_counter() - start < 10
    assert "Open: <strong>3000</strong>" in c.get("/review?version=nb-t1").get_data(as_text=True)


# ---------------------------------------------------------------- fuzz

def test_fuzzed_i_version_and_cookies_never_500(tmp_path):
    db = tmp_path / "f.db"
    build_db(db, many(5))
    c = make_console(db)
    login(c)
    rnd = random.Random(1234)
    alphabet = "0123456789-+.e %\x00'\";<>/\\٣é\n"
    for _ in range(300):
        i = "".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 12)))
        v = rnd.choice(["nb-t1", "nb-none", "".join(rnd.choice(alphabet + "abc") for _ in range(rnd.randint(0, 120)))])
        r = c.get("/review", query_string={"i": i, "version": v})
        assert r.status_code in (200, 400), (i, v)
        assert "Traceback" not in r.get_data(as_text=True)
    for raw in ("i=1&i=2&i=3", "i[]=1", "version=a&version=b", "i=%ff", "version=%ff", "%00=1"):
        assert c.get("/review?" + raw).status_code in (200, 400), raw


def test_fuzzed_cookies_never_500_and_do_not_log_in(tmp_path):
    db = tmp_path / "f.db"
    build_db(db, many(2))
    rnd = random.Random(7)
    c = make_console(db)
    login(c)
    good = c.get_cookie("shubha_console").value
    junk = ["", "x", ".", "..", "a.b.c", "e30.AAAA.AAAA", good[:-3] + "AAA", good[::-1], "é" * 5,
            "".join(rnd.choice("abcdefABCDEF0123456789-_.") for _ in range(200))]
    for value in junk:
        c2 = make_console(db)
        c2.set_cookie("shubha_console", value)
        for path in ("/review", "/overview"):
            r = c2.get(path)
            assert r.status_code == 302 and r.headers["Location"].endswith("/login"), (value, path)
        r = c2.post("/review/1/decision", data={"decision": "fraud", "version": "nb-t1", "csrf_token": "x"})
        assert r.status_code == 302
    assert decided_count(db) == 0


def test_hostile_post_fields_never_500(tmp_path):
    db = tmp_path / "f.db"
    build_db(db, many(2))
    c = make_console(db)
    login(c)
    csrf = token(c, "/review")
    for fields in ({"decision": ["fraud", "legitimate"]}, {"decision": "fraud\x00"}, {"decision": "FRAUD"},
                   {"i": ["1", "2"]}, {"version": ["nb-t1", "nb-t1"]}, {"decision": "x" * 100000}):
        data = {"decision": "fraud", "version": "nb-t1", "i": "0", "csrf_token": csrf, **fields}
        r = c.post("/review/1/decision", data=data)
        assert r.status_code in (302, 400, 404, 413), fields
    assert decided_count(db) == 0


# ---------------------------------------------------------------- CSRF and expiry

def test_csrf_token_from_another_session_is_refused_and_nothing_is_written(tmp_path):
    db = tmp_path / "c.db"
    build_db(db, many(2))
    with LiveApi(db) as api:
        a, b = make_console(db, api.url), make_console(db, api.url)
        login(a)
        login(b)
        ta, tb = token(a, "/review"), token(b, "/review")
        assert ta != tb
        r = a.post("/review/2/decision", data={"decision": "fraud", "version": "nb-t1", "i": "0", "csrf_token": tb})
        assert r.status_code == 400 and decided_count(db) == 0


def test_csrf_token_is_stable_in_a_session_and_dies_with_logout_and_new_login(tmp_path):
    db = tmp_path / "c.db"
    build_db(db, many(2))
    with LiveApi(db) as api:
        c = make_console(db, api.url)
        login(c)
        old = token(c, "/review")
        assert token(c, "/review") == old
        c.post("/logout", data={"csrf_token": old})
        login(c)
        r = c.post("/review/2/decision", data={"decision": "fraud", "version": "nb-t1", "i": "0", "csrf_token": old})
        assert r.status_code == 400 and decided_count(db) == 0


def test_session_expiry_between_page_load_and_post_redirects_to_login_and_writes_nothing(tmp_path, monkeypatch):
    db = tmp_path / "e.db"
    build_db(db, many(2))
    with LiveApi(db) as api:
        c = make_console(db, api.url)
        login(c)
        html = c.get("/review?version=nb-t1").get_data(as_text=True)
        real = time.time
        monkeypatch.setattr(time, "time", lambda: real() + 9 * 3600)
        r = decide(c, html)
        assert r.status_code == 302 and r.headers["Location"].endswith("/login")
        assert c.get("/review").status_code == 302
        monkeypatch.setattr(time, "time", real)
        assert decided_count(db) == 0


# ---------------------------------------------------------------- every page

PAGES = ["/review", "/queue", "/overview", "/dashboard", "/threshold", "/statistics", "/try", "/about", "/alerts/1"]


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    db = tmp_path_factory.mktemp("p") / "p.db"
    build_db(db, many(4))
    c = make_console(db)
    login(c)
    return {p: c.get(p + ("?version=nb-t1" if p != "/try" else "")) for p in PAGES}


@pytest.mark.parametrize("path", PAGES)
def test_every_page_renders_with_one_h1_one_current_item_and_no_external_url(pages, path):
    r = pages[path]
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert len(re.findall(r"<h1[\s>]", html)) == 1, path
    assert html.count('aria-current="page"') == 1, path
    assert html.count("<main") == 1 and "Traceback" not in html
    assert not re.search(r"""(?:src|href|action)=["'](?:https?:)?//""", html)
    assert not re.search(r"https?://", re.sub(r"<svg\b.*?</svg>", "", html, flags=re.S)), path
    for ref in re.findall(r'(?:src|href)="(/static/[^"?#]+)', html):
        assert (CONSOLE / ref[1:]).is_file(), ref


def test_css_has_no_external_url_and_every_referenced_file_exists():
    assert not re.search(r"https?:|//[a-z0-9.-]+\.[a-z]{2,}|@import", CSS)
    for ref in re.findall(r"url\(\s*['\"]?([^'\")]+)", CSS):
        assert not ref.startswith(("http", "//", "data:")) or ref.startswith("data:"), ref
        if not ref.startswith("data:"):
            assert (CONSOLE / "static" / ref).resolve().is_file(), ref


def test_static_files_referenced_by_templates_exist():
    for tpl in (CONSOLE / "templates").glob("*.html"):
        for name in re.findall(r"filename='([^']+)'", tpl.read_text(encoding="utf-8")):
            assert (CONSOLE / "static" / name).is_file(), (tpl.name, name)


def test_css_and_js_served_with_status_200_and_right_font_type(tmp_path):
    db = tmp_path / "p.db"
    build_db(db, many(1))
    c = make_console(db)
    for f in ("console.css", "review.js", "fonts/figtree-latin-wght-normal.woff2",
              "fonts/schibsted-grotesk-latin-wght-normal.woff2"):
        r = c.get("/static/" + f)
        assert r.status_code == 200 and len(r.data) > 100, f
    assert c.get("/static/fonts/figtree-latin-wght-normal.woff2").headers["Content-Type"].startswith("font/woff2")
    assert c.get("/static/../app.py").status_code == 404


def test_dark_mode_overrides_declare_no_unknown_property_and_cover_every_light_colour():
    dark_blocks = re.findall(r"@media \(prefers-color-scheme: dark\) \{\s*:root \{(.*?)\}\s*\}", CSS, re.S)
    top = re.sub(r"@media \(prefers-color-scheme: dark\) \{\s*:root \{.*?\}\s*\}", "", CSS, flags=re.S)
    light = {}
    for block in re.findall(r"(?m)^:root \{(.*?)\}", top, re.S):
        light.update(tokens(block))
    dark = {}
    for b in dark_blocks:
        dark.update(tokens(b))
    assert dark_blocks and light
    assert set(light) <= set(dark), sorted(set(light) - set(dark))
    assert set(dark) <= set(light), sorted(set(dark) - set(light))


def test_every_var_used_in_css_is_declared():
    declared = set(re.findall(r"(--[a-z0-9-]+)\s*:", CSS))
    used = set(re.findall(r"var\((--[a-z0-9-]+)", CSS))
    assert used <= declared, sorted(used - declared)
