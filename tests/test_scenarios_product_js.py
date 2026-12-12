"""Scenario 6: what the server renders against what static/live.js draws from the server's own /live.json.

The node harness of tests/test_console_live_js.py is reused: its fake page is fed the real answer of /live.json for
a database built here, and the figures, bars and table rows it draws are compared with the server-rendered page.
"""
import json
import random
import re
import shutil

import pytest

from tests.test_console_live_js import answer, run
from tests.test_scenarios_product_helpers import DbBuilder, body, console_client, fresh_cache, live, overview_figures


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    """The 3 second cache has its own tests elsewhere; here every test must see its own writes at once."""
    yield from fresh_cache(monkeypatch)

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def database(tmp_path, probabilities, alerts=()):
    """One scored transaction per probability (steps 1, 2, 3 ...); alerts = indexes that raised an alert."""
    b = DbBuilder(tmp_path / "js.db")
    for n, p in enumerate(probabilities):
        tid = b.tx(step=1 + n % 250)
        b.pred(tid, p=p, verdict="FRAUD" if n in alerts else "NOT_FRAUD")
    return console_client(b.done(), tmp=tmp_path)


def server_rows(html):
    """[(position, step, percent, result)] of the table behind the pulse strip, newest first."""
    return re.findall(r"<tr><td>(\d+)</td><td>(\d+)</td><td>([\d.]+%)</td><td>(Alert|No alert)</td></tr>", html)


def server_bars(html):
    strip = re.search(r'<svg class="pulse-svg".*?</svg>', html, re.S).group(0)
    return re.findall(r'<rect class="(bar \w+)" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"', strip)


def drawn(tmp_path, client):
    """What live.js draws on the Overview from the server's real /live.json answer."""
    return run(tmp_path, page="overview", answers=[{"body": live(client)}], steps=[])


# ------------------------------------------------------------------ parity on probabilities the page can show exactly

@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_script_draws_the_same_bars_rows_and_figures_as_the_server_for_three_digit_probabilities(tmp_path, seed):
    rng = random.Random(seed)
    probabilities = [round(rng.random(), 3) for _ in range(40)] + [0.0, 1.0, 0.25, 0.6, 0.249, 0.599]
    alerts = {n for n, p in enumerate(probabilities) if p >= 0.9}
    client = database(tmp_path, probabilities, alerts)
    html = body(client, "/overview")
    out = drawn(tmp_path, client)
    ov = overview_figures(html)
    assert out["figures"]["scored"][0] == f"{ov['scored']:,}" and out["figures"]["alerts"][0] == f"{ov['alerts']:,}"
    assert out["figures"]["decided"][0] == str(ov["decided"])
    server = server_bars(html)
    assert [b["class"] for b in out["bars"]] == [cls for cls, *_ in server]
    for js, (_, x, y, w, h) in zip(out["bars"], server):
        assert (js["x"], js["width"]) == (x, w)
        assert abs(float(js["y"]) - float(y)) < 0.011 and abs(float(js["height"]) - float(h)) < 0.011
    assert [tuple(r) for r in out["rows"]] == server_rows(html)
    assert len(out["caps"]) == ov["caps"]


def test_the_script_draws_the_title_the_label_and_the_axis_the_server_wrote(tmp_path):
    client = database(tmp_path, [0.1, 0.2, 0.97, 0.3], alerts={2})
    html = body(client, "/overview")
    out = drawn(tmp_path, client)
    assert re.search(r"<h2 id=\"pulse-title\">([^<]+)</h2>", html).group(1) == out["title"]
    server_label = re.search(r'aria-label="(Pulse strip[^"]+)"', html).group(1)
    assert out["label"].replace("model version nb-t1", "model version nb-v3") == server_label


def test_a_database_with_one_row_and_one_with_more_than_150_rows_give_the_same_strip_length(tmp_path):
    for count, shown in ((1, 1), (151, 150), (400, 150)):
        sub = tmp_path / f"c{count}"
        sub.mkdir()
        client = database(sub, [0.1] * count)
        out = drawn(sub, client)
        assert len(out["bars"]) == len(server_bars(body(client, "/overview"))) == shown
        assert out["figures"]["scored"][0] == f"{count:,}"


# ------------------------------------------------------------------ the real server answer is accepted by the script

def test_the_script_accepts_every_answer_shape_the_server_can_send(tmp_path):
    for n, rows in enumerate(([], [0.5], [0.0, 1.0], [1e-9, 0.999999999, 0.0004999, 0.5004])):
        sub = tmp_path / f"s{n}"
        sub.mkdir()
        client = database(sub, rows, alerts={len(rows) - 1} if rows else ())
        out = drawn(sub, client) if rows else run(sub, page="empty-overview", answers=[{"body": live(client)}],
                                                  steps=["timer"])
        assert out["reloads"] == 0 or rows
        if rows:
            assert out["note"] == "Live: this page updates every 4 seconds." and len(out["bars"]) == len(rows)


def test_the_script_stops_for_good_on_the_servers_own_error_answers(tmp_path):
    client = database(tmp_path, [0.3])
    for query in ("?after=x", "?version=%20"):
        response = client.get("/live.json" + query)
        assert response.status_code == 400
        out = run(tmp_path, page="overview", answers=[{"status": 400, "body": json.loads(response.get_data(as_text=True))}],  # noqa: E501
                  steps=["timer"])
        assert out["note"] == "Live updates stopped. Reload the page to start them again." and len(out["fetches"]) == 1


# ------------------------------------------------------------------ gaps between server and script (strict xfail)

def test_the_share_figure_does_not_change_when_live_js_takes_over(tmp_path):
    client = database(tmp_path, [0.99] + [0.1] * 15, alerts={0})
    server = overview_figures(body(client, "/overview"))["share"]
    assert drawn(tmp_path, client)["figures"]["share"][0] == server


@pytest.mark.parametrize("p", [0.2496, 0.5996])
def test_a_bar_keeps_its_colour_band_when_live_js_redraws_it(tmp_path, p):
    client = database(tmp_path, [p])
    server = server_bars(body(client, "/overview"))
    assert drawn(tmp_path, client)["bars"][0]["class"] == server[0][0]


def test_a_table_row_keeps_its_percentage_when_live_js_redraws_it(tmp_path):
    client = database(tmp_path, [0.0015, 0.0075, 0.0325])
    server = server_rows(body(client, "/overview"))
    assert [tuple(r) for r in drawn(tmp_path, client)["rows"]] == server


def test_the_pill_announces_new_alerts_after_a_re_score_removed_some(tmp_path):
    steps = [answer(scored=10, alerts=5), answer(scored=10, alerts=3), answer(scored=12, alerts=5)]
    out = run(tmp_path, page="alerts", answers=steps, steps=["timer", "timer"])
    assert out["pill"]["hidden"] is False and out["pill"]["text"].startswith("2 new alerts")


def test_the_pill_counts_alerts_that_arrive_after_the_first_poll(tmp_path):
    steps = [answer(scored=10, alerts=5), answer(scored=11, alerts=6), answer(scored=13, alerts=8)]
    out = run(tmp_path, page="alerts", answers=steps, steps=["timer", "timer"])
    assert out["pill"] == {"text": "3 new alerts - open the queue", "hidden": False}
