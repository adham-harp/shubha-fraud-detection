"""The look of the console: drain bar, top-alert class, current page marker, threshold strip, headings,
no inline style."""
import re
import sqlite3
from contextlib import closing

import pytest

from tests.test_console import build_db, login, make_console


def make(tmp_path, rows, balances):
    path = tmp_path / "d.db"
    build_db(path, rows)
    with closing(sqlite3.connect(path)) as conn:
        for tid, (old, new) in enumerate(balances, 1):
            conn.execute("UPDATE transactions SET old_balance_orig = ?, new_balance_orig = ? WHERE transaction_id = ?",
                         (old, new, tid))
        conn.commit()
    client = make_console(path)
    login(client)
    return client


def bar_widths(html):
    return re.findall(r'class="drain-bar".*?<rect width="100" height="3" class="track"/><rect width="([^"]+)"', html)


def test_drain_bar_shows_the_share_of_the_sender_balance_left(tmp_path):
    rows = [{"p": 0.95}, {"p": 0.94}, {"p": 0.93}, {"p": 0.92}, {"p": 0.91}]
    client = make(tmp_path, rows, [(100.0, 0.0), (100.0, 50.0), (100.0, 150.0), (100.0, -20.0), (0.0, 0.0)])
    html = client.get("/queue").get_data(as_text=True)
    # newest highest-risk first: p 0.95 down to 0.91; the last row has no balance, so no bar
    assert bar_widths(html) == ["0.0", "50.0", "100.0", "0.0"]
    assert "Sender balance left after the transaction: 50.0%" in html
    assert html.count('class="drain-bar"') == 4


def test_the_top_class_marks_only_probabilities_of_99_percent_or_more(tmp_path):
    client = make(tmp_path, [{"p": 0.995}, {"p": 0.99}, {"p": 0.9899}], [(100.0, 0.0)] * 3)
    html = client.get("/queue").get_data(as_text=True)
    assert html.count('class="alert top"') == 2 and html.count('class="alert"') == 1


def test_the_current_page_is_marked_in_the_navigation(tmp_path):
    client = make(tmp_path, [{"p": 0.9}], [(100.0, 0.0)])
    queue = client.get("/queue").get_data(as_text=True)
    assert re.search(r'<a href="/queue" aria-current="page">', queue) and 'href="/threshold" aria-current' not in queue
    threshold = client.get("/threshold").get_data(as_text=True)
    assert re.search(r'<a href="/threshold" aria-current="page">',
                     threshold) and 'href="/queue" aria-current' not in threshold


def test_the_threshold_strip_follows_the_counts_shown_on_the_page(tmp_path):
    rows = [{"p": 0.9, "label": 1}, {"p": 0.8, "label": 0}, {"p": 0.2, "label": 1}, {"p": 0.1, "label": 0}]
    client = make(tmp_path, rows, [(100.0, 0.0)] * 4)
    html = client.get("/threshold?t=0.5").get_data(as_text=True)
    # 1 real fraud caught, 1 false alarm, 1 fraud missed
    assert re.search(r'class="caught"', html)
    widths = re.findall(r'<rect x="([^"]+)" width="([^"]+)" height="3" class="(caught|false|missed)"/>', html)
    assert widths == [("0", "33.33", "caught"), ("33.33", "33.33", "false"), ("66.67", "33.33", "missed")]
    assert "1 real fraud caught, 1 false alarms, 1 fraud missed" in html


def test_the_threshold_strip_is_left_out_when_nothing_is_counted(tmp_path):
    client = make(tmp_path, [{"p": 0.2, "label": 0}], [(100.0, 0.0)])
    html = client.get("/threshold?t=0.9").get_data(as_text=True)
    assert 'class="strip"' not in html


@pytest.mark.parametrize("path", ["/queue", "/threshold", "/nope"])
def test_every_page_has_exactly_one_h1(tmp_path, path):
    client = make(tmp_path, [{"p": 0.9}], [(100.0, 0.0)])
    assert client.get(path).get_data(as_text=True).count("<h1>") == 1


def test_the_login_page_has_one_h1_and_no_navigation(tmp_path):
    make(tmp_path, [{"p": 0.9}], [(100.0, 0.0)])
    client = make_console(tmp_path / "d.db")             # a new client that has not logged in
    html = client.get("/login").get_data(as_text=True)
    assert html.count("<h1>") == 1 and "<nav" not in html and 'type="password"' in html
    assert "before and after" in html


def test_the_threshold_table_sits_in_a_focusable_scroll_region(tmp_path):
    client = make(tmp_path, [{"p": 0.9}], [(100.0, 0.0)])
    html = client.get("/threshold").get_data(as_text=True)
    assert re.search(r'<div class="scroll" tabindex="0" role="region" aria-label="[^"]+">\s*<table>', html)
