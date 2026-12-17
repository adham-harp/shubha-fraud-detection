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
    assert re.search(r'<a href="/queue" aria-current="page">', queue) and 'href="/dashboard" aria-current' not in queue
    dashboard = client.get("/dashboard").get_data(as_text=True)
    assert re.search(r'<a href="/dashboard" aria-current="page">',
                     dashboard) and 'href="/queue" aria-current' not in dashboard


@pytest.mark.parametrize("path", ["/queue", "/dashboard", "/nope"])
def test_every_page_has_exactly_one_h1(tmp_path, path):
    client = make(tmp_path, [{"p": 0.9}], [(100.0, 0.0)])
    assert client.get(path).get_data(as_text=True).count("<h1>") == 1


def test_the_login_page_has_one_h1_and_no_navigation(tmp_path):
    make(tmp_path, [{"p": 0.9}], [(100.0, 0.0)])
    client = make_console(tmp_path / "d.db")             # a new client that has not logged in
    html = client.get("/login").get_data(as_text=True)
    assert html.count("<h1>") == 1 and "<nav" not in html and 'type="password"' in html
    assert "before and after" in html
