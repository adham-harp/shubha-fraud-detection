"""The look of the console: the signs of a transaction, top-alert class, current page marker, headings,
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


def test_the_queue_card_shows_the_unusual_signs_of_the_transaction(tmp_path):
    rows = [{"p": 0.95}, {"p": 0.94, "features": {"new_device": 0, "location_change": "same_city", "tx_count_1h": 0,
                                                  "amount_vs_avg": 1.0, "new_recipient": 0, "recipient_reports": 0,
                                                  "failed_logins_24h": 0, "recipient_account_age_days": 900}}]
    client = make(tmp_path, rows, [(100.0, 0.0)] * 2)
    html = client.get("/queue").get_data(as_text=True)
    cards = html.split('<section class="alert')[1:]
    assert len(cards) == 2
    assert "New device, never used on this account" in cards[0] and "Abroad" in cards[0]
    assert "3.1 times the customer&#39;s usual amount" in cards[0] and "3 earlier fraud reports" in cards[0]
    assert "Nothing about the transaction looks unusual." in cards[1] and "New device" not in cards[1]
    assert "balance" not in html.lower()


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
    assert "balance" not in html.lower() and "emptied" not in html
