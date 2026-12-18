"""The case file /alerts/<prediction_id>: content, when it opens, hostile data, held-out safety, plans, speed."""
import json
import math
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest

from shubha.console import casefile, queries
from tests.test_console import BAD, SCHEMA, LiveApi, build_db, login, make_console, strip_own_scripts

ROOT = Path(__file__).resolve().parents[1]
NOT_FOUND = "This alert is not in the queue any more."


def add_tx(path, step, sender, receiver, amount=10.0, kind="TRANSFER", balances=(100.0, 0.0, 0.0, 0.0)):
    """One more stored transaction (no prediction); returns its transaction_id."""
    with closing(sqlite3.connect(path)) as conn:
        for name in (sender, receiver):
            conn.execute("INSERT OR IGNORE INTO accounts (account_name) VALUES (?)", (name,))
        cur = conn.execute(
            "INSERT INTO transactions (step, type_id, amount, sender_id, receiver_id, old_balance_orig, "
            "new_balance_orig, old_balance_dest, new_balance_dest) VALUES "
            "(?, (SELECT type_id FROM transaction_types WHERE type_name = ?), "
            "?, (SELECT account_id FROM accounts WHERE account_name = ?), "
            "(SELECT account_id FROM accounts WHERE account_name = ?), ?, ?, ?, ?)",
            (step, kind, amount, sender, receiver, *balances))
        conn.execute("INSERT INTO fraud_labels (transaction_id, is_fraud) VALUES (?, 0)", (cur.lastrowid,))
        conn.commit()
        return cur.lastrowid


def add_prediction(path, tid, p=0.95, verdict="FRAUD", version="nb-t1", reasons=("Rule: account emptied",),
                   decision=None):
    """One more prediction row; returns its prediction_id."""
    with closing(sqlite3.connect(path)) as conn:
        cur = conn.execute(
            "INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, verdict, "
            "reasons, analyst_decision) VALUES (?, 'fake', ?, ?, ?, ?, ?)",
            (tid, version, p, verdict, json.dumps(list(reasons)), decision))
        conn.commit()
        return cur.lastrowid


def update(path, sql, params=()):
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(sql, params)
        conn.commit()


def make(tmp_path, rows=None, **kw):
    path = tmp_path / "case.db"
    build_db(path, rows if rows is not None else [{"p": 0.95, "sender": "CS", "receiver": "RX", "step": 100,
                                                    "amount": 500.0}])
    client = make_console(path, **kw)
    login(client)
    return path, client


def get(client, url, status=200):
    response = client.get(url)
    assert response.status_code == status, (url, response.status_code)
    return response.get_data(as_text=True)


def text_of(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


def history_section(html, who):
    return re.search(rf'<section class="history" aria-labelledby="h-{who}">(.*?)</section>', html, re.S).group(1)


def role_block(html, who, role):
    """The block of one role (receiver or sender) inside the history section of one account, or None."""
    found = re.search(rf'<div class="role" id="role-{who}-{role}">(.*?)\n</div>', html, re.S)
    return found.group(1) if found else None


def role_figures(html, who, role):
    return dict(re.findall(r"<div><dt>([^<]+)</dt><dd>([^<]+)</dd></div>", role_block(html, who, role)))


def history_rows(html, who):
    body = history_section(html, who)
    cells = r"<tr><td>(\d+)</td><td>([^<]*)</td><td>([^<]*)</td><td>([^<]*)</td><td>(.*?)</td></tr>"
    rows = re.findall(cells, body, re.S)
    return [(int(s), t, a, o, re.sub(r"<[^>]+>", "", v)) for s, t, a, o, v in rows]


# ---------------------------------------------------------------- the page for an open alert

def test_the_case_file_of_an_open_alert_shows_the_transaction_in_full(tmp_path):
    path, client = make(tmp_path, [{"p": 0.987, "sender": "CS", "receiver": "RX", "step": 100, "amount": 1234.5,
                                    "type": "CASH_OUT", "reasons": ["Rule: account emptied", "Model: big amount"]}])
    html = get(client, "/alerts/1")
    flat = text_of(html)
    assert "<title>Alerts - case file #1 - Shubha console</title>" in html
    assert "<h1>Case file: alert #1</h1>" in html
    for want in ("CASH_OUT", "1,234.50", "CS", "RX", "98.7%", "Step 100", "Transaction 1", "nb-t1"):
        assert want in flat, want
    assert re.findall(r"<li>([^<]*)</li>", html)[-2:] == ["Rule: account emptied", "Model: big amount"]
    assert 'href="/queue?version=nb-t1">Back to the alerts</a>' in html
    assert 'action="/queue/1/decision"' in html and 'name="version" value="nb-t1"' in html
    assert "Confirm fraud" in html and "Mark legitimate" in html and 'name="csrf_token"' in html


def test_the_page_structure_one_h1_headings_in_order_one_current_link_on_alerts(tmp_path):
    _, client = make(tmp_path)
    html = get(client, "/alerts/1")
    assert html.count("<h1") == 1 and html.count("<main") == 1
    levels = [int(n) for n in re.findall(r"<h([1-6])\b", html.split("<main")[1])]
    assert levels[0] == 1 and set(levels[1:]) == {2}
    assert html.count('aria-current="page"') == 1
    assert re.search(r'<a href="/queue" aria-current="page">', html)
    assert get(client, "/alerts/1?version=nb-t1").count("<h2") == html.count("<h2")   # the version spelled out


def test_the_page_follows_the_shell_rules(tmp_path):
    _, client = make(tmp_path, [{"p": 0.95, "sender": "CS", "receiver": "RX", "step": 100}])
    add_tx(tmp_path / "case.db", 90, "CO", "RX")
    html = get(client, "/alerts/1")
    html = strip_own_scripts(html)   # the shell and chat panel scripts
    assert not re.search(r"https?://|<style|\sstyle\s*=|\son[a-z]+\s*=|javascript:|xmlns|<script", html, re.I)
    region = r'<div class="scroll" tabindex="0" role="region" aria-label="[^"]+">\s*<table\b'
    assert len(re.findall(r"<table\b", html)) == len(re.findall(region, html)) >= 1
    for svg in re.findall(r"<svg\b.*?</svg>", html, re.S):
        assert 'width="100%"' not in svg and "viewBox" in svg
        for name, value in re.findall(r'\s(x|y|x1|x2|y1|y2|cx|cy|r|width|height)="([^"]*)"', svg):
            assert math.isfinite(float(value)), (name, value)


def test_the_page_needs_login_and_is_not_cached(tmp_path):
    _, client = make(tmp_path)
    anonymous = make_console(tmp_path / "case.db")
    response = anonymous.get("/alerts/1")
    assert response.status_code == 302 and response.headers["Location"].endswith("/login")
    assert client.get("/alerts/1").headers["Cache-Control"] == "no-store"
    assert "default-src 'none'" in client.get("/alerts/1").headers["Content-Security-Policy"]


# ---------------------------------------------------------------- receiver history

def receiver_case(tmp_path):
    """Alert 1 sends to RX at step 100. RX has 12 other transactions (steps 10..21) and one at a held-out step."""
    path, client = make(tmp_path, [{"p": 0.95, "sender": "CS", "receiver": "RX", "step": 100, "amount": 500.0}])
    tids = [add_tx(path, 10 + n, f"S{n}", "RX", amount=100.0 + n) for n in range(12)]
    held_out = add_tx(path, 241, "SHELD", "RX", amount=999999.0)
    return path, client, tids, held_out


def test_the_receiver_history_counts_sums_and_bounds_only_other_console_range_transactions(tmp_path):
    path, client, tids, held_out = receiver_case(tmp_path)
    html = get(client, "/alerts/1")
    body = history_section(html, "receiver")
    figures = dict(re.findall(r"<div><dt>([^<]+)</dt><dd>([^<]+)</dd></div>", body))
    assert figures == {"Other transactions": "12", "Total received": f"{sum(100.0 + n for n in range(12)):,.2f}",
                       "First step": "10", "Last step": "21"}
    assert "999,999" not in html and "SHELD" not in html and "241" not in html


def test_the_receiver_history_lists_the_ten_latest_newest_step_first_then_highest_transaction_id(tmp_path):
    path, client, tids, _ = receiver_case(tmp_path)
    tie_a = add_tx(path, 21, "TIE_A", "RX", amount=1.0)
    tie_b = add_tx(path, 21, "TIE_B", "RX", amount=2.0)
    rows = history_rows(get(client, "/alerts/1"), "receiver")
    assert len(rows) == 10
    assert [r[3] for r in rows[:3]] == ["TIE_B", "TIE_A", "S11"] and tie_b > tie_a
    assert [r[0] for r in rows] == sorted((r[0] for r in rows), reverse=True)
    assert rows[-1][0] == 14                       # steps 10..21 plus two at 21: the tenth latest is step 14
    figures = dict(re.findall(r"<div><dt>([^<]+)</dt><dd>([^<]+)</dd></div>",
                              history_section(get(client, "/alerts/1"), "receiver")))
    assert figures["Other transactions"] == "14"

def test_each_history_row_shows_its_own_latest_verdict_in_this_version(tmp_path):
    path, client, tids, _ = receiver_case(tmp_path)
    add_prediction(path, tids[8], p=0.99, version="nb-old")                      # another version: not scored here
    add_prediction(path, tids[11], p=0.97)                                       # alert
    add_prediction(path, tids[10], p=0.12, verdict="NOT_FRAUD")                  # no alert
    add_prediction(path, tids[9], p=0.99)                                        # scored twice: the latest counts
    add_prediction(path, tids[9], p=0.30, verdict="NOT_FRAUD")
    add_prediction(path, None, p=0.99)                                           # a typed prediction: nobody's
    rows = {r[3]: r[4] for r in history_rows(get(client, "/alerts/1"), "receiver")}
    assert rows["S11"] == "Alert (97.0%)" and rows["S10"] == "No alert (12.0%)"
    assert rows["S9"] == "No alert (30.0%)" and rows["S8"] == "Not scored" and rows["S7"] == "Not scored"


def test_history_verdicts_follow_the_version_in_the_address(tmp_path):
    path, client, tids, _ = receiver_case(tmp_path)
    add_prediction(path, tids[11], p=0.97, version="nb-old")
    add_prediction(path, 1, p=0.9, version="nb-old")                             # the alert transaction in nb-old
    rows = {r[3]: r[4] for r in history_rows(get(client, "/alerts/3?version=nb-old"), "receiver")}
    assert rows["S11"] == "Alert (97.0%)" and rows["S10"] == "Not scored"
    other = {r[3]: r[4] for r in history_rows(get(client, "/alerts/1?version=nb-t1"), "receiver")}
    assert other["S11"] == "Not scored"


def test_a_history_row_with_a_damaged_probability_shows_the_verdict_without_a_number(tmp_path):
    path, client, tids, _ = receiver_case(tmp_path)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA ignore_check_constraints = ON")
        conn.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, "
                           "fraud_probability, verdict, reasons) VALUES (?, 'f', 'nb-t1', 7.5, 'FRAUD', '[]')",
                           (tids[11],))
        conn.commit()
    row = [r for r in history_rows(get(client, "/alerts/1"), "receiver") if r[3] == "S11"][0]
    assert row[4] == "Alert"


# ---------------------------------------------------------------- sender history

EMPTY = "This account has no other transactions in the data."


def test_the_sender_with_no_other_transactions_gets_the_plain_sentence(tmp_path):
    _, client = make(tmp_path)
    body = history_section(get(client, "/alerts/1"), "sender")
    assert EMPTY in body
    assert "<table" not in body and "<dl" not in body and "No other transactions as" not in body


def test_the_receiver_with_no_other_transactions_gets_the_same_sentence(tmp_path):
    _, client = make(tmp_path)
    body = history_section(get(client, "/alerts/1"), "receiver")
    assert EMPTY in body and "<table" not in body


def test_a_sender_with_history_shows_it_with_the_total_sent(tmp_path):
    path, client = make(tmp_path)
    add_tx(path, 50, "CS", "OTHER1", amount=40.0)
    add_tx(path, 60, "CS", "OTHER2", amount=2.5)
    add_tx(path, 255, "CS", "OTHER3", amount=1000.0)                              # held-out step: never counted
    html = get(client, "/alerts/1")
    figures = role_figures(html, "sender", "sender")
    assert figures == {"Other transactions": "2", "Total sent": "42.50", "First step": "50", "Last step": "60"}
    assert [r[3] for r in history_rows(html, "sender")] == ["OTHER2", "OTHER1"]
    assert "No other transactions as receiver." in role_block(html, "sender", "receiver")
    assert EMPTY not in history_section(html, "sender")


def test_an_account_that_sent_and_received_elsewhere_shows_both_roles_each_with_its_own_numbers(tmp_path):
    path, client = make(tmp_path)
    add_tx(path, 5, "CS", "ELSEWHERE", amount=11.0)          # CS as a sender
    add_tx(path, 6, "SOMEONE", "CS", amount=22.0)            # CS as a receiver
    add_tx(path, 7, "SOMEONE2", "CS", amount=3.0)
    html = get(client, "/alerts/1")
    assert role_figures(html, "sender", "sender") == {"Other transactions": "1", "Total sent": "11.00",
                                                      "First step": "5", "Last step": "5"}
    assert role_figures(html, "sender", "receiver") == {"Other transactions": "2", "Total received": "25.00",
                                                        "First step": "6", "Last step": "7"}
    assert EMPTY not in history_section(html, "sender") and "No other transactions as" not in history_section(
        html, "sender")
    assert EMPTY in history_section(html, "receiver")        # RX has nothing else in either role


def test_the_sentence_is_never_printed_for_an_account_that_has_transactions_in_the_other_role(tmp_path):
    # the reviewed bug: an account that received elsewhere but never sent was said to have no other transactions
    path, client = make(tmp_path)
    add_tx(path, 30, "SOMEONE", "CS", amount=9.0)            # the sender CS received something elsewhere
    add_tx(path, 31, "RX", "ELSEWHERE", amount=8.0)          # the receiver RX sent something elsewhere
    html = get(client, "/alerts/1")
    assert EMPTY not in html
    assert "No other transactions as sender." in role_block(html, "sender", "sender")
    assert role_figures(html, "sender", "receiver")["Other transactions"] == "1"
    assert "No other transactions as receiver." in role_block(html, "receiver", "receiver")
    assert role_figures(html, "receiver", "sender")["Other transactions"] == "1"


def test_each_section_leads_with_its_own_role(tmp_path):
    path, client = make(tmp_path)
    add_tx(path, 30, "SOMEONE", "CS", amount=9.0)
    add_tx(path, 31, "RX", "ELSEWHERE", amount=8.0)
    html = get(client, "/alerts/1")
    receiver = history_section(html, "receiver")
    sender = history_section(html, "sender")
    assert receiver.index("As receiver") < receiver.index("As sender")
    assert sender.index("As sender") < sender.index("As receiver")


@pytest.mark.parametrize("extra", [
    [],                                                       # nothing else
    [(30, "CS", "O1")],                                       # the sender sends elsewhere
    [(30, "O1", "CS")],                                       # the sender receives elsewhere
    [(30, "RX", "O1")],                                       # the receiver sends elsewhere
    [(30, "O1", "RX")],                                       # the receiver receives elsewhere
    [(30, "CS", "O1"), (31, "O2", "CS"), (32, "RX", "O3"), (33, "O4", "RX")],      # everything
    [(255, "CS", "O1"), (260, "O2", "RX")],                   # only held-out steps: still nothing to show
])
def test_the_empty_sentence_is_printed_exactly_when_both_roles_are_empty_checked_with_sql(tmp_path, extra):
    path, client = make(tmp_path)
    for step, sender, receiver in extra:
        add_tx(path, step, sender, receiver)
    html = get(client, "/alerts/1")
    first, last = queries.CONSOLE_STEPS
    with closing(sqlite3.connect(path)) as conn:
        for name, who in (("CS", "sender"), ("RX", "receiver")):
            counts = {}
            for role, column in (("sender", "sender_id"), ("receiver", "receiver_id")):
                counts[role] = conn.execute(
                    f"SELECT COUNT(*) FROM transactions WHERE {column} = (SELECT account_id FROM accounts "
                    "WHERE account_name = ?) AND transaction_id != 1 AND step BETWEEN ? AND ?",
                    (name, first, last)).fetchone()[0]
            section = history_section(html, who)
            assert (EMPTY in section) == (counts["sender"] == 0 and counts["receiver"] == 0), (name, counts)
            for role in ("sender", "receiver"):
                block = role_block(html, who, role)
                if EMPTY in section:
                    assert block is None
                else:
                    assert (f"No other transactions as {role}." in block) == (counts[role] == 0), (name, role)
                    assert ("<table" in block) == (counts[role] > 0)


def test_a_transfer_from_an_account_to_itself_does_not_count_as_its_own_history(tmp_path):
    _, client = make(tmp_path, [{"p": 0.95, "sender": "SELF", "receiver": "SELF", "step": 100}])
    html = get(client, "/alerts/1")
    assert EMPTY in history_section(html, "sender") and EMPTY in history_section(html, "receiver")


def test_the_page_note_says_what_the_measurements_support_and_no_unmeasured_numbers(tmp_path):
    _, client = make(tmp_path)
    html = get(client, "/alerts/1")
    assert "Shubha-Sim is synthetic" in text_of(html) and "ranking aid" in text_of(html)
    assert "almost never" not in html and "99,624" not in html and "650,000" not in html
    source = (ROOT / "src" / "shubha" / "console" / "casefile.py").read_text(encoding="utf-8")
    assert "99,624" not in source and "650,000" not in source and "almost never" not in source


# ---------------------------------------------------------------- the signs of the transaction

def test_the_signs_are_shown_in_plain_words_and_no_balance_is(tmp_path):
    path, client = make(tmp_path)
    update(path, "UPDATE transactions SET old_balance_orig = 200, new_balance_orig = 50")
    html = get(client, "/alerts/1")
    section = re.search(r'<section aria-labelledby="signs-title">(.*?)</section>', html, re.S).group(1)
    for words in ("New device, never used on this account", "Abroad", "3 transactions by the sender in the last hour",
                  "3.1 times the customer&#39;s usual amount for this type", "New recipient, never paid before",
                  "3 earlier fraud reports against the recipient", "12 days old",
                  "2 failed sign-ins in the last 24 hours",
                  "300 days old", "Mobile app", "Basic identity check", "Hour 03:00 (step 100)"):
        assert words in section, words
    assert section.count("(unusual)") == 8
    assert "balance" not in html.lower() and "200.00" not in html and "emptied" not in html


def test_a_transaction_without_features_says_not_recorded(tmp_path):
    path, client = make(tmp_path)
    update(path, "UPDATE transactions SET new_device = NULL, location_change = NULL, tx_count_1h = NULL, "
                 "amount_vs_avg = NULL, channel = NULL, recipient_reports = NULL")
    html = get(client, "/alerts/1")
    assert html.count("Not recorded") >= 6 and "None" not in text_of(html) and "nan" not in text_of(html).lower()


def test_describe_features_marks_only_the_typical_fraud_signs():
    quiet = queries.describe_features({"new_device": 0, "location_change": "same_city", "tx_count_1h": 1,
                                       "amount_vs_avg": 1.0, "new_recipient": 0, "recipient_reports": 0,
                                       "failed_logins_24h": 0, "recipient_account_age_days": 500,
                                       "sender_account_age_days": 500, "channel": "agent", "kyc_level": "verified",
                                       "step": 30})
    assert [label for label, _, unusual in quiet if unusual] == []
    assert dict((label, text) for label, text, _ in quiet)["Time"] == "Hour 05:00 (step 30)"
    assert dict((label, text) for label, text, _ in quiet)["Velocity"] == "1 transaction by the sender in the last hour"
    loud = queries.describe_features({"new_device": 1, "location_change": "other_city", "tx_count_1h": 3,
                                      "amount_vs_avg": 3.0, "new_recipient": 1, "recipient_reports": 1,
                                      "failed_logins_24h": 1, "recipient_account_age_days": 29,
                                      "sender_account_age_days": 29})
    assert [label for label, _, unusual in loud if unusual] == [
        "Device", "Location", "Velocity", "Amount", "Recipient", "Reports", "Recipient account", "Failed sign-ins",
        "Sender account"]
    assert queries.describe_features({"new_device": True, "tx_count_1h": float("nan")})[0][1] == "Not recorded"


# ---------------------------------------------------------------- when it does not open

def not_found(client, url):
    response = client.get(url)
    html = response.get_data(as_text=True)
    assert response.status_code == 404, url
    assert NOT_FOUND in html and "Traceback" not in html and "case file" not in html.lower().split("<main")[1]
    return html


def test_404_matrix_for_every_alert_that_is_not_open_in_the_current_slice(tmp_path):
    path, client = make(tmp_path, [
        {"p": 0.95, "sender": "C1", "receiver": "R1"},                                   # 1 open
        {"p": 0.95, "decision": "fraud"},                                                # 2 decided
        {"p": 0.2, "verdict": "NOT_FRAUD"},                                              # 3 not an alert
        {"p": 0.95, "transaction_id": None},                                             # 4 typed
        {"p": 0.95, "step": 241},                                                        # 5 held-out step
        {"p": 0.95, "step": 720},                                                        # 6 held-out step
        {"p": 0.95, "version": "nb-old"},                                                # 7 other version
        {"p": 0.95},                                                                     # 8 open, newest version nb-t1
    ])
    assert "C1" in get(client, "/alerts/1")
    assert "C8" in get(client, "/alerts/8")
    for pid in (2, 3, 4, 5, 6):
        not_found(client, f"/alerts/{pid}")
    not_found(client, "/alerts/7")                          # default version is the newest (nb-t1)
    not_found(client, "/alerts/1?version=nb-old")           # the version in the address must match
    assert "C7" in get(client, "/alerts/7?version=nb-old")
    not_found(client, "/alerts/8?version=nb-none")


def test_a_transaction_scored_again_only_opens_its_latest_prediction(tmp_path):
    path, client = make(tmp_path, [{"p": 0.95, "sender": "CS", "receiver": "RX"}])
    second = add_prediction(path, 1, p=0.96)
    not_found(client, "/alerts/1")
    assert "RX" in get(client, f"/alerts/{second}")
    third = add_prediction(path, 1, p=0.1, verdict="NOT_FRAUD")
    not_found(client, f"/alerts/{second}")
    not_found(client, f"/alerts/{third}")
    other = add_prediction(path, 1, p=0.99, version="nb-other")                  # another version's own latest
    assert "RX" in get(client, f"/alerts/{other}?version=nb-other")
    not_found(client, f"/alerts/{second}")


@pytest.mark.parametrize("pid", ["0", "-1", "99", "99999999999999999999", str(2**63), str(2**63 - 1), "abc", "1.5",
                                 "1%00", "1;2", "%3Cscript%3E"])
def test_odd_ids_are_a_404_that_does_not_echo_them(tmp_path, pid):
    _, client = make(tmp_path)
    response = client.get(f"/alerts/{pid}")
    html = response.get_data(as_text=True)
    assert response.status_code == 404 and "<script>" not in html and "Traceback" not in html
    assert NOT_FOUND in html or "Not Found" in html
    assert "%3C" not in html and "1;2" not in html and "99999999999999999999" not in html


@pytest.mark.parametrize("bad", ["a b", "x" * 101, "<script>", "nb;v", "nb\nv", "", "nb-t1&version=x"])
def test_a_hostile_version_is_a_400_page_that_does_not_echo_it(tmp_path, bad):
    _, client = make(tmp_path)
    response = client.get("/alerts/1", query_string={"version": bad})
    html = response.get_data(as_text=True)
    assert response.status_code == 400 and "<script>" not in html and "Traceback" not in html


def test_the_first_of_two_version_parameters_wins(tmp_path):
    _, client = make(tmp_path)
    assert get(client, "/alerts/1?version=nb-t1&version=nb-old")
    not_found(client, "/alerts/1?version=nb-old&version=nb-t1")


def test_an_empty_database_and_a_database_without_predictions_are_a_404(tmp_path):
    path = tmp_path / "empty.db"
    build_db(path, [])
    client = make_console(path)
    login(client)
    not_found(client, "/alerts/1")


def test_the_case_file_is_the_same_rule_as_the_decision_route(tmp_path):
    """For every prediction of a mixed database: it opens exactly when queries.is_open_alert says it is open."""
    path, client = make(tmp_path, [
        {"p": 0.95}, {"p": 0.95, "decision": "legitimate"}, {"p": 0.3, "verdict": "NOT_FRAUD"},
        {"p": 0.95, "transaction_id": None}, {"p": 0.95, "version": "nb-old"}, {"p": 0.99, "step": 240},
        {"p": 0.9, "transaction_id": None, "tid_of": 1}, {"p": 0.9, "transaction_id": None, "tid_of": 2},
        {"p": 0.9, "transaction_id": None, "tid_of": 3, "verdict": "NOT_FRAUD"},
    ])
    for version in ("nb-t1", "nb-old"):
        for pid in range(1, 12):
            expected = queries.is_open_alert(path, pid, version)
            got = client.get(f"/alerts/{pid}?version={version}").status_code
            assert got == (200 if expected else 404), (pid, version)


def test_a_decision_from_the_case_file_saves_it_and_the_case_file_closes(tmp_path):
    path = tmp_path / "live.db"
    build_db(path, [{"p": 0.95, "sender": "CS", "receiver": "RX"}, {"p": 0.96}])
    with LiveApi(path) as api:
        client = make_console(path, api.url)
        login(client)
        html = get(client, "/alerts/1")
        tok = re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)
        response = client.post("/queue/1/decision", data={"decision": "legitimate", "version": "nb-t1",
                                                          "csrf_token": tok})
        assert response.status_code == 302 and response.headers["Location"] == "/queue?version=nb-t1"
        not_found(client, "/alerts/1")
        assert "Decision saved." in get(client, "/queue?version=nb-t1")


# ---------------------------------------------------------------- hostile data

def test_hostile_names_reasons_and_types_are_escaped_everywhere(tmp_path):
    path, client = make(tmp_path, [{"p": 0.95, "sender": BAD, "receiver": BAD, "reasons": ["Rule: " + BAD]}])
    add_tx(path, 3, BAD + "2", BAD, amount=1.0)
    add_tx(path, 4, BAD, BAD + "3", amount=1.0)
    html = get(client, "/alerts/1")
    assert "<script>alert" not in html and html.count("&lt;script&gt;") >= 6
    assert not re.search(r'\son[a-z]+="', html)


@pytest.mark.parametrize("name", ["\u0623\u062d\u0645\u062f", "C‮evil", "\U0001F4B0 wallet", "<img src=x onerror=1>",
                                  "a&b", "'; DROP TABLE accounts;--", "x" * 5000])
def test_odd_account_names_render(tmp_path, name):
    path, client = make(tmp_path, [{"p": 0.95, "sender": name, "receiver": name + "r"}])
    html = get(client, "/alerts/1")
    assert "<img src=x" not in html and "onerror=1>" not in html.replace("onerror=1&gt;", "")


def test_a_thousand_reasons_all_render(tmp_path):
    _, client = make(tmp_path, [{"p": 0.95, "reasons": [f"Rule: r{n}" for n in range(1000)]}])
    html = get(client, "/alerts/1")
    assert html.count("<li>") == 1000 + 6


def test_reason_text_that_is_not_json_gives_a_page_without_reasons(tmp_path):
    path, client = make(tmp_path)
    update(path, "UPDATE predictions_log SET reasons = 'not json'")
    html = get(client, "/alerts/1")
    assert "No reasons were stored with this alert." in html


# ---------------------------------------------------------------- the answer key and the held-out steps

def test_the_case_file_does_not_depend_on_the_fraud_labels_and_works_without_the_table(tmp_path):
    pages = []
    for label in (0, 1):
        path = tmp_path / f"l{label}.db"
        build_db(path, [{"p": 0.95, "label": label}, {"p": 0.9, "label": label}])
        client = make_console(path)
        login(client)
        pages.append(re.sub(r'(csrf_token" value|data-csrf)="[^"]+', "", get(client, "/alerts/1")))
    assert pages[0] == pages[1]
    update(tmp_path / "l0.db", "DROP TABLE fraud_labels")
    client = make_console(tmp_path / "l0.db")
    login(client)
    assert get(client, "/alerts/1")


def test_the_module_never_names_the_label_table_or_its_columns():
    source = (ROOT / "src" / "shubha" / "console" / "casefile.py").read_text(encoding="utf-8")
    assert not re.search(r"fraud_labels|is_fraud|is_flagged", source)
    template = (ROOT / "src" / "shubha" / "console" / "templates" / "casefile.html").read_text(encoding="utf-8")
    assert not re.search(r"fraud_labels|is_fraud|is_flagged", template, re.I)


def test_the_connection_of_the_case_file_cannot_read_the_label_table(tmp_path):
    path, _ = make(tmp_path)
    with closing(queries.connect(path)) as conn:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("SELECT is_fraud FROM fraud_labels").fetchall()
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("UPDATE predictions_log SET analyst_decision = 'fraud'")


def test_a_held_out_prediction_never_appears_in_the_case_file_or_its_history(tmp_path):
    path, client, tids, held_out = receiver_case(tmp_path)
    held_alert = add_tx(path, 400, "CSX", "RXX", amount=7.0)
    pid = add_prediction(path, held_alert, p=0.99)
    add_prediction(path, held_out, p=0.99)                          # a prediction on a held-out history row
    not_found(client, f"/alerts/{pid}")
    html = get(client, "/alerts/1")
    assert "RXX" not in html and "CSX" not in html and "SHELD" not in html
    assert all(row[0] <= queries.CONSOLE_STEPS[1] for row in history_rows(html, "receiver"))
    # the last console step itself is shown
    add_tx(path, 240, "EDGE", "RX", amount=3.0)
    assert "EDGE" in get(client, "/alerts/1")


def test_the_case_file_never_changes_the_database(tmp_path):
    path, client, _, _ = receiver_case(tmp_path)
    before = path.read_bytes()
    for _ in range(3):
        get(client, "/alerts/1")
    assert path.read_bytes() == before


# ---------------------------------------------------------------- query plans (the indices are used)

@pytest.fixture
def planned(tmp_path):
    path, client, tids, _ = receiver_case(tmp_path)
    add_prediction(path, tids[0], p=0.5, verdict="NOT_FRAUD")
    return path


def scans(plan_text):
    """The names after SCAN in a query plan text (a SCAN of a co-routine is the small subquery result)."""
    return re.findall(r"SCAN (\w+)", plan_text)


def plan(conn, sql, params):
    return [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + sql, params)]


def test_the_case_query_finds_the_alert_by_key_and_the_newer_check_by_index(planned):
    first, last = queries.CONSOLE_STEPS
    with closing(queries.connect(planned)) as conn:
        steps = plan(conn, casefile.CASE_SQL, (1, "nb-t1", first, last))
    joined = " | ".join(steps)
    assert "SEARCH p USING INTEGER PRIMARY KEY" in joined and "idx_pred_tx" in joined
    assert scans(joined) == [], joined


@pytest.mark.parametrize("direction, index", [(casefile.RECEIVER, "idx_tx_receiver"),
                                              (casefile.SENDER, "idx_tx_sender")])
def test_the_history_queries_use_the_account_index_and_never_scan_the_table(planned, direction, index):
    first, last = queries.CONSOLE_STEPS
    column, other = direction
    with closing(queries.connect(planned)) as conn:
        stats = " | ".join(plan(conn, casefile._stats_sql(column), (1, 1, first, last)))
        latest = " | ".join(plan(conn, casefile._latest_sql(column, other), (1, 1, first, last, 10, "nb-t1")))
    assert index in stats and index in latest
    assert "idx_pred_tx" in latest
    assert scans(stats) == []
    assert scans(latest) == ["t"], latest          # only the co-routine that holds the (at most 10) rows of the account


def test_no_history_statement_combines_sender_and_receiver_with_an_or():
    for sql in (casefile._stats_sql("receiver_id"), casefile._latest_sql("receiver_id", "sender_id"),
                casefile._stats_sql("sender_id"), casefile._latest_sql("sender_id", "receiver_id"), casefile.CASE_SQL):
        assert " OR " not in sql.upper()
        assert "?" in sql and not re.search(r"'\s*\+|%s|\{", sql)


def test_the_directions_are_fixed_constants():
    assert casefile.RECEIVER == ("receiver_id", "sender_id") and casefile.SENDER == ("sender_id", "receiver_id")


# ---------------------------------------------------------------- speed at the size of the real console database

@pytest.fixture(scope="module")
def big_db(tmp_path_factory):
    """650,000 transactions (steps 1-240), one prediction each, a receiver with 200 transactions, a few alerts."""
    path = tmp_path_factory.mktemp("big") / "big.db"
    rows = 650_000
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
        conn.executemany("INSERT INTO transaction_types (type_name) VALUES (?)",
                         [(t,) for t in ("PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT")])
        conn.execute("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < ?) "
                     "INSERT INTO accounts (account_name) SELECT 'A' || i FROM n", (rows,))
        # receiver of transaction i = account 1 + (i % 3000): about 217 transactions per receiver
        conn.execute("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < ?) "
                     "INSERT INTO transactions (step, type_id, amount, sender_id, receiver_id, old_balance_orig, "
                     "new_balance_orig, old_balance_dest, new_balance_dest) "
                     "SELECT 1 + (i % 240), 1 + (i % 5), i * 1.5, i, 1 + (i % 3000), 100.0, 0.0, 0.0, 100.0 FROM n",
                     (rows,))
        conn.execute("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < ?) "
                     "INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, "
                     "verdict, reasons) SELECT i, 'fake', 'nb-t1', CASE WHEN i % 5000 = 0 THEN 0.97 ELSE 0.05 END, "
                     "CASE WHEN i % 5000 = 0 THEN 'FRAUD' ELSE 'NOT_FRAUD' END, '[\"Rule: x\", \"Model: y\"]' FROM n",
                     (rows,))
        conn.commit()
        alert = conn.execute("SELECT prediction_id FROM predictions_log WHERE verdict = 'FRAUD' "
                             "ORDER BY prediction_id DESC LIMIT 1").fetchone()[0]
    return path, alert


def test_the_case_file_of_a_650k_row_database_answers_quickly_and_the_plans_use_the_indices(big_db, capsys):
    # The speed comes from the indices; test_the_big_database_plans_use_the_indices pins that. The time here is only
    # a generous guard (2 s) against a scan of the table, so a slow or busy machine cannot make it fail.
    path, alert = big_db
    client = make_console(path)
    login(client)
    assert get(client, f"/alerts/{alert}")                          # warm up (page cache, imports)
    best = min(_timed(client, f"/alerts/{alert}") for _ in range(5))
    print(f"case file of a 650k-row database: best of 5 = {best * 1000:.1f} ms (informational)")
    assert best < 2.0, best


def _timed(client, url):
    start = time.perf_counter()
    response = client.get(url)
    elapsed = time.perf_counter() - start
    assert response.status_code == 200
    return elapsed


def test_a_big_database_gives_the_receiver_history_with_the_right_numbers(big_db):
    path, alert = big_db
    with closing(queries.connect(path)) as conn:
        tid, receiver = conn.execute("SELECT transaction_id, receiver_id FROM transactions "
                                     "WHERE transaction_id = (SELECT transaction_id FROM predictions_log "
                                     "WHERE prediction_id = ?)", (alert,)).fetchone()
        count, total = conn.execute("SELECT COUNT(*), SUM(amount) FROM transactions WHERE receiver_id = ? "
                                    "AND transaction_id != ?", (receiver, tid)).fetchone()
    client = make_console(path)
    login(client)
    html = get(client, f"/alerts/{alert}")
    figures = role_figures(html, "receiver", "receiver")
    assert figures["Other transactions"] == f"{count:,}" and figures["Total received"] == f"{total:,.2f}"
    # the receiver account also sends one transaction elsewhere (account i is the sender of transaction i)
    assert role_figures(html, "receiver", "sender")["Other transactions"] == "1"
    assert "This account has no other transactions" in history_section(html, "sender")


def test_the_big_database_plans_use_the_indices(big_db):
    path, alert = big_db
    first, last = queries.CONSOLE_STEPS
    with closing(queries.connect(path)) as conn:
        text = " | ".join(plan(conn, casefile.CASE_SQL, (alert, "nb-t1", first, last)))
        history = " | ".join(plan(conn, casefile._latest_sql("receiver_id", "sender_id"),
                                  (1, 1, first, last, 10, "nb-t1")))
    assert "SEARCH p USING INTEGER PRIMARY KEY" in text and "idx_tx_receiver" in history
    assert scans(text) == [] and scans(history) == ["t"]


def test_all_four_history_queries_use_their_account_index_and_the_stats_ones_too(big_db):
    path, _ = big_db
    first, last = queries.CONSOLE_STEPS
    with closing(queries.connect(path)) as conn:
        for column, other, index in (("receiver_id", "sender_id", "idx_tx_receiver"),
                                     ("sender_id", "receiver_id", "idx_tx_sender")):
            latest = " | ".join(plan(conn, casefile._latest_sql(column, other), (1, 1, first, last, 10, "nb-t1")))
            stats = " | ".join(plan(conn, casefile._stats_sql(column), (1, 1, first, last)))
            assert index in latest and index in stats, (column, latest, stats)
            assert scans(stats) == [] and scans(latest) == ["t"], (column, latest, stats)


def test_a_big_database_case_file_shows_both_roles_of_the_receiver_account(big_db):
    path, alert = big_db
    client = make_console(path)
    login(client)
    html = get(client, f"/alerts/{alert}")
    assert role_block(html, "receiver", "receiver") is not None and role_block(html, "receiver", "sender") is not None
    assert EMPTY not in history_section(html, "receiver")


def test_the_repeat_queries_of_the_number_audit_parse_and_run_on_a_tiny_invented_database(tmp_path):
    path, _ = make(tmp_path)
    add_tx(path, 5, "CS", "RX", kind="CASH_OUT")                 # RX receives twice more, CS sends twice more
    add_tx(path, 6, "S2", "RX")
    text = (ROOT / "docs" / "queries" / "console_range_repeats.sql").read_text(encoding="utf-8")
    assert "fraud_labels" not in text and "is_fraud" not in text            # never the answer key
    statements = [part.strip() for part in re.sub(r"(?m)^--.*$", "", text).split(";") if part.strip()]
    assert len(statements) == 5
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
        answers = [conn.execute(statement).fetchone()[0] for statement in statements]
    # transactions: CS->RX (TRANSFER, step 100), CS->RX (CASH_OUT, step 5), S2->RX (TRANSFER, step 6)
    assert answers == [3, 1, 1, 2, 1]
