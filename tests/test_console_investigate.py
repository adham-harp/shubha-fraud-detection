"""The investigation page /alerts/<prediction_id>/investigation: points, citations, gate, hostile data, safety."""
import ast
import math
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest

from shubha.console import investigate, queries
from tests.test_console import login, make_console
from tests.test_console_casefile import NOT_FOUND, add_prediction, add_tx, get, make, text_of, update

ROOT = Path(__file__).resolve().parents[1]
URL = "/alerts/1/investigation"


def items_of(html):
    return dict(re.findall(r'<li id="E(\d+)">E\d+: (.*?)</li>', html, re.S))


# ---------------------------------------------------------------- drain share

@pytest.mark.parametrize("old, new, want", [
    (100.0, 0.0, 1.0), (100.0, 100.0, 0.0), (100.0, 50.0, 0.5), (100, 10, 0.9),
    (0, 0, None), (0.0, 5.0, None), (-5.0, 0.0, None), (float("nan"), 0.0, None), (100.0, float("nan"), None),
    (float("inf"), 0.0, None), (100.0, float("inf"), None), (100.0, float("-inf"), None),
    (100.0, 150.0, 0.0), (100.0, -50.0, 1.0), ("100", "0", None), (True, 0.0, None), (100.0, False, None),
    (None, 0.0, None), (100.0, None, None),
])
def test_drain_share(old, new, want):
    got = investigate.drain_share(old, new)
    assert got == want if want is None else math.isclose(got, want)


# ---------------------------------------------------------------- points and the verdict

def points(**kw):
    args = dict(drain=None, receiver_prior=None, similar=None, similar_alerts=0, sender_count=None,
                sender_prior=None)
    args.update(kw)
    return investigate.score_points(**args)


def total(**kw):
    return sum(p[1] for p in points(**kw))


def test_each_point_rule_and_its_boundaries():
    assert total(drain=investigate.DRAIN_HIGH) == 1 and total(drain=0.8999) == 0
    assert total(drain=investigate.DRAIN_LOW) == 0 and total(drain=0.0999) == -1
    assert total(receiver_prior=investigate.RECEIVER_REPEAT) == 1 and total(receiver_prior=1) == 0
    assert total(similar=3, similar_alerts=2) == 1 and total(similar=3, similar_alerts=1) == 0
    assert total(similar=2, similar_alerts=2) == 0 and total(similar=4, similar_alerts=2) == 1
    assert total(sender_count=5, sender_prior=0) == -1 and total(sender_count=5, sender_prior=1) == 0
    assert total(sender_count=0, sender_prior=0) == 0
    assert total() == 0


@pytest.mark.parametrize("score, usable, suggestion, confidence", [
    (-2, 6, "legitimate", "medium"), (-1, 6, "legitimate", "low"), (0, 6, "needs a person", "low"),
    (1, 6, "needs a person", "low"), (2, 6, "fraud", "medium"), (3, 6, "fraud", "high"), (4, 6, "fraud", "high"),
    (-3, 6, "legitimate", "high"), (4, 2, "needs a person", "low"), (-2, 2, "needs a person", "low"),
    (4, 3, "fraud", "high"),
])
def test_every_score_boundary(score, usable, suggestion, confidence):
    assert investigate.decide(score, usable) == (suggestion, confidence)


def test_missing_evidence_gives_zero_points_and_says_not_available():
    assert all(p[1] == 0 for p in points())
    assert all("not available" in p[2] for p in points())


def test_every_sentence_cites_an_existing_item():
    for sentence in [p[2] for p in points()] + [p[2] for p in points(
            drain=1.0, receiver_prior=3, similar=5, similar_alerts=5, sender_count=2, sender_prior=0)]:
        found = investigate.CITATION.search(sentence)
        assert found and 1 <= int(found.group(1)) <= 6, sentence


# ---------------------------------------------------------------- the page

def test_the_page_shows_tally_rule_and_disclaimers_and_cites_items(tmp_path):
    _, client = make(tmp_path)
    html = get(client, URL)
    flat = text_of(html)
    assert "<h1>Investigation: alert #1</h1>" in html
    for line in investigate.DISCLAIMERS:
        assert line in flat
    assert "Suggestion only; decide in the queue." in flat
    assert "Heuristic, not validated; no accuracy is claimed." in flat
    assert "already a model FRAUD flag" in flat and "not independent proof" in flat
    assert investigate.RULE_TEXT in flat and "Points tally" in html
    items = items_of(html)
    assert sorted(items, key=int) == ["1", "2", "3", "4", "5", "6"]
    assert "inflated because training used 6.2% fraud" in items["6"]
    for sentence in re.findall(r"<li>(.*?)</li>", html.split('id="inv-story"')[1]):
        found = re.search(r"\[E(\d+)\]$", sentence)
        assert found and found.group(1) in items, sentence


def test_a_clear_fraud_pattern_suggests_fraud_with_the_right_points(tmp_path):
    path, client = make(tmp_path, [{"p": 0.95, "sender": "S", "receiver": "R", "step": 100, "amount": 500.0}])
    for step in (10, 20):                                  # two earlier alerts on the same receiver
        tid = add_tx(path, step, f"o{step}", "R", amount=500.0)
        add_prediction(path, tid)
    html = get(client, URL)
    flat = text_of(html)
    assert "Suggestion: fraud (confidence: medium, points: 2)" in flat
    assert "+1" in flat and "earlier alerts" in flat


def test_stored_rule_reasons_and_probability_give_no_points(tmp_path):
    path, client = make(tmp_path, [{"p": 0.99, "sender": "S", "receiver": "R", "step": 100, "amount": 500.0,
                                    "reasons": ["Rule: account emptied", "Model: big amount"]}])
    html = get(client, URL)
    assert "points: 1)" in text_of(html)                  # only the drain point
    assert "Rule: account emptied | Model: big amount" in items_of(html)["1"]


def test_sparse_evidence_forces_needs_a_person(tmp_path):
    path, client = make(tmp_path, [{"p": 0.95, "sender": "S", "receiver": "R", "step": 100, "amount": 500.0,
                                    "reasons": []}])
    update(path, "UPDATE transactions SET old_balance_orig = 0")
    html = get(client, URL)
    assert "Suggestion: needs a person" in html
    assert html.count("not available") >= 3


def test_prior_alerts_and_similar_ignore_held_out_and_later_steps(tmp_path):
    path, client = make(tmp_path, [{"p": 0.95, "sender": "S", "receiver": "R", "step": 100, "amount": 500.0}])
    for step in (101, 200, 251, 400):                      # later than this alert, or held out
        tid = add_tx(path, step, f"x{step}", "R", amount=500.0)
        add_prediction(path, tid)
    html = get(client, URL)
    items = items_of(html)
    assert "0 earlier alerts" in items["3"] and "0 similar" in items["5"]
    tid = add_tx(path, 50, "early", "R", amount=500.0)
    add_prediction(path, tid)
    items = items_of(get(client, URL))
    assert "1 earlier alerts" in items["3"] and "1 similar" in items["5"] and "1 were alerts" in items["5"]


def test_similar_band_edges_and_type(tmp_path):
    path, client = make(tmp_path, [{"p": 0.95, "sender": "S", "receiver": "R", "step": 100, "amount": 1000.0}])
    add_tx(path, 5, "a", "b", amount=1000.0 * 1.09)
    add_tx(path, 6, "c", "d", amount=1000.0 * 0.91)
    add_tx(path, 7, "e", "f", amount=1000.0 * 1.2)
    add_tx(path, 8, "g", "h", amount=1000.0, kind="CASH_OUT")
    assert "2 similar" in items_of(get(client, URL))["5"]


def test_similar_is_limited_to_ten(tmp_path):
    path, client = make(tmp_path)
    for n in range(15):
        add_tx(path, 5, f"a{n}", f"b{n}", amount=500.0)
    assert "10 similar" in items_of(get(client, URL))["5"]


def test_sql_uses_only_placeholders():
    statements = [investigate.SIMILAR_SQL, *investigate.PRIOR_ALERTS_SQL.values(), *investigate.HISTORY_SQL.values()]
    assert set(investigate.HISTORY_SQL) == set(investigate.PRIOR_ALERTS_SQL) == {"sender_id", "receiver_id"}
    for sql in statements:
        assert "?" in sql and "{" not in sql and "%" not in sql, sql
        assert not re.search(r"=\s*['\"]?\d", sql), sql
        assert "fraud_labels" not in sql
    assert investigate.SIMILAR_SQL.count("?") == 9


def test_the_connection_refuses_fraud_labels(tmp_path):
    path, _ = make(tmp_path)
    with closing(queries.connect(path)) as conn, pytest.raises(sqlite3.DatabaseError):
        conn.execute("SELECT COUNT(*) FROM fraud_labels").fetchone()


def test_investigate_imports_nothing_forbidden():
    tree = ast.parse((ROOT / "src/shubha/console/investigate.py").read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
    for bad in ("shubha.ai", "shubha.web", "requests", "urllib", "socket", "http"):
        assert not any(n == bad or n.startswith(bad + ".") for n in names), (bad, names)
    assert not any("model" in n for n in names)


def test_no_change_to_the_database_and_the_decision_stays_open(tmp_path):
    path, client = make(tmp_path)
    before = path.read_bytes()
    get(client, URL)
    get(client, URL)
    client.post(URL)
    assert path.read_bytes() == before
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT analyst_decision FROM predictions_log").fetchone()[0] is None


def test_two_requests_are_identical(tmp_path):
    _, client = make(tmp_path)
    assert get(client, URL) == get(client, URL)


def test_the_page_has_no_form_no_script_no_safe_filter(tmp_path):
    _, client = make(tmp_path)
    html = get(client, URL)
    main = html.split("<main")[1].split("</main>")[0]
    assert "<form" not in main and "<button" not in main and "<script" not in html and "decision" not in main
    assert 'href="/alerts/1?version=nb-t1"' in html and 'href="/queue?version=nb-t1"' in html
    source = (ROOT / "src/shubha/console/templates/investigation.html").read_text(encoding="utf-8")
    assert "|safe" not in source.replace(" ", "") and "script" not in source


# ---------------------------------------------------------------- hostile requests

@pytest.mark.parametrize("url", [
    "/alerts/0/investigation", "/alerts/-1/investigation", f"/alerts/{2**63}/investigation",
    "/alerts/99/investigation", "/alerts/1/investigation?version=nb-zz",
])
def test_ids_and_unknown_versions_give_404(tmp_path, url):
    _, client = make(tmp_path)
    assert client.get(url).status_code == 404


@pytest.mark.parametrize("version", ["bad version", "a" * 101, "", "x/y", "v;1", "%00"])
def test_a_bad_version_gives_400(tmp_path, version):
    _, client = make(tmp_path)
    assert client.get(URL, query_string={"version": version}).status_code == 400


@pytest.mark.parametrize("row", [
    {"decision": "fraud"}, {"verdict": "LEGIT"}, {"step": 251}, {"step": 0}, {"step": 744},
])
def test_not_an_open_fraud_alert_of_the_console_range_gives_404(tmp_path, row):
    base = {"p": 0.95, "sender": "S", "receiver": "R", "step": 100, "amount": 500.0}
    _, client = make(tmp_path, [{**base, **row}])
    assert NOT_FOUND in get(client, URL, 404)


def test_a_stale_alert_gives_404(tmp_path):
    path, client = make(tmp_path)
    add_prediction(path, 1)                                # a newer prediction of the same transaction
    assert NOT_FOUND in get(client, URL, 404)
    assert get(client, "/alerts/2/investigation").count("Investigation") >= 1


def test_the_gate_runs_before_any_evidence_query(tmp_path, monkeypatch):
    path, client = make(tmp_path, [{"decision": "fraud"}])
    calls = []
    monkeypatch.setattr(investigate, "_history", lambda *a: calls.append(a))
    get(client, URL, 404)
    assert calls == []


def test_login_is_required_and_headers_are_set_everywhere(tmp_path):
    path, _ = make(tmp_path)
    anon = make_console(path)
    redirect = anon.get(URL)
    assert redirect.status_code == 302 and "/login" in redirect.headers["Location"]
    assert redirect.headers["Cache-Control"] == "no-store"
    assert "Content-Security-Policy" in redirect.headers
    logged = make_console(path)
    login(logged)
    for response in (logged.get(URL), logged.get("/alerts/99/investigation")):
        assert response.headers["Cache-Control"] == "no-store"
        assert "script-src" in response.headers["Content-Security-Policy"]
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["X-Frame-Options"] == "DENY"


def test_post_gives_405(tmp_path):
    _, client = make(tmp_path)
    assert client.post(URL).status_code == 405


def test_hostile_text_is_escaped(tmp_path):
    evil = "<script>alert(1)</script>"
    _, client = make(tmp_path, [{"p": 0.95, "sender": evil, "receiver": "<img src=x>", "step": 100, "amount": 5.0,
                                 "reasons": ["Rule: " + evil, "Model: <b>x</b>"]}])
    html = get(client, URL)
    assert "<script" not in html and "<img" not in html and "<b>" not in html
    assert "&lt;script&gt;" in html


def test_long_reasons_are_capped(tmp_path):
    _, client = make(tmp_path, [{"p": 0.95, "sender": "S", "receiver": "R", "step": 100, "amount": 5.0,
                                 "reasons": ["Rule: " + "x" * 5000]}])
    assert len(items_of(get(client, URL))["1"]) < 400


@pytest.mark.parametrize("amount", ["1e999", "-1e999", "0"])
def test_odd_amounts_do_not_break_the_page(tmp_path, amount):
    path, client = make(tmp_path)
    update(path, f"UPDATE transactions SET amount = {amount}")
    html = get(client, URL)
    assert "not available" in items_of(html)["5"] or "similar" in items_of(html)["5"]
    assert "nan" not in html.lower().replace("financ", "")


@pytest.mark.parametrize("old, new", [("1e999", "0"), ("0", "0"), ("100", "1e999")])
def test_odd_balances_give_drain_not_available(tmp_path, old, new):
    path, client = make(tmp_path)
    update(path, f"UPDATE transactions SET old_balance_orig = {old}, new_balance_orig = {new}")
    assert "not available" in items_of(get(client, URL))["4"]


def test_self_send_and_zero_history_accounts(tmp_path):
    path, client = make(tmp_path, [{"p": 0.95, "sender": "ME", "receiver": "ME", "step": 100, "amount": 5.0}])
    html = get(client, URL)
    assert "0 other transactions as sender" in items_of(html)["2"]
    assert "Investigation" in html


def test_an_account_with_ten_thousand_rows_stays_fast(tmp_path):
    path, client = make(tmp_path, [{"p": 0.95, "sender": "S", "receiver": "BIG", "step": 100, "amount": 500.0}])
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("INSERT OR IGNORE INTO accounts (account_name) VALUES ('BIGS')")
        conn.execute(
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 10000) "
            "INSERT INTO transactions (step, type_id, amount, sender_id, receiver_id, old_balance_orig, "
            "new_balance_orig, old_balance_dest, new_balance_dest) SELECT 1 + (i % 99), 2, 500.0, "
            "(SELECT account_id FROM accounts WHERE account_name = 'BIGS'), "
            "(SELECT account_id FROM accounts WHERE account_name = 'BIG'), 10, 0, 0, 0 FROM n")
        conn.commit()
    start = time.perf_counter()
    html = get(client, URL)
    assert time.perf_counter() - start < 2.0
    assert "10 similar" in items_of(html)["5"] and "10,000" not in items_of(html)["5"]


def test_the_response_is_ascii_only(tmp_path):
    _, client = make(tmp_path)
    data = client.get(URL).get_data()
    assert data.isascii()
    assert all(ord(c) < 128 for c in (ROOT / "src/shubha/console/investigate.py").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the case file link

def test_the_case_file_has_the_button_with_the_same_version(tmp_path):
    path, client = make(tmp_path)
    html = get(client, "/alerts/1")
    assert ('<a class="button solid" href="/alerts/1/investigation?version=nb-t1">Investigate this alert</a>'
            in html)
    update(path, "UPDATE predictions_log SET model_version = 'nb-t2'")
    assert 'href="/alerts/1/investigation?version=nb-t2"' in get(client, "/alerts/1?version=nb-t2")


def test_an_earlier_alert_the_analyst_cleared_gives_no_prior_alert(tmp_path):
    path, client = make(tmp_path, [{"p": 0.95, "sender": "S", "receiver": "R", "step": 100, "amount": 500.0}])
    tid = add_tx(path, 50, "early", "R", amount=500.0)
    add_prediction(path, tid)
    assert "1 earlier alerts" in items_of(get(client, URL))["3"]
    update(path, "UPDATE predictions_log SET analyst_decision = 'legitimate' WHERE transaction_id = %d" % tid)
    assert "0 earlier alerts" in items_of(get(client, URL))["3"]
    update(path, "UPDATE predictions_log SET analyst_decision = 'fraud' WHERE transaction_id = %d" % tid)
    assert "1 earlier alerts" in items_of(get(client, URL))["3"]
