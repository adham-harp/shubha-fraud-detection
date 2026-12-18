"""The investigation page /alerts/<prediction_id>/investigation: points on the Shubha-Sim features, citations, gate,
hostile data, safety."""
import ast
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
ROW = {"p": 0.95, "sender": "S", "receiver": "R", "step": 100, "amount": 500.0}
QUIET = {"new_device": 0, "location_change": "same_city", "failed_logins_24h": 0, "recipient_reports": 0,
         "new_recipient": 0, "tx_count_1h": 0, "amount_vs_avg": 1.0}


def items_of(html):
    return dict(re.findall(r'<li id="E(\d+)">E\d+: (.*?)</li>', html, re.S))


def set_features(path, **values):
    update(path, "UPDATE transactions SET " + ", ".join(f"{k} = ?" for k in values), tuple(values.values()))


# ---------------------------------------------------------------- points and the verdict

def points(**kw):
    f = {"new_device": None, "location_change": None, "failed_logins_24h": None, "recipient_reports": None,
         "new_recipient": None, "tx_count_1h": None, "amount_vs_avg": None}
    sender_count, sender_prior = kw.pop("sender_count", None), kw.pop("sender_prior", None)
    f.update(kw)
    return investigate.score_points(f, sender_count, sender_prior)


def total(**kw):
    return sum(p[1] for p in points(**kw))


def test_takeover_signs_are_listed_and_none_recorded_is_none():
    assert investigate.takeover_signs({"new_device": None, "location_change": None, "failed_logins_24h": None}) is None
    assert investigate.takeover_signs({"new_device": 0, "location_change": "same_city", "failed_logins_24h": 0}) == []
    assert investigate.takeover_signs({"new_device": 1, "location_change": "foreign", "failed_logins_24h": 2}) == [
        "a new device", "abroad", "2 failed sign-ins"]
    assert investigate.takeover_signs({"new_device": 0, "location_change": "other_city", "failed_logins_24h": 1}) == [
        "another city", "1 failed sign-in"]
    assert investigate.takeover_signs(
        {"new_device": 0, "location_change": None, "failed_logins_24h": float("nan")}
    ) == []


def test_each_point_rule_and_its_boundaries():
    assert total(new_device=1, location_change="foreign") == 1 and total(new_device=1, location_change="same_city") == 0
    assert total(new_device=0, location_change="same_city", failed_logins_24h=0) == -1
    assert total(recipient_reports=1) == 1 and total(recipient_reports=0, new_recipient=0) == -1
    assert total(recipient_reports=0, new_recipient=1) == 0
    assert total(tx_count_1h=investigate.BURST) == 1 and total(tx_count_1h=investigate.BURST - 1) == 0
    assert total(amount_vs_avg=investigate.BIG_AMOUNT) == 1 and total(amount_vs_avg=2.9) == 0
    assert total(amount_vs_avg=investigate.USUAL_AMOUNT) == -1 and total(amount_vs_avg=1.51) == 0
    assert total(sender_count=5, sender_prior=0) == -1 and total(sender_count=5, sender_prior=1) == 1
    assert total(sender_count=0, sender_prior=0) == 0
    assert total() == 0                                     # nothing recorded gives no points at all


def test_the_hour_of_the_day_gives_no_points_but_has_its_own_line():
    assert [p for p in points() if p[0] == 5] == [
        (5, 0, "The hour of the day is a weak sign and gives no points. [E5]")
    ]


@pytest.mark.parametrize("score, usable, suggestion, confidence", [
    (-3, 6, "legitimate", "high"), (-2, 6, "legitimate", "medium"), (-1, 6, "needs a person", "low"),
    (0, 6, "needs a person", "low"), (1, 6, "needs a person", "low"), (2, 6, "fraud", "medium"),
    (3, 6, "fraud", "high"), (4, 2, "needs a person", "low"), (-3, 2, "needs a person", "low"), (4, 3, "fraud", "high"),
])
def test_every_score_boundary(score, usable, suggestion, confidence):
    assert investigate.decide(score, usable) == (suggestion, confidence)


def test_missing_evidence_gives_zero_points_and_says_not_available():
    assert all(pts == 0 for _, pts, _ in points())
    assert sum("not available" in text for _, _, text in points()) == 5


def test_every_sentence_cites_an_existing_item():
    for n, _, text in points(new_device=1, location_change="foreign", recipient_reports=2, tx_count_1h=4,
                             amount_vs_avg=5.0, sender_count=3, sender_prior=1):
        assert text.endswith(f"[E{n}]")


def test_the_rule_text_names_no_balance_and_no_drain():
    assert "balance" not in investigate.RULE_TEXT and "drain" not in investigate.RULE_TEXT.lower()
    source = (ROOT / "src/shubha/console/investigate.py").read_text(encoding="utf-8")
    assert "old_balance" not in source and "new_balance" not in source


# ---------------------------------------------------------------- the page

def test_the_page_shows_tally_rule_and_disclaimers_and_cites_items(tmp_path):
    _, client = make(tmp_path, [ROW])
    html = get(client, URL)
    items = items_of(html)
    assert sorted(items, key=int) == [str(n) for n in range(1, 9)]
    assert items["1"] == "Takeover signs: a new device, abroad, 2 failed sign-ins."
    assert items["2"].startswith("Recipient: 3 earlier fraud report(s), account 12 days old, new to the customer.")
    assert items["3"] == "Velocity: 3 transaction(s) by the sender in the last hour."
    assert items["4"] == "Amount: 3.1 times the customer's usual amount for this type.".replace("'", "&#39;")
    assert items["5"] == "Hour of the day: 03:00 (night)."
    flat = text_of(html)
    assert "Heuristic, not validated" in flat and "repeats the model" in flat
    assert "Points tally (total" in flat and "The rule:" in flat
    for sentence in re.findall(r"<li>(.*?)</li>", html.split('id="inv-story"')[1]):
        found = re.search(r"\[E(\d+)\]$", sentence)
        assert found and found.group(1) in items, sentence


def test_a_clear_fraud_pattern_suggests_fraud(tmp_path):
    path, client = make(tmp_path, [ROW])
    flat = text_of(get(client, URL))
    # takeover signs +1, reported recipient +1, burst +1, big amount +1, no earlier alert on a sender with no history 0
    assert "Suggestion: fraud (confidence: high, points: 4)" in flat


def test_a_quiet_transaction_with_history_suggests_legitimate(tmp_path):
    path, client = make(tmp_path, [ROW])
    set_features(path, **QUIET)
    add_tx(path, 20, "S", "R2", amount=10.0)                # the sender has history and no earlier alert
    flat = text_of(get(client, URL))
    assert "Suggestion: legitimate" in flat and "points: -4)" in flat


def test_stored_rule_reasons_and_probability_give_no_points(tmp_path):
    path, client = make(tmp_path, [{**ROW, "p": 0.99, "reasons": ["Rule: takeover", "Model: big amount"]}])
    set_features(path, **QUIET, recipient_account_age_days=500)
    html = get(client, URL)
    assert "Rule: takeover | Model: big amount" in items_of(html)["7"] and "gives no points" in items_of(html)["8"]
    assert "points: -3)" in text_of(html)                    # only the three quiet signs count


def test_sparse_evidence_forces_needs_a_person(tmp_path):
    path, client = make(tmp_path, [{**ROW, "reasons": []}])
    update(path, "UPDATE transactions SET new_device = NULL, location_change = NULL, failed_logins_24h = NULL, "
                 "recipient_reports = NULL, tx_count_1h = NULL, amount_vs_avg = NULL, new_recipient = NULL, "
                 "recipient_account_age_days = NULL")
    html = get(client, URL)
    assert "Suggestion: needs a person" in html and html.count("not available") >= 4


# ---------------------------------------------------------------- what counts as an earlier alert

def earlier_alert(path, step=50, sender="S", **kw):
    tid = add_tx(path, step, sender, "other", amount=500.0)
    add_prediction(path, tid, **kw)
    return tid


def sender_line(client):
    return items_of(get(client, URL))["6"]


def test_prior_alerts_count_only_earlier_console_steps_of_this_version(tmp_path):
    path, client = make(tmp_path, [ROW])
    assert "0 earlier alerts" in sender_line(client)
    earlier_alert(path, 100)                                # the same step is not earlier
    earlier_alert(path, 101)                                # later than the alert
    earlier_alert(path, 241)                                # held out
    earlier_alert(path, 50, version="nb-other")             # another model version
    earlier_alert(path, 51, verdict="NOT_FRAUD")            # not an alert
    assert "0 earlier alerts" in sender_line(client)
    earlier_alert(path, 52)
    assert "1 earlier alerts" in sender_line(client)


def test_a_superseded_or_cleared_alert_is_not_a_prior_alert(tmp_path):
    path, client = make(tmp_path, [ROW])
    tid = earlier_alert(path)
    assert "1 earlier alerts" in sender_line(client)
    add_prediction(path, tid, verdict="NOT_FRAUD")          # a newer prediction of that transaction says no alert
    assert "0 earlier alerts" in sender_line(client)
    other = earlier_alert(path, 60)
    update(path, "UPDATE predictions_log SET analyst_decision = 'legitimate' WHERE transaction_id = ?", (other,))
    assert "0 earlier alerts" in sender_line(client)
    update(path, "UPDATE predictions_log SET analyst_decision = 'fraud' WHERE transaction_id = ?", (other,))
    assert "1 earlier alerts" in sender_line(client)


def test_an_earlier_alert_on_the_sender_gives_a_point_and_history_without_one_a_minus_point(tmp_path):
    path, client = make(tmp_path, [ROW])
    add_tx(path, 20, "S", "R2")
    assert "has 1 other transactions and no earlier alert: -1" in text_of(get(client, URL))
    earlier_alert(path)
    assert "already has 1 earlier alert that were not cleared: +1" in text_of(get(client, URL))


# ---------------------------------------------------------------- safety

def test_sql_uses_only_placeholders():
    statements = [*investigate.PRIOR_ALERTS_SQL.values(), *investigate.HISTORY_SQL.values()]
    assert set(investigate.HISTORY_SQL) == set(investigate.PRIOR_ALERTS_SQL) == {"sender_id", "receiver_id"}
    for sql in statements:
        assert "?" in sql and "{" not in sql and "%" not in sql, sql
        assert not re.search(r"=\s*['\"]?\d", sql), sql
        assert "fraud_labels" not in sql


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


def test_two_requests_are_identical_and_ascii_only(tmp_path):
    _, client = make(tmp_path)
    first = get(client, URL)
    assert first == get(client, URL) and first.isascii()
    assert all(ord(c) < 128 for c in (ROOT / "src/shubha/console/investigate.py").read_text(encoding="utf-8"))


def test_the_page_has_no_form_no_script_no_safe_filter(tmp_path):
    _, client = make(tmp_path)
    html = get(client, URL)
    main = html.split("<main")[1].split("</main>")[0]
    main = re.sub(r'<section class="chat".*?</section>', "", main, flags=re.S)       # the "Ask about this alert" panel
    html = html.replace('<script src="/static/chat.js" defer></script>', "")
    assert "<form" not in main and "<button" not in main and "<script" not in html and "decision" not in main
    assert 'href="/alerts/1?version=nb-t1"' in html and 'href="/queue?version=nb-t1"' in html
    source = (ROOT / "src/shubha/console/templates/investigation.html").read_text(encoding="utf-8")
    assert "|safe" not in source.replace(" ", "") and "script" not in source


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


@pytest.mark.parametrize("row", [{"decision": "fraud"}, {"verdict": "NOT_FRAUD"}, {"step": 241}, {"step": 0}])
def test_not_an_open_fraud_alert_of_the_console_range_gives_404(tmp_path, row):
    _, client = make(tmp_path, [{**ROW, **row}])
    assert NOT_FOUND in get(client, URL, 404)


def test_a_stale_alert_gives_404(tmp_path):
    path, client = make(tmp_path)
    add_prediction(path, 1)                                 # a newer prediction of the same transaction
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
    redirect = make_console(path).get(URL)
    assert redirect.status_code == 302 and "/login" in redirect.headers["Location"]
    assert redirect.headers["Cache-Control"] == "no-store" and "Content-Security-Policy" in redirect.headers
    logged = make_console(path)
    login(logged)
    for response in (logged.get(URL), logged.get("/alerts/99/investigation")):
        assert response.headers["Cache-Control"] == "no-store"
        assert "script-src" in response.headers["Content-Security-Policy"]
        assert response.headers["X-Content-Type-Options"] == "nosniff" and response.headers["X-Frame-Options"] == "DENY"


def test_post_gives_405(tmp_path):
    _, client = make(tmp_path)
    assert client.post(URL).status_code == 405


def test_hostile_text_and_damaged_reasons_are_escaped_and_bounded(tmp_path):
    evil = "<script>alert(1)</script>"
    path, client = make(tmp_path, [{**ROW, "sender": evil, "receiver": "<img src=x>",
                                    "reasons": ["Rule: " + evil, "Model: <b>x</b>", "Rule: " + "x" * 5000]}])
    html = get(client, URL)
    assert "<script" not in html.replace('<script src="/static/chat.js" defer></script>', "")
    assert "<img" not in html and "<b>" not in html and "&lt;script&gt;" in html
    assert len(items_of(html)["7"]) < 1500
    update(path, "UPDATE predictions_log SET reasons = '{not json'")
    assert "Stored reasons: not available" in get(client, URL)


@pytest.mark.parametrize("column, value", [("amount_vs_avg", "1e999"), ("tx_count_1h", "1e999"),
                                           ("recipient_reports", "1e999"), ("failed_logins_24h", "1e999"),
                                           ("recipient_account_age_days", "1e999")])
def test_odd_numbers_do_not_break_the_page(tmp_path, column, value):
    path, client = make(tmp_path)
    update(path, f"UPDATE transactions SET {column} = {value}")
    html = get(client, URL)
    assert "Investigation" in html and "nan" not in html.lower().replace("financ", "")


def test_self_send_and_zero_history_accounts(tmp_path):
    _, client = make(tmp_path, [{**ROW, "sender": "ME", "receiver": "ME"}])
    html = get(client, URL)
    assert "0 other transactions as sender" in items_of(html)["6"] and "Investigation" in html


def test_an_account_with_ten_thousand_rows_stays_fast(tmp_path):
    path, client = make(tmp_path, [{**ROW, "receiver": "BIG"}])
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
    get(client, URL)
    assert time.perf_counter() - start < 2.0


def test_the_case_file_has_the_button_with_the_same_version(tmp_path):
    path, client = make(tmp_path)
    assert ('<a class="button solid" href="/alerts/1/investigation?version=nb-t1">Investigate this alert</a>'
            in get(client, "/alerts/1"))
    update(path, "UPDATE predictions_log SET model_version = 'nb-t2'")
    assert 'href="/alerts/1/investigation?version=nb-t2"' in get(client, "/alerts/1?version=nb-t2")
