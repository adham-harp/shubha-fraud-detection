"""Scenario 1: a whole analyst day across every page, on the real pipeline (demo data, loader, replay_score,
the real API with models/nb_v3.json, the real console). Everything lives in tmp_path."""
import json
import math
import re

import pytest

from tests.test_scenarios_final_helpers import (  # noqa: F401  (fixtures are used by name)
    KEY,
    PAGES,
    VERSION,
    alert_ids,
    alert_percents,
    csrf,
    day,
    decide,
    histogram_rows,
    open_count,
    scored_template,
    sql,
    text,
    threshold_alerts,
    type_rows,
)

EMPTYING = {"type": "TRANSFER", "amount": "25000.00", "sender_before": "25000.00", "receiver_before": "0"}
NORMAL = {"type": "PAYMENT", "amount": "250.00", "sender_before": "8000.00", "receiver_before": "0"}


def try_check(day, **fields):
    data = {"csrf_token": csrf(day.client, "/try"), **(fields or EMPTYING)}
    return day.client.post("/try", data=data)


def reference_slice(day):
    """(type, label, probability, step) of each stored transaction's latest nb-v3 prediction, steps 1-250."""
    return sql(day.db, "SELECT tt.type_name, f.is_fraud, p.fraud_probability, t.step "
                       "FROM predictions_log p JOIN transactions t ON t.transaction_id = p.transaction_id "
                       "JOIN transaction_types tt ON tt.type_id = t.type_id "
                       "JOIN fraud_labels f ON f.transaction_id = t.transaction_id "
                       "WHERE p.model_version = ? AND p.prediction_id IN (SELECT MAX(prediction_id) FROM "
                       "predictions_log WHERE transaction_id IS NOT NULL GROUP BY transaction_id) "
                       "AND t.step BETWEEN 1 AND 250", (VERSION,))


# ------------------------------------------------------------------ the data the day starts from

def test_the_replay_scored_exactly_the_steps_one_to_twenty_four(day):
    rows = day.predictions()
    steps = {s for (s,) in sql(day.db, "SELECT DISTINCT t.step FROM predictions_log p JOIN transactions t "
                                       "ON t.transaction_id = p.transaction_id")}
    assert steps == set(range(1, 25))
    in_range = sql(day.db, "SELECT COUNT(*) FROM transactions WHERE step <= 24")[0][0]
    assert len(rows) == in_range > 100
    assert all(r[1] is not None and r[2] == VERSION and r[6] is None for r in rows)


def test_no_row_above_step_250_exists_anywhere(day):
    assert sql(day.db, "SELECT MAX(step), MIN(step) FROM transactions")[0][0] <= 250


def test_every_logged_alert_has_prefixed_reasons(day):
    for row in day.predictions():
        reasons = json.loads(row[5])
        assert all(r.startswith(("Rule: ", "Model: ")) for r in reasons), reasons
        assert bool(reasons) or row[4] == "NOT_FRAUD"           # every alert explains itself


# ------------------------------------------------------------------ the queue

def test_queue_lists_every_fraud_verdict_best_first(day):
    html = text(day.client, "/queue")
    expected = [r for r in day.predictions() if r[4] == "FRAUD"]
    assert expected, "the demo day must contain alerts"
    ids = alert_ids(html)
    assert set(ids) == {r[0] for r in expected} and open_count(html) == len(expected)
    probabilities = alert_percents(html)
    assert probabilities == sorted(probabilities, reverse=True)
    assert all(p >= 90.0 for p in probabilities)           # the model's saved threshold is 0.9


def test_queue_reasons_are_shown_with_their_prefix(day):
    html = text(day.client, "/queue")
    reasons = re.findall(r"<li>([^<]*)</li>", html)
    assert reasons and all(r.startswith(("Rule: ", "Model: ")) for r in reasons)
    assert any(r.startswith("Rule: ") for r in reasons) and any(r.startswith("Model: ") for r in reasons)


def test_queue_shows_no_label_and_no_decided_alert(day):
    html = text(day.client, "/queue")
    assert "is_fraud" not in html and "fraud_labels" not in html
    first = alert_ids(html)[0]
    assert decide(day.client, first).status_code == 302
    assert first not in alert_ids(text(day.client, "/queue"))


# ------------------------------------------------------------------ a decision through the console

def test_a_decision_is_saved_by_the_api_and_the_queue_shrinks_by_one(day):
    html = text(day.client, "/queue")
    before, first = open_count(html), alert_ids(html)[0]
    response = decide(day.client, first, "fraud")
    assert response.status_code == 302 and response.headers["Location"].endswith(f"/queue?version={VERSION}")
    after = text(day.client, "/queue")
    assert open_count(after) == before - 1 and "Decision saved." in after
    row = sql(day.db, "SELECT analyst_decision, reviewed_at FROM predictions_log WHERE prediction_id = ?", (first,))[0]
    assert row[0] == "fraud" and row[1]


@pytest.mark.parametrize("decision", ["fraud", "legitimate"])
def test_both_decisions_are_stored_exactly(day, decision):
    first = alert_ids(text(day.client, "/queue"))[0]
    decide(day.client, first, decision)
    assert sql(day.db, "SELECT analyst_decision FROM predictions_log WHERE prediction_id = ?",
               (first,)) == [(decision,)]


def test_the_same_alert_cannot_be_decided_twice(day):
    first = alert_ids(text(day.client, "/queue"))[0]
    tok = csrf(day.client)
    assert decide(day.client, first, "fraud", tok=tok).status_code == 302
    snapshot = day.predictions()
    for decision in ("fraud", "legitimate"):
        again = decide(day.client, first, decision, tok=tok)
        assert again.status_code == 404
    assert day.predictions() == snapshot


def test_the_api_itself_also_refuses_a_second_decision_with_409(day):
    from shubha.replay_score import make_opener, request_json
    first = alert_ids(text(day.client, "/queue"))[0]
    decide(day.client, first, "legitimate")
    status, body = request_json(make_opener(), "POST", day.api_url + "/decisions", KEY,
                                {"prediction_id": first, "decision": "fraud"})
    assert status == 409 and "Traceback" not in json.dumps(body)
    assert sql(day.db, "SELECT analyst_decision FROM predictions_log WHERE prediction_id = ?",
               (first,)) == [("legitimate",)]


def test_a_decision_without_the_csrf_token_changes_nothing(day):
    first = alert_ids(text(day.client, "/queue"))[0]
    snapshot = day.predictions()
    response = day.client.post(f"/queue/{first}/decision", data={"decision": "fraud", "version": VERSION})
    assert response.status_code == 400 and day.predictions() == snapshot


def test_deciding_every_alert_empties_the_queue(day):
    ids = alert_ids(text(day.client, "/queue"))
    for n, prediction_id in enumerate(ids):
        assert decide(day.client, prediction_id, "fraud" if n % 2 else "legitimate").status_code == 302
    html = text(day.client, "/queue")
    assert "The queue is empty" in html and open_count(html) == 0
    decided = sql(day.db, "SELECT COUNT(*) FROM predictions_log WHERE analyst_decision IS NOT NULL")[0][0]
    assert decided == len(ids)


# ------------------------------------------------------------------ dashboard

def test_dashboard_histogram_counts_every_logged_prediction_once(day):
    html = text(day.client, "/dashboard")
    rows = histogram_rows(html)
    assert len(rows) == 20 and rows[-1][0].endswith("(including 1.00)")
    logged = sql(day.db, "SELECT COUNT(*), COUNT(DISTINCT transaction_id) FROM predictions_log")[0]
    assert logged[0] == logged[1]
    assert sum(c for _, c in rows) == logged[0]
    expected = [0] * 20
    for _, _, p, _ in reference_slice(day):
        expected[min(math.floor(p * 20), 19)] += 1
    assert [c for _, c in rows] == expected


def test_dashboard_fraud_counts_match_the_labels(day):
    html = text(day.client, "/dashboard")
    found = type_rows(html)
    reference = {}
    for kind, label, _, _ in reference_slice(day):
        scored, fraud = reference.get(kind, (0, 0))
        reference[kind] = (scored + 1, fraud + label)
    assert found == reference
    assert sum(f for _, f in found.values()) == sql(
        day.db, "SELECT COUNT(*) FROM fraud_labels f JOIN predictions_log p "
                "ON p.transaction_id = f.transaction_id WHERE f.is_fraud = 1")[0][0]


def test_deciding_alerts_does_not_change_the_dashboard(day):
    before = text(day.client, "/dashboard")
    for prediction_id in alert_ids(text(day.client, "/queue"))[:3]:
        decide(day.client, prediction_id, "fraud")
    after = text(day.client, "/dashboard")

    def without_decision_counts(page):
        """Drop the lead sentence and the workload panel, the only two places that count analyst decisions."""
        page = re.sub(r'<p class="lead">.*?</p>', "", page, flags=re.S)
        page = re.sub(r'<section class="panel">.*?</section>', "", page, count=1, flags=re.S)
        return re.sub(r'value="[^"]+"', "", page)

    assert without_decision_counts(after) == without_decision_counts(before)
    assert "No analyst has decided an alert yet" in before
    assert "Analysts have decided 3 alerts and confirmed 3 of them as fraud" in after


def test_a_transaction_scored_twice_still_counts_once_in_the_histogram(day):
    """The API accepts a second score for the same stored transaction; the page counts its latest prediction only."""
    from shubha.replay_score import request_json
    tid, step, kind, amount, sender, ob, nb, receiver, od, nd = sql(
        day.db, "SELECT t.transaction_id, t.step, tt.type_name, t.amount, s.account_name, t.old_balance_orig, "
                "t.new_balance_orig, r.account_name, t.old_balance_dest, t.new_balance_dest FROM transactions t "
                "JOIN transaction_types tt ON tt.type_id = t.type_id JOIN accounts s ON s.account_id = t.sender_id "
                "JOIN accounts r ON r.account_id = t.receiver_id WHERE t.step = 1 LIMIT 1")[0]
    before = sum(c for _, c in histogram_rows(text(day.client, "/dashboard")))
    body = {"step": step, "type": kind, "amount": amount, "nameOrig": sender, "oldbalanceOrg": ob,
            "newbalanceOrig": nb, "nameDest": receiver, "oldbalanceDest": od, "newbalanceDest": nd,
            "transaction_id": tid}
    status, _ = request_json(__import__("shubha.replay_score", fromlist=["x"]).make_opener(), "POST",
                             day.api_url + "/score", KEY, body)
    assert status == 200
    assert sum(c for _, c in histogram_rows(text(day.client, "/dashboard"))) == before
    assert sql(day.db, "SELECT COUNT(*) FROM predictions_log WHERE transaction_id = ?", (tid,)) == [(2,)]


def test_chart_three_comes_from_the_run_log_not_from_the_database(day):
    html = text(day.client, "/dashboard")
    assert "held-out" in html.lower() or "Held-out" in html
    assert "not recomputed" in html


# ------------------------------------------------------------------ threshold page against the queue

def test_threshold_alerts_at_the_models_threshold_equal_the_queue(day):
    queue_total = open_count(text(day.client, "/queue"))
    alerts, real = threshold_alerts(text(day.client, "/threshold?t=0.9"))
    assert alerts == queue_total and 0 <= real <= alerts


@pytest.mark.parametrize("t", ["0", "0.5", "0.7", "0.9", "0.95", "0.99", "1", "1.0", "0.05"])
def test_threshold_page_counts_match_an_independent_count(day, t):
    html = text(day.client, f"/threshold?t={t}")
    alerts, real = threshold_alerts(html)
    rows = reference_slice(day)
    expected = [(p, label) for _, label, p, _ in rows if p >= float(t)]
    assert (alerts, real) == (len(expected), sum(label for _, label in expected))


def test_threshold_counts_are_monotone_over_the_grid(day):
    counts = [threshold_alerts(text(day.client, f"/threshold?t={t / 20:g}"))[0] for t in range(0, 21)]
    assert counts == sorted(counts, reverse=True)


def test_deciding_does_not_change_the_threshold_page(day):
    before = text(day.client, "/threshold?t=0.9")
    for prediction_id in alert_ids(text(day.client, "/queue"))[:2]:
        decide(day.client, prediction_id, "legitimate")
    assert text(day.client, "/threshold?t=0.9") == before


def test_threshold_counts_only_the_scored_rows_not_all_two_thousand(day):
    html = text(day.client, "/threshold?t=0.5")
    rows = int(re.search(r"Counts come from (\d+) scored", html).group(1))
    assert rows == len(day.predictions()) < 2000


# ------------------------------------------------------------------ Try the AI

def test_a_try_check_logs_a_row_without_a_transaction_link(day):
    before = len(day.predictions())
    response = try_check(day)
    assert response.status_code == 302
    rows = day.predictions()
    assert len(rows) == before + 1
    last = rows[-1]
    assert last[1] is None and last[2] == VERSION and last[4] == "FRAUD" and last[6] is None


def test_a_try_check_never_reaches_the_queue_or_the_threshold_or_the_dashboard(day):
    pages = {p: text(day.client, p) for p in ("/queue", "/threshold?t=0.9", "/dashboard")}
    for fields in (EMPTYING, NORMAL, EMPTYING):
        assert try_check(day, **fields).status_code == 302
    def strip(h):
        return re.sub(r'(name="csrf_token" )?value="[^"]+"', "", h)
    for path, before in pages.items():
        assert strip(text(day.client, path)) == strip(before), path
    assert sql(day.db, "SELECT COUNT(*) FROM predictions_log WHERE transaction_id IS NULL") == [(3,)]


def test_a_try_check_result_page_shows_the_verdict_and_prefixed_reasons(day):
    try_check(day)
    html = text(day.client, "/try")
    assert "Flagged as possible fraud (FRAUD)" in html and "A screening rule fired:" in html
    assert "The model noticed:" in html and VERSION in html


def test_a_try_check_with_a_normal_payment_is_not_fraud(day):
    try_check(day, **NORMAL)
    assert "Not flagged (NOT_FRAUD)" in text(day.client, "/try")
    assert sql(day.db, "SELECT verdict FROM predictions_log ORDER BY prediction_id DESC LIMIT 1") == [("NOT_FRAUD",)]


def test_a_try_check_is_shown_once_then_gone(day):
    try_check(day)
    assert "result-title" in text(day.client, "/try")
    assert "result-title" not in text(day.client, "/try")


def test_try_checks_are_not_counted_as_open_alerts_even_with_the_newest_version(day):
    """A typed FRAUD row has the highest prediction_id, so the pages pick its version: it must stay invisible."""
    queue = open_count(text(day.client, "/queue"))
    try_check(day)
    assert open_count(text(day.client, "/queue")) == queue
    assert all(f"#{r[0]}," not in text(day.client, "/queue") for r in day.predictions() if r[1] is None)


# ------------------------------------------------------------------ the other pages

def test_statistics_page_renders_from_the_shipped_file(day):
    html = text(day.client, "/statistics")
    assert "has not been generated yet" not in html and "6,362,620" in html
    assert "Cohen" in html and "Wilson" in html


def test_about_page(day):
    html = text(day.client, "/about")
    assert "About Shubha" in html and "Naive Bayes" in html


def test_every_page_has_the_navigation_with_the_current_page_marked(day):
    for path in PAGES:
        html = text(day.client, path)
        assert html.count('aria-current="page"') == 1, path
        for link in ("/queue", "/dashboard", "/threshold", "/statistics", "/try", "/about"):
            assert f'href="{link}"' in html, (path, link)


# ------------------------------------------------------------------ logout ends everything

def test_logout_then_every_page_redirects_to_login(day):
    tok = csrf(day.client)
    assert day.client.post("/logout", data={"csrf_token": tok}).status_code == 302
    for path in ("/", *PAGES, "/threshold?t=0.5", "/queue?version=nb-v3", "/dashboard?version=nb-v3"):
        response = day.client.get(path)
        assert response.status_code == 302 and response.headers["Location"].endswith("/login"), path


def test_logout_then_posts_are_refused_and_change_nothing(day):
    first = alert_ids(text(day.client, "/queue"))[0]
    tok = csrf(day.client)
    day.client.post("/logout", data={"csrf_token": tok})
    snapshot = day.predictions()
    for path, data in ((f"/queue/{first}/decision", {"decision": "fraud", "version": VERSION, "csrf_token": tok}),
                       ("/try", {"csrf_token": tok, **EMPTYING})):
        response = day.client.post(path, data=data)
        assert response.status_code == 302 and response.headers["Location"].endswith("/login")
    assert day.predictions() == snapshot


def test_a_logout_without_a_token_keeps_the_session(day):
    assert day.client.post("/logout", data={}).status_code == 302
    assert text(day.client, "/queue")


def test_the_whole_day_in_one_go(day):
    """The brief's story in order, with the numbers that must hold between the steps."""
    queue = text(day.client, "/queue")
    alerts, first = open_count(queue), alert_ids(queue)[0]
    assert alerts == threshold_alerts(text(day.client, "/threshold?t=0.9"))[0] > 0
    hist_before = histogram_rows(text(day.client, "/dashboard"))
    assert decide(day.client, first, "fraud").status_code == 302
    assert decide(day.client, first, "fraud").status_code == 404
    assert open_count(text(day.client, "/queue")) == alerts - 1
    assert try_check(day).status_code == 302
    assert open_count(text(day.client, "/queue")) == alerts - 1
    assert histogram_rows(text(day.client, "/dashboard")) == hist_before
    assert threshold_alerts(text(day.client, "/threshold?t=0.9"))[0] == alerts
    assert "Cohen" in text(day.client, "/statistics") and "About Shubha" in text(day.client, "/about")
    day.client.post("/logout", data={"csrf_token": csrf(day.client)})
    assert all(day.client.get(p).status_code == 302 for p in PAGES)
