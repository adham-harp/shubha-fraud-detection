"""Scenario 1: an analyst day through the REAL API (real model, real replay_score), reading every page.

After each step (start, decisions, a re-score, a second model version) every number on every page must agree with
every other page: Overview figures, /live.json, the Performance funnel and tables, the sidebar sparkline, the queue
count, the decisions collected and the offline export.
"""
import csv
import io
import json
import re
from contextlib import redirect_stdout

import pytest

from shubha import export_decisions
from shubha.console import metrics
from tests.test_scenarios_product_helpers import (
    KEY,
    VERSION,
    Served,
    api_with_version,
    body,
    build_scored_database,
    check_agreement,
    copy_db,
    csrf,
    fresh_cache,
    live,
    login,
    make_console,
    overview_figures,
    queue_ids,
    quiet_replay,
    real_api,
    snapshot,
    sql,
)


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    """The 3 second cache has its own tests elsewhere; here every test must see its own writes at once."""
    yield from fresh_cache(monkeypatch)



@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """4,000 invented rows, steps 1-40 scored by the real model through the real API (copy it, never use it)."""
    return build_scored_database(tmp_path_factory.mktemp("product_day"), rows=4000, seed=11, last=40)


class Day:
    def __init__(self, db, api, client, runs):
        self.db, self.api, self.client, self.runs = db, api, client, runs

    def replay(self, version, steps):
        """Score steps with a second model version (a copy of nb_v3 under another name) through a second real API."""
        with Served(api_with_version(self.db, self.runs.parent, version)) as other:
            return quiet_replay(["--db", str(self.db), "--api-url", other.url, "--model-version", version,
                                 "--steps", steps])

    def decide(self, prediction_id, decision="fraud", version=VERSION, token=None, sort=None):
        data = {"decision": decision, "version": version, "csrf_token": token or csrf(self.client)}
        if sort:
            data["sort"] = sort
        return self.client.post(f"/queue/{prediction_id}/decision", data=data)

    def open_alerts(self):
        return queue_ids(body(self.client, f"/queue?version={VERSION}"))

    def snap(self, version=VERSION):
        return snapshot(self.client, version)

    def score_again(self, transaction_id, version=None):
        """POST /score for a stored transaction (same fields as the row) through the real API."""
        from shubha.replay_score import make_opener, request_json
        row = sql(self.db, "SELECT t.step, tt.type_name, t.amount, s.account_name, t.old_balance_orig, "
                           "t.new_balance_orig, r.account_name, t.old_balance_dest, t.new_balance_dest "
                           "FROM transactions t JOIN transaction_types tt ON tt.type_id = t.type_id "
                           "JOIN accounts s ON s.account_id = t.sender_id JOIN accounts r ON r.account_id = t.receiver_id "  # noqa: E501
                           "WHERE t.transaction_id = ?", (transaction_id,))[0]
        keys = ("step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
                "oldbalanceDest", "newbalanceDest")
        payload = dict(zip(keys, row), transaction_id=transaction_id)
        status, answer = request_json(make_opener(), "POST", self.api + "/score", KEY, payload)
        assert status == 200, answer
        return answer["prediction_id"]


@pytest.fixture
def day(template, tmp_path):
    db = copy_db(template, tmp_path, "day.db")
    runs = tmp_path / "runs.jsonl"
    from tests.test_dashboard import GOOD_RUNS
    runs.write_text(GOOD_RUNS + "\n", encoding="utf-8")
    with Served(real_api(db)) as api:
        app = make_console(db, api.url, runs_log=runs)
        client = app.test_client()
        login(client)
        yield Day(db, api.url, client, runs)


# ------------------------------------------------------------------ the start of the day

def test_the_demo_day_has_enough_alerts_to_work_with(day):
    scored, alerts, decided = check_agreement(day.snap())
    assert scored > 300 and alerts >= 8 and decided == 0


def test_every_page_agrees_with_the_database_before_any_decision(day):
    scored, alerts, decided = check_agreement(day.snap())
    rows = sql(day.db, "SELECT COUNT(*), SUM(verdict = 'FRAUD') FROM predictions_log WHERE model_version = ? "
                       "AND transaction_id IS NOT NULL", (VERSION,))[0]
    assert (scored, alerts) == rows


def test_the_sparkline_counts_the_alerts_among_the_last_sixty_predictions(day):
    last = sql(day.db, "SELECT verdict FROM predictions_log WHERE model_version = ? ORDER BY prediction_id DESC "
                       "LIMIT 60", (VERSION,))
    snap = day.snap()
    assert snap["spark"]["overview"][:2] == (60, sum(1 for (v,) in last if v == "FRAUD"))


def test_the_pulse_strip_shows_the_latest_transactions_in_scoring_order(day):
    data = live(day.client)
    ids = [item["id"] for item in data["recent"]]
    assert ids == sorted(ids) and data["latest_id"] == ids[-1]
    steps = [item["step"] for item in data["recent"]]
    assert steps == sorted(steps), "replay_score scores in step order, so the strip is in step order"
    html = body(day.client, "/overview")
    assert f"Step {steps[0]}" in html and f"Step {steps[-1]}" in html


def test_the_queue_cards_equal_the_case_files(day):
    queue = body(day.client, f"/queue?version={VERSION}")
    percents = re.findall(r'class="prob">([^<]+)%</span>', queue)
    ids = queue_ids(queue)
    assert len(percents) == len(ids) >= 8
    for prediction_id, percent in zip(ids[:6], percents[:6]):
        case = body(day.client, f"/alerts/{prediction_id}?version={VERSION}")
        assert f"scored {percent}% likely" in case and f"<dd>{percent}%</dd>" in case
        assert f"Case file: alert #{prediction_id}" in case


def test_the_case_file_amount_and_names_equal_the_database(day):
    prediction_id = queue_ids(body(day.client, "/queue"))[0]
    row = sql(day.db, "SELECT t.amount, s.account_name, r.account_name, t.step FROM predictions_log p "
                      "JOIN transactions t ON t.transaction_id = p.transaction_id "
                      "JOIN accounts s ON s.account_id = t.sender_id JOIN accounts r ON r.account_id = t.receiver_id "
                      "WHERE p.prediction_id = ?", (prediction_id,))[0]
    case = body(day.client, f"/alerts/{prediction_id}")
    assert f"{row[0]:,.2f}" in case and row[1] in case and row[2] in case and f"<dt>Step</dt><dd>{row[3]}</dd>" in case


# ------------------------------------------------------------------ decisions

def test_a_decision_moves_every_number_by_exactly_one(day):
    before = check_agreement(day.snap())
    first = day.open_alerts()[0]
    assert day.decide(first, "fraud").status_code == 302
    snap = day.snap()
    after = check_agreement(snap)
    assert after == (before[0], before[1], before[2] + 1)
    assert snap["overview"]["fraud"] == 1 and snap["overview"]["legitimate"] == 0
    assert snap["funnel"]["fraud"] == 1 and first not in snap["queue_ids"]


def test_three_decisions_in_both_directions_keep_the_pages_in_step(day):
    ids = day.open_alerts()
    for prediction_id, decision in zip(ids[:3], ("fraud", "legitimate", "fraud")):
        assert day.decide(prediction_id, decision).status_code == 302
        check_agreement(day.snap())
    snap = day.snap()
    assert (snap["overview"]["fraud"], snap["overview"]["legitimate"], snap["overview"]["decided"]) == (2, 1, 3)
    assert snap["queue_total"] == snap["overview"]["alerts"] - 3
    stored = sql(day.db, "SELECT analyst_decision, COUNT(*) FROM predictions_log WHERE analyst_decision IS NOT NULL "
                         "GROUP BY analyst_decision ORDER BY 1")
    assert stored == [("fraud", 2), ("legitimate", 1)]


def test_the_cache_does_not_hide_a_decision_made_in_the_console(day, monkeypatch):
    from shubha.console import overview
    monkeypatch.setattr(overview, "CACHE_SECONDS", 60.0)          # a long cache: only clear_cache() can show it
    overview.clear_cache()
    before = overview_figures(body(day.client, "/overview"))
    first = day.open_alerts()[0]
    day.decide(first, "legitimate")
    after = overview_figures(body(day.client, "/overview"))
    assert after["decided"] == before["decided"] + 1 and after["legitimate"] == 1
    assert live(day.client)["decided"] == after["decided"]


def test_a_decided_alert_has_no_case_file_and_cannot_be_decided_again(day):
    first = day.open_alerts()[0]
    token = csrf(day.client)
    day.decide(first, "fraud", token=token)
    assert day.client.get(f"/alerts/{first}").status_code == 404
    assert day.decide(first, "legitimate", token=token).status_code == 404
    assert sql(day.db, "SELECT analyst_decision FROM predictions_log WHERE prediction_id = ?", (first,)) == [("fraud",)]


def test_a_double_submit_saves_one_decision_and_counts_it_once(day):
    first = day.open_alerts()[0]
    token = csrf(day.client)
    answers = [day.decide(first, "fraud", token=token).status_code for _ in range(3)]
    assert answers == [302, 404, 404]
    snap = day.snap()
    check_agreement(snap)
    assert snap["overview"]["decided"] == 1


def test_deciding_every_alert_empties_the_queue_and_leaves_consistent_pages(day):
    for prediction_id in day.open_alerts():
        assert day.decide(prediction_id, "legitimate").status_code == 302
    while day.open_alerts():                     # the queue shows 50 at most
        for prediction_id in day.open_alerts():
            day.decide(prediction_id, "fraud")
    snap = day.snap()
    scored, alerts, decided = check_agreement(snap)
    assert alerts == decided and snap["queue_total"] == 0
    assert "The queue is empty." in body(day.client, "/queue")


def test_the_redirect_after_a_decision_keeps_the_sort_and_the_version(day):
    first = day.open_alerts()[0]
    response = day.decide(first, "fraud", sort="new")
    assert response.headers["Location"].endswith(f"/queue?version={VERSION}&sort=new")
    html = body(day.client, response.headers["Location"])
    assert "Decision saved." in html and "newest first" in html


def test_the_newest_first_order_is_descending_prediction_id(day):
    ids = queue_ids(body(day.client, f"/queue?version={VERSION}&sort=new"))
    assert ids == sorted(ids, reverse=True) and set(ids) == set(day.open_alerts())


# ------------------------------------------------------------------ a re-score

def test_a_rescored_transaction_is_counted_once_everywhere(day):
    snap = day.snap()
    scored, alerts, _ = check_agreement(snap)
    first = day.open_alerts()[0]
    tid = sql(day.db, "SELECT transaction_id FROM predictions_log WHERE prediction_id = ?", (first,))[0][0]
    new = day.score_again(tid)
    assert new > first
    snap = day.snap()
    assert check_agreement(snap) == (scored, alerts, 0)
    assert snap["live"]["latest_id"] == new, "the strip's newest bar is the re-score"
    assert first not in snap["queue_ids"] and new in snap["queue_ids"]
    assert [item["tx"] for item in snap["live"]["recent"]].count(tid) == 1


def test_the_old_alert_of_a_rescored_transaction_has_no_case_file_but_the_new_one_has(day):
    first = day.open_alerts()[0]
    tid = sql(day.db, "SELECT transaction_id FROM predictions_log WHERE prediction_id = ?", (first,))[0][0]
    new = day.score_again(tid)
    assert day.client.get(f"/alerts/{first}").status_code == 404
    assert day.client.get(f"/alerts/{new}").status_code == 200
    assert day.decide(first, "fraud").status_code == 404
    assert day.decide(new, "fraud").status_code == 302


def test_rescoring_a_decided_alert_brings_it_back_to_the_queue_and_every_page_agrees(day):
    first = day.open_alerts()[0]
    tid = sql(day.db, "SELECT transaction_id FROM predictions_log WHERE prediction_id = ?", (first,))[0][0]
    day.decide(first, "fraud")
    assert check_agreement(day.snap())[2] == 1
    new = day.score_again(tid)
    snap = day.snap()
    assert check_agreement(snap)[2] == 0, "only the latest prediction of a transaction counts"
    assert snap["overview"]["fraud"] == 0 and new in snap["queue_ids"]
    assert sql(day.db, "SELECT analyst_decision FROM predictions_log WHERE prediction_id = ?", (first,)) == [("fraud",)]


def test_rescoring_a_quiet_transaction_adds_a_bar_but_no_count(day):
    tid = sql(day.db, "SELECT transaction_id FROM predictions_log WHERE verdict = 'NOT_FRAUD' AND model_version = ? "
                      "ORDER BY prediction_id DESC LIMIT 1", (VERSION,))[0][0]
    before = check_agreement(day.snap())
    day.score_again(tid)
    snap = day.snap()
    assert check_agreement(snap) == before
    assert sql(day.db, "SELECT COUNT(*) FROM predictions_log WHERE transaction_id = ?", (tid,)) == [(2,)]


def test_a_typed_prediction_from_the_try_page_changes_no_number(day):
    from shubha.replay_score import make_opener, request_json
    before = check_agreement(day.snap())
    status, _ = request_json(make_opener(), "POST", day.api + "/score", KEY, {
        "step": 1, "type": "TRANSFER", "amount": 25000, "nameOrig": "Ctyped", "oldbalanceOrg": 25000,
        "newbalanceOrig": 0, "nameDest": "Dtyped", "oldbalanceDest": 0, "newbalanceDest": 25000})
    assert status == 200
    assert check_agreement(day.snap()) == before


# ------------------------------------------------------------------ two model versions, interleaved

def test_two_versions_interleaved_each_have_their_own_consistent_numbers(day):
    scored1, alerts1, _ = check_agreement(day.snap(VERSION))
    assert day.replay("nb-v4", "10-20") == 0
    v4 = day.snap("nb-v4")
    scored4, alerts4, _ = check_agreement(v4)
    assert scored4 == sql(day.db, "SELECT COUNT(*) FROM predictions_log WHERE model_version = 'nb-v4'")[0][0]
    assert check_agreement(day.snap(VERSION)) == (scored1, alerts1, 0), "the other version did not move"
    default = overview_figures(body(day.client, "/overview"))
    assert default["scored"] == scored4, "the newest version is the default"
    # a decision on one version leaves the other alone
    first = queue_ids(body(day.client, "/queue?version=nb-v4"))[0]
    assert day.decide(first, "fraud", version="nb-v4").status_code == 302
    assert check_agreement(day.snap("nb-v4"))[2] == 1
    assert check_agreement(day.snap(VERSION))[2] == 0


def test_a_decision_with_the_wrong_version_is_a_404_and_changes_nothing(day):
    first = day.open_alerts()[0]
    assert day.decide(first, "fraud", version="nb-v9").status_code == 404
    assert day.snap()["overview"]["decided"] == 0


def test_the_same_transaction_scored_by_two_versions_is_one_bar_in_each(day):
    assert day.replay("nb-v4", "1-5") == 0
    for version in (VERSION, "nb-v4"):
        recent = live(day.client, f"?version={version}")["recent"]
        txs = [item["tx"] for item in recent]
        assert len(txs) == len(set(txs))


# ------------------------------------------------------------------ the export agrees with the Overview

def run_export(day, tmp_path, version=VERSION):
    out = tmp_path / f"export-{version}.csv"
    with redirect_stdout(io.StringIO()):
        code = export_decisions.main(["--db", str(day.db), "--model-version", version, "--out", str(out)])
    assert code == 0
    with open(out, newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


def test_the_export_holds_exactly_the_decisions_the_overview_counts(day, tmp_path):
    ids = day.open_alerts()
    for prediction_id, decision in zip(ids[:5], ("fraud", "fraud", "legitimate", "fraud", "legitimate")):
        day.decide(prediction_id, decision)
    rows = run_export(day, tmp_path)
    figures = overview_figures(body(day.client, "/overview"))
    assert rows[0] == ["transaction_id", "decision"]
    assert len(rows) - 1 == figures["decided"] == 5
    assert sum(1 for r in rows[1:] if r[1] == "fraud") == figures["fraud"] == 3
    assert sum(1 for r in rows[1:] if r[1] == "legitimate") == figures["legitimate"] == 2


def test_the_export_command_on_the_overview_names_the_shown_version(day):
    html = body(day.client, f"/overview?version={VERSION}")
    assert f"--model-version {VERSION} --out decisions-{VERSION}.csv" in html


def test_the_export_of_an_undecided_day_is_only_the_header(day, tmp_path):
    assert run_export(day, tmp_path) == [["transaction_id", "decision"]]


def test_the_export_never_holds_a_step_above_250_and_never_a_label(day, tmp_path):
    day.decide(day.open_alerts()[0], "fraud")
    rows = run_export(day, tmp_path)
    assert all(len(r) == 2 and r[1] in ("fraud", "legitimate") for r in rows[1:])
    steps = sql(day.db, "SELECT MAX(step) FROM transactions")[0][0]
    assert steps <= metrics.CONSOLE_STEPS[1]


def test_rescoring_after_a_decision_the_export_and_the_overview_disagree_by_design_of_the_slice(day, tmp_path):
    """The Overview counts the latest prediction of a transaction; the export keeps the latest DECIDED prediction.
    This test pins the documented difference so a change of either rule is noticed."""
    first = day.open_alerts()[0]
    tid = sql(day.db, "SELECT transaction_id FROM predictions_log WHERE prediction_id = ?", (first,))[0][0]
    day.decide(first, "fraud")
    day.score_again(tid)
    rows = run_export(day, tmp_path)
    assert len(rows) - 1 == 1 and rows[1][0] == str(tid)
    assert overview_figures(body(day.client, "/overview"))["decided"] == 0


# ------------------------------------------------------------------ pages that must not change a number

@pytest.mark.parametrize("path", ["/threshold", "/statistics", "/try", "/about", "/dashboard", "/overview", "/queue"])
def test_looking_at_a_page_changes_nothing_in_the_database(day, path):
    before = sql(day.db, "SELECT prediction_id, analyst_decision, reviewed_at FROM predictions_log ORDER BY 1")
    for _ in range(2):
        day.client.get(path)
    assert sql(day.db, "SELECT prediction_id, analyst_decision, reviewed_at FROM predictions_log ORDER BY 1") == before
    assert sql(day.db, "SELECT COUNT(*) FROM predictions_log")[0][0] == len(before)


def test_no_page_of_the_day_shows_a_label_a_key_or_a_path(day):
    day.decide(day.open_alerts()[0], "fraud")
    first = day.open_alerts()[0]
    for path in ("/overview", "/queue", f"/alerts/{first}", "/dashboard", "/live.json"):
        html = body(day.client, path)
        for forbidden in (KEY, "fraud_labels", "is_fraud", "Traceback", str(day.db), "sqlite", "/tmp/"):
            assert forbidden not in html, (path, forbidden)
    live_text = json.dumps(live(day.client))
    assert "label" not in live_text and "version" not in live_text
