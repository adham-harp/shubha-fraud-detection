"""Scenario 6: concurrency where state is written. Several threads save the same decision, several threads call
/score, and console pages are read while predictions are written. Threads are joined with a timeout and every
result is collected, so a failure shows the numbers; nothing sleeps for long."""
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest

from shubha.replay_score import make_opener, request_json
from tests.test_scenarios_final_helpers import (  # noqa: F401
    KEY,
    VERSION,
    alert_ids,
    csrf,
    day,
    login,
    make_console,
    open_count,
    scored_template,
    sql,
    text,
)

THREADS = 12
PAYMENT = {"step": 1, "type": "PAYMENT", "amount": 100.0, "nameOrig": "CNEW1", "oldbalanceOrg": 500.0,
           "newbalanceOrig": 400.0, "nameDest": "MNEW1", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
EMPTYING = {"step": 1, "type": "TRANSFER", "amount": 900.0, "nameOrig": "CNEW2", "oldbalanceOrg": 900.0,
            "newbalanceOrig": 0.0, "nameDest": "DNEW2", "oldbalanceDest": 0.0, "newbalanceDest": 900.0}


def api_call(url, path, body):
    return request_json(make_opener(), "POST", url + path, KEY, body)


def run_parallel(function, items, workers=THREADS):
    """Start every call at the same moment (a barrier) and return the results in input order."""
    items = list(items)
    barrier = threading.Barrier(len(items)) if len(items) <= workers else None

    def wrapped(item):
        if barrier is not None:
            barrier.wait(10)
        return function(item)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(wrapped, items, timeout=60))


def decisions_column(db):
    return {r[0]: r[1] for r in sql(db, "SELECT prediction_id, analyst_decision FROM predictions_log")}


# ------------------------------------------------------------------ the same decision from many threads

@pytest.mark.parametrize("round_number", range(3))
def test_many_threads_deciding_the_same_prediction_give_exactly_one_success(day, round_number):
    target = alert_ids(text(day.client, "/queue"))[round_number]
    choices = ["fraud" if n % 2 else "legitimate" for n in range(THREADS)]
    results = run_parallel(lambda c: api_call(day.api_url, "/decisions", {"prediction_id": target, "decision": c}),
                           choices)
    codes = Counter(status for status, _ in results)
    assert codes == {200: 1, 409: THREADS - 1}, codes
    winner = next(choices[i] for i, (status, _) in enumerate(results) if status == 200)
    assert decisions_column(day.db)[target] == winner
    for status, body in results:
        assert "Traceback" not in json.dumps(body)
    reviewed = sql(day.db, "SELECT reviewed_at FROM predictions_log WHERE prediction_id = ?", (target,))[0][0]
    assert reviewed


def test_the_stored_decision_is_the_one_the_winning_response_reported(day):
    target = alert_ids(text(day.client, "/queue"))[0]
    results = run_parallel(lambda c: api_call(day.api_url, "/decisions", {"prediction_id": target, "decision": c}),
                           ["fraud", "legitimate"] * 6)
    winners = [body for status, body in results if status == 200]
    assert len(winners) == 1
    assert decisions_column(day.db)[target] == winners[0]["decision"]
    assert sql(day.db, "SELECT reviewed_at FROM predictions_log WHERE prediction_id = ?", (target,))[0][0] \
        == winners[0]["reviewed_at"]


def test_other_predictions_are_untouched_by_the_race(day):
    ids = alert_ids(text(day.client, "/queue"))
    target = ids[0]
    before = decisions_column(day.db)
    run_parallel(lambda c: api_call(day.api_url, "/decisions", {"prediction_id": target, "decision": c}),
                 ["fraud"] * THREADS)
    after = decisions_column(day.db)
    assert {k: v for k, v in after.items() if k != target} == {k: v for k, v in before.items() if k != target}


def test_different_predictions_decided_at_once_are_all_saved(day):
    ids = alert_ids(text(day.client, "/queue"))
    results = run_parallel(lambda i: api_call(day.api_url, "/decisions", {"prediction_id": i, "decision": "fraud"}),
                           ids)
    assert [status for status, _ in results] == [200] * len(ids)
    assert sum(1 for v in decisions_column(day.db).values() if v == "fraud") == len(ids)


# ------------------------------------------------------------------ several analysts at the console

def test_several_analysts_clicking_the_same_alert_save_it_once(day):
    clients = []
    for _ in range(6):
        c = make_console(day.db, day.api_url).test_client()
        login(c)
        clients.append(c)
    target = alert_ids(text(clients[0], "/queue"))[0]
    tokens = [csrf(c) for c in clients]

    def click(index):
        client = clients[index]
        response = client.post(f"/queue/{target}/decision",
                               data={"decision": "fraud" if index % 2 else "legitimate", "version": VERSION,
                                     "csrf_token": tokens[index]})
        return response.status_code

    codes = run_parallel(click, range(len(clients)), workers=len(clients))
    assert set(codes) <= {302, 404}
    flashed = Counter()
    for client in clients:
        page = client.get("/queue").get_data(as_text=True)
        for sentence in ("Decision saved.", "Someone else already decided this alert.",
                         "This alert is not in the queue any more."):
            flashed[sentence] += sentence in page
    # a 302 reached the API (saved, or 409 if it lost the race); a 404 page was shown before any API call
    assert flashed["Decision saved."] == 1 and flashed["This alert is not in the queue any more."] == 0
    assert codes.count(302) == flashed["Decision saved."] + flashed["Someone else already decided this alert."]
    assert codes.count(404) + codes.count(302) == len(clients)
    saved = decisions_column(day.db)
    assert saved[target] in ("fraud", "legitimate") and sum(v is not None for v in saved.values()) == 1


def test_a_double_submit_from_one_session_saves_once(day):
    target = alert_ids(text(day.client, "/queue"))[0]
    tok = csrf(day.client)
    codes = run_parallel(lambda _: day.client.post(f"/queue/{target}/decision", data={
        "decision": "fraud", "version": VERSION, "csrf_token": tok}).status_code, range(4), workers=4)
    assert set(codes) <= {302, 404}
    assert sum(v is not None for v in decisions_column(day.db).values()) == 1


# ------------------------------------------------------------------ /score from many threads

def test_many_threads_calling_score_log_one_row_each_with_distinct_ids(day):
    before = len(day.predictions())
    bodies = [{**(EMPTYING if n % 2 else PAYMENT), "nameOrig": f"CT{n}"} for n in range(THREADS * 2)]
    results = run_parallel(lambda b: api_call(day.api_url, "/score", b), bodies, workers=THREADS)
    assert [status for status, _ in results] == [200] * len(bodies)
    ids = [body["prediction_id"] for _, body in results]
    assert len(set(ids)) == len(ids)
    rows = day.predictions()
    assert len(rows) == before + len(bodies)
    for (status, body), request_body in zip(results, bodies):
        row = next(r for r in rows if r[0] == body["prediction_id"])
        assert row[4] == body["verdict"] and row[1] is None and abs(row[3] - body["probability"]) < 1e-12


def test_the_same_input_scored_concurrently_gives_the_same_answer(day):
    results = run_parallel(lambda _: api_call(day.api_url, "/score", EMPTYING), range(THREADS))
    answers = {(body["probability"], body["verdict"], tuple(body["reasons"])) for _, body in results}
    assert len(answers) == 1


def test_concurrent_scores_of_one_stored_transaction_all_log_but_the_page_counts_it_once(day):
    from tests.test_scenarios_final_helpers import histogram_rows
    tid, step, kind, amount, sender, ob, nb, receiver, od, nd = sql(
        day.db, "SELECT t.transaction_id, t.step, tt.type_name, t.amount, s.account_name, t.old_balance_orig, "
                "t.new_balance_orig, r.account_name, t.old_balance_dest, t.new_balance_dest FROM transactions t "
                "JOIN transaction_types tt ON tt.type_id = t.type_id JOIN accounts s ON s.account_id = t.sender_id "
                "JOIN accounts r ON r.account_id = t.receiver_id WHERE t.step = 2 LIMIT 1")[0]
    body = {"step": step, "type": kind, "amount": amount, "nameOrig": sender, "oldbalanceOrg": ob,
            "newbalanceOrig": nb, "nameDest": receiver, "oldbalanceDest": od, "newbalanceDest": nd,
            "transaction_id": tid}
    before = sum(c for _, c in histogram_rows(text(day.client, "/dashboard")))
    results = run_parallel(lambda _: api_call(day.api_url, "/score", body), range(8), workers=8)
    assert [s for s, _ in results] == [200] * 8
    assert sql(day.db, "SELECT COUNT(*) FROM predictions_log WHERE transaction_id = ?", (tid,)) == [(9,)]
    assert sum(c for _, c in histogram_rows(text(day.client, "/dashboard"))) == before


def test_concurrent_bad_requests_write_nothing(day):
    before = len(day.predictions())
    bad = [{**PAYMENT, "amount": "x"}, {**PAYMENT, "type": "NOPE"}, {**PAYMENT, "step": 0},
           {}, {**PAYMENT, "transaction_id": 10**9}]
    results = run_parallel(lambda b: api_call(day.api_url, "/score", b), bad * 3, workers=10)
    assert all(status in (400, 404) for status, _ in results)
    assert len(day.predictions()) == before


# ------------------------------------------------------------------ reads while writing

def test_dashboard_queue_and_threshold_reads_never_lock_the_api_out(day):
    """Writers POST /score and /decisions while readers load the console pages with the read-only connection."""
    stop = threading.Event()
    problems, reads = [], []
    ids = alert_ids(text(day.client, "/queue"))

    def reader(path):
        client = make_console(day.db, day.api_url).test_client()
        login(client)
        while not stop.is_set():
            response = client.get(path)
            reads.append(response.status_code)
            if response.status_code != 200:
                problems.append((path, response.status_code))
                return

    readers = [threading.Thread(target=reader, args=(p,), daemon=True)
               for p in ("/dashboard", "/queue", "/threshold?t=0.9", "/dashboard", "/queue")]
    for t in readers:
        t.start()
    try:
        scores = run_parallel(lambda n: api_call(day.api_url, "/score", {**PAYMENT, "nameOrig": f"CW{n}"}),
                              range(24), workers=4)
        decisions = run_parallel(
            lambda i: api_call(day.api_url, "/decisions", {"prediction_id": i, "decision": "fraud"}),
            ids, workers=4)
    finally:
        stop.set()
        for t in readers:
            t.join(10)
    assert not problems, problems
    assert len(reads) >= 5
    assert [status for status, _ in scores] == [200] * 24
    assert [status for status, _ in decisions] == [200] * len(ids)


def test_a_short_read_lock_makes_a_write_wait_not_fail(day):
    """An open read transaction (what one page view holds) blocks the commit of a write only until it ends."""
    import sqlite3
    reader = sqlite3.connect(f"file:{day.db}?mode=ro", uri=True, check_same_thread=False)
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM predictions_log").fetchone()
    timer = threading.Timer(0.4, reader.rollback)
    timer.start()
    try:
        status, body = api_call(day.api_url, "/score", PAYMENT)
    finally:
        timer.join(5)
        reader.close()
    assert status == 200 and body["prediction_id"] > 0


def test_pages_read_during_a_write_burst_show_a_consistent_count(day):
    """Each page view sees a whole number of rows: the queue count never exceeds what the table can hold."""
    counts = []
    stop = threading.Event()

    def watch():
        client = make_console(day.db, day.api_url).test_client()
        login(client)
        while not stop.is_set():
            counts.append(open_count(client.get("/queue").get_data(as_text=True)))

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    start = open_count(text(day.client, "/queue"))
    try:
        run_parallel(lambda n: api_call(day.api_url, "/score", {**EMPTYING, "nameOrig": f"CZ{n}"}),
                     range(16), workers=4)
    finally:
        stop.set()
        watcher.join(10)
    assert counts and all(c == start for c in counts)      # typed checks never enter the queue
    assert open_count(text(day.client, "/queue")) == start


def test_the_console_pages_serve_many_clients_at_once(day):
    def visit(index):
        client = make_console(day.db, day.api_url).test_client()
        login(client)
        return [client.get(p).status_code for p in
                 ("/queue", "/dashboard", "/threshold", "/statistics", "/try", "/about")]

    results = run_parallel(visit, range(8), workers=8)
    assert all(codes == [200] * 6 for codes in results)
