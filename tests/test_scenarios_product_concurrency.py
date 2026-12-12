"""Scenario 4: concurrency where state is written.

A real replay_score run scores through the real API while pollers read /live.json, the Overview, the queue, the
Performance page and case files, and while an analyst thread decides alerts; decisions are also double-submitted
from two sessions at once. No poller may see a 5xx, a number that goes backwards, or a broken answer, and the final
numbers must agree on every page.
"""
import json
import threading
import time

import pytest

from shubha.console import overview
from tests.test_scenarios_product_helpers import (
    VERSION,
    Served,
    body,
    build_unscored,
    check_agreement,
    csrf,
    fresh_cache,
    login,
    make_console,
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

KEYS = {"latest_id", "scored", "alerts", "decided", "recent"}
LAST_STEP = 14


@pytest.fixture(scope="module")
def unscored(tmp_path_factory):
    """A loaded database with no prediction yet (copy it, never use it)."""
    return build_unscored(tmp_path_factory.mktemp("conc"))


class Run:
    """A real API and a console on a private copy of the unscored database."""

    def __init__(self, template, folder):
        import shutil
        self.db = folder / "run.db"
        shutil.copy(template, self.db)
        self.runs = folder / "runs.jsonl"
        self.server = Served(real_api(self.db))

    def __enter__(self):
        self.server.__enter__()
        self.app = make_console(self.db, self.server.url, runs_log=self.runs)
        return self

    def __exit__(self, *exc):
        self.server.__exit__(*exc)

    def client(self):
        client = self.app.test_client()
        login(client)
        return client


def start(target, *args):
    thread = threading.Thread(target=target, args=args, daemon=True)
    thread.start()
    return thread


@pytest.fixture
def run(unscored, tmp_path):
    with Run(unscored, tmp_path) as running:
        yield running


def test_pollers_never_see_an_error_or_a_number_going_backwards_while_a_replay_scores(run):
    stop = threading.Event()
    problems, seen = [], []

    def poller(number):
        client = run.client()
        last = {"scored": 0, "latest_id": 0, "alerts": 0}
        while not stop.is_set():
            for path in ("/live.json", "/overview", "/queue", "/dashboard", "/live.json?after=5"):
                response = client.get(path)
                if response.status_code != 200:
                    problems.append((number, path, response.status_code))
                    continue
                if path.startswith("/live.json"):
                    data = json.loads(response.get_data(as_text=True))
                    if set(data) != KEYS or len(data["recent"]) > 150:
                        problems.append((number, path, "schema"))
                    if path == "/live.json":
                        for key in last:
                            if data[key] < last[key]:
                                problems.append((number, key, last[key], data[key]))
                            last[key] = data[key]
                        if not data["alerts"] <= data["scored"] or data["decided"] > data["alerts"]:
                            problems.append((number, "order", data))
                        seen.append(data["scored"])

    threads = [start(poller, n) for n in range(4)]
    code = quiet_replay(["--db", str(run.db), "--api-url", run.server.url, "--model-version", VERSION,
                         "--steps", f"1-{LAST_STEP}", "--pace", "0.002"])
    time.sleep(0.2)
    stop.set()
    for thread in threads:
        thread.join(20)
    assert code == 0 and problems == []
    assert max(seen) == sql(run.db, "SELECT COUNT(*) FROM predictions_log")[0][0] > 100
    assert len(set(seen)) > 5, "the pollers watched the scoring happen, not only the end"
    check_agreement(snapshot(run.client()))


def test_an_analyst_deciding_while_the_replay_scores_leaves_every_page_in_step(run):
    stop = threading.Event()
    problems, saved = [], []
    scoring = start(quiet_replay, ["--db", str(run.db), "--api-url", run.server.url, "--model-version", VERSION,
                                   "--steps", f"1-{LAST_STEP}", "--pace", "0.002"])

    def analyst():
        client = run.client()
        while not stop.is_set():
            ids = queue_ids(body(client, f"/queue?version={VERSION}"))
            if not ids:
                time.sleep(0.01)
                continue
            response = client.post(f"/queue/{ids[0]}/decision", data={
                "decision": "fraud" if ids[0] % 2 else "legitimate", "version": VERSION, "csrf_token": csrf(client)})
            if response.status_code not in (302, 404):
                problems.append(("decision", ids[0], response.status_code))
            else:
                saved.append(ids[0])

    def reader():
        client = run.client()
        last = (0, 0)
        while not stop.is_set():
            data = json.loads(client.get("/live.json").get_data(as_text=True))
            if (data["scored"], data["decided"]) < last:
                problems.append(("backwards", last, data["scored"], data["decided"]))
            last = (max(last[0], data["scored"]), max(last[1], data["decided"]))
            for path in ("/overview", "/dashboard"):
                status = client.get(path).status_code
                if status != 200:
                    problems.append((path, status))

    threads = [start(analyst), start(reader), start(reader)]
    scoring.join(60)
    time.sleep(0.3)
    stop.set()
    for thread in threads:
        thread.join(20)
    assert problems == [] and saved
    snap = snapshot(run.client())
    scored, alerts, decided = check_agreement(snap)
    assert decided == sql(run.db, "SELECT COUNT(*) FROM predictions_log WHERE analyst_decision IS NOT NULL")[0][0]
    assert decided >= 1


def test_the_same_alert_decided_from_two_sessions_at_once_is_saved_once_and_never_an_error(run):
    quiet_replay(["--db", str(run.db), "--api-url", run.server.url, "--model-version", VERSION, "--steps", "1-10"])
    clients = [run.client(), run.client()]
    tokens = [csrf(c) for c in clients]
    ids = queue_ids(body(clients[0], f"/queue?version={VERSION}"))[:6]
    assert len(ids) >= 4
    answers, problems = [], []
    for prediction_id in ids:
        barrier = threading.Barrier(2)

        def submit(index, decision):
            barrier.wait(5)
            response = clients[index].post(f"/queue/{prediction_id}/decision", data={
                "decision": decision, "version": VERSION, "csrf_token": tokens[index]})
            answers.append((prediction_id, index, response.status_code))
            if response.status_code not in (302, 404):
                problems.append((prediction_id, response.status_code))

        threads = [start(submit, 0, "fraud"), start(submit, 1, "legitimate")]
        for thread in threads:
            thread.join(10)
    assert problems == [] and len(answers) == 2 * len(ids)
    stored = sql(run.db, "SELECT prediction_id, analyst_decision FROM predictions_log WHERE analyst_decision IS NOT NULL")  # noqa: E501
    assert sorted(p for p, _ in stored) == sorted(ids) and all(d in ("fraud", "legitimate") for _, d in stored)
    scored, alerts, decided = check_agreement(snapshot(clients[0]))
    assert decided == len(ids)
    messages = []
    for client in clients:                                  # the flash messages say saved or already decided, nothing else  # noqa: E501
        html = body(client, f"/queue?version={VERSION}")
        messages += [m for m in ("Decision saved.", "Someone else already decided this alert.") if m in html]
    assert messages


def test_a_case_file_polled_while_its_alert_is_decided_is_a_200_then_a_404_never_an_error(run):
    quiet_replay(["--db", str(run.db), "--api-url", run.server.url, "--model-version", VERSION, "--steps", "1-10"])
    client = run.client()
    target = queue_ids(body(client, f"/queue?version={VERSION}"))[0]
    stop, statuses = threading.Event(), []

    def poll():
        mine = run.client()
        while not stop.is_set():
            statuses.append(mine.get(f"/alerts/{target}?version={VERSION}").status_code)

    threads = [start(poll) for _ in range(4)]
    time.sleep(0.1)
    response = client.post(f"/queue/{target}/decision", data={"decision": "fraud", "version": VERSION,
                                                              "csrf_token": csrf(client)})
    time.sleep(0.15)
    stop.set()
    for thread in threads:
        thread.join(10)
    assert response.status_code == 302
    assert set(statuses) <= {200, 404} and 200 in statuses and statuses[-1] == 404


def test_pollers_with_a_long_cache_still_see_a_decision_made_by_their_own_console(run, monkeypatch):
    quiet_replay(["--db", str(run.db), "--api-url", run.server.url, "--model-version", VERSION, "--steps", "1-6"])
    monkeypatch.setattr(overview, "CACHE_SECONDS", 30.0)
    overview.clear_cache()
    clients = [run.client() for _ in range(3)]
    before = [json.loads(c.get("/live.json").get_data(as_text=True))["decided"] for c in clients]
    assert before == [0, 0, 0]
    ids = queue_ids(body(clients[0], f"/queue?version={VERSION}"))
    assert clients[0].post(f"/queue/{ids[0]}/decision", data={
        "decision": "fraud", "version": VERSION, "csrf_token": csrf(clients[0])}).status_code == 302
    after = [json.loads(c.get("/live.json").get_data(as_text=True))["decided"] for c in clients]
    assert after == [1, 1, 1], "one decision clears the cache of every page of this console"


def test_many_pollers_on_a_cold_cache_all_get_the_same_counts(run, monkeypatch):
    quiet_replay(["--db", str(run.db), "--api-url", run.server.url, "--model-version", VERSION, "--steps", "1-8"])
    monkeypatch.setattr(overview, "CACHE_SECONDS", 5.0)
    overview.clear_cache()
    answers, barrier = [], threading.Barrier(8)

    def poll():
        client = run.client()
        barrier.wait(10)
        data = json.loads(client.get("/live.json").get_data(as_text=True))
        answers.append((data["scored"], data["alerts"], data["decided"], data["latest_id"]))

    threads = [start(poll) for _ in range(8)]
    for thread in threads:
        thread.join(20)
    assert len(answers) == 8 and len(set(answers)) == 1
