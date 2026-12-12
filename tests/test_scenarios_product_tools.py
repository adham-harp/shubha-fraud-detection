"""Scenario: the offline tools (replay_score, export_decisions) next to the console pages, and the default version.

Real API, real model, tmp_path only. The typed-prediction test pins what an analyst sees after one "Try it" check
with a newer model version.
"""
import csv
import io
from contextlib import redirect_stdout

import pytest

from shubha import export_decisions
from tests.test_scenarios_product_helpers import (
    VERSION,
    DbBuilder,
    Served,
    body,
    build_unscored,
    check_agreement,
    console_client,
    copy_db,
    csrf,
    fresh_cache,
    live,
    login,
    make_console,
    overview_figures,
    queue_ids,
    queue_total,
    quiet_replay,
    real_api,
    snapshot,
    spark,
    sql,
)


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    """The 3 second cache has its own tests elsewhere; here every test must see its own writes at once."""
    yield from fresh_cache(monkeypatch)



@pytest.fixture(scope="module")
def unscored(tmp_path_factory):
    return build_unscored(tmp_path_factory.mktemp("tools"))


@pytest.fixture
def stack(unscored, tmp_path):
    db = copy_db(unscored, tmp_path, "tools.db")
    with Served(real_api(db)) as api:
        app = make_console(db, api.url, runs_log=tmp_path / "no.jsonl")
        client = app.test_client()
        login(client)
        yield db, api, client


def replay(db, api, steps):
    return quiet_replay(["--db", str(db), "--api-url", api.url, "--model-version", VERSION, "--steps", steps])


def test_a_second_replay_of_the_same_steps_adds_nothing_and_moves_no_number(stack):
    db, api, client = stack
    assert replay(db, api, "1-8") == 0
    first = check_agreement(snapshot(client))
    ids = sql(db, "SELECT prediction_id FROM predictions_log ORDER BY 1")
    assert replay(db, api, "1-8") == 0
    assert sql(db, "SELECT prediction_id FROM predictions_log ORDER BY 1") == ids
    assert check_agreement(snapshot(client)) == first


def test_a_later_range_extends_the_strip_on_the_right_and_keeps_the_old_decisions(stack):
    db, api, client = stack
    replay(db, api, "1-6")
    before = live(client)
    first_alert = queue_ids(body(client, f"/queue?version={VERSION}"))[0]
    assert client.post(f"/queue/{first_alert}/decision", data={"decision": "fraud", "version": VERSION,
                                                              "csrf_token": csrf(client)}).status_code == 302
    replay(db, api, "7-12")
    after = live(client)
    ids = [i["id"] for i in after["recent"]]
    assert ids == sorted(ids) and ids[-1] > before["latest_id"] and len(ids) <= 150
    assert set(i["id"] for i in before["recent"]) & set(ids), "the older bars slide left, they are not replaced"
    assert after["scored"] > before["scored"] and after["decided"] == 1
    assert [i["step"] for i in after["recent"]] == sorted(i["step"] for i in after["recent"])
    check_agreement(snapshot(client))
    assert sql(db, "SELECT analyst_decision FROM predictions_log WHERE prediction_id = ?", (first_alert,)) == [("fraud",)]  # noqa: E501


def test_the_export_after_a_day_matches_the_database_row_for_row(stack, tmp_path):
    db, api, client = stack
    replay(db, api, "1-12")
    for n, prediction_id in enumerate(queue_ids(body(client, f"/queue?version={VERSION}"))[:6]):
        client.post(f"/queue/{prediction_id}/decision", data={
            "decision": ("fraud", "legitimate")[n % 2], "version": VERSION, "csrf_token": csrf(client)})
    out = tmp_path / "decisions.csv"
    with redirect_stdout(io.StringIO()):
        assert export_decisions.main(["--db", str(db), "--model-version", VERSION, "--out", str(out)]) == 0
    with open(out, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))[1:]
    expected = sql(db, "SELECT transaction_id, analyst_decision FROM predictions_log "
                       "WHERE analyst_decision IS NOT NULL ORDER BY transaction_id")
    assert [(int(a), b) for a, b in rows] == expected and len(rows) == 6
    assert overview_figures(body(client, "/overview"))["decided"] == len(rows)


def test_the_export_keeps_the_latest_decided_prediction_when_both_scores_were_decided(tmp_path):
    b = DbBuilder(tmp_path / "x.db")
    tid = b.tx(step=3)
    b.pred(tid, p=0.95, decision="fraud")
    b.pred(tid, p=0.96, decision="legitimate")
    b.pred(tid, p=0.97)                                           # the latest prediction is not decided
    other = b.tx(step=4)
    b.pred(other, p=0.95, decision="fraud", version="nb-other")
    held_out = b.tx(step=300)
    b.pred(held_out, p=0.95, decision="fraud")
    typed = b.pred(None, p=0.95, decision="fraud")
    db = b.done()
    out = tmp_path / "o.csv"
    with redirect_stdout(io.StringIO()):
        assert export_decisions.main(["--db", str(db), "--model-version", VERSION, "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").splitlines() == ["transaction_id,decision", f"{tid},legitimate"]
    assert typed and held_out


def test_one_typed_prediction_of_a_newer_version_does_not_hide_the_scored_data(tmp_path):
    b = DbBuilder(tmp_path / "t.db")
    for n in range(8):
        b.scored(step=1 + n, p=0.97 if n % 2 == 0 else 0.1)
    b.pred(None, p=0.99, version="nb-v4")                         # typed in "Try it": no stored transaction
    client = console_client(b.done(), tmp=tmp_path)
    assert overview_figures(body(client, "/overview"))["scored"] == 8
    assert live(client)["scored"] == 8 and spark(body(client, "/about")) is not None
    assert queue_total(body(client, "/queue")) == 4


def test_a_typed_prediction_of_the_same_version_changes_no_default(tmp_path):
    b = DbBuilder(tmp_path / "t.db")
    for n in range(8):
        b.scored(step=1 + n, p=0.97 if n % 2 == 0 else 0.1)
    b.pred(None, p=0.99)
    client = console_client(b.done(), tmp=tmp_path)
    assert check_agreement(snapshot(client)) == (8, 4, 0)
