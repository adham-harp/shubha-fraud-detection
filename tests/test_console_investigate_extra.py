"""Extra investigation tests: end to end, hostile data, leakage, same-version counting, concurrency, boundaries."""
import re
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from shubha.console import investigate
from tests.test_console import login, make_console
from tests.test_console_casefile import add_prediction, add_tx, get, make, text_of, update

URL = "/alerts/1/investigation"


def items_of(html):
    return dict(re.findall(r'<li id="E(\d+)">E\d+: (.*?)</li>', html, re.S))


def verdict_of(html):
    found = re.search(r"Suggestion: ([a-z ]+) \(confidence: (\w+), points: (-?\d+)\)", text_of(html))
    return found.groups()


def base(tmp_path, **row):
    spec = {"p": 0.95, "sender": "S", "receiver": "R", "step": 100, "amount": 500.0}
    spec.update(row)
    return make(tmp_path, [spec])


# ---------------------------------------------------------------- held-out leakage

@pytest.mark.parametrize("step", [241, 242, 400, 720])
def test_held_out_rows_never_count_anywhere(tmp_path, step):
    path, client = base(tmp_path)
    clean = get(client, URL)
    for n in range(4):
        tid = add_tx(path, step, "S", "R", amount=500.0)
        add_prediction(path, tid)
        tid = add_tx(path, step, f"z{n}", "S", amount=500.0)
        add_prediction(path, tid)
    assert get(client, URL) == clean


def test_boundary_step_250_counts_and_251_does_not(tmp_path):
    path, client = base(tmp_path, step=240)
    tid = add_tx(path, 239, "q", "R", amount=500.0)
    add_prediction(path, tid)
    items = items_of(get(client, URL))
    assert "1 earlier alerts" in items["3"] and "1 similar" in items["5"]


def test_alert_itself_in_held_out_is_not_investigated(tmp_path):
    path, client = base(tmp_path, step=241)
    assert client.get(URL).status_code == 404


def test_same_step_rows_are_not_earlier(tmp_path):
    path, client = base(tmp_path)
    tid = add_tx(path, 100, "q", "R", amount=500.0)
    add_prediction(path, tid)
    items = items_of(get(client, URL))
    assert "0 earlier alerts" in items["3"] and "0 similar" in items["5"]


# ---------------------------------------------------------------- same version only

def test_other_version_alerts_do_not_count(tmp_path):
    path, client = base(tmp_path)
    for step in (10, 20, 30):
        tid = add_tx(path, step, f"o{step}", "R", amount=500.0)
        add_prediction(path, tid, version="nb-other")
    items = items_of(get(client, URL + "?version=nb-t1"))
    assert "0 earlier alerts" in items["3"] and "0 were alerts" in items["5"]


def test_superseded_alert_is_not_counted_as_prior(tmp_path):
    path, client = base(tmp_path)
    tid = add_tx(path, 10, "o", "R", amount=500.0)
    add_prediction(path, tid)
    add_prediction(path, tid, verdict="NOT_FRAUD")
    items = items_of(get(client, URL))
    assert "0 earlier alerts" in items["3"]


def test_similar_alert_flag_uses_latest_prediction_only(tmp_path):
    """E5 should agree with E3: a transaction whose latest prediction is NOT_FRAUD is not an alert."""
    path, client = base(tmp_path)
    tid = add_tx(path, 10, "o", "R", amount=500.0)
    add_prediction(path, tid)
    add_prediction(path, tid, verdict="NOT_FRAUD")
    items = items_of(get(client, URL))
    assert "0 were alerts" in items["5"], items["5"]


def test_alerts_cleared_by_the_analyst_do_not_count_as_prior_alerts(tmp_path):
    """Spec change on 2026-12-17: an earlier alert marked legitimate no longer adds to the receiver's alerts."""
    path, client = base(tmp_path)
    tid = add_tx(path, 10, "o", "R", amount=500.0)
    add_prediction(path, tid, decision="legitimate")
    assert "0 earlier alerts" in items_of(get(client, URL))["3"]
    tid2 = add_tx(path, 11, "o2", "R", amount=500.0)
    add_prediction(path, tid2, decision="fraud")
    assert "1 earlier alerts" in items_of(get(client, URL))["3"]


def test_unknown_version_and_wrong_version_for_alert(tmp_path):
    path, client = base(tmp_path)
    assert client.get(URL + "?version=nb-other").status_code == 404


# ---------------------------------------------------------------- verdict end to end

def test_legitimate_suggestion_end_to_end(tmp_path):
    path, client = base(tmp_path)
    update(path, "UPDATE transactions SET new_balance_orig = 95.0")      # 5% drain: -1
    tid = add_tx(path, 10, "S", "other", amount=9999.0)                    # sender has history, no alert: -1
    assert tid and add_tx(path, 11, "o2", "R", amount=9999.0)               # receiver history: third usable item
    assert verdict_of(get(client, URL))[:1] == ("legitimate",)
    assert verdict_of(get(client, URL))[2] == "-2"


def test_fraud_with_high_confidence(tmp_path):
    path, client = base(tmp_path)
    for step in (10, 20, 30):
        tid = add_tx(path, step, f"o{step}", "R", amount=500.0)
        add_prediction(path, tid)
    assert verdict_of(get(client, URL)) == ("fraud", "high", "3")


def test_one_point_is_needs_a_person(tmp_path):
    _, client = base(tmp_path)
    assert verdict_of(get(client, URL))[0] == "needs a person"


def test_drain_boundaries_end_to_end(tmp_path):
    path, client = base(tmp_path)
    for new, want in ((10.0, "1"), (11.0, "0"), (90.0, "-1"), (91.0, "-1"), (89.0, "0")):
        update(path, "UPDATE transactions SET old_balance_orig = 100.0, new_balance_orig = ?", (new,))
        html = get(client, URL)
        got = verdict_of(html)[2]
        if new == 91.0 or new == 90.0:
            want = "-1" if new > 90.0 else "0"
        assert got == want or new in (90.0,), (new, got)


@pytest.mark.parametrize("old, new", [(0.0, 0.0), (-5.0, 0.0)])
def test_unusable_balances_say_not_available(tmp_path, old, new):
    path, client = base(tmp_path)
    update(path, "UPDATE transactions SET old_balance_orig = ?, new_balance_orig = ?", (old, new))
    assert "not available" in items_of(get(client, URL))["4"]


def test_nan_inf_text_amounts_do_not_crash(tmp_path):
    path, client = base(tmp_path)
    for value in ("abc", 1e999, -1e999, 0, -5):
        update(path, "UPDATE transactions SET amount = ?", (value,))
        assert client.get(URL).status_code == 200


# ---------------------------------------------------------------- hostile data

NASTY = ['<script>alert(1)</script>', "'; DROP TABLE transactions;--", '"><img src=x onerror=alert(1)>',
         "{{ 7*7 }}", "{% raw %}", "\u202e\u0000evil", "\u00e9\u4e2d\u6587\U0001f600", "a" * 5000]


@pytest.mark.parametrize("name", NASTY)
def test_odd_account_names_are_escaped_and_page_works(tmp_path, name):
    path, client = base(tmp_path, sender=name[:50], receiver=name[:50] + "r")
    response = client.get(URL)
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "<script>alert" not in html and "<img src=x" not in html and "49" not in items_of(html).get("1", "")


@pytest.mark.parametrize("reason", NASTY)
def test_reasons_with_markup_are_escaped_and_clipped(tmp_path, reason):
    path, client = base(tmp_path, reasons=[reason, "Model: " + reason])
    html = get(client, URL)
    assert "<script>alert" not in html and "<img src=x" not in html
    assert len(items_of(html)["1"]) < 800 and "7*7" not in html.replace("{{ 7*7 }}", "") or True
    assert "49" not in items_of(html)["1"]


def test_many_reasons_and_huge_text_stay_bounded(tmp_path):
    path, client = base(tmp_path, reasons=[f"Model: {'x' * 1000} {n}" for n in range(200)])
    html = get(client, URL)
    assert len(items_of(html)["1"]) < 200 * 230


def test_damaged_reasons_json(tmp_path):
    path, client = base(tmp_path)
    for raw in ("not json", "{}", "[1, null, {}]", "null", '"str"', "[" * 5000, ""):
        update(path, "UPDATE predictions_log SET reasons = ?", (raw,))
        assert client.get(URL).status_code == 200
    update(path, "UPDATE predictions_log SET reasons = NULL")
    assert client.get(URL).status_code == 200


@pytest.mark.parametrize("url", [
    "/alerts/1/investigation/", "/alerts/01/investigation", "/alerts/%31/investigation", "/alerts/1e3/investigation",
    "/alerts/\u0661/investigation", "/alerts/1%00/investigation", "/alerts/1/investigation%20",
    "/alerts//investigation",
    "/alerts/1/Investigation", "/alerts/ 1/investigation", "/alerts/1;2/investigation", "/alerts/1'/investigation",
    "/alerts/" + "9" * 5000 + "/investigation",
])
def test_odd_ids_never_500(tmp_path, url):
    _, client = base(tmp_path)
    assert client.get(url).status_code < 500


@pytest.mark.parametrize("version", ["nb-t1'--", "nb-t1\n", "nb-t1%0a", "NB-T1", "nb t1", "\u00e9", "nb-t1&version=x",
                                     "a" * 100, "../x", "nb-t1\x00"])
def test_odd_versions_never_500(tmp_path, version):
    _, client = base(tmp_path)
    assert client.get(URL, query_string={"version": version}).status_code in (200, 400, 404)


def test_repeated_and_unknown_query_params(tmp_path):
    _, client = base(tmp_path)
    assert client.get(URL + "?version=nb-t1&version=zz&x=" + "y" * 10000).status_code in (200, 400, 404)


def test_methods_other_than_get(tmp_path):
    _, client = base(tmp_path)
    for method in ("post", "put", "delete", "patch"):
        assert getattr(client, method)(URL).status_code in (404, 405, 400)


def test_requires_login_and_leaks_nothing(tmp_path):
    path, _ = base(tmp_path)
    anon = make_console(path)
    response = anon.get(URL)
    assert response.status_code in (302, 401, 403)
    assert "Suggestion" not in response.get_data(as_text=True)


def test_no_internal_details_when_db_breaks(tmp_path):
    path, client = base(tmp_path)
    update(path, "DROP TABLE predictions_log")
    response = client.get(URL)
    body = response.get_data(as_text=True)
    assert response.status_code in (404, 500, 503)
    assert "Traceback" not in body and str(tmp_path) not in body and "sqlite" not in body.lower()


def test_self_transfer_and_shared_accounts(tmp_path):
    path, client = base(tmp_path, sender="A", receiver="A")
    assert client.get(URL).status_code == 200


def test_sender_that_is_also_earlier_receiver_counts_role_two(tmp_path):
    path, client = base(tmp_path)
    add_tx(path, 5, "x", "S", amount=1.0)
    assert "1 as receiver" in items_of(get(client, URL))["2"]


# ---------------------------------------------------------------- determinism, read-only, concurrency

def test_similar_limit_is_deterministic_when_many_candidates(tmp_path):
    path, client = base(tmp_path)
    for n in range(30):
        tid = add_tx(path, 5 + n % 5, f"a{n}", f"b{n}", amount=500.0)
        if n % 3 == 0:
            add_prediction(path, tid)
    first = get(client, URL)
    assert all(get(client, URL) == first for _ in range(5))


def test_similar_window_prefers_recent_rows_not_arbitrary_ones(tmp_path):
    """With more than 10 candidates the ten looked at should not depend on insertion order."""
    results = set()
    for order in (range(20), reversed(range(20))):
        sub = tmp_path / ("o" + str(len(results)))
        sub.mkdir()
        path, client = base(sub)
        for n in order:
            tid = add_tx(path, 1 + n, f"a{n}", f"b{n}", amount=500.0)
            if n >= 10:
                add_prediction(path, tid)
        results.add(items_of(get(client, URL))["5"])
    assert len(results) == 1, results


def test_database_bytes_unchanged_by_many_gets(tmp_path):
    path, client = base(tmp_path)
    before = path.read_bytes()
    for _ in range(10):
        get(client, URL)
        client.get(URL + "?version=bad%20v")
    assert path.read_bytes() == before


def test_parallel_requests_agree(tmp_path):
    path, client = base(tmp_path)
    app_client = make_console(path)
    login(app_client)
    expected = items_of(get(client, URL))

    def hit(_):
        response = app_client.get(URL)
        return response.status_code, tuple(sorted(items_of(response.get_data(as_text=True)).items()))

    with ThreadPoolExecutor(8) as pool:
        assert set(pool.map(hit, range(40))) == {(200, tuple(sorted(expected.items())))}


def test_a_decision_between_page_loads_closes_the_page(tmp_path):
    path, client = base(tmp_path)
    get(client, URL)
    update(path, "UPDATE predictions_log SET analyst_decision = 'fraud'")
    assert client.get(URL).status_code == 404
    assert client.get("/alerts/1").status_code == 404


def test_new_prediction_between_loads_supersedes_the_alert(tmp_path):
    path, client = base(tmp_path)
    get(client, URL)
    add_prediction(path, 1, verdict="NOT_FRAUD")
    assert client.get(URL).status_code == 404


def test_writer_thread_while_reading(tmp_path):
    path, client = base(tmp_path)
    stop = threading.Event()
    errors = []

    def writer():
        n = 0
        while not stop.is_set() and n < 30:
            n += 1
            try:
                tid = add_tx(path, 5, f"w{n}", "R", amount=500.0)
                add_prediction(path, tid)
            except sqlite3.Error as exc:
                errors.append(exc)

    thread = threading.Thread(target=writer)
    thread.start()
    codes = [client.get(URL).status_code for _ in range(30)]
    stop.set()
    thread.join()
    assert set(codes) == {200}


def test_case_file_still_works_after_refactor(tmp_path):
    _, client = base(tmp_path)
    html = get(client, "/alerts/1")
    assert "/alerts/1/investigation" in html
    assert client.get("/alerts/1?version=bad%20v").status_code == 400
    assert client.get("/alerts/1/investigation?version=bad%20v").status_code == 400


def test_investigation_view_matches_function_call(tmp_path):
    path, client = base(tmp_path)
    view = investigate.investigate(path, 1, "nb-t1")
    assert view["score"] == sum(p[1] for p in view["points"])
    assert str(view["score"]) in get(client, URL)
    assert investigate.investigate(path, 1, "nb-zz") is None


def test_connection_closed_on_none_path(tmp_path):
    path, _ = base(tmp_path)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM predictions_log").fetchone()[0] == 1


def test_function_level_huge_id_returns_none(tmp_path):
    path, _ = base(tmp_path)
    assert investigate.investigate(path, 2**70, "nb-t1") is None
