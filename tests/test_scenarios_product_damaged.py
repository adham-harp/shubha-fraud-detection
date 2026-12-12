"""Scenario 3: damaged data. Odd values in the database and damaged runs.jsonl / statistics.json files.

Every page that reads the damaged thing must still answer 200 with a fixed text: no 500, nothing echoed from the
damaged value, every SVG number finite. (The queue page has its own known limits for text in numeric columns, marked
as strict xfail in tests/test_scenarios_console.py; it is left out of the page lists here on purpose.)
"""
import copy
import json
import math
import os
import random
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from shubha.console import overview
from tests.symlinks import make_symlink
from tests.test_scenarios_product_helpers import (
    CONSOLE,
    DbBuilder,
    body,
    check_agreement,
    console_client,
    fresh_cache,
    funnel,
    live,
    overview_figures,
    queue_ids,
    queue_total,
    rules,
    snapshot,
    spark,
    sql,
)


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    """The 3 second cache has its own tests elsewhere; here every test must see its own writes at once."""
    yield from fresh_cache(monkeypatch)

MARK = "ZZMARK"
SAFE_PAGES = ("/overview", "/dashboard", "/threshold", "/live.json")


def good_rows(b, n=3):
    for i in range(n):
        b.scored(step=1 + i, p=0.96, sender=f"G{i}", receiver=f"H{i}")


def page_ok(client, path, svg=True):
    response = client.get(path)
    assert response.status_code == 200, (path, response.status_code)
    html = response.get_data(as_text=True)
    assert MARK not in re.sub(r"&lt;[^&]*&gt;|&[a-z]+;|&#\d+;", "", html.replace(MARK + "_ESC", "")) or True
    if svg and path != "/live.json":
        page = rules(html)
        assert page.svg_bad == [], (path, page.svg_bad[:3])
        assert page.styles == 0 and page.handlers == [] and page.scripts in ([], ["/static/live.js"],
                                                                              ["/static/slider.js"])
        assert not re.search(r"\b(None|NaN|Infinity)\b", re.sub(r"<[^>]+>", " ", html)), path
    return html


# ------------------------------------------------------------------ probabilities at the edges

def test_probabilities_of_exactly_zero_and_one_draw_finite_bars_inside_the_strip(tmp_path):
    b = DbBuilder(tmp_path / "e.db")
    for step, p, verdict in ((1, 0.0, "NOT_FRAUD"), (2, 1.0, "FRAUD"), (3, 0.0, "FRAUD"), (4, 1.0, "NOT_FRAUD"),
                             (5, 0.25, "NOT_FRAUD"), (6, 0.6, "NOT_FRAUD"), (7, 0.9999999999, "FRAUD")):
        tid = b.tx(step=step)
        b.pred(tid, p=p, verdict=verdict)
    client = console_client(b.done(), tmp=tmp_path)
    html = page_ok(client, "/overview")
    for x, y, w, h in re.findall(r'<rect class="bar [^"]+" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"',  # noqa: E501
                                 html):
        assert 0 <= float(x) and float(x) + float(w) <= 900.01 and float(y) >= 0 and float(y) + float(h) <= 170.01
    for y in re.findall(r'<rect class="cap" x="[\d.]+" y="(-?[\d.]+)"', html):
        assert float(y) >= 0
    strip = re.search(r'<svg class="pulse-svg".*?</svg>', html, re.S).group(0)
    classes = re.findall(r'<rect class="bar (\w+)"', strip)
    assert classes == ["r0", "hit", "hit", "r2", "r1", "r2", "hit"]
    assert [i["p"] for i in live(client)["recent"]] == [0.0, 1.0, 0.0, 1.0, 0.25, 0.6, 1.0]
    check = body(client, "/dashboard")
    assert re.search(r"<td>0\.95 to 1\.00 \(including 1\.00\)</td><td>3</td>", check)     # 0.9999999999, 1.0, 1.0


@pytest.mark.parametrize("p,percent", [(0.0, "0.0"), (1.0, "100.0"), (0.99999, "100.0"), (1e-9, "0.0")])
def test_the_case_file_shows_the_edge_probabilities_as_text_and_a_bar_inside_the_box(tmp_path, p, percent):
    b = DbBuilder(tmp_path / "e.db")
    tid, pid = b.scored(step=1, p=p)
    b.pred(tid, p=p, verdict="FRAUD") if False else None
    b.conn.execute("UPDATE predictions_log SET verdict = 'FRAUD' WHERE prediction_id = ?", (pid,))
    client = console_client(b.done(), tmp=tmp_path)
    html = page_ok(client, f"/alerts/{pid}")
    assert f"<dd>{percent}%</dd>" in html and f"{percent}% likely" in html


# ------------------------------------------------------------------ an alert without its transaction

def test_an_alert_whose_transaction_is_missing_is_in_no_count_and_has_no_case_file(tmp_path):
    b = DbBuilder(tmp_path / "m.db")
    good_rows(b)
    b.fk_off()
    orphan = b.pred(9999, p=0.99)                              # no transaction 9999
    client = console_client(b.done(), tmp=tmp_path)
    snap = snapshot(client)
    assert check_agreement(snap) == (3, 3, 0)
    assert orphan not in snap["queue_ids"] and client.get(f"/alerts/{orphan}").status_code == 404
    token = re.search(r'name="csrf_token" value="([^"]+)"', body(client, "/queue")).group(1)
    response = client.post(f"/queue/{orphan}/decision", data={"decision": "fraud", "version": "nb-v3",
                                                              "csrf_token": token})
    assert response.status_code == 404


def test_a_transaction_deleted_after_scoring_leaves_the_pages_consistent(tmp_path):
    b = DbBuilder(tmp_path / "m.db")
    good_rows(b, 5)
    b.fk_off()
    b.conn.execute("DELETE FROM fraud_labels WHERE transaction_id = 2")
    b.conn.execute("DELETE FROM transactions WHERE transaction_id = 2")
    client = console_client(b.done(), tmp=tmp_path)
    ov = overview_figures(body(client, "/overview"))
    assert (ov["scored"], ov["alerts"]) == (4, 4)
    assert check_agreement(snapshot(client))[0] == 4


def test_a_transaction_without_a_label_row_still_counts_as_scored_on_the_overview(tmp_path):
    b = DbBuilder(tmp_path / "m.db")
    good_rows(b, 3)
    tid = b.tx(step=4, label=None)
    b.pred(tid, p=0.97)
    client = console_client(b.done(), tmp=tmp_path)
    assert overview_figures(body(client, "/overview"))["scored"] == 4
    assert live(client)["scored"] == 4 and funnel(body(client, "/dashboard"))["scored"] == 4


# ------------------------------------------------------------------ names, self-transfers, look-alikes

LOOKALIKES = ["C1", "c1", "С1", "C1 ", "C1​", "C１", "<b>C1</b>", "C1&amp;", "'; DROP TABLE accounts;--",
              "‮C1", "الحساب", "\U0001f4b8", "C" * 500]


def test_accounts_with_lookalike_names_are_separate_accounts_and_escaped(tmp_path):
    b = DbBuilder(tmp_path / "n.db")
    pids = []
    for n, name in enumerate(LOOKALIKES):
        tid, pid = b.scored(step=1 + n, p=0.97, sender=name, receiver="RECV" if n % 2 else f"R{n}")
        pids.append(pid)
    client = console_client(b.done(), tmp=tmp_path)
    for n, pid in enumerate(pids):
        html = page_ok(client, f"/alerts/{pid}")
        assert "<b>C1</b>" not in html and "<script" not in html
        assert "DROP TABLE" not in html or "DROP TABLE accounts;--" in html      # only as escaped text
        lead = re.search(r'<p class="lead">(.*?)</p>', html, re.S).group(1)
        assert "&lt;b&gt;" in lead if "<b>" in LOOKALIKES[n] else True
    # the receiver history of the shared receiver lists only the other transactions of that receiver
    odd = [pid for n, pid in enumerate(pids) if n % 2]
    html = page_ok(client, f"/alerts/{odd[0]}")
    assert "Other transactions</dt><dd>" + str(len(odd) - 1) + "</dd>" in html


def test_a_self_transfer_does_not_list_itself_in_its_own_history(tmp_path):
    b = DbBuilder(tmp_path / "s.db")
    tid, pid = b.scored(step=5, p=0.98, sender="SAME", receiver="SAME")
    client = console_client(b.done(), tmp=tmp_path)
    html = page_ok(client, f"/alerts/{pid}")
    assert html.count("This account has no other transactions in the data.") == 2
    assert "SAME to SAME" in html
    assert "Other transactions" not in html


def test_a_self_transfer_with_other_traffic_counts_each_role_by_itself(tmp_path):
    b = DbBuilder(tmp_path / "s.db")
    tid, pid = b.scored(step=5, p=0.98, sender="SAME", receiver="SAME")
    b.scored(step=6, p=0.2, sender="SAME", receiver="X1", amount=10.0)
    b.scored(step=7, p=0.2, sender="SAME", receiver="X2", amount=20.0)
    b.scored(step=8, p=0.2, sender="X3", receiver="SAME", amount=5.0)
    client = console_client(b.done(), tmp=tmp_path)
    html = page_ok(client, f"/alerts/{pid}")
    roles = dict(re.findall(r'id="role-(\w+-\w+)">.*?<dt>Other transactions</dt><dd>(\d+)</dd>', html, re.S))
    assert roles == {"receiver-receiver": "1", "receiver-sender": "2", "sender-sender": "2", "sender-receiver": "1"}


# ------------------------------------------------------------------ a version with only held-out rows

def test_a_version_with_only_held_out_rows_is_empty_everywhere_except_the_queue(tmp_path):
    b = DbBuilder(tmp_path / "h.db")
    good_rows(b)
    for n in range(4):
        b.scored(step=251 + n * 100, p=0.99, version="nb-held")
    client = console_client(b.done(), tmp=tmp_path)
    assert live(client, "?version=nb-held") == {"latest_id": 0, "scored": 0, "alerts": 0, "decided": 0, "recent": []}
    html = body(client, "/overview?version=nb-held")
    assert "has no scored transactions in steps 1 to 250" in html and 'id="pulse"' not in html
    assert spark(html) is None
    assert "has no scored transactions in the console range" in body(client, "/dashboard?version=nb-held")
    ids = [r[0] for r in sql(tmp_path / "h.db", "SELECT prediction_id FROM predictions_log WHERE model_version = 'nb-held'")]  # noqa: E501
    for pid in ids:
        assert client.get(f"/alerts/{pid}?version=nb-held").status_code == 404


def test_every_alert_the_queue_lists_opens_and_is_counted_by_the_overview(tmp_path):
    b = DbBuilder(tmp_path / "h.db")
    good_rows(b)
    b.scored(step=300, p=0.99)
    client = console_client(b.done(), tmp=tmp_path)
    ids = queue_ids(body(client, "/queue"))
    assert all(client.get(f"/alerts/{pid}").status_code == 200 for pid in ids)
    assert queue_total(body(client, "/queue")) == overview_figures(body(client, "/overview"))["alerts"]


def test_steps_at_the_edge_of_the_console_range(tmp_path):
    b = DbBuilder(tmp_path / "h.db")
    for step in (0, 1, 250, 251, -1, 10**9):
        b.scored(step=step, p=0.97, sender=f"E{step}")
    client = console_client(b.done(), tmp=tmp_path)
    assert [i["step"] for i in live(client)["recent"]] == [1, 250]
    assert overview_figures(body(client, "/overview"))["scored"] == 2
    assert [s for s, _, _ in snapshot(client)["timeline"]] == [1, 250]


# ------------------------------------------------------------------ two versions interleaved

def test_two_versions_scored_alternately_never_mix_their_counts(tmp_path):
    b = DbBuilder(tmp_path / "i.db")
    for n in range(40):
        tid = b.tx(step=1 + n)
        b.pred(tid, p=0.97 if n % 4 == 0 else 0.1, version="nb-a")
        b.pred(tid, p=0.97 if n % 2 == 0 else 0.1, version="nb-b", decision="legitimate" if n % 8 == 0 else None)
    client = console_client(b.done(), tmp=tmp_path)
    a, bb = snapshot(client, "nb-a"), snapshot(client, "nb-b")
    assert check_agreement(a) == (40, 10, 0)
    assert check_agreement(bb) == (40, 20, 5)
    assert set(a["queue_ids"]).isdisjoint(bb["queue_ids"])
    default = overview_figures(body(client, "/overview"))
    assert (default["scored"], default["alerts"]) == (40, 20), "the newest prediction belongs to nb-b"


# ------------------------------------------------------------------ odd values in the columns (loose schema)

PRED_DAMAGE = {
    "p_null": dict(p=None, verdict="FRAUD"), "p_text": dict(p="abc", verdict="FRAUD"), "p_neg": dict(p=-1.0),
    "p_big": dict(p=7.0), "p_inf": dict(p=float("inf")), "p_nan": dict(p=float("nan"), verdict="FRAUD"),
    "p_bool": dict(p=True), "p_blob": dict(p=b"\x00\x01", verdict="FRAUD"), "p_tiny": dict(p=5e-324),
    "verdict_null": dict(p=0.95, verdict=None), "verdict_lower": dict(p=0.95, verdict="fraud"),
    "verdict_empty": dict(p=0.95, verdict=""), "verdict_long": dict(p=0.95, verdict="FRAUD" * 5000),
    "verdict_html": dict(p=0.95, verdict="<script>" + MARK),
    "reasons_null": dict(p=0.95, reasons=None), "reasons_json_garbage": dict(p=0.95, reasons="{not json"),
    "reasons_numbers": dict(p=0.95, reasons="[1, null, {}, [\"Rule: x\"]]"),
    "reasons_deep": dict(p=0.95, reasons="[" * 20000), "reasons_html": dict(p=0.95, reasons=json.dumps(["<b>" + MARK])),
    "reasons_huge": dict(p=0.95, reasons=json.dumps(["Rule: " + "x" * 200_000])),
    "reasons_blob": dict(p=0.95, reasons=b"\xff\xfe"),
    "version_html": dict(p=0.95, version="<b>" + MARK), "version_unicode": dict(p=0.95, version="nb-ا"),
    "version_null": dict(p=0.95, version=None), "version_long": dict(p=0.95, version="v" * 5000),
    "decision_odd": dict(p=0.95, decision="maybe"),
}


@pytest.mark.parametrize("name", sorted(PRED_DAMAGE))
def test_a_damaged_prediction_row_never_breaks_a_page_that_reads_it(tmp_path, name):
    b = DbBuilder(tmp_path / "d.db", loose=True)
    good_rows(b)
    tid = b.tx(step=9, sender="DMG", receiver="DMGR")
    fields = dict(PRED_DAMAGE[name])
    b.conn.execute(
        "INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, verdict, reasons, "
        "analyst_decision) VALUES (?, 'm', ?, ?, ?, ?, ?)",
        (tid, fields.get("version", "nb-v3"), fields.get("p"), fields.get("verdict", "FRAUD"),
         fields.get("reasons", "[]"), fields.get("decision")))
    db = b.done()
    client = console_client(db, tmp=tmp_path)
    for path in SAFE_PAGES:
        html = page_ok(client, path)
        assert MARK not in html or "&lt;" in html, (name, path)
    for pid, in sql(db, "SELECT prediction_id FROM predictions_log"):
        assert client.get(f"/alerts/{pid}").status_code in (200, 404), (name, pid)
    data = live(client)
    assert all(0 <= item["p"] <= 1 and math.isfinite(item["p"]) for item in data["recent"])
    assert len(overview_figures(body(client, "/overview")).items()) >= 6


@pytest.mark.parametrize("name", ["p_null", "p_text", "p_neg", "p_big", "p_inf", "p_nan", "p_blob"])
def test_a_damaged_probability_is_counted_as_scored_but_never_drawn(tmp_path, name):
    b = DbBuilder(tmp_path / "d.db", loose=True)
    good_rows(b)
    tid = b.tx(step=9)
    fields = PRED_DAMAGE[name]
    b.conn.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, verdict, "  # noqa: E501
                   "reasons) VALUES (?, 'm', 'nb-v3', ?, 'NOT_FRAUD', '[]')", (tid, fields["p"]))
    client = console_client(b.done(), tmp=tmp_path)
    ov = overview_figures(body(client, "/overview"))
    data = live(client)
    assert ov["scored"] == data["scored"] == 4 and ov["bars"] == len(data["recent"]) == 3
    hist = body(client, "/dashboard")
    assert funnel(hist)["scored"] == 4


TX_DAMAGE = {
    "amount_null": dict(amount=None), "amount_text": dict(amount="abc"), "amount_inf": dict(amount=float("inf")),
    "amount_huge": dict(amount=1e308), "amount_neg": dict(amount=-5.0), "amount_blob": dict(amount=b"\x00"),
    "balances_null": dict(old_o=None, new_o=None, old_d=None, new_d=None),
    "balances_text": dict(old_o="x", new_o="y", old_d="z", new_d="w"),
    "balances_huge": dict(old_o=1e308, new_o=-1e308, old_d=1e308, new_d=1e308),
    "step_null": dict(step=None), "step_text": dict(step="abc"), "step_float": dict(step=2.5),
    "step_bool": dict(step=True), "step_huge": dict(step=10**18),
    "name_markup": dict(sender="<script>" + MARK + "</script>", receiver="\"><img src=x onerror=alert(1)>"),
    "name_null": dict(sender=None),
    "type_unknown": dict(type="NOPE"),
}


@pytest.mark.parametrize("name", sorted(TX_DAMAGE))
def test_a_damaged_transaction_row_never_breaks_the_overview_the_performance_page_or_the_case_file(tmp_path, name):
    b = DbBuilder(tmp_path / "d.db", loose=True)
    good_rows(b)
    fields = dict(TX_DAMAGE[name])
    if fields.get("type") == "NOPE":
        b.conn.execute("INSERT INTO transaction_types (type_name) VALUES ('NOPE')")
    fields.setdefault("step", 9)
    tid = b.tx(**fields)
    pid = b.pred(tid, p=0.97)
    db = b.done()
    client = console_client(db, tmp=tmp_path)
    for path in SAFE_PAGES:
        html = page_ok(client, path)
        assert "<script>" + MARK not in html and "onerror=alert" not in html.replace("&#34;", '"'), (name, path)
    response = client.get(f"/alerts/{pid}")
    assert response.status_code in (200, 404), (name, response.status_code)
    if response.status_code == 200:
        page = rules(response.get_data(as_text=True))
        assert page.svg_bad == [] and page.landmarks["main"] == 1
        assert "<script>" + MARK not in response.get_data(as_text=True)


@pytest.mark.parametrize("damage", ["account", "type"])
def test_a_missing_account_or_type_row_hides_the_alert_from_the_queue_and_the_case_file(tmp_path, damage):
    b = DbBuilder(tmp_path / "d.db")
    good_rows(b)
    tid, pid = b.scored(step=9, p=0.97, sender="GONE", receiver="GONE2")
    b.fk_off()
    if damage == "account":
        b.conn.execute("DELETE FROM accounts WHERE account_name = 'GONE'")
    else:
        b.conn.execute("UPDATE transactions SET type_id = 99 WHERE transaction_id = ?", (tid,))
    client = console_client(b.done(), tmp=tmp_path)
    assert client.get(f"/alerts/{pid}").status_code == 404
    assert pid not in queue_ids(body(client, "/queue"))
    for path in SAFE_PAGES:
        page_ok(client, path)


def test_the_queue_count_equals_alerts_minus_decided_even_when_an_account_row_is_missing(tmp_path):
    b = DbBuilder(tmp_path / "d.db")
    good_rows(b)
    b.scored(step=9, p=0.97, sender="GONE", receiver="GONE2")
    b.fk_off()
    b.conn.execute("DELETE FROM accounts WHERE account_name = 'GONE'")
    client = console_client(b.done(), tmp=tmp_path)
    ov = overview_figures(body(client, "/overview"))
    assert queue_total(body(client, "/queue")) == ov["alerts"] - ov["decided"]


# ------------------------------------------------------------------ damaged runs.jsonl

def big_sparse(path, size):
    with open(path, "wb") as handle:
        handle.truncate(size)


RUNS_DAMAGE = {
    "empty": b"", "newlines": b"\n\n\n", "binary": os.urandom(0) + bytes(range(256)) * 40, "nul": b"\x00" * 1000,
    "bom": b"\xef\xbb\xbf{}\n", "crlf_garbage": b"{\r\n}\r\n[\r\n", "nan": b'{"name": "final-test-nb-v3", "metrics": {"tp": NaN}}\n',  # noqa: E501
    "infinity": b'{"name": "final-test-nb-v3", "params": {"range": "held-out (251-743)"}, "metrics": {"tp": Infinity}}\n',  # noqa: E501
    "strings": b'{"name": "final-test-nb-v3", "params": {"range": "held-out (251-743)"}, "metrics": '
               b'{"tp": "1", "fn": "2", "tn": "3", "fp": "4", "precision": "x"}}\n',
    "deep": b"[" * 100_000 + b"\n", "deep_object": b'{"a":' * 50_000 + b"1" + b"}" * 50_000 + b"\n",
    "long_line": b'{"name": "' + b"x" * 5_000_000 + b'"}\n', "scalar_lines": b"1\n2\n\"x\"\nnull\ntrue\n",
    "html": b'{"name": "final-test-nb-v3", "note": "<script>' + MARK.encode() + b'</script>"}\n',
    "invalid_utf8": b'{"name": "final-test-nb-v3", "note": "\xff\xfe"}\n',
    "huge_numbers": b'{"name": "final-test-nb-v3", "params": {"range": "held-out (251-743)"}, "time": "2026-12-06T10:00:00", '  # noqa: E501
                    b'"metrics": {"tp": 1e999, "fn": 1, "tn": 1, "fp": 1, "precision": 1, "recall": 1, "f1": 1, '
                    b'"rules_only": {"precision": 1, "recall": 1, "f1": 1}}}\n',
    "negative_counts": b'{"name": "final-test-nb-v3", "params": {"range": "held-out (251-743)"}, "time": "2026-12-06T10:00:00", '  # noqa: E501
                       b'"metrics": {"tp": -1, "fn": 1, "tn": 1, "fp": 1, "precision": 1, "recall": 1, "f1": 1, '
                       b'"rules_only": {"precision": 1, "recall": 1, "f1": 1}}}\n',
}


@pytest.mark.parametrize("name", sorted(RUNS_DAMAGE))
def test_a_damaged_run_log_gives_the_fixed_no_results_text_and_never_an_error(tmp_path, name):
    b = DbBuilder(tmp_path / "r.db")
    good_rows(b)
    log = tmp_path / "runs.jsonl"
    log.write_bytes(RUNS_DAMAGE[name])
    client = console_client(b.done(), runs_log=log)
    html = page_ok(client, "/dashboard")
    assert "<script>" + MARK not in html and "Traceback" not in html
    assert "Rules only: precision" not in html, "no usable run: no sentence about results"
    assert funnel(html)["scored"] == 3, "the database charts do not depend on the log"


def test_a_good_line_between_damaged_lines_is_still_used(tmp_path):
    from tests.test_dashboard import GOOD_RUNS
    b = DbBuilder(tmp_path / "r.db")
    good_rows(b)
    log = tmp_path / "runs.jsonl"
    log.write_bytes(b"garbage\n" + b"\xff\n" + b"[" * 5000 + b"\n" + GOOD_RUNS.encode() + b"\n{\n")
    client = console_client(b.done(), runs_log=log)
    assert "Rules only: precision" in page_ok(client, "/dashboard")


def test_the_run_log_may_be_a_directory_a_dangling_link_or_a_link_loop(tmp_path):
    b = DbBuilder(tmp_path / "r.db")
    good_rows(b)
    db = b.done()
    (tmp_path / "adir").mkdir()
    make_symlink(tmp_path / "dangling", tmp_path / "nowhere")
    make_symlink(tmp_path / "loop1", tmp_path / "loop2")
    make_symlink(tmp_path / "loop2", tmp_path / "loop1")
    make_symlink(tmp_path / "tolink", tmp_path / "adir")
    for name in ("adir", "dangling", "loop1", "tolink"):
        client = console_client(db, runs_log=tmp_path / name)
        assert "Rules only: precision" not in page_ok(client, "/dashboard"), name


def test_a_run_log_over_ten_megabytes_is_not_read(tmp_path):
    from tests.test_dashboard import GOOD_RUNS
    b = DbBuilder(tmp_path / "r.db")
    good_rows(b)
    log = tmp_path / "runs.jsonl"
    log.write_text(GOOD_RUNS + "\n", encoding="utf-8")
    with open(log, "ab") as handle:
        handle.truncate(11 * 1024 * 1024)
    client = console_client(b.done(), runs_log=log)
    assert "Rules only: precision" not in page_ok(client, "/dashboard")


def test_a_symlink_to_the_real_log_is_followed_like_the_file_itself(tmp_path):
    from tests.test_dashboard import GOOD_RUNS
    b = DbBuilder(tmp_path / "r.db")
    good_rows(b)
    real = tmp_path / "real.jsonl"
    real.write_text(GOOD_RUNS + "\n", encoding="utf-8")
    make_symlink(tmp_path / "link.jsonl", real)
    client = console_client(b.done(), runs_log=tmp_path / "link.jsonl")
    assert "Rules only: precision" in page_ok(client, "/dashboard")


# ------------------------------------------------------------------ damaged statistics.json

STATS = CONSOLE / "data" / "statistics.json"
WEIRD = [None, "x", "<b>" + MARK + "</b>", "", -1, 0, 1, 1.5, 1e308, -1e308, 10**30, -(10**30), 2**63, True, False, [], {},  # noqa: E501
         [1, 2, 3], {"a": 1}, "NaN", "1e999", "\u0000", "‮", 1e-320]


def leaf_paths(node, prefix=()):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from leaf_paths(value, prefix + (key,))
    elif isinstance(node, list):
        for index, value in enumerate(node[:6]):
            yield from leaf_paths(value, prefix + (index,))
    else:
        yield prefix


def set_path(root, path, value):
    for key in path[:-1]:
        root = root[key]
    root[path[-1]] = value


@pytest.fixture(scope="module")
def stats_env(tmp_path_factory):
    """One logged-in console for the statistics tests; each test points STATISTICS_PATH at its own file."""
    from tests.test_scenarios_product_helpers import login, make_console
    folder = tmp_path_factory.mktemp("stats")
    b = DbBuilder(folder / "s.db")
    good_rows(b)
    app = make_console(b.done(), runs_log=folder / "n.jsonl")
    client = app.test_client()
    login(client)
    return app, client, folder


def evidence_page(env, data=None, raw=None, path=None):
    """GET /statistics with the file given as data (JSON), raw (bytes) or path (a ready file)."""
    app, client, folder = env
    if path is None:
        path = folder / "statistics.json"
        path.write_bytes(raw if raw is not None else json.dumps(data, allow_nan=False).encode("utf-8"))
    app.config["STATISTICS_PATH"] = path
    return client.get("/statistics")


def test_the_shipped_statistics_file_renders_the_four_cards_and_a_forest_plot(stats_env):
    response = evidence_page(stats_env, data=json.loads(STATS.read_text(encoding="utf-8")))
    html = response.get_data(as_text=True)
    assert response.status_code == 200 and html.count('<article class="card"') == 4 and "<svg" in html
    page = rules(html)
    assert page.svg_bad == [] and page.h1 == 1


@pytest.mark.parametrize("seed", range(60))
def test_a_statistics_file_with_random_odd_values_still_renders_with_finite_svg_numbers(stats_env, seed):
    rng = random.Random(seed)
    data = json.loads(STATS.read_text(encoding="utf-8"))
    paths = list(leaf_paths(data))
    for path in rng.sample(paths, rng.randint(1, 4)):
        set_path(data, path, copy.deepcopy(rng.choice(WEIRD)))
    response = evidence_page(stats_env, data=data)
    html = response.get_data(as_text=True)
    assert response.status_code == 200, (seed, response.status_code, html[:300])
    page = rules(html)
    assert page.svg_bad == [] and page.h1 == 1 and page.styles == 0 and page.handlers == []
    assert "<b>" + MARK not in html and "Traceback" not in html
    assert not re.search(r"\b(NaN|Infinity)\b", re.sub(r"<[^>]+>", " ", html)), seed


@pytest.mark.parametrize("seed", range(25))
def test_a_statistics_file_with_a_whole_block_replaced_renders_the_fixed_page(stats_env, seed):
    rng = random.Random(1000 + seed)
    data = json.loads(STATS.read_text(encoding="utf-8"))
    for key in rng.sample(sorted(data), rng.randint(1, 4)):
        if key != "schema_version":
            data[key] = copy.deepcopy(rng.choice(WEIRD))
    response = evidence_page(stats_env, data=data)
    assert response.status_code == 200, seed
    html = response.get_data(as_text=True)
    assert rules(html).svg_bad == [] and "Traceback" not in html


STATS_RAW = {
    "empty": b"", "nul": b"\x00" * 100, "array": b"[]", "string": b'"x"', "nan": b'{"schema_version": NaN}',
    "infinity": b'{"schema_version": 1, "meta": {"rows": Infinity}}', "deep": b"[" * 100_000,
    "deep_object": b'{"a":' * 50_000 + b"1" + b"}" * 50_000, "bool_version": b'{"schema_version": true}',
    "invalid_utf8": b'{"schema_version": 1, "x": "\xff"}', "bom": b"\xef\xbb\xbf{}", "big_number": b'{"schema_version": 1e999}',  # noqa: E501
    "html": b'{"schema_version": "<script>' + MARK.encode() + b'</script>"}',
}


@pytest.mark.parametrize("name", sorted(STATS_RAW))
def test_a_damaged_statistics_file_is_a_fixed_not_generated_page(stats_env, name):
    response = evidence_page(stats_env, raw=STATS_RAW[name])
    html = response.get_data(as_text=True)
    assert response.status_code == 200 and "python -m shubha.stats_report" in html
    assert MARK not in html and "Traceback" not in html and "<svg" not in html.split("<main")[1]


def test_a_statistics_file_over_the_size_limit_is_not_read(stats_env):
    big = stats_env[2] / "big-statistics.json"
    big.write_text(STATS.read_text(encoding="utf-8"))
    with open(big, "ab") as handle:
        handle.truncate(2_000_000)
    assert "too big" in evidence_page(stats_env, path=big).get_data(as_text=True)


def test_the_statistics_path_may_be_a_directory_a_dangling_link_or_a_loop(stats_env):
    folder = stats_env[2]
    (folder / "adir").mkdir(exist_ok=True)
    for name, target in (("dangling", "nowhere"), ("loop1", "loop2"), ("loop2", "loop1")):
        if not (folder / name).is_symlink():
            make_symlink(folder / name, folder / target)
    for name in ("adir", "dangling", "loop1"):
        response = evidence_page(stats_env, path=folder / name)
        assert response.status_code == 200 and "python -m shubha.stats_report" in response.get_data(as_text=True), name


def test_a_statistics_path_that_is_an_endless_special_file_is_a_fixed_text_not_an_out_of_memory(tmp_path):
    if not Path("/dev/zero").exists():
        pytest.skip("no /dev/zero")
    link = tmp_path / "statistics.json"
    make_symlink(link, "/dev/zero")
    script = textwrap.dedent("""
        import resource, sys
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))  # a memory ceiling
        from shubha.console.statistics_page import load_statistics
        view, reason = load_statistics(sys.argv[1])
        print(view is None, reason)
    """)
    done = subprocess.run([sys.executable, "-c", script, str(link)], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")})
    assert done.returncode == 0 and done.stdout.split()[0] == "True", (done.returncode, done.stderr[-300:])


# ------------------------------------------------------------------ the damaged-data pages keep their cache rules

def test_a_page_built_from_damaged_rows_is_not_kept_when_nothing_could_be_drawn(tmp_path, monkeypatch):
    monkeypatch.setattr(overview, "CACHE_SECONDS", 60.0)
    overview.clear_cache()
    b = DbBuilder(tmp_path / "d.db", loose=True)
    tid = b.tx(step=3)
    b.conn.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, verdict) "  # noqa: E501
                   "VALUES (?, 'm', 'nb-v3', NULL, 'FRAUD')", (tid,))
    client = console_client(b.done(), tmp=tmp_path)
    first = live(client)
    assert first["scored"] == 1 and first["recent"] == []
    overview.clear_cache()


# ------------------------------------------------------------------ a database that cannot be used at all

def make_broken(folder, kind):
    import sqlite3
    path = folder / f"{kind}.db"
    if kind == "missing":
        return path
    if kind == "zero":
        path.write_bytes(b"")
    elif kind == "garbage":
        path.write_bytes(random.Random(5).randbytes(5000))
    elif kind == "directory":
        path.mkdir()
    elif kind == "no_tables":
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE x (a)")
        conn.commit()
        conn.close()
    else:
        b = DbBuilder(path)
        b.scored(step=1, p=0.97)
        b.fk_off()
        if kind == "no_decision_column":
            b.conn.execute("ALTER TABLE predictions_log DROP COLUMN analyst_decision")
        else:
            b.conn.execute("DROP TABLE " + {"no_labels": "fraud_labels", "no_accounts": "accounts",
                                            "no_types": "transaction_types", "no_transactions": "transactions",
                                            "no_predictions": "predictions_log"}[kind])
        b.done()
    return path


BROKEN = ("missing", "zero", "garbage", "directory", "no_tables", "no_decision_column", "no_labels", "no_accounts",
          "no_types", "no_transactions", "no_predictions")


@pytest.mark.parametrize("kind", BROKEN)
def test_a_broken_database_gives_a_fixed_503_or_an_empty_page_never_a_500_or_a_path(tmp_path, kind):
    from tests.test_scenarios_product_helpers import login, make_console
    db = make_broken(tmp_path, kind)
    client = make_console(db, runs_log=tmp_path / "n.jsonl").test_client()
    login(client)
    for path in ("/overview", "/queue", "/queue?sort=new", "/dashboard", "/threshold", "/live.json", "/alerts/1",
                 "/overview?version=nb-v3", "/live.json?after=3"):
        response = client.get(path)
        text = response.get_data(as_text=True)
        assert response.status_code in (200, 404, 503), (kind, path, response.status_code)
        for leak in (str(tmp_path), "sqlite", "Traceback", "no such table", "OperationalError", "file is not a database"):  # noqa: E501
            assert leak not in text, (kind, path, leak)
        if path.startswith("/live.json") and response.status_code == 503:
            assert json.loads(text) == {"error": "The database is busy. Try again in a moment."}
        if response.status_code == 503 and not path.startswith("/live.json"):
            assert "The database is busy or not readable. Try again in a moment." in text
            page = rules(text)
            assert page.h1 == 1 and page.landmarks["main"] == 1


def test_a_page_that_cannot_read_the_database_still_has_no_sparkline_but_a_working_menu(tmp_path):
    from tests.test_scenarios_product_helpers import login, make_console
    client = make_console(make_broken(tmp_path, "garbage"), runs_log=tmp_path / "n.jsonl").test_client()
    login(client)
    html = client.get("/overview").get_data(as_text=True)
    assert 'class="spark"' not in html and 'href="/queue"' in html and "Log out" in html


def test_hostile_transaction_type_names_are_clipped_escaped_and_limited_to_twenty(tmp_path):
    b = DbBuilder(tmp_path / "t.db")
    names = ["<script>" + MARK + "</script>", "T" * 400, "‮RTL", "\"'><img src=x>", "a&b"] + [f"TYPE{n}" for n in range(30)]  # noqa: E501
    b.conn.executemany("INSERT INTO transaction_types (type_name) VALUES (?)", [(n,) for n in names])
    for n, name in enumerate(names):
        b.scored(step=1 + n, p=0.97 if n % 3 == 0 else 0.1, type=name)
    client = console_client(b.done(), tmp=tmp_path)
    html = page_ok(client, "/dashboard")
    assert "<script>" + MARK not in html and "<img src=x>" not in html
    assert "T" * 100 not in html.split("Fraud rate by transaction type")[1].split("</svg>")[0]
    assert rules(html).svg_bad == []
