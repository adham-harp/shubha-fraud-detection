"""Scenario 5b: the charts for every shape of data (steps, alert shares, decision shares).

Every inline SVG must keep its marks inside its own viewBox and every table must add up to the counts of the
funnel; the same data is read from the Overview, the Performance page and live.json.
"""
import random
import re

import pytest

from shubha.console import overview
from tests.test_scenarios_product_helpers import (
    DbBuilder,
    body,
    check_agreement,
    console_client,
    fresh_cache,
    funnel,
    live,
    overview_figures,
    rules,
    snapshot,
    timeline,
)


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    """The 3 second cache has its own tests elsewhere; here every test must see its own writes at once."""
    yield from fresh_cache(monkeypatch)


STEP_PATTERNS = {
    "one_step": [1], "last_step": [250], "edges": [1, 250], "all": list(range(1, 251)), "middle": [125],
    "gap": [1, 2, 3, 200, 201], "every_tenth": list(range(1, 251, 10)), "two_apart": [100, 102],
}
ALERT_SHARES = {"none": 0.0, "some": 0.2, "all": 1.0}
DECISION_SHARES = {"none": 0.0, "half": 0.5, "all": 1.0}


def shaped(tmp_path, steps, alert_share, decision_share, per_step=3, seed=7):
    rng = random.Random(seed)
    b = DbBuilder(tmp_path / "shape.db")
    for step in steps:
        for _ in range(per_step):
            alert = rng.random() < alert_share
            decided = alert and rng.random() < decision_share
            b.scored(step=step, p=0.97 if alert else round(rng.random() * 0.8, 3),
                     decision=rng.choice(("fraud", "legitimate")) if decided else None,
                     type=rng.choice(("TRANSFER", "CASH_OUT", "PAYMENT")))
    return console_client(b.done(), tmp=tmp_path)


def inside_the_boxes(html):
    """Every rect/line/text of every inline SVG with a viewBox lies inside it (a small tolerance for strokes)."""
    problems = []
    for svg in re.findall(r"<svg\b[^>]*viewBox=\"([^\"]+)\"[^>]*>(.*?)</svg>", html, re.S):
        left, top, width, height = (float(v) for v in svg[0].split())
        for tag, attrs in re.findall(r"<(rect|line|text|circle)\b([^>]*)>", svg[1]):
            values = {k: float(v) for k, v in re.findall(r'\s(x|y|x1|x2|y1|y2|cx|cy|width|height)="(-?[\d.]+)"', attrs)}
            if tag == "rect" and {"x", "y", "width", "height"} <= set(values):
                if values["x"] < -0.01 or values["y"] < -0.01 or values["x"] + values["width"] > width + 0.01 \
                        or values["y"] + values["height"] > height + 0.01:
                    problems.append((tag, values, svg[0]))
            for key in ("x", "x1", "x2", "cx"):
                if key in values and not -0.01 <= values[key] <= width + 0.01:
                    problems.append((tag, key, values[key], svg[0]))
            for key in ("y", "y1", "y2", "cy"):
                if key in values and not -0.01 <= values[key] <= height + 0.01:
                    problems.append((tag, key, values[key], svg[0]))
    return problems


@pytest.mark.parametrize("decisions", DECISION_SHARES)
@pytest.mark.parametrize("alerts", ALERT_SHARES)
@pytest.mark.parametrize("pattern", STEP_PATTERNS)
def test_every_shape_of_data_gives_charts_inside_their_boxes_and_numbers_that_agree(tmp_path, pattern, alerts, decisions):  # noqa: E501
    client = shaped(tmp_path, STEP_PATTERNS[pattern], ALERT_SHARES[alerts], DECISION_SHARES[decisions])
    snap = snapshot(client)
    scored, found, decided = check_agreement(snap)
    assert scored == 3 * len(STEP_PATTERNS[pattern])
    assert [s for s, _, _ in snap["timeline"]] == STEP_PATTERNS[pattern]
    for path in ("/dashboard",):
        html = body(client, path)
        assert inside_the_boxes(html) == [], (path, inside_the_boxes(html)[:2])
        page = rules(html)
        assert page.svg_bad == [] and page.h1 == 1
    if alerts == "none":
        assert found == 0 and "No alert was raised" in body(client, "/dashboard")
    if alerts == "all":
        assert found == scored
    if found and decisions == "all":
        assert decided == found and snap["queue_total"] == 0


@pytest.mark.parametrize("seed", range(12))
def test_random_data_keeps_every_page_in_agreement(tmp_path, seed):
    rng = random.Random(seed)
    steps = sorted(rng.sample(range(1, 251), rng.randint(1, 40)))
    client = shaped(tmp_path, steps, rng.random(), rng.random(), per_step=rng.randint(1, 5), seed=seed)
    check_agreement(snapshot(client))
    assert inside_the_boxes(body(client, "/dashboard")) == []


def test_two_hundred_and_fifty_steps_of_fifty_rows_keep_the_timeline_table_complete(tmp_path):
    client = shaped(tmp_path, range(1, 251), 0.3, 0.2, per_step=2)
    rows = timeline(body(client, "/dashboard"))
    assert len(rows) == 250 and rows[0][0] == 1 and rows[-1][0] == 250
    assert sum(r[1] for r in rows) == funnel(body(client, "/dashboard"))["scored"] == 500


def test_the_strip_shows_the_150_newest_of_a_thousand_and_says_so(tmp_path):
    b = DbBuilder(tmp_path / "many.db")
    for n in range(1000):
        b.scored(step=1 + n % 250, p=0.97 if n % 100 == 99 else 0.05, sender=f"S{n}", receiver=f"R{n % 7}")
    client = console_client(b.done(), tmp=tmp_path)
    ov = overview_figures(client)
    assert ov["scored"] == 1000 and ov["bars"] == 150 and ov["table_rows"] == 150
    assert overview.overview_view(client.application.shubha_db, "nb-v3")["shown"] == 150
    assert [i["id"] for i in live(client)["recent"]] == list(range(851, 1001))
    assert ov["caps"] == 2, "the alerts at ids 900 and 1000"


def test_the_strip_query_walks_the_newest_predictions_and_does_not_read_every_transaction(tmp_path):
    from contextlib import closing

    from shubha.console import overview, queries
    from tests.test_scenarios_product_helpers import bulk_database
    db = bulk_database(tmp_path / "plan.db", 3000)
    with closing(queries.connect(db)) as conn:
        plan = " | ".join(row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + overview.RECENT_SQL,
                                                          ("nb-v3", 1, 250, overview.FETCH_ROWS)))
    assert "idx_tx_step" not in plan and "TEMP B-TREE" not in plan, plan
