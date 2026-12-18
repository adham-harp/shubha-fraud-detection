"""shubha.replay_score --pace: a pause after each scored transaction; validated; not timed; not on a skip."""
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from shubha import replay_score
from shubha.replay_score import MAX_PACE_SECONDS, UsageError, main, parse_pace
from tests.test_replay_score import KEY, ROWS, Served, make_db, real_app


@pytest.fixture(autouse=True)
def key_env(monkeypatch):
    monkeypatch.setenv("SHUBHA_API_KEY", KEY)


@pytest.fixture
def stack(tmp_path):
    db = make_db(tmp_path / "pace.db")
    served = Served(real_app(db))
    yield db, served.url
    served.stop()


@pytest.fixture
def sleeps(monkeypatch):
    """Replace the clock of replay_score: sleeping records the pause and returns at once."""
    calls = []
    import time
    monkeypatch.setattr(replay_score, "time", SimpleNamespace(perf_counter=time.perf_counter,
                                                               sleep=lambda seconds: calls.append(seconds)))
    return calls


def run_cli(capsys, db, url, *extra, steps="1-2"):
    code = main(["--db", str(db), "--api-url", url, "--model-version=nb-v4", f"--steps={steps}", *extra])
    captured = capsys.readouterr()
    assert KEY not in captured.out + captured.err and "Traceback" not in captured.err
    return code, captured.out, captured.err


def count(db, sql="SELECT COUNT(*) FROM predictions_log"):
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(sql).fetchone()[0]


# ---------------------------------------------------------------- the value

@pytest.mark.parametrize("text, value", [("0", 0.0), ("0.0", 0.0), ("0.2", 0.2), ("1", 1.0), ("2.5", 2.5),
                                         ("5", 5.0), ("5.0", 5.0), ("00.5", 0.5), ("4.999999", 4.999999)])
def test_parse_pace_accepts_plain_numbers_from_0_to_5(text, value):
    assert parse_pace(text) == value


@pytest.mark.parametrize("text", ["-1", "-0.1", "5.1", "5.000001", "6", "10", "99", "nan", "NaN", "inf", "-inf",
                                  "Infinity",
                                  "1e0", "1e-3", "", " ", " 1", "1 ", "0,2", "abc", "0.2s", "0x1",
                                      "\u0661", "1_0", "+1",
                                  ".5", "5.", "0.1234567", "100", "1.5.2", "--1", "None", "True"])
def test_parse_pace_refuses_everything_else(text):
    with pytest.raises(UsageError):
        parse_pace(text)


def test_parse_pace_refuses_non_text():
    for value in (None, 1, 0.2, [], b"1"):
        with pytest.raises(UsageError):
            parse_pace(value)


def test_the_limit_is_five_seconds():
    assert MAX_PACE_SECONDS == 5.0


@pytest.mark.parametrize("bad", ["-1", "5.1", "nan", "inf", "text", "", "1e1"])
def test_the_command_refuses_a_bad_pace_before_anything_is_sent(stack, capsys, sleeps, bad):
    db, url = stack
    code, out, err = run_cli(capsys, db, url, "--pace", bad)
    assert code == 2 and "--pace must be a plain number of seconds from 0 to 5" in err and out == ""
    assert count(db) == 0 and sleeps == []


def test_a_pace_that_looks_like_an_option_is_refused_by_the_parser(stack, capsys):
    db, url = stack
    with pytest.raises(SystemExit) as stop:
        main(["--db", str(db), "--api-url", url, "--model-version=nb-v4", "--steps=1-2", "--pace", "--steps=1"])
    assert stop.value.code == 2
    capsys.readouterr()
    assert count(db) == 0


def test_the_hostile_text_is_never_echoed(stack, capsys):
    db, url = stack
    code, out, err = run_cli(capsys, db, url, "--pace", "<script>alert(1)</script>")
    assert code == 2 and "<script>" not in err


# ---------------------------------------------------------------- the pause

def test_default_pace_never_sleeps(stack, capsys, sleeps):
    db, url = stack
    code, out, _ = run_cli(capsys, db, url)
    assert code == 0 and "scored: 6" in out and sleeps == []


def test_pace_zero_never_sleeps(stack, capsys, sleeps):
    db, url = stack
    run_cli(capsys, db, url, "--pace", "0")
    assert sleeps == [] and count(db) == len(ROWS)


def test_a_pace_sleeps_once_after_each_scored_row(stack, capsys, sleeps):
    db, url = stack
    code, out, _ = run_cli(capsys, db, url, "--pace", "0.2")
    assert code == 0 and "scored: 6" in out
    assert sleeps == [0.2] * len(ROWS)
    assert count(db) == len(ROWS)


def test_skipped_rows_are_not_paced(stack, capsys, sleeps):
    db, url = stack
    run_cli(capsys, db, url, "--pace", "1", steps="1")           # step 1 has two rows
    assert sleeps == [1.0, 1.0]
    sleeps.clear()
    code, out, _ = run_cli(capsys, db, url, "--pace", "1", steps="1-2")
    assert code == 0 and "skipped (already scored with this model version): 2" in out and "scored: 4" in out
    assert sleeps == [1.0] * 4


def test_the_pause_is_not_part_of_the_reported_timing(stack, capsys, monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(replay_score, "time", SimpleNamespace(perf_counter=lambda: clock["now"],
                                                               sleep=lambda s: clock.update(now=clock["now"] + s)))
    db, url = stack
    code, out, _ = run_cli(capsys, db, url, "--pace", "3")
    assert code == 0 and "seconds: 0.00" in out and clock["now"] == 18.0


def test_an_unreachable_api_stops_before_any_pause(tmp_path, capsys, sleeps):
    db = make_db(tmp_path / "stop.db")
    served = Served(real_app(db))
    url = served.url
    served.stop()
    code, _, _ = run_cli(capsys, db, url, "--pace", "0.5")
    assert code == 2 and sleeps == [] and count(db) == 0                # not reachable at the start: nothing sent


def test_the_rules_of_the_tool_are_unchanged_by_a_pace(stack, capsys, sleeps):
    db, url = stack
    code, _, err = run_cli(capsys, db, url, "--pace", "0.2", steps="241")
    assert code == 2 and "--steps must be within 1 to 240" in err and sleeps == []
    before = count(db, "SELECT COUNT(*) FROM transactions")
    run_cli(capsys, db, url, "--pace", "0.2")
    assert count(db, "SELECT COUNT(*) FROM transactions") == before     # still read-only on the stored rows


def test_the_source_keeps_the_read_only_database_and_has_one_sleep():
    with open(replay_score.__file__, encoding="utf-8") as handle:
        text = handle.read()
    assert "mode=ro" in text and "--pace" in text and "time.sleep(pace)" in text
    assert text.count("time.sleep(") == 1
