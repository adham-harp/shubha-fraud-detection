"""Scenario tests for the loader and replay on a tiny hand-written CSV (no real data is read)."""

import csv
import sqlite3
import sys
from contextlib import closing

import pytest

from shubha.db import load
from shubha.db.load import load_csv
from shubha.replay import CONSOLE_LAST_STEP, replay, replay_by_step

COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
           "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]

# Deliberately NOT in step order, with shared accounts and one step above the console range.
ROWS = [
    [3, "PAYMENT", 50.0, "C1", 500.0, 450.0, "M1", 0.0, 0.0, 0, 0],
    [1, "TRANSFER", 900.0, "C2", 900.0, 0.0, "C3", 10.0, 910.0, 1, 0],
    [3, "CASH_OUT", 900.0, "C3", 910.0, 10.0, "C4", 0.0, 900.0, 1, 1],
    [1, "CASH_IN", 20.5, "C1", 450.0, 470.5, "C5", 1.0, 0.0, 0, 0],
    [240, "DEBIT", 5.0, "C4", 900.0, 895.0, "C1", 470.5, 475.5, 0, 0],
    [2, "PAYMENT", 12.25, "C1", 470.5, 458.25, "M1", 0.0, 0.0, 0, 0],
    [241, "TRANSFER", 77.0, "C5", 100.0, 23.0, "C2", 0.0, 77.0, 0, 0],
    [720, "CASH_OUT", 10.0, "C2", 50.0, 40.0, "C5", 5.0, 15.0, 0, 0],
    [1, "PAYMENT", 1.0, "C6", 1.0, 0.0, "M1", 0.0, 0.0, 0, 0],
]


def write_csv(path, rows=ROWS, columns=COLUMNS):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)
    return path


@pytest.fixture
def csv_path(tmp_path):
    return write_csv(tmp_path / "tiny.csv")


@pytest.fixture
def db_path(tmp_path, csv_path):
    path = tmp_path / "tiny.db"
    load_csv(csv_path, path)
    return path


def query(db_path, sql, params=()):
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute(sql, params).fetchall()


# ---- loader ----

def test_loader_refuses_an_existing_database_without_rebuild_and_leaves_it_byte_identical(db_path, csv_path):
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute("INSERT INTO predictions_log (model_name, model_version, fraud_probability, verdict) "
                         "VALUES ('m', 'v', 0.5, 'FRAUD')")
    before = db_path.read_bytes()
    with pytest.raises(FileExistsError):
        load_csv(csv_path, db_path)
    assert db_path.read_bytes() == before
    assert not db_path.with_name(db_path.name + ".loading").exists()


def test_loader_command_line_without_rebuild_exits_with_an_error_and_keeps_the_file(db_path, csv_path, monkeypatch):
    before = db_path.read_bytes()
    monkeypatch.setattr(sys, "argv", ["load", "--input", str(csv_path), "--db", str(db_path)])
    with pytest.raises(SystemExit) as exit_info:
        load.main()
    assert exit_info.value.code != 0
    assert db_path.read_bytes() == before


def test_rebuild_replaces_the_database_and_drops_old_predictions(db_path, csv_path):
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute("INSERT INTO predictions_log (model_name, model_version, fraud_probability, verdict) "
                         "VALUES ('m', 'v', 0.5, 'FRAUD')")
    counts = load_csv(csv_path, db_path, overwrite=True)
    assert counts["transactions"] == len(ROWS)
    assert query(db_path, "SELECT COUNT(*) FROM predictions_log") == [(0,)]


def test_table_counts_match_the_csv(tmp_path, csv_path):
    counts = load_csv(csv_path, tmp_path / "counts.db")
    assert counts == {
        "transaction_types": len({row[1] for row in ROWS}),
        "accounts": len({row[3] for row in ROWS} | {row[6] for row in ROWS}),
        "transactions": len(ROWS),
        "fraud_labels": len(ROWS),
    }


def test_fraud_and_flag_totals_match_the_csv(db_path):
    assert query(db_path, "SELECT SUM(is_fraud), SUM(is_flagged_fraud) FROM fraud_labels") == [
        (sum(r[9] for r in ROWS), sum(r[10] for r in ROWS))]


def test_an_account_used_as_sender_and_receiver_is_stored_once(db_path):
    assert query(db_path, "SELECT COUNT(*) FROM accounts WHERE account_name = 'C1'") == [(1,)]
    names = [r[0] for r in query(db_path, "SELECT account_name FROM accounts")]
    assert len(names) == len(set(names))
    # C1 sends rows 1, 4 and 6 and receives row 5: every one of them must use the same account id
    c1 = query(db_path, "SELECT account_id FROM accounts WHERE account_name = 'C1'")[0][0]
    assert query(db_path, "SELECT COUNT(*) FROM transactions WHERE sender_id = ?", (c1,)) == [(3,)]
    assert query(db_path, "SELECT COUNT(*) FROM transactions WHERE receiver_id = ?", (c1,)) == [(1,)]


def test_every_row_keeps_its_values_and_csv_order_in_the_transaction_id(db_path):
    stored = query(
        db_path,
        "SELECT t.transaction_id, t.step, tt.type_name, t.amount, s.account_name, t.old_balance_orig, "
        "t.new_balance_orig, r.account_name, t.old_balance_dest, t.new_balance_dest, f.is_fraud, f.is_flagged_fraud "
        "FROM transactions t JOIN transaction_types tt ON tt.type_id = t.type_id "
        "JOIN accounts s ON s.account_id = t.sender_id JOIN accounts r ON r.account_id = t.receiver_id "
        "JOIN fraud_labels f ON f.transaction_id = t.transaction_id ORDER BY t.transaction_id")
    for number, (got, row) in enumerate(zip(stored, ROWS), start=1):
        step, type_, amount, orig, old_o, new_o, dest, old_d, new_d, fraud, flagged = row
        assert got == (number, step, type_, amount, orig, old_o, new_o, dest, old_d, new_d, fraud, flagged)


def test_loading_in_small_chunks_gives_the_same_data_as_one_big_chunk(tmp_path, csv_path):
    """Account and type ids may differ between chunk sizes, but the rows they resolve to must not."""
    resolved = []
    for name, size in (("big.db", 50_000), ("small.db", 1), ("two.db", 2)):
        load_csv(csv_path, tmp_path / name, chunksize=size)
        resolved.append(query(
            tmp_path / name,
            "SELECT t.transaction_id, t.step, tt.type_name, t.amount, s.account_name, r.account_name, "
            "f.is_fraud FROM transactions t JOIN transaction_types tt ON tt.type_id = t.type_id "
            "JOIN accounts s ON s.account_id = t.sender_id JOIN accounts r ON r.account_id = t.receiver_id "
            "JOIN fraud_labels f ON f.transaction_id = t.transaction_id ORDER BY t.transaction_id"))
    assert resolved[0] == resolved[1] == resolved[2]
    assert len(resolved[0]) == len(ROWS)


def test_identical_csv_rows_are_kept_as_separate_transactions(tmp_path):
    path = write_csv(tmp_path / "dup.csv", [ROWS[0], ROWS[0], ROWS[0]])
    counts = load_csv(path, tmp_path / "dup.db")
    assert counts["transactions"] == 3 and counts["accounts"] == 2 and counts["transaction_types"] == 1


def test_a_csv_with_only_a_header_loads_an_empty_database(tmp_path):
    path = write_csv(tmp_path / "empty.csv", [])
    counts = load_csv(path, tmp_path / "empty.db")
    assert set(counts.values()) == {0}


def test_a_csv_without_a_required_column_creates_no_database(tmp_path):
    path = write_csv(tmp_path / "bad.csv", [r[:-1] for r in ROWS], COLUMNS[:-1])
    with pytest.raises(ValueError, match="isFlaggedFraud"):
        load_csv(path, tmp_path / "bad.db")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bad.csv"]


def test_a_missing_csv_creates_no_database(tmp_path):
    with pytest.raises(OSError):
        load_csv(tmp_path / "nothing.csv", tmp_path / "x.db")
    assert not (tmp_path / "x.db").exists()


def test_the_loaded_database_has_the_five_tables_and_foreign_keys_hold(db_path):
    tables = {r[0] for r in query(db_path, "SELECT name FROM sqlite_master WHERE type = 'table' "
                                           "AND name NOT LIKE 'sqlite_%'")}
    assert tables == {"transaction_types", "accounts", "transactions", "fraud_labels", "predictions_log"}
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)


# ---- replay ----

def test_replay_is_ordered_by_step_then_transaction_id(db_path):
    got = [(t["step"], t["transaction_id"]) for t in replay(db_path, 1, 720)]
    assert got == sorted(got)
    assert len(got) == len(ROWS)
    steps = [s for s, _ in got]
    assert steps == sorted(r[0] for r in ROWS)


def test_rows_of_the_same_step_keep_their_load_order(db_path):
    ids_step_1 = [t["transaction_id"] for t in replay(db_path, 1, 1)]
    assert ids_step_1 == [2, 4, 9]  # CSV rows 2, 4 and 9 are in step 1


def test_replay_default_stops_at_step_250_and_includes_it(db_path):
    got = list(replay(db_path))
    assert max(t["step"] for t in got) == CONSOLE_LAST_STEP == 240
    assert {t["transaction_id"] for t in got} == {1, 2, 3, 4, 5, 6, 9}
    assert not any(t["step"] > 240 for t in got)


def test_replay_never_shows_the_held_out_steps_unless_asked(db_path):
    assert [t["step"] for t in replay(db_path, 241, 720)] == [241, 720]
    with pytest.raises(ValueError):  # the default end is 240, so a start of 241 is refused, not silently empty
        list(replay(db_path, 241))


@pytest.mark.parametrize("start, end", [(5, 1), (241, 240), (720, 1), (2, 1)])
def test_replay_refuses_a_start_after_the_end(db_path, start, end):
    with pytest.raises(ValueError, match="start_step"):
        list(replay(db_path, start, end))


def test_replay_by_step_also_refuses_a_start_after_the_end(db_path):
    with pytest.raises(ValueError):
        list(replay_by_step(db_path, 9, 2))


def test_replay_start_and_end_are_both_inclusive(db_path):
    assert {t["step"] for t in replay(db_path, 2, 3)} == {2, 3}
    assert [t["step"] for t in replay(db_path, 3, 3)] == [3, 3]


def test_replay_of_an_empty_range_is_empty(db_path):
    assert list(replay(db_path, 100, 200)) == []
    assert list(replay(db_path, 0, 0)) == []


def test_replay_by_step_groups_each_hour_in_order(db_path):
    groups = list(replay_by_step(db_path))
    assert [step for step, _ in groups] == [1, 2, 3, 240]
    assert [len(batch) for _, batch in groups] == [3, 1, 2, 1]
    for step, batch in groups:
        assert all(t["step"] == step for t in batch)


def test_replay_by_step_on_an_empty_range_yields_nothing(db_path):
    assert list(replay_by_step(db_path, 500, 600)) == []


def test_replay_rows_have_the_type_name_and_the_stored_numbers(db_path):
    first = next(replay(db_path, 1, 1))
    assert first == {"transaction_id": 2, "step": 1, "type_name": "TRANSFER", "amount": 900.0,
                     "old_balance_orig": 900.0, "new_balance_orig": 0.0,
                     "old_balance_dest": 10.0, "new_balance_dest": 910.0}


def test_replay_changes_nothing_in_the_database(db_path):
    before = db_path.read_bytes()
    list(replay(db_path, 1, 720))
    list(replay_by_step(db_path, 1, 720))
    assert db_path.read_bytes() == before
    assert sorted(p.name for p in db_path.parent.iterdir() if p.name.startswith("tiny.db")) == ["tiny.db"]


def test_replay_of_a_missing_database_fails_and_creates_no_file(tmp_path):
    missing = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError):
        list(replay(missing))
    assert not missing.exists()
    assert list(tmp_path.iterdir()) == [] or [p.name for p in tmp_path.iterdir()] == []


def test_replay_stops_cleanly_when_the_caller_abandons_it_midway(db_path):
    generator = replay(db_path, 1, 720)
    next(generator)
    generator.close()  # must close the connection without raising
