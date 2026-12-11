"""shubha.demo_data: the invented PaySim-shaped DEMO file for the Docker demo."""

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest

from shubha.db.load import REQUIRED_COLUMNS, load_csv
from shubha.demo_data import (
    DEFAULT_ROWS,
    DEFAULT_SEED,
    FRAUD_TYPES,
    MAX_ROWS,
    MIN_ROWS,
    RefusedError,
    generate,
    main,
    write_demo,
)
from shubha.replay_score import main as replay_main
from shubha.web.settings import app_from_env
from tests.test_replay_score import Served

ROOT = Path(__file__).resolve().parents[1]
MODEL = str(ROOT / "models" / "nb_v3.json")
KEY = "demo-test-key-0123456789abcdef"
TYPES = {"PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"}


@pytest.fixture(scope="module")
def demo():
    return generate(DEFAULT_ROWS, DEFAULT_SEED)


def test_columns_are_the_eleven_clean_csv_columns_in_order(demo):
    assert list(demo.columns) == REQUIRED_COLUMNS
    assert len(REQUIRED_COLUMNS) == 11


def test_default_size_and_minimum(demo):
    assert len(demo) == 5000 >= MIN_ROWS == 1000


def test_steps_are_only_1_to_250_and_every_step_has_rows_in_order(demo):
    assert demo["step"].min() == 1 and demo["step"].max() == 250
    assert demo["step"].nunique() == 250
    assert demo["step"].is_monotonic_increasing


def test_fraud_only_in_transfer_and_cash_out_and_it_empties_the_sender(demo):
    fraud = demo[demo["isFraud"] == 1]
    assert len(fraud) > 50
    assert set(fraud["type"]) == set(FRAUD_TYPES)
    assert (fraud["oldbalanceOrg"] == fraud["amount"]).all() and (fraud["newbalanceOrig"] == 0).all()
    assert set(demo["isFraud"]) == {0, 1}
    assert not set(demo.loc[~demo["type"].isin(FRAUD_TYPES), "isFraud"]) - {0}


def test_legitimate_rows_are_not_all_perfectly_separable(demo):
    legit = demo[demo["isFraud"] == 0]
    emptying = (legit["oldbalanceOrg"] == legit["amount"]) & (legit["newbalanceOrig"] == 0) & legit["type"].isin(
        FRAUD_TYPES)
    assert emptying.sum() > 0


def test_all_five_types_appear_and_values_are_sane(demo):
    assert set(demo["type"]) == TYPES
    for column in ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        assert (demo[column] >= 0).all() and demo[column].notna().all()
    assert (demo["amount"] > 0).all()
    assert (demo["isFlaggedFraud"] == 0).all()
    assert demo.duplicated().sum() == 0


def test_fraud_amounts_are_larger_than_legitimate_ones(demo):
    risky = demo[demo["type"].isin(FRAUD_TYPES)]
    assert risky.loc[risky["isFraud"] == 1, "amount"].median() > 3 * risky.loc[risky["isFraud"] == 0, "amount"].median()


def test_payments_go_to_merchants_and_the_rest_to_customers(demo):
    assert demo.loc[demo["type"] == "PAYMENT", "nameDest"].str.startswith("M").all()
    assert demo.loc[demo["type"] != "PAYMENT", "nameDest"].str.startswith("C").all()
    assert demo["nameOrig"].str.fullmatch(r"C\d{9}").all()
    assert demo["nameOrig"].is_unique


def test_same_seed_gives_the_same_file_and_another_seed_a_different_one():
    first = generate(2000, 3)
    assert first.equals(generate(2000, 3))
    assert not first.equals(generate(2000, 4))


def test_the_written_file_is_identical_for_the_same_arguments(tmp_path):
    write_demo(tmp_path / "a.csv", 1500, 11)
    write_demo(tmp_path / "b.csv", 1500, 11)
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()


@pytest.mark.parametrize("rows", [0, 999, MAX_ROWS + 1, -5, 1000.5, "5000", None, True])
def test_bad_row_counts_are_refused(rows):
    with pytest.raises(ValueError):
        generate(rows, 7)


@pytest.mark.parametrize("seed", [-1, 1.5, "7", None, True])
def test_bad_seeds_are_refused(seed):
    with pytest.raises(ValueError):
        generate(1000, seed)


def test_limits_are_accepted():
    assert len(generate(MIN_ROWS, 0)) == MIN_ROWS


def test_never_overwrites_an_existing_file(tmp_path):
    target = tmp_path / "demo.csv"
    target.write_text("keep me", encoding="utf-8")
    with pytest.raises(RefusedError):
        write_demo(target)
    assert target.read_text(encoding="utf-8") == "keep me"
    assert main(["--out", str(target)]) == 2
    assert list(tmp_path.iterdir()) == [target]


def test_refuses_a_leftover_part_file_a_missing_folder_and_real_data_names(tmp_path, capsys):
    (tmp_path / "x.csv.part").write_text("old", encoding="utf-8")
    assert main(["--out", str(tmp_path / "x.csv")]) == 2
    assert main(["--out", str(tmp_path / "missing" / "x.csv")]) == 2
    for name in ("clean.csv", "train_sample.csv", "test_natural.csv", "console_range.csv", "CLEAN.CSV"):
        assert main(["--out", str(tmp_path / name)]) == 2
        assert not (tmp_path / name).exists()
    assert "Traceback" not in capsys.readouterr().err


def test_refuses_a_symlink_output(tmp_path):
    target = tmp_path / "real.csv"
    target.write_text("keep", encoding="utf-8")
    link = tmp_path / "link.csv"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symbolic links are not allowed here")
    with pytest.raises(RefusedError):
        write_demo(link)
    assert target.read_text(encoding="utf-8") == "keep"


def test_a_bad_argument_writes_no_file(tmp_path, capsys):
    assert main(["--out", str(tmp_path / "d.csv"), "--rows", "10"]) == 2
    assert list(tmp_path.iterdir()) == []
    assert "rows must be" in capsys.readouterr().err


def test_cli_writes_a_labelled_demo_file(tmp_path, capsys):
    assert main(["--out", str(tmp_path / "demo.csv"), "--rows", "1200", "--seed", "5"]) == 0
    out = capsys.readouterr().out
    assert "DEMO" in out and "not PaySim" in out and "1,200" in out
    assert len(pd.read_csv(tmp_path / "demo.csv")) == 1200
    assert not list(tmp_path.glob("*.part"))


def test_the_file_round_trips_through_pandas_unchanged(tmp_path, demo):
    write_demo(tmp_path / "d.csv", DEFAULT_ROWS, DEFAULT_SEED)
    back = pd.read_csv(tmp_path / "d.csv")
    assert list(back.columns) == REQUIRED_COLUMNS
    assert back["amount"].round(2).equals(demo["amount"].round(2))
    assert back["isFraud"].tolist() == demo["isFraud"].tolist()


def test_the_real_loader_accepts_it_and_nothing_is_outside_the_console_range(tmp_path, demo):
    write_demo(tmp_path / "demo.csv", 2000, 1)
    counts = load_csv(tmp_path / "demo.csv", tmp_path / "demo.db")
    assert counts["transactions"] == 2000 and counts["fraud_labels"] == 2000 and counts["transaction_types"] == 5
    with closing(sqlite3.connect(tmp_path / "demo.db")) as conn:
        assert conn.execute("SELECT MIN(step), MAX(step) FROM transactions").fetchone() == (1, 250)
        assert conn.execute("SELECT COUNT(*) FROM fraud_labels WHERE is_fraud = 1").fetchone()[0] > 0


def test_replay_score_accepts_it_with_the_real_model_and_the_real_api(tmp_path, monkeypatch, capsys):
    write_demo(tmp_path / "demo.csv", 1000, 7)
    db = tmp_path / "demo.db"
    load_csv(tmp_path / "demo.csv", db)
    monkeypatch.setenv("SHUBHA_API_KEY", KEY)
    served = Served(app_from_env({"SHUBHA_DB": str(db), "SHUBHA_MODEL": MODEL, "SHUBHA_API_KEY": KEY}))
    try:
        code = replay_main(["--db", str(db), "--api-url", served.url, "--model-version", "nb-v3", "--steps", "1-250"])
    finally:
        served.stop()
    out = capsys.readouterr().out
    assert code == 0 and KEY not in out
    scored = int(re.search(r"^scored: (\d+)", out, re.M).group(1))
    fraud = int(re.search(r"^FRAUD: (\d+)", out, re.M).group(1))
    assert scored == 1000
    assert 0 < fraud < scored  # the console has alerts to show, and not everything is an alert
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT COUNT(DISTINCT transaction_id) FROM predictions_log").fetchone()[0] == 1000
        assert conn.execute("SELECT DISTINCT model_version FROM predictions_log").fetchall() == [("nb-v3",)]


# ---------------------------------------------------------------- demo numbers must never reach a document

RESULT_DOCS = ("final_report.md", "results.md", "statistics.md", "experiments.md", "feature_search.md", "extras.md",
               "data_split.md", "requirements.md")


@pytest.mark.parametrize("name", RESULT_DOCS)
def test_result_documents_do_not_cite_demo_files(name):
    path = ROOT / "docs" / name
    if not path.exists():
        pytest.skip(f"docs/{name} does not exist yet")
    text = path.read_text(encoding="utf-8")
    for forbidden in ("demo.csv", "demo_data", "DEMO DATA", "demo database"):
        assert forbidden not in text, f"docs/{name} mentions {forbidden!r}: demo numbers must never be reported"


def test_the_experiment_log_and_notebooks_have_no_demo_run():
    log = (ROOT / "experiments" / "runs.jsonl").read_text(encoding="utf-8")
    assert "demo" not in log.lower()
    for line in log.splitlines():
        assert "demo" not in json.loads(line).get("name", "").lower()
    for notebook in (ROOT / "notebooks").glob("*.ipynb"):
        assert "demo.csv" not in notebook.read_text(encoding="utf-8")


def test_the_demo_module_says_it_is_not_paysim():
    doc = (ROOT / "src" / "shubha" / "demo_data.py").read_text(encoding="utf-8").split('"""')[1]
    assert doc.startswith("DEMO DATA") and "Nothing made here is PaySim" in doc and "seed" in doc
