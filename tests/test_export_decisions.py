"""shubha.export_decisions: the decisions of one model version as a CSV; offline, read-only, never overwriting."""
import ast
import csv
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from shubha import export_decisions
from shubha.console import overview
from shubha.export_decisions import UsageError, check_version, main, read_decisions, write_csv
from tests.symlinks import make_symlink
from tests.test_console import build_db, login, make_console

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "shubha" / "export_decisions.py"


def decided_rows():
    # prediction ids 1..8
    return [
        {"p": 0.95, "decision": "fraud", "step": 1},                       # 1 exported
        {"p": 0.95, "decision": "legitimate", "step": 2},                  # 2 exported
        {"p": 0.95, "step": 3},                                            # 3 open: not a decision
        {"p": 0.2, "verdict": "NOT_FRAUD", "step": 4},                     # 4 no decision
        {"p": 0.95, "decision": "fraud", "version": "nb-old", "step": 5},  # 5 another version
        {"p": 0.95, "decision": "fraud", "transaction_id": None},          # 6 typed (no transaction): never exported
        {"p": 0.95, "decision": "fraud", "step": 251},                     # 7 held-out step: never exported
        {"p": 0.95, "decision": "legitimate", "step": 250},                # 8 last console step: exported
    ]


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "export.db"
    build_db(path, decided_rows())
    return path


def run(capsys, *args):
    code = main(list(args))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


# ---------------------------------------------------------------- the file

def test_it_writes_the_header_and_one_row_per_decided_console_transaction(db, tmp_path, capsys):
    out = tmp_path / "d.csv"
    code, text, err = run(capsys, "--db", str(db), "--model-version", "nb-t1", "--out", str(out))
    assert code == 0 and err == ""
    assert read_csv(out) == [["transaction_id", "decision"], ["1", "fraud"], ["2", "legitimate"], ["7", "legitimate"]]
    assert "decisions exported: 3" in text and "fraud: 1" in text and "legitimate: 2" in text
    assert "model version: nb-t1" in text and f"file: {out}" in text


def test_another_version_gives_its_own_decisions(db, tmp_path, capsys):
    out = tmp_path / "old.csv"
    assert run(capsys, "--db", str(db), "--model-version", "nb-old", "--out", str(out))[0] == 0
    assert read_csv(out) == [["transaction_id", "decision"], ["5", "fraud"]]


def test_a_version_without_decisions_gives_a_header_only_file_and_a_note(db, tmp_path, capsys):
    out = tmp_path / "none.csv"
    code, text, _ = run(capsys, "--db", str(db), "--model-version", "nb-none", "--out", str(out))
    assert code == 0 and read_csv(out) == [["transaction_id", "decision"]]
    assert "decisions exported: 0" in text and "only the header" in text


def test_a_transaction_decided_twice_is_exported_once_with_its_latest_decided_prediction(db, tmp_path, capsys):
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, "
                     "verdict, reasons, analyst_decision) VALUES (1, 'f', 'nb-t1', 0.9, 'FRAUD', '[]', 'legitimate')")
        conn.execute("INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, "
                     "verdict, reasons) VALUES (1, 'f', 'nb-t1', 0.9, 'FRAUD', '[]')")           # newest, undecided
        conn.commit()
    out = tmp_path / "twice.csv"
    run(capsys, "--db", str(db), "--model-version", "nb-t1", "--out", str(out))
    rows = read_csv(out)[1:]
    assert [r for r in rows if r[0] == "1"] == [["1", "legitimate"]] and len(rows) == 3


def test_the_rows_are_ordered_by_transaction_id(tmp_path, capsys):
    path = tmp_path / "o.db"
    build_db(path, [{"p": 0.9, "decision": "fraud"} for _ in range(30)])
    out = tmp_path / "o.csv"
    run(capsys, "--db", str(path), "--model-version", "nb-t1", "--out", str(out))
    ids = [int(r[0]) for r in read_csv(out)[1:]]
    assert ids == sorted(ids) == list(range(1, 31))


def test_the_file_never_holds_anything_but_ids_and_the_two_words(db, tmp_path, capsys):
    out = tmp_path / "d.csv"
    run(capsys, "--db", str(db), "--model-version", "nb-t1", "--out", str(out))
    for row in read_csv(out)[1:]:
        assert re.fullmatch(r"[0-9]+", row[0]) and row[1] in ("fraud", "legitimate") and len(row) == 2


# ---------------------------------------------------------------- never overwrite, no half files

def test_an_existing_out_file_is_refused_and_left_untouched(db, tmp_path, capsys):
    out = tmp_path / "keep.csv"
    out.write_text("precious\n")
    code, text, err = run(capsys, "--db", str(db), "--model-version", "nb-t1", "--out", str(out))
    assert code == 2 and text == "" and "never overwrites" in err
    assert out.read_text() == "precious\n"


def test_an_existing_link_as_out_is_refused_too(db, tmp_path, capsys):
    target = tmp_path / "target.csv"
    target.write_text("keep\n")
    link = tmp_path / "link.csv"
    make_symlink(link, target)
    assert run(capsys, "--db", str(db), "--model-version", "nb-t1", "--out", str(link))[0] == 2
    assert target.read_text() == "keep\n"
    dangling = tmp_path / "dangling.csv"
    make_symlink(dangling, tmp_path / "nowhere.csv")
    assert run(capsys, "--db", str(db), "--model-version", "nb-t1", "--out", str(dangling))[0] == 2
    assert not (tmp_path / "nowhere.csv").exists()


def test_the_database_itself_is_never_a_valid_out(db, capsys):
    before = db.read_bytes()
    assert run(capsys, "--db", str(db), "--model-version", "nb-t1", "--out", str(db))[0] == 2
    assert db.read_bytes() == before


def test_an_out_in_a_missing_folder_is_a_plain_error(db, tmp_path, capsys):
    code, _, err = run(capsys, "--db", str(db), "--model-version", "nb-t1", "--out", str(tmp_path / "no" / "d.csv"))
    assert code == 2 and "Traceback" not in err and "could not be created" in err


def test_a_failing_write_removes_the_file_it_created(tmp_path):
    out = tmp_path / "half.csv"

    def rows():
        yield (1, "fraud")
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        write_csv(out, rows())
    assert not out.exists()


def test_a_bad_database_creates_no_out_file(tmp_path, capsys):
    out = tmp_path / "x.csv"
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"this is not a database" * 50)
    assert run(capsys, "--db", str(bad), "--model-version", "nb-t1", "--out", str(out))[0] == 2
    empty = tmp_path / "empty.db"
    sqlite3.connect(empty).close()
    assert run(capsys, "--db", str(empty), "--model-version", "nb-t1", "--out", str(out))[0] == 2
    assert run(capsys, "--db", str(tmp_path / "missing.db"), "--model-version", "nb-t1", "--out", str(out))[0] == 2
    assert not out.exists()


# ---------------------------------------------------------------- arguments

@pytest.mark.parametrize("bad", ["", "a b", "x" * 101, "<script>", "nb;v", "nb\nv", "nb'v", "../x", "nb/v", "١"])
def test_a_bad_model_version_is_refused_without_echo(db, tmp_path, capsys, bad):
    out = tmp_path / "v.csv"
    code, text, err = run(capsys, "--db", str(db), "--model-version", bad, "--out", str(out))
    assert code == 2 and not out.exists() and "<script>" not in err and text == ""


@pytest.mark.parametrize("good", ["nb-v3", "nb_t1", "v1.2", "A" * 100])
def test_check_version_accepts_plain_names(good):
    assert check_version(good) == good


def test_check_version_refuses_non_text():
    for value in (None, 3, b"nb"):
        with pytest.raises(UsageError):
            check_version(value)


def test_every_option_is_required(db, tmp_path, capsys):
    for args in ([], ["--db", str(db)], ["--db", str(db), "--model-version", "nb-t1"],
                 ["--model-version", "nb-t1", "--out", str(tmp_path / "o.csv")]):
        with pytest.raises(SystemExit) as stop:
            main(args)
        assert stop.value.code == 2
    capsys.readouterr()


# ---------------------------------------------------------------- read-only and the answer key

def test_the_database_is_not_changed_and_no_journal_is_left(db, tmp_path, capsys):
    before = db.read_bytes()
    run(capsys, "--db", str(db), "--model-version", "nb-t1", "--out", str(tmp_path / "d.csv"))
    assert db.read_bytes() == before
    assert sorted(p.name for p in db.parent.iterdir() if p.name.startswith("export.db")) == ["export.db"]


def test_the_source_never_names_the_label_table_or_its_columns():
    text = SRC.read_text(encoding="utf-8")
    assert not re.search(r"fraud_labels|is_fraud|is_flagged", text)
    assert "mode=ro" in text and "set_authorizer" in text


def test_the_connection_refuses_every_table_but_the_two(db):
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.set_authorizer(export_decisions._allow_only_the_two_tables)
        assert conn.execute("SELECT COUNT(*) FROM predictions_log").fetchone()[0] == 8
        assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 7
        for table in ("fraud_labels", "accounts", "transaction_types"):
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute(f"SELECT * FROM {table}").fetchall()


def test_the_export_does_not_depend_on_the_labels_or_the_table(tmp_path, capsys):
    outputs = []
    for label in (0, 1):
        path = tmp_path / f"l{label}.db"
        build_db(path, [{**r, "label": label} for r in decided_rows()])
        out = tmp_path / f"l{label}.csv"
        run(capsys, "--db", str(path), "--model-version", "nb-t1", "--out", str(out))
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1]
    with closing(sqlite3.connect(tmp_path / "l0.db")) as conn:
        conn.execute("DROP TABLE fraud_labels")
        conn.commit()
    assert len(read_decisions(tmp_path / "l0.db", "nb-t1")) == 3


def test_a_damaged_decision_value_is_never_exported(db, tmp_path):
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("PRAGMA ignore_check_constraints = ON")
        conn.execute("UPDATE predictions_log SET analyst_decision = 'maybe' WHERE prediction_id = 1")
        conn.commit()
    assert [r[0] for r in read_decisions(db, "nb-t1")] == [2, 7]


# ---------------------------------------------------------------- the layers

def test_no_console_module_imports_the_tool():
    for path in sorted((ROOT / "src" / "shubha" / "console").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] + [a.name for a in node.names] if isinstance(node, ast.ImportFrom)
                     else [])
            assert not any("export_decisions" in n for n in names), path.name


def test_the_tool_imports_no_model_api_or_console_code():
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith(("shubha.ai", "shubha.web", "shubha.console")), node.module
        if isinstance(node, ast.Import):
            assert not any(a.name.startswith(("shubha.ai", "shubha.web", "shubha.console")) for a in node.names)


# ---------------------------------------------------------------- the command shown on the Overview

def test_the_overview_shows_the_command_with_the_version_of_the_page(tmp_path):
    path = tmp_path / "o.db"
    build_db(path, [{"p": 0.95, "version": "nb-v3"}])
    client = make_console(path)
    login(client)
    html = client.get("/overview").get_data(as_text=True)
    command = ("python -m shubha.export_decisions --db data/console.db --model-version nb-v3 "
               "--out decisions-nb-v3.csv")
    assert f"<code>{command}</code>" in html


def test_the_command_on_the_overview_is_one_the_tool_accepts(tmp_path, capsys):
    command = overview.EXPORT_COMMAND.format(version="nb-v3")
    parts = command.split()
    assert parts[:3] == ["python", "-m", "shubha.export_decisions"]
    path = tmp_path / "console.db"
    build_db(path, [{"p": 0.95, "version": "nb-v3", "decision": "fraud"}])
    args = parts[3:]
    args[args.index("--db") + 1] = str(path)
    args[args.index("--out") + 1] = str(tmp_path / "decisions-nb-v3.csv")
    assert main(args) == 0
    assert read_csv(tmp_path / "decisions-nb-v3.csv") == [["transaction_id", "decision"], ["1", "fraud"]]
    capsys.readouterr()


def test_a_hostile_version_in_the_address_never_reaches_the_command(tmp_path):
    path = tmp_path / "o.db"
    build_db(path, [{"p": 0.95}])
    client = make_console(path)
    login(client)
    response = client.get("/overview", query_string={"version": "nb; rm -rf /"})
    assert response.status_code == 400 and "rm -rf" not in response.get_data(as_text=True)


def test_the_template_holds_no_literal_command_and_no_address():
    text = (ROOT / "src/shubha/console/templates/overview.html").read_text(encoding="utf-8")
    assert "export_decisions" not in text and "https://" not in text and "http://" not in text


# ---------------------------------------------------------------- review follow-ups

@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit, MemoryError, RuntimeError])
def test_any_interruption_while_writing_removes_the_file_and_is_raised_again(tmp_path, error):
    out = tmp_path / "half.csv"

    def rows():
        yield (1, "fraud")
        raise error()

    with pytest.raises(error):
        write_csv(out, rows())
    assert not out.exists()


SPLIT_WORDS = ("test split", "no longer unseen", "fresh split", "final evaluation")


def test_the_tool_prints_the_test_split_warning_with_every_run(db, tmp_path, capsys):
    assert main(["--db", str(db), "--model-version", "nb-t1", "--out", str(tmp_path / "o.csv")]) == 0
    out = capsys.readouterr().out
    assert export_decisions.TEST_SPLIT_NOTE in out
    assert all(word in out for word in SPLIT_WORDS)


def test_the_tool_text_and_the_overview_text_carry_the_same_warning(tmp_path):
    for text in (export_decisions.__doc__, export_decisions.TEST_SPLIT_NOTE, overview.EXPORT_NOTE):
        flat = " ".join(text.split())
        assert all(word in flat for word in SPLIT_WORDS), flat[:80]
    path = tmp_path / "o.db"
    build_db(path, [{"p": 0.95, "version": "nb-v3"}])
    client = make_console(path)
    login(client)
    html = client.get("/overview").get_data(as_text=True)
    assert f'<p class="note">{overview.EXPORT_NOTE}</p>' in html
    assert html.index(overview.EXPORT_NOTE) > html.index("export_decisions")        # next to the command


def test_the_readme_and_the_split_document_carry_the_warning_too():
    for name in ("README.md", "docs/data_split.md"):
        text = " ".join((ROOT / name).read_text(encoding="utf-8").split())
        assert "export_decisions" in text and "no longer unseen" in text and "final evaluation" in text, name
