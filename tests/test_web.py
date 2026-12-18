import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from shubha.web.app import create_app
from tests.sim_helpers import API_FIELDS, EVERYDAY, sim_body, sim_row

SCHEMA = Path(__file__).resolve().parents[1] / "src" / "shubha" / "db" / "schema.sql"

VALID = sim_body()  # a takeover-like transfer; the 14 fields of docs/sim_spec.md the API reads


class FakeModel:
    """Same interface the web app needs from the real model (see the agreement line in app.py)."""

    model_name = "fake"
    model_version = "fake-0.1"
    threshold = 0.5

    def __init__(self, probability=0.9, reasons=("a new device from another country",), error=None):
        self.probability = probability
        self.reasons = list(reasons)
        self.error = error

    def score_transaction(self, tx):
        if self.error:
            raise self.error
        return self.probability, self.reasons


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "test.db"
    with closing(sqlite3.connect(path)) as conn:  # closing(): `with connect()` alone does not close it
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
    return path


def make_client(db_path, model=None):
    return create_app(db_path, model or FakeModel()).test_client()


@pytest.fixture
def client(db_path):
    return make_client(db_path)


def count_rows(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute("SELECT COUNT(*) FROM predictions_log").fetchone()[0]


# ---- the 5 required tests ----

def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_valid_score_returns_exactly_5_keys(client, db_path):
    response = client.post("/score", json=VALID)
    assert response.status_code == 200
    data = response.get_json()
    assert set(data) == {"prediction_id", "probability", "verdict", "reasons", "model_version"}
    assert isinstance(data["prediction_id"], int) and not isinstance(data["prediction_id"], bool)
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("SELECT prediction_id FROM predictions_log").fetchall() == [(data["prediction_id"],)]
    assert data["verdict"] == "FRAUD"
    assert data["probability"] == 0.9
    assert data["model_version"] == "fake-0.1"


def test_successful_prediction_creates_exactly_one_row(client, db_path):
    client.post("/score", json=VALID)
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT transaction_id, model_name, model_version, fraud_probability, verdict, reasons, "
            "analyst_decision, reviewed_at, created_at FROM predictions_log"
        ).fetchall()
    assert len(rows) == 1
    tx_id, name, version, prob, verdict, reasons, decision, reviewed, created = rows[0]
    assert (tx_id, name, version, prob, verdict) == (None, "fake", "fake-0.1", 0.9, "FRAUD")
    assert json.loads(reasons) == ["a new device from another country"]
    assert decision is None and reviewed is None
    assert created is not None  # filled by the database default


def test_missing_field_returns_400_and_logs_nothing(client, db_path):
    body = {k: v for k, v in VALID.items() if k != "amount"}
    response = client.post("/score", json=body)
    assert response.status_code == 400
    assert "amount" in response.get_json()["error"]
    assert count_rows(db_path) == 0


def test_unknown_type_returns_400(client, db_path):
    response = client.post("/score", json={**VALID, "type": "GIFT"})
    assert response.status_code == 400
    assert "error" in response.get_json()
    assert count_rows(db_path) == 0


# ---- extra validation tests ----

@pytest.mark.parametrize("changes", [
    {"amount": -1},                  # negative
    {"amount_vs_avg": -0.01},
    {"amount": "2400"},              # number sent as text
    {"amount": None},
    {"amount": True},                # bool must not pass as a number
    {"amount_vs_avg": True},
    {"step": True},
    {"step": 0},                     # step must be 1 or more
    {"step": 721},                   # and at most 720
    {"step": 1.5},                   # step must be a whole number
    {"new_device": 2},               # a flag is 0 or 1
    {"new_device": True},
    {"new_device": 1.0},
    {"new_recipient": "1"},
    {"tx_count_1h": -1},
    {"tx_count_1h": 2.5},
    {"failed_logins_24h": None},
    {"recipient_reports": True},
    {"sender_account_age_days": -1},
    {"recipient_account_age_days": 10 ** 9},
    {"location_change": "mars"},     # not in the list
    {"location_change": "Foreign"},  # wrong case
    {"location_change": 5},
    {"channel": ""},
    {"channel": None},
    {"kyc_level": "gold"},
    {"type": "transfer"},            # wrong case
    {"type": "DEBIT"},               # a PaySim type, not a Shubha-Sim type
    {"type": None},
    {"amount": 10 ** 400},           # integer too big for a float
])
def test_invalid_values_return_400_and_log_nothing(client, db_path, changes):
    response = client.post("/score", json={**VALID, **changes})
    assert response.status_code == 400
    assert response.get_json()["error"]
    assert count_rows(db_path) == 0


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_return_400(client, db_path, literal):
    for field, value in (("amount", "2400.0"), ("amount_vs_avg", "3.1")):
        raw = json.dumps(VALID).replace(f'"{field}": {value}', f'"{field}": {literal}')
        assert literal in raw  # the replacement really happened
        response = client.post("/score", data=raw, content_type="application/json")
        assert response.status_code == 400
    assert count_rows(db_path) == 0


@pytest.mark.parametrize("raw", ["", "not json", "{", "[1, 2]", "null", '"text"'])
def test_empty_or_malformed_body_returns_400(client, db_path, raw):
    response = client.post("/score", data=raw, content_type="application/json")
    assert response.status_code == 400
    assert "error" in response.get_json()
    assert count_rows(db_path) == 0


def test_body_without_json_content_type_returns_400(client):
    assert client.post("/score", data="step=1").status_code == 400


# ---- verdict and threshold ----

@pytest.mark.parametrize("probability, verdict", [(0.5, "FRAUD"), (0.4999, "NOT_FRAUD"), (1, "FRAUD"), (0,
    "NOT_FRAUD")])
def test_verdict_follows_the_model_threshold(db_path, probability, verdict):
    response = make_client(db_path, FakeModel(probability=probability)).post("/score", json=VALID)
    assert response.status_code == 200
    assert response.get_json()["verdict"] == verdict


# ---- failures inside the server: 500, and nothing is logged ----

def test_model_exception_returns_500_and_logs_nothing(db_path):
    client = make_client(db_path, FakeModel(error=RuntimeError("boom")))
    response = client.post("/score", json=VALID)
    assert response.status_code == 500
    assert "boom" not in response.get_data(as_text=True)  # internal details are not leaked
    assert count_rows(db_path) == 0


@pytest.mark.parametrize("probability", [1.5, -0.1, float("nan"), "0.9", None, True])
def test_invalid_model_probability_returns_500_and_logs_nothing(db_path, probability):
    response = make_client(db_path, FakeModel(probability=probability)).post("/score", json=VALID)
    assert response.status_code == 500
    assert count_rows(db_path) == 0


def test_invalid_model_reasons_return_500(db_path):
    model = FakeModel()
    model.reasons = "not a list"
    assert make_client(db_path, model).post("/score", json=VALID).status_code == 500
    assert count_rows(db_path) == 0


def test_database_error_returns_500(tmp_path):
    empty_db = tmp_path / "empty.db"
    sqlite3.connect(empty_db).close()  # a database file with no predictions_log table
    response = make_client(empty_db).post("/score", json=VALID)
    assert response.status_code == 500
    assert response.get_json()["error"]


def test_deleted_database_returns_500_and_is_not_recreated(client, db_path):
    db_path.unlink()  # the file disappears after the app was started
    response = client.post("/score", json=VALID)
    assert response.status_code == 500
    assert not db_path.exists()  # never silently replaced by an empty database


def test_sql_injection_text_is_stored_as_plain_text(client, db_path):
    evil = "x'); DROP TABLE predictions_log; --"
    assert client.post("/score", json={**VALID, "nameOrig": evil}).status_code == 200  # an extra field is ignored
    assert client.post("/score", json={**VALID, "channel": evil}).status_code == 400   # and a known field is checked
    assert count_rows(db_path) == 1  # the table still exists


# ---- review fixes: every error is JSON, and request sizes are capped ----

def test_deeply_nested_json_gets_a_json_400_and_logs_nothing(client, db_path):
    body = "[" * 7_000 + "]" * 7_000  # 14 KB: under the size cap, far deeper than Python can parse
    response = client.post("/score", data=body, content_type="application/json")
    assert response.status_code == 400 and response.is_json
    assert "error" in response.get_json() and count_rows(db_path) == 0


def test_unknown_route_and_wrong_method_return_json(client):
    for response in (client.get("/nope"), client.get("/score"), client.post("/health")):
        assert response.status_code in (404, 405) and response.is_json
        assert set(response.get_json()) == {"error"}


def test_oversized_body_is_refused_with_json_and_logs_nothing(client, db_path):
    response = client.post("/score", json={**VALID, "note": "C" * 50_000})
    assert response.status_code in (400, 413) and response.is_json
    assert count_rows(db_path) == 0


def test_a_long_text_in_a_checked_field_is_refused_and_extra_fields_are_not_stored(client, db_path):
    response = client.post("/score", json={**VALID, "channel": "a" * 5000})
    assert response.status_code == 400 and "channel" in response.get_json()["error"]
    assert client.post("/score", json={**VALID, "nameOrig": "C" * 5000}).status_code == 200  # ignored, not stored
    assert count_rows(db_path) == 1


def test_a_body_over_the_size_cap_is_refused_before_parsing(client, db_path):
    response = client.post("/score", data="[" * 200_000 + "]" * 200_000, content_type="application/json")
    assert response.status_code == 413 and response.is_json and count_rows(db_path) == 0


def test_405_keeps_the_allow_header(client):
    response = client.get("/score")
    assert response.status_code == 405 and response.is_json
    assert "POST" in response.headers["Allow"]


# ---- linking a prediction to a stored transaction (optional field transaction_id) ----

def store_transaction(db_path, tx=VALID):
    """Insert one transaction like the loader would; return its transaction_id."""
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute("INSERT OR IGNORE INTO transaction_types (type_name) VALUES (?)", (tx["type"],))
            for name in ("C0000001", "C0000002"):
                conn.execute("INSERT OR IGNORE INTO accounts (account_name) VALUES (?)", (name,))
            columns = ", ".join(API_FIELDS[3:])
            marks = ", ".join("?" * len(API_FIELDS[3:]))
            cursor = conn.execute(
                "INSERT INTO transactions (step, type_id, amount, sender_id, receiver_id, old_balance_orig, "
                "new_balance_orig, old_balance_dest, new_balance_dest, " + columns + ") VALUES (?, "
                "(SELECT type_id FROM transaction_types WHERE type_name = ?), ?, "
                "(SELECT account_id FROM accounts WHERE account_name = 'C0000001'), "
                "(SELECT account_id FROM accounts WHERE account_name = 'C0000002'), 1.0, 1.0, 1.0, 1.0, "
                + marks + ")",
                (tx["step"], tx["type"], tx["amount"], *[tx[name] for name in API_FIELDS[3:]]),
            )
            return cursor.lastrowid


def logged_transaction_ids(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        return [row[0] for row in conn.execute("SELECT transaction_id FROM predictions_log ORDER BY prediction_id")]


def test_a_stored_transaction_is_linked_in_predictions_log(db_path, client):
    transaction_id = store_transaction(db_path)
    response = client.post("/score", json={**VALID, "transaction_id": transaction_id})
    assert response.status_code == 200
    assert set(response.get_json()) == {"prediction_id", "probability", "verdict", "reasons", "model_version"}
    assert logged_transaction_ids(db_path) == [transaction_id]


def test_a_typed_in_transaction_still_has_no_link(db_path, client):
    store_transaction(db_path)
    assert client.post("/score", json=VALID).status_code == 200
    assert logged_transaction_ids(db_path) == [None]


def test_the_model_never_sees_the_transaction_id(db_path):
    seen = []

    class Spy(FakeModel):
        def score_transaction(self, tx):
            seen.append(dict(tx))
            return super().score_transaction(tx)

    transaction_id = store_transaction(db_path)
    client = make_client(db_path, Spy())
    assert client.post("/score", json={**VALID, "transaction_id": transaction_id}).status_code == 200
    assert seen and "transaction_id" not in seen[0]


def test_an_unknown_transaction_id_is_404_and_nothing_is_saved(db_path, client):
    store_transaction(db_path)
    response = client.post("/score", json={**VALID, "transaction_id": 999})
    assert response.status_code == 404
    assert count_rows(db_path) == 0


@pytest.mark.parametrize("change", [{"amount": 2401.0}, {"type": "CASH_OUT"}, {"step": 4}] + [
    {name: (value + 1 if isinstance(value, (int, float)) and not isinstance(value, bool) else value)}
    for name, value in VALID.items() if name not in ("step", "amount", "type", "location_change", "channel",
                                                     "kyc_level", "new_device", "new_recipient")
] + [{"location_change": "same_city"}, {"channel": "ussd"}, {"kyc_level": "verified"}, {"new_device": 0},
     {"new_recipient": 0}])
def test_a_request_that_does_not_match_the_stored_transaction_is_400(db_path, client, change):
    transaction_id = store_transaction(db_path)
    response = client.post("/score", json={**VALID, **change, "transaction_id": transaction_id})
    assert response.status_code == 400
    assert "does not match" in response.get_json()["error"]
    assert count_rows(db_path) == 0


def test_rounding_noise_in_the_numbers_is_accepted(db_path, client):
    tx = {**VALID, "amount": 9839.64, "amount_vs_avg": 3.1234}
    transaction_id = store_transaction(db_path, tx)
    noisy = {**tx, "amount": 9839.640000001, "amount_vs_avg": 3.1234000000001, "transaction_id": transaction_id}
    assert client.post("/score", json=noisy).status_code == 200


@pytest.mark.parametrize("bad", [0, -1, "1", "1; DROP TABLE predictions_log", 1.5, True, None, [1], 2**63])
def test_a_bad_transaction_id_is_400(db_path, client, bad):
    store_transaction(db_path)
    response = client.post("/score", json={**VALID, "transaction_id": bad})
    assert response.status_code == 400
    assert "transaction_id" in response.get_json()["error"]
    assert count_rows(db_path) == 0


def test_looking_up_a_transaction_changes_nothing_else(db_path, client):
    transaction_id = store_transaction(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        before = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    client.post("/score", json={**VALID, "transaction_id": transaction_id})
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == before == 1


def test_a_database_without_the_transactions_table_gives_a_safe_500(tmp_path):
    path = tmp_path / "partial.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(
            "CREATE TABLE predictions_log (prediction_id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id INTEGER, "
            "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, model_name TEXT NOT NULL, "
            "model_version TEXT NOT NULL, "
            "fraud_probability REAL NOT NULL, verdict TEXT NOT NULL, reasons TEXT, analyst_decision TEXT, "
            "reviewed_at TEXT);"
        )
    response = make_client(path).post("/score", json={**VALID, "transaction_id": 1})
    assert response.status_code == 500
    assert response.get_json() == {"error": "The transaction could not be looked up."}
    assert ("sqlite" not in response.get_data(as_text=True).lower()
            and "no such table" not in response.get_data(as_text=True))


def test_deleting_the_transaction_later_keeps_the_prediction_and_clears_the_link(db_path, client):
    transaction_id = store_transaction(db_path)
    client.post("/score", json={**VALID, "transaction_id": transaction_id})
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            conn.execute("DELETE FROM transactions WHERE transaction_id = ?", (transaction_id,))
    assert count_rows(db_path) == 1
    assert logged_transaction_ids(db_path) == [None]


def test_a_transaction_loaded_by_the_real_loader_can_be_linked(tmp_path):
    import pandas as pd

    from shubha.db.load import load_csv

    csv = tmp_path / "sample.csv"
    from tests.sim_helpers import CSV_COLUMNS
    pd.DataFrame([
        sim_row(1, "PAYMENT", 98.4, orig="C0000100", dest="M0000200", features=EVERYDAY),
        sim_row(3, "TRANSFER", 2400.0, fraud=1, orig="C0000300", dest="C0000400"),
    ], columns=CSV_COLUMNS).to_csv(csv, index=False)
    db = tmp_path / "loaded.db"
    load_csv(csv, db)
    with closing(sqlite3.connect(db)) as conn:
        loaded_id = conn.execute(
            "SELECT t.transaction_id FROM transactions t JOIN accounts a ON a.account_id = t.sender_id "
            "WHERE a.account_name = ?", ("C0000300",)
        ).fetchone()[0]
    client = make_client(db)
    assert client.post("/score", json={**VALID, "transaction_id": loaded_id}).status_code == 200
    other = 1 if loaded_id != 1 else 2  # the other loaded row is a different transaction: a mismatch
    assert client.post("/score", json={**VALID, "transaction_id": other}).status_code == 400
    assert client.post("/score", json={**VALID, "transaction_id": 3}).status_code == 404
    assert logged_transaction_ids(db)[0] == loaded_id

# ---- API key (Authorization: Bearer) ----

KEY = "test-key-0123456789"


def key_client(db_path, key=KEY):
    return create_app(db_path, FakeModel(), api_key=key).test_client()


def bearer(key=KEY):
    return {"Authorization": f"Bearer {key}"}


def test_score_with_the_right_key_works(db_path):
    response = key_client(db_path).post("/score", json=VALID, headers=bearer())
    assert response.status_code == 200
    assert count_rows(db_path) == 1


def test_scheme_name_is_not_case_sensitive(db_path):
    response = key_client(db_path).post("/score", json=VALID, headers={"Authorization": f"bearer {KEY}"})
    assert response.status_code == 200


@pytest.mark.parametrize("headers", [
    {},                                              # no header
    {"Authorization": ""},
    {"Authorization": "Bearer"},                     # no token
    {"Authorization": "Bearer "},
    {"Authorization": KEY},                          # no scheme
    {"Authorization": f"Basic {KEY}"},               # wrong scheme
    {"Authorization": "Bearer wrong-key-0123456789"},
    {"Authorization": f"Bearer {KEY}x"},             # one character too many
    {"Authorization": f"Bearer {KEY[:-1]}"},         # one character too few
    {"Authorization": "Bearer caf\u00e9-key-0123456789"},  # non-ASCII must be a 401, never a 500
    {"X-API-Key": KEY},                              # only the Authorization header counts
])
def test_missing_or_wrong_key_is_401_and_nothing_is_saved(db_path, headers):
    response = key_client(db_path).post("/score", json=VALID, headers=headers)
    assert response.status_code == 401
    assert response.get_json() == {"error": "Unauthorized"}
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert count_rows(db_path) == 0


def test_the_key_is_checked_before_the_body(db_path):
    client = key_client(db_path)
    assert client.post("/score", data="not json", content_type="application/json").status_code == 401
    assert client.post("/score", json={"step": 0}).status_code == 401
    assert client.post("/score", data="not json", content_type="application/json", headers=bearer()).status_code == 400


def test_a_401_never_shows_the_key(db_path):
    response = key_client(db_path).post("/score", json=VALID, headers={"Authorization": "Bearer wrong-key-0123456789"})
    assert KEY not in response.get_data(as_text=True)
    assert "wrong-key" not in response.get_data(as_text=True)


def test_health_needs_no_key(db_path):
    assert key_client(db_path).get("/health").status_code == 200


def test_without_api_key_the_check_is_off(db_path):
    assert create_app(db_path, FakeModel()).test_client().post("/score", json=VALID).status_code == 200


@pytest.mark.parametrize("bad", ["", "   ", 123, b"key"])
def test_create_app_refuses_an_unusable_api_key(db_path, bad):
    with pytest.raises(ValueError):
        create_app(db_path, FakeModel(), api_key=bad)


def test_the_key_is_needed_even_when_a_transaction_id_is_sent(db_path):
    transaction_id = store_transaction(db_path)
    client = key_client(db_path)
    body = {**VALID, "transaction_id": transaction_id}
    assert client.post("/score", json=body).status_code == 401
    assert count_rows(db_path) == 0
    assert client.post("/score", json=body, headers=bearer()).status_code == 200
    assert logged_transaction_ids(db_path) == [transaction_id]


def test_the_app_module_documents_the_model_contract():
    """The module docstring states what create_app needs from a model, in neutral words."""
    import shubha.web.app as app_module

    for name in (".model_name", ".model_version", ".threshold", ".score_transaction"):
        assert name in app_module.__doc__, name
    # the file starts with the docstring: no leftover agreement comment above it
    assert Path(app_module.__file__).read_text(encoding="utf-8").startswith('"""')


# ---- analyst decisions: POST /decisions ----

DECISION_KEYS = {"prediction_id", "decision", "reviewed_at", "model_version"}


def score_id(client, headers=None, **extra):
    """Score VALID (plus extra fields) and return the prediction_id."""
    response = client.post("/score", json={**VALID, **extra}, headers=headers)
    assert response.status_code == 200
    return response.get_json()["prediction_id"]


def stored_decision(db_path, prediction_id):
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute(
            "SELECT analyst_decision, reviewed_at FROM predictions_log WHERE prediction_id = ?", (prediction_id,)
        ).fetchone()


def count_decisions(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute("SELECT COUNT(*) FROM predictions_log WHERE analyst_decision IS NOT NULL").fetchone()[0]


def test_score_then_decide_stores_the_decision(client, db_path):
    from datetime import datetime

    prediction_id = score_id(client)
    response = client.post("/decisions", json={"prediction_id": prediction_id, "decision": "fraud"})
    assert response.status_code == 200
    data = response.get_json()
    assert set(data) == DECISION_KEYS
    assert data["prediction_id"] == prediction_id and data["decision"] == "fraud"
    assert data["model_version"] == "fake-0.1"
    parsed = datetime.strptime(data["reviewed_at"], "%Y-%m-%d %H:%M:%S")  # same format as created_at (UTC)
    with closing(sqlite3.connect(db_path)) as conn:
        created_at, same_or_later = conn.execute(
            "SELECT created_at, reviewed_at >= created_at FROM predictions_log WHERE prediction_id = ?", (prediction_id,
            )
        ).fetchone()
    assert abs((parsed - datetime.strptime(created_at, "%Y-%m-%d %H:%M:%S")).total_seconds()) < 60
    assert same_or_later == 1  # text comparison works because both columns use one format
    assert stored_decision(db_path, prediction_id) == ("fraud", data["reviewed_at"])


@pytest.mark.parametrize("decision", ["fraud", "legitimate"])
def test_both_decisions_work(client, db_path, decision):
    prediction_id = score_id(client)
    response = client.post("/decisions", json={"prediction_id": prediction_id, "decision": decision})
    assert response.status_code == 200 and response.get_json()["decision"] == decision
    assert stored_decision(db_path, prediction_id)[0] == decision


def test_a_second_decision_is_409_and_changes_nothing(client, db_path):
    prediction_id = score_id(client)
    assert client.post("/decisions", json={"prediction_id": prediction_id, "decision": "fraud"}).status_code == 200
    before = stored_decision(db_path, prediction_id)
    for decision in ("legitimate", "fraud"):
        response = client.post("/decisions", json={"prediction_id": prediction_id, "decision": decision})
        assert response.status_code == 409
        assert response.get_json() == {"error": "This prediction already has a decision."}
    assert stored_decision(db_path, prediction_id) == before


def test_an_unknown_prediction_id_is_404_and_nothing_changes(client, db_path):
    prediction_id = score_id(client)
    response = client.post("/decisions", json={"prediction_id": prediction_id + 1, "decision": "fraud"})
    assert response.status_code == 404
    assert response.get_json() == {"error": "No prediction has this prediction_id."}
    assert count_decisions(db_path) == 0 and count_rows(db_path) == 1


BAD_DECISION_BODIES = [
    {"prediction_id": "{id}", "decision": "fraud", "extra": 1},
    {"decision": "fraud"},
    {"prediction_id": "{id}"},
    *[{"prediction_id": bad, "decision": "fraud"} for bad in (0, -1, "1", 1.5, True, None, 2**63)],
    *[{"prediction_id": "{id}", "decision": bad}
      for bad in ("Fraud", "FRAUD", "maybe", "", 1, None, "fraud'; DROP TABLE predictions_log; --")],
]


@pytest.mark.parametrize("body", BAD_DECISION_BODIES, ids=lambda b: json.dumps(b))
def test_bad_decision_bodies_are_400_and_write_nothing(client, db_path, body):
    prediction_id = score_id(client)
    body = {k: (prediction_id if v == "{id}" else v) for k, v in body.items()}
    response = client.post("/decisions", json=body)
    assert response.status_code == 400
    assert response.get_json()["error"]
    assert count_rows(db_path) == 1 and count_decisions(db_path) == 0  # the table still exists, nothing written


def test_error_sentences_name_the_field(client):
    prediction_id = score_id(client)
    assert "prediction_id" in client.post("/decisions", json={"prediction_id": 0,
                                                              "decision": "fraud"}).get_json()["error"]
    assert "decision" in client.post("/decisions", json={"prediction_id": prediction_id,
                                                         "decision": "x"}).get_json()["error"]
    assert "prediction_id" in client.post("/decisions", json={"decision": "fraud"}).get_json()["error"]
    assert "decision" in client.post("/decisions", json={"prediction_id": prediction_id}).get_json()["error"]


@pytest.mark.parametrize("raw", ["", "not json", "{", "[1, 2]", "null", '"text"'])
def test_decision_body_that_is_not_a_json_object_is_400(client, db_path, raw):
    score_id(client)
    response = client.post("/decisions", data=raw, content_type="application/json")
    assert response.status_code == 400 and response.get_json()["error"]
    assert count_decisions(db_path) == 0


def test_deeply_nested_decision_body_is_400(client, db_path):
    score_id(client)
    response = client.post("/decisions", data="[" * 7_000 + "]" * 7_000, content_type="application/json")
    assert response.status_code == 400 and response.is_json and count_decisions(db_path) == 0


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong-key-0123456789"}, {"Authorization": KEY}])
def test_decisions_without_the_right_key_are_401_and_write_nothing(db_path, headers):
    client = key_client(db_path)
    prediction_id = score_id(client, headers=bearer())
    response = client.post("/decisions", json={"prediction_id": prediction_id, "decision": "fraud"}, headers=headers)
    assert response.status_code == 401
    assert response.get_json() == {"error": "Unauthorized"}
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert count_decisions(db_path) == 0


def test_decisions_check_the_key_before_the_body(db_path):
    client = key_client(db_path)
    assert client.post("/decisions", data="not json", content_type="application/json").status_code == 401
    assert client.post("/decisions", json={"prediction_id": 0}).status_code == 401
    assert client.post("/decisions", data="not json", content_type="application/json",
                       headers=bearer()).status_code == 400


def test_decisions_with_the_right_key_work(db_path):
    client = key_client(db_path)
    prediction_id = score_id(client, headers=bearer())
    response = client.post("/decisions", json={"prediction_id": prediction_id, "decision": "legitimate"},
                           headers=bearer())
    assert response.status_code == 200
    assert stored_decision(db_path, prediction_id)[0] == "legitimate"


def test_a_decision_can_be_joined_to_the_fraud_label_of_its_transaction(db_path, client):
    transaction_id = store_transaction(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute("INSERT INTO fraud_labels (transaction_id, is_fraud, is_flagged_fraud) VALUES (?, 1, 0)",
                         (transaction_id,))
    prediction_id = score_id(client, transaction_id=transaction_id)
    assert client.post("/decisions", json={"prediction_id": prediction_id, "decision": "fraud"}).status_code == 200
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT p.analyst_decision, f.is_fraud FROM predictions_log p "
            "JOIN fraud_labels f ON f.transaction_id = p.transaction_id WHERE p.prediction_id = ?",
            (prediction_id,),
        ).fetchall()
    assert rows == [("fraud", 1)]


def test_decisions_on_a_database_without_predictions_log_is_a_safe_500(tmp_path):
    empty_db = tmp_path / "empty.db"
    sqlite3.connect(empty_db).close()
    response = make_client(empty_db).post("/decisions", json={"prediction_id": 1, "decision": "fraud"})
    assert response.status_code == 500
    assert response.get_json() == {"error": "The decision could not be saved."}
    text = response.get_data(as_text=True).lower()
    assert "sqlite" not in text and "no such table" not in text


def test_decisions_on_a_deleted_database_is_500_and_not_recreated(client, db_path):
    db_path.unlink()
    response = client.post("/decisions", json={"prediction_id": 1, "decision": "fraud"})
    assert response.status_code == 500
    assert not db_path.exists()


def test_get_decisions_is_405_json_with_allow_header(client):
    response = client.get("/decisions")
    assert response.status_code == 405 and response.is_json
    assert "POST" in response.headers["Allow"]


def test_a_decision_changes_only_its_own_prediction(client, db_path):
    first, second = score_id(client), score_id(client)
    assert first != second
    response = client.post("/decisions", json={"prediction_id": second, "decision": "legitimate"})
    assert response.status_code == 200 and response.get_json()["prediction_id"] == second
    assert stored_decision(db_path, first) == (None, None)
    assert stored_decision(db_path, second)[0] == "legitimate"
