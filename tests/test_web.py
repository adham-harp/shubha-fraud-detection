import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from shubha.web.app import create_app

SCHEMA = Path(__file__).resolve().parents[1] / "src" / "shubha" / "db" / "schema.sql"

VALID = {
    "step": 1,
    "type": "TRANSFER",
    "amount": 181.0,
    "nameOrig": "C1305486145",
    "oldbalanceOrg": 181.0,
    "newbalanceOrig": 0.0,
    "nameDest": "C553264065",
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
}


class FakeModel:
    """Same interface the web app needs from the real model (see the agreement line in app.py)."""

    model_name = "fake"
    model_version = "fake-0.1"
    threshold = 0.5

    def __init__(self, probability=0.9, reasons=("amount equals the whole balance",), error=None):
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


def test_valid_score_returns_exactly_4_keys(client):
    response = client.post("/score", json=VALID)
    assert response.status_code == 200
    data = response.get_json()
    assert set(data) == {"probability", "verdict", "reasons", "model_version"}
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
    assert json.loads(reasons) == ["amount equals the whole balance"]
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
    {"oldbalanceDest": -0.01},
    {"amount": "181"},               # number sent as text
    {"amount": None},
    {"amount": True},                # bool must not pass as a number
    {"step": True},
    {"step": 0},                     # step must be 1 or more
    {"step": 1.5},                   # step must be a whole number
    {"nameOrig": ""},                # empty text
    {"nameDest": "   "},
    {"nameOrig": 123},               # wrong kind of value
    {"type": "transfer"},            # wrong case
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
    raw = json.dumps(VALID).replace('"amount": 181.0', f'"amount": {literal}')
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

@pytest.mark.parametrize("probability, verdict", [(0.5, "FRAUD"), (0.4999, "NOT_FRAUD"), (1, "FRAUD"), (0, "NOT_FRAUD")])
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
    assert client.post("/score", json={**VALID, "nameOrig": evil}).status_code == 200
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
    response = client.post("/score", json={**VALID, "nameOrig": "C" * 50_000})
    assert response.status_code in (400, 413) and response.is_json
    assert count_rows(db_path) == 0


@pytest.mark.parametrize("name", ["nameOrig", "nameDest"])
def test_overlong_account_names_are_refused(client, db_path, name):
    response = client.post("/score", json={**VALID, name: "C" * 101})
    assert response.status_code == 400 and name in response.get_json()["error"]
    assert client.post("/score", json={**VALID, name: "C" * 100}).status_code == 200
    assert count_rows(db_path) == 1


def test_a_body_over_the_size_cap_is_refused_before_parsing(client, db_path):
    response = client.post("/score", data="[" * 200_000 + "]" * 200_000, content_type="application/json")
    assert response.status_code == 413 and response.is_json and count_rows(db_path) == 0


def test_405_keeps_the_allow_header(client):
    response = client.get("/score")
    assert response.status_code == 405 and response.is_json
    assert "POST" in response.headers["Allow"]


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
