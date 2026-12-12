"""End-to-end scenarios for the scoring API: real models, real schema, real loader, tiny temp CSV/DB."""

import csv
import json
import random
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pytest

from shubha.db.load import load_csv
from shubha.replay import replay
from shubha.web.settings import ConfigError, app_from_env
from tests.old_models import write_v1_model

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
KEY = "scenario-key-0123456789"
AUTH = {"Authorization": f"Bearer {KEY}"}
JSON_HEADERS = {**AUTH, "Content-Type": "application/json"}

COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
           "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]
CSV_ROWS = [
    [1, "PAYMENT", 9839.64, "C1231006815", 170136.0, 160296.36, "M1979787155", 0.0, 0.0, 0, 0],
    [1, "TRANSFER", 181.0, "C1305486145", 181.0, 0.0, "C553264065", 0.0, 0.0, 1, 0],
    [1, "CASH_OUT", 181.0, "C840083671", 181.0, 0.0, "C38997010", 21182.0, 0.0, 1, 0],
    [2, "CASH_IN", 5000.0, "C2", 100.0, 5100.0, "C553264065", 500.0, 0.0, 0, 0],
    [2, "DEBIT", 3.5, "C3", 1000.0, 996.5, "C4", 10.0, 13.5, 0, 0],
    [2, "TRANSFER", 250.0, "C5", 900000.0, 899750.0, "C6", 0.0, 250.0, 0, 0],
    [3, "PAYMENT", 12.0, "C7", 40.0, 28.0, "M2", 0.0, 0.0, 0, 0],
    [3, "TRANSFER", 2500000.0, "C8", 2500000.0, 0.0, "C9", 0.0, 0.0, 1, 0],
    [3, "CASH_OUT", 75000.0, "C10", 75000.0, 0.0, "C11", 100.0, 75100.0, 1, 1],
    [4, "PAYMENT", 1.25, "C12", 3.0, 1.75, "M3", 0.0, 0.0, 0, 0],
    [300, "TRANSFER", 10.0, "C13", 10.0, 0.0, "C14", 0.0, 0.0, 0, 0],  # step 300 is outside the replay range
]
SECRET_MARKERS = ("traceback", "sqlite", "/home", "/tmp", "site-packages", ".py", "file \"", KEY.lower(),
                  "operationalerror", "databaseerror", "no such table", "not a database")


def write_csv(path):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(CSV_ROWS)
    return path


def old_style_model(tmp_path):
    """The repository keeps only models/nb_v3.json. The old format (4 features, threshold 0.5 saved inside, like the
    retired nb-v2) is built in tmp_path with the project's own code, so the API is still tested with both."""
    return write_v1_model(tmp_path / "nb_v2.json", version="nb-v2", threshold=0.5)


def make_env(tmp_path, model="nb_v2", **extra):
    csv_path = write_csv(tmp_path / "tiny.csv")
    db = tmp_path / "shubha.db"
    load_csv(csv_path, db)
    model_path = MODELS / f"{model}.json" if model == "nb_v3" else old_style_model(tmp_path)
    env = {"SHUBHA_DB": str(db), "SHUBHA_MODEL": str(model_path), "SHUBHA_API_KEY": KEY}
    env.update(extra)
    return env


def db_of(env):
    return Path(env["SHUBHA_DB"])


@pytest.fixture(params=["nb_v2", "nb_v3"])
def model_name(request):
    return request.param


@pytest.fixture
def env(tmp_path, model_name):
    return make_env(tmp_path, model_name)


@pytest.fixture
def client(env):
    return app_from_env(env).test_client()


@pytest.fixture
def plain(tmp_path):
    """One old-style (4-feature, nb-v2 format) environment for tests that do not depend on the model."""
    env = make_env(tmp_path)
    return env, app_from_env(env).test_client()


def sql(env, statement, params=()):
    with closing(sqlite3.connect(db_of(env))) as conn:
        return conn.execute(statement, params).fetchall()


def predictions(env):
    return sql(env, "SELECT * FROM predictions_log ORDER BY prediction_id")


def stored_bodies(env, start=1, end=250):
    """Replay the stored transactions in order and return the full API body (with account names) for each."""
    bodies = []
    for tx in replay(db_of(env), start, end):
        row = sql(env, "SELECT s.account_name, r.account_name FROM transactions t "
                       "JOIN accounts s ON s.account_id = t.sender_id JOIN accounts r ON r.account_id = t.receiver_id "
                       "WHERE t.transaction_id = ?", (tx["transaction_id"],))[0]
        bodies.append({"transaction_id": tx["transaction_id"], "step": tx["step"], "type": tx["type_name"],
                       "amount": tx["amount"], "nameOrig": row[0], "oldbalanceOrg": tx["old_balance_orig"],
                       "newbalanceOrig": tx["new_balance_orig"], "nameDest": row[1],
                       "oldbalanceDest": tx["old_balance_dest"], "newbalanceDest": tx["new_balance_dest"]})
    return bodies


def valid_body(**changes):
    body = {"step": 1, "type": "TRANSFER", "amount": 181.0, "nameOrig": "C1305486145", "oldbalanceOrg": 181.0,
            "newbalanceOrig": 0.0, "nameDest": "C553264065", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
    body.update(changes)
    return body


def post(client, path, payload, headers=None):
    data = payload if isinstance(payload, (str, bytes)) else json.dumps(payload)
    return client.post(path, data=data, headers=headers or JSON_HEADERS)


def assert_clean_error(response):
    """An error answer is JSON with only an 'error' sentence that leaks nothing internal."""
    assert response.mimetype == "application/json"
    body = response.get_json()
    assert isinstance(body, dict) and set(body) == {"error"} and isinstance(body["error"], str) and body["error"]
    text = response.get_data(as_text=True).lower()
    for marker in SECRET_MARKERS:
        assert marker not in text, marker


# ---------------------------------------------------------------------------------------------------------
# 1. The analyst workflow
# ---------------------------------------------------------------------------------------------------------

def test_replay_then_score_then_decide_leaves_a_joinable_audit_trail(env, client, model_name):
    bodies = stored_bodies(env)
    assert [b["step"] for b in bodies] == sorted(b["step"] for b in bodies)
    assert len(bodies) == len(CSV_ROWS) - 1  # the step 300 row is not replayed

    answers = {}
    for body in bodies:
        response = post(client, "/score", body)
        assert response.status_code == 200, response.get_data(as_text=True)
        answers[body["transaction_id"]] = response.get_json()

    version = model_name.replace("_", "-")
    alerts = [tid for tid, a in answers.items() if a["verdict"] == "FRAUD"]
    assert alerts, "the three account-emptying transfers should raise at least one alert"
    for tid in alerts:
        truth = sql(env, "SELECT is_fraud FROM fraud_labels WHERE transaction_id = ?", (tid,))[0][0]
        decision = "fraud" if truth else "legitimate"
        response = post(client, "/decisions", {"prediction_id": answers[tid]["prediction_id"], "decision": decision})
        assert response.status_code == 200
        assert response.get_json()["model_version"] == version

    rows = sql(env, "SELECT p.prediction_id, p.transaction_id, p.model_version, p.verdict, p.analyst_decision, "
                    "p.reviewed_at, p.created_at, p.fraud_probability, p.reasons, f.is_fraud "
                    "FROM predictions_log p JOIN fraud_labels f ON f.transaction_id = p.transaction_id "
                    "ORDER BY p.prediction_id")
    assert len(rows) == len(bodies)
    for pid, tid, row_version, verdict, decision, reviewed_at, created_at, probability, reasons, is_fraud in rows:
        answer = answers[tid]
        assert (pid, row_version, verdict) == (answer["prediction_id"], version, answer["verdict"])
        assert probability == pytest.approx(answer["probability"])
        assert json.loads(reasons) == answer["reasons"]
        if verdict == "FRAUD":
            assert decision == ("fraud" if is_fraud else "legitimate")
            assert reviewed_at is not None and reviewed_at >= created_at
        else:
            assert decision is None and reviewed_at is None


def test_two_analysts_scoring_the_same_stored_transaction_get_two_separate_predictions(env, client):
    body = stored_bodies(env)[1]
    first = post(client, "/score", body).get_json()
    second = post(client, "/score", body).get_json()
    assert first["prediction_id"] != second["prediction_id"]
    assert first["probability"] == second["probability"]
    assert len(sql(env, "SELECT 1 FROM predictions_log WHERE transaction_id = ?", (body["transaction_id"],))) == 2


def test_the_step_300_row_can_still_be_scored_when_asked_for_by_id(env, client):
    body = stored_bodies(env, 300, 300)[0]
    assert post(client, "/score", body).status_code == 200


def test_a_decision_is_refused_for_a_prediction_that_never_alerted_only_by_the_one_decision_rule(env, client):
    """The API lets an analyst decide any logged prediction, alerted or not (README: one decision per prediction)."""
    body = stored_bodies(env)[0]
    pid = post(client, "/score", body).get_json()["prediction_id"]
    assert post(client, "/decisions", {"prediction_id": pid, "decision": "legitimate"}).status_code == 200
    assert post(client, "/decisions", {"prediction_id": pid, "decision": "fraud"}).status_code == 409
    assert sql(env, "SELECT analyst_decision FROM predictions_log WHERE prediction_id = ?", (pid,)) == [("legitimate",)]


# ---------------------------------------------------------------------------------------------------------
# 2. Authentication matrix
# ---------------------------------------------------------------------------------------------------------

METHODS = ("GET", "POST", "PUT", "DELETE")
# route -> methods the route allows
ROUTES = {"/health": {"GET"}, "/score": {"POST"}, "/decisions": {"POST"}, "/": set(), "/nothing": set(),
          "/score/": set(), "/health/": set(), "/Score": set(), "/decisions/1": set()}


def request_for(client, method, path, headers):
    if path == "/decisions":
        payload = json.dumps({"prediction_id": 10**9, "decision": "fraud"})
    else:
        payload = json.dumps(valid_body())
    return client.open(path, method=method, data=payload, headers={"Content-Type": "application/json", **headers})


HEADER_CASES = {
    "right key": ({"Authorization": f"Bearer {KEY}"}, True),
    "lower-case scheme": ({"Authorization": f"bearer {KEY}"}, True),
    "upper-case scheme": ({"Authorization": f"BEARER {KEY}"}, True),
    "two spaces": ({"Authorization": f"Bearer  {KEY}"}, True),
    "wrong key": ({"Authorization": "Bearer " + KEY[:-1] + "X"}, False),
    "key with a different case": ({"Authorization": "Bearer " + KEY.upper()}, False),
    "key plus extra text": ({"Authorization": f"Bearer {KEY}extra"}, False),
    "key cut short": ({"Authorization": f"Bearer {KEY[:-1]}"}, False),
    "no header": ({}, False),
    "empty header": ({"Authorization": ""}, False),
    "scheme only": ({"Authorization": "Bearer"}, False),
    "scheme and spaces": ({"Authorization": "Bearer    "}, False),
    "key without scheme": ({"Authorization": KEY}, False),
    "basic scheme": ({"Authorization": f"Basic {KEY}"}, False),
    "token scheme": ({"Authorization": f"Token {KEY}"}, False),
    "very long header": ({"Authorization": "Bearer " + "A" * 20000}, False),
    "very long key prefix": ({"Authorization": "Bearer " + KEY + "A" * 20000}, False),
    "latin-1 text": ({"Authorization": "Bearer clé-0123456789012345"}, False),
    "key in another header": ({"X-Api-Key": KEY}, False),
}


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    """One environment for the whole matrix: it only ever adds rows through accepted /score calls."""
    env = make_env(tmp_path_factory.mktemp("matrix"))
    return env, app_from_env(env).test_client()


@pytest.mark.parametrize("path", sorted(ROUTES))
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("case", sorted(HEADER_CASES))
def test_status_for_every_route_method_and_header_combination(shared, case, method, path):
    env, client = shared
    headers, accepted = HEADER_CASES[case]
    before = predictions(env)
    response = request_for(client, method, path, headers)

    if path not in ("/health", "/score", "/decisions"):
        expected = 404
    elif method not in ROUTES[path]:
        expected = 405
    elif path == "/health":
        expected = 200  # open to everybody
    elif not accepted:
        expected = 401
    elif path == "/score":
        expected = 200
    else:
        expected = 404  # the key is accepted but no prediction with this id exists (id 10**9)
    assert response.status_code == expected, (case, method, path, response.get_data(as_text=True)[:200])
    if expected != 200:
        assert_clean_error(response)
    if expected == 401:
        assert response.headers["WWW-Authenticate"] == "Bearer"
    if expected == 405:
        assert set(response.headers["Allow"].replace(" ", "").split(",")) >= ROUTES[path]
    if not (path == "/score" and expected == 200):
        assert predictions(env) == before  # nothing is written by any other outcome


def test_a_non_ascii_authorization_header_is_a_clean_401(plain):
    env, client = plain
    for value in ("Bearer ключ-secret-0123456789", "Bearer ☃" * 3, " "):
        response = client.post("/score", json=valid_body(),
                               environ_overrides={"HTTP_AUTHORIZATION": value})
        assert response.status_code == 401
        assert_clean_error(response)
    assert predictions(env) == []


def test_an_oversized_body_with_a_wrong_key_is_still_401_not_413(plain):
    env, client = plain
    response = client.post("/score", data=b" " * 20000, headers={"Content-Type": "application/json",
                                                              "Authorization": "Bearer wrong"})
    assert response.status_code == 401


def test_a_401_for_decisions_leaves_every_decision_alone(plain):
    env, client = plain
    pid = post(client, "/score", valid_body()).get_json()["prediction_id"]
    response = post(client, "/decisions", {"prediction_id": pid, "decision": "fraud"},
                    headers={"Authorization": "Bearer nope", "Content-Type": "application/json"})
    assert response.status_code == 401
    assert sql(env, "SELECT analyst_decision, reviewed_at FROM predictions_log") == [(None, None)]


def test_the_health_check_works_with_any_header_including_broken_ones(plain):
    _, client = plain
    for headers in ({}, {"Authorization": "garbage"}, {"Authorization": "Bearer " + "x" * 9000}):
        assert client.get("/health", headers=headers).get_json() == {"status": "ok"}


# ---------------------------------------------------------------------------------------------------------
# 3. Input fuzzing with a seeded generator
# ---------------------------------------------------------------------------------------------------------

NAN_TOKENS = {"__NaN__": "NaN", "__Inf__": "Infinity", "__NegInf__": "-Infinity"}
JUNK = [None, True, False, "", " ", "   ", "x", "TRANSFER", "transfer", "Transfer ", "PAYMENT\u0000", "üñîçødé",
        "☃\U0001F600", "‮", "x" * 100, "x" * 101, "y" * 5000, "'; DROP TABLE predictions_log; --",
        "<script>alert(1)</script>", "../../etc/passwd", "1", "1.5", "0", "-1",
        0, 1, -1, 2, 1.5, -0.0, 0.0, 1e-300, 1e308, 1.7e308, 2**31, 2**63, 2**63 - 1, 2**64, -(2**63),
        10**30, 10**200, [], [1], [[]], {}, {"a": 1}, {"a": {"b": [1, 2, {"c": None}]}},
        "__NaN__", "__Inf__", "__NegInf__"]
SCORE_FIELDS = list(valid_body()) + ["transaction_id"]


def encode(payload):
    text = json.dumps(payload)
    for token, literal in NAN_TOKENS.items():
        text = text.replace(f'"{token}"', literal)
    return text


def random_score_body(rng):
    kind = rng.random()
    if kind < 0.04:
        return rng.choice(["", " ", "null", "true", "[]", "[1,2]", "42", '"text"', "{", "}", "{'a': 1}", "{\"a\":",
                           "ÿþ", "NaN", "{\"step\": 1,}", "[" * 3000 + "]" * 3000,
                           '{"a":' * 2500 + "1" + "}" * 2500])
    body = valid_body()
    if rng.random() < 0.3:
        body["transaction_id"] = rng.choice([1, 2, 3, 999, 0, -1, 2**63, "1", None, 1.0, True])
    for _ in range(rng.choice([0, 1, 1, 2, 3, 5])):
        mutation = rng.random()
        field = rng.choice(SCORE_FIELDS)
        if mutation < 0.55:
            body[field] = rng.choice(JUNK)
        elif mutation < 0.75:
            body.pop(field, None)
        elif mutation < 0.9:
            body[rng.choice(["extra", "isFraud", "__proto__", "amount ", "Amount", "é", ""])] = rng.choice(JUNK)
        else:
            body = {k: rng.choice(JUNK) for k in rng.sample(SCORE_FIELDS, rng.randint(0, len(SCORE_FIELDS)))}
    return encode(body)


def random_decision_body(rng, known_ids):
    kind = rng.random()
    if kind < 0.05:
        return rng.choice(["", "null", "[]", "7", "{", '"fraud"', "[" * 2000 + "]" * 2000])
    body = {"prediction_id": rng.choice(known_ids + [1, 2, 3, 4, 999999, 0, -1]),
            "decision": rng.choice(["fraud", "legitimate"])}
    for _ in range(rng.choice([0, 1, 1, 2, 3])):
        mutation = rng.random()
        if mutation < 0.6:
            body[rng.choice(["prediction_id", "decision"])] = rng.choice(JUNK + ["Fraud", "FRAUD", "fraud ",
                "LEGITIMATE"])
        elif mutation < 0.8:
            body.pop(rng.choice(["prediction_id", "decision"]), None)
        else:
            body[rng.choice(["note", "user", "reviewed_at", "analyst_decision"])] = rng.choice(JUNK)
    return encode(body)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_fuzzed_score_bodies_never_crash_and_only_valid_ones_write_a_row(plain, seed):
    env, client = plain
    rng = random.Random(seed)
    rows_now = 0
    statuses = set()
    for _ in range(300):
        payload = random_score_body(rng)
        response = post(client, "/score", payload)
        statuses.add(response.status_code)
        assert response.status_code in (200, 400, 404), (response.status_code, payload[:200])
        if response.status_code == 200:
            rows_now += 1
            assert set(response.get_json()) == {"prediction_id", "probability", "verdict", "reasons", "model_version"}
            assert KEY not in response.get_data(as_text=True)
        else:
            assert_clean_error(response)
        assert sql(env, "SELECT COUNT(*) FROM predictions_log") == [(rows_now,)], payload[:200]
    assert 200 in statuses and 400 in statuses  # the generator really produces both kinds


def test_fuzzed_score_bodies_accepted_with_a_transaction_id_always_match_a_stored_row(plain):
    env, client = plain
    rng = random.Random(11)
    for _ in range(300):
        payload = random_score_body(rng)
        response = post(client, "/score", payload)
        if response.status_code == 200:
            data = json.loads(payload)
            pid = response.get_json()["prediction_id"]
            stored_tid = sql(env, "SELECT transaction_id FROM predictions_log WHERE prediction_id = ?", (pid,))[0][0]
            assert stored_tid == data.get("transaction_id")


@pytest.mark.parametrize("seed", [4, 5, 6])
def test_fuzzed_decision_bodies_never_crash_and_only_a_200_changes_a_decision(plain, seed):
    env, client = plain
    ids = [post(client, "/score", valid_body(step=n)).get_json()["prediction_id"] for n in (1, 2, 3)]
    rng = random.Random(seed)
    won = set()
    for _ in range(300):
        payload = random_decision_body(rng, ids)
        before = sql(env, "SELECT prediction_id, analyst_decision, reviewed_at FROM predictions_log ORDER BY 1")
        response = post(client, "/decisions", payload)
        after = sql(env, "SELECT prediction_id, analyst_decision, reviewed_at FROM predictions_log ORDER BY 1")
        assert response.status_code in (200, 400, 404, 409), (response.status_code, payload[:200])
        if response.status_code == 200:
            data = response.get_json()
            changed = [(b, a) for b, a in zip(before, after) if b != a]
            assert len(changed) == 1 and changed[0][0][1] is None and changed[0][1][0] == data["prediction_id"]
            assert changed[0][1][1] == data["decision"]
            won.add(data["prediction_id"])
        else:
            assert_clean_error(response)
            assert before == after, payload[:200]
    assert len(sql(env, "SELECT 1 FROM predictions_log")) == 3  # /decisions never adds rows
    assert won  # the generator reaches the success path


def test_a_body_of_exactly_16_kb_is_accepted_and_one_byte_more_is_refused(plain):
    env, client = plain
    base = json.dumps(valid_body())
    limit = 16 * 1024
    at_limit = base + " " * (limit - len(base))
    over_limit = at_limit + " "
    assert len(at_limit.encode()) == limit
    assert post(client, "/score", at_limit).status_code == 200
    response = post(client, "/score", over_limit)
    assert response.status_code == 413
    assert_clean_error(response)
    assert len(predictions(env)) == 1


def test_a_big_but_legal_body_with_one_long_extra_field_is_accepted_but_a_long_name_is_not(plain):
    env, client = plain
    extra = valid_body(note="n" * 15000)  # unknown fields are ignored by /score
    assert post(client, "/score", extra).status_code == 200
    assert post(client, "/score", valid_body(nameOrig="n" * 15000)).status_code == 400
    assert post(client, "/score", valid_body(note="n" * 17000)).status_code == 413


def test_a_body_of_exactly_16_kb_on_decisions_is_accepted_and_one_more_byte_is_refused(plain):
    env, client = plain
    pid = post(client, "/score", valid_body()).get_json()["prediction_id"]
    base = json.dumps({"prediction_id": pid, "decision": "fraud"})
    limit = 16 * 1024
    assert post(client, "/decisions", base + " " * (limit - len(base) + 1)).status_code == 413
    assert sql(env, "SELECT analyst_decision FROM predictions_log") == [(None,)]
    assert post(client, "/decisions", base + " " * (limit - len(base))).status_code == 200


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize("field", ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
                                   "step", "transaction_id"])
def test_non_finite_json_literals_in_any_number_field_are_400(plain, field, literal):
    env, client = plain
    body = valid_body()
    body[field] = "__X__"
    raw = json.dumps(body).replace('"__X__"', literal)
    response = post(client, "/score", raw)
    assert response.status_code == 400
    assert predictions(env) == []


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_non_finite_values_for_prediction_id_are_400(plain, literal):
    _, client = plain
    assert post(client, "/decisions", '{"prediction_id": %s, "decision": "fraud"}' % literal).status_code == 400


@pytest.mark.parametrize("value", [2**63, 10**25, 1e308, 1.7976931348623157e308])
def test_huge_amounts_are_accepted_or_refused_but_never_crash(plain, value):
    env, client = plain
    response = post(client, "/score", valid_body(amount=value, oldbalanceOrg=value))
    assert response.status_code in (200, 400)
    if response.status_code == 200:
        assert 0 <= response.get_json()["probability"] <= 1


def test_json_with_duplicate_keys_uses_the_last_value_and_is_still_validated(plain):
    env, client = plain
    raw = json.dumps(valid_body()).replace('"amount": 181.0', '"amount": "bad", "amount": 181.0')
    assert post(client, "/score", raw).status_code == 200
    raw = json.dumps(valid_body()).replace('"amount": 181.0', '"amount": 181.0, "amount": "bad"')
    assert post(client, "/score", raw).status_code == 400


def test_wrong_content_types_are_answered_cleanly(plain):
    env, client = plain
    for content_type in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data", "",
                         "application/xml"):
        response = client.post("/score", data=json.dumps(valid_body()), headers={**AUTH, "Content-Type": content_type})
        assert response.status_code == 400
        assert_clean_error(response)
    assert predictions(env) == []


def test_bool_and_float_forms_of_integers_are_refused_for_ids(plain):
    env, client = plain
    for bad in (True, 1.0, "1", [1], None):
        assert post(client, "/decisions", {"prediction_id": bad, "decision": "fraud"}).status_code == 400
        assert post(client, "/score", valid_body(transaction_id=bad)).status_code == 400


def test_a_nul_character_or_odd_whitespace_in_a_name_is_stored_as_plain_text(plain):
    env, client = plain
    name = "C\u0000 \n\t‮'--"
    accounts_before = sql(env, "SELECT COUNT(*) FROM accounts")
    response = post(client, "/score", valid_body(nameOrig=name))
    assert response.status_code == 200
    assert sql(env, "SELECT COUNT(*) FROM predictions_log") == [(1,)]
    assert sql(env, "SELECT COUNT(*) FROM accounts") == accounts_before  # the API never stores account names


def test_scoring_without_a_transaction_id_never_touches_the_other_tables(plain):
    env, client = plain
    tables = ("transactions", "accounts", "transaction_types", "fraud_labels")
    before = [sql(env, f"SELECT * FROM {t}") for t in tables]  # fixed names, no user input
    for step in range(1, 30):
        post(client, "/score", valid_body(step=step, nameOrig=f"NEW{step}"))
    assert [sql(env, f"SELECT * FROM {t}") for t in tables] == before


# ---------------------------------------------------------------------------------------------------------
# 4. Decision lifecycle
# ---------------------------------------------------------------------------------------------------------

def test_eight_threads_deciding_the_same_prediction_produce_exactly_one_winner(plain):
    env, _ = plain
    app = app_from_env(env)
    pid = post(app.test_client(), "/score", valid_body()).get_json()["prediction_id"]
    results = []
    barrier = threading.Barrier(8)

    def worker(n):
        local = app.test_client()
        decision = "fraud" if n % 2 else "legitimate"
        barrier.wait()
        response = post(local, "/decisions", {"prediction_id": pid, "decision": decision})
        results.append((response.status_code, decision))

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert sorted(code for code, _ in results) == [200] + [409] * 7
    winner = [d for code, d in results if code == 200][0]
    assert sql(env, "SELECT analyst_decision FROM predictions_log WHERE prediction_id = ?", (pid,)) == [(winner,)]


def test_threads_scoring_at_the_same_time_get_distinct_prediction_ids(plain):
    env, _ = plain
    app = app_from_env(env)
    ids, codes = [], []
    barrier = threading.Barrier(8)

    def worker(n):
        local = app.test_client()
        barrier.wait()
        for k in range(3):
            response = post(local, "/score", valid_body(step=n + 1, nameOrig=f"T{n}-{k}"))
            codes.append(response.status_code)
            if response.status_code == 200:
                ids.append(response.get_json()["prediction_id"])

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert codes == [200] * 24
    assert len(set(ids)) == 24
    assert sql(env, "SELECT COUNT(*) FROM predictions_log") == [(24,)]


def test_a_decision_on_a_typed_in_prediction_works_and_has_no_label_to_join(plain):
    env, client = plain
    pid = post(client, "/score", valid_body()).get_json()["prediction_id"]
    assert sql(env, "SELECT transaction_id FROM predictions_log") == [(None,)]
    assert post(client, "/decisions", {"prediction_id": pid, "decision": "fraud"}).status_code == 200
    joined = sql(env, "SELECT p.analyst_decision, f.is_fraud FROM predictions_log p "
                      "LEFT JOIN fraud_labels f ON f.transaction_id = p.transaction_id")
    assert joined == [("fraud", None)]


def test_a_decision_after_the_stored_transaction_was_deleted_still_works(plain):
    env, client = plain
    body = stored_bodies(env)[1]
    pid = post(client, "/score", body).get_json()["prediction_id"]
    with closing(sqlite3.connect(db_of(env))) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            conn.execute("DELETE FROM transactions WHERE transaction_id = ?", (body["transaction_id"],))
    assert sql(env, "SELECT transaction_id FROM predictions_log WHERE prediction_id = ?", (pid,)) == [(None,)]
    assert post(client, "/decisions", {"prediction_id": pid, "decision": "fraud"}).status_code == 200
    # and scoring that deleted transaction by id is now a clean 404
    response = post(client, "/score", body)
    assert response.status_code == 404
    assert_clean_error(response)


def test_deciding_one_prediction_never_touches_the_others(plain):
    env, client = plain
    ids = [post(client, "/score", valid_body(step=s)).get_json()["prediction_id"] for s in (1, 2, 3, 4, 5)]
    before = sql(env, "SELECT * FROM predictions_log ORDER BY prediction_id")
    assert post(client, "/decisions", {"prediction_id": ids[2], "decision": "legitimate"}).status_code == 200
    after = sql(env, "SELECT * FROM predictions_log ORDER BY prediction_id")
    for old, new in zip(before, after):
        if old[0] == ids[2]:
            assert new[8] == "legitimate" and new[9] is not None
            assert old[:8] == new[:8]  # nothing but the two decision columns changed
        else:
            assert old == new


def test_ids_just_outside_the_stored_range_are_404_not_500(plain):
    env, client = plain
    pid = post(client, "/score", valid_body()).get_json()["prediction_id"]
    for other in (pid + 1, pid + 1000, 2**63 - 1):
        response = post(client, "/decisions", {"prediction_id": other, "decision": "fraud"})
        assert response.status_code == 404
        assert_clean_error(response)
    assert post(client, "/decisions", {"prediction_id": 2**63, "decision": "fraud"}).status_code == 400
    assert sql(env, "SELECT analyst_decision FROM predictions_log") == [(None,)]


def test_a_rejected_second_decision_keeps_the_first_time_and_value(plain):
    env, client = plain
    pid = post(client, "/score", valid_body()).get_json()["prediction_id"]
    first = post(client, "/decisions", {"prediction_id": pid, "decision": "fraud"}).get_json()
    stored = sql(env, "SELECT analyst_decision, reviewed_at FROM predictions_log")
    for decision in ("fraud", "legitimate"):
        response = post(client, "/decisions", {"prediction_id": pid, "decision": decision})
        assert response.status_code == 409
        assert_clean_error(response)
    assert sql(env, "SELECT analyst_decision, reviewed_at FROM predictions_log") == stored == [("fraud",
        first["reviewed_at"])]


def test_the_decision_answer_uses_the_model_version_stored_with_the_prediction(env, client, model_name):
    pid = post(client, "/score", valid_body()).get_json()["prediction_id"]
    with closing(sqlite3.connect(db_of(env))) as conn:
        with conn:
            conn.execute("UPDATE predictions_log SET model_version = 'older-model' WHERE prediction_id = ?", (pid,))
    assert post(client, "/decisions", {"prediction_id": pid,
                                       "decision": "fraud"}).get_json()["model_version"] == "older-model"


# ---------------------------------------------------------------------------------------------------------
# 5. Database safety
# ---------------------------------------------------------------------------------------------------------

def test_a_database_deleted_after_start_up_is_never_recreated_by_any_request(plain):
    env, client = plain
    db = db_of(env)
    db.unlink()
    folder = sorted(p.name for p in db.parent.iterdir())
    assert client.get("/health").status_code == 200
    for path, body in (("/score", valid_body()), ("/score", valid_body(transaction_id=1)),
                       ("/decisions", {"prediction_id": 1, "decision": "fraud"})):
        response = post(client, path, body)
        assert response.status_code == 500
        assert_clean_error(response)
    assert sorted(p.name for p in db.parent.iterdir()) == folder
    assert not db.exists()


def test_a_corrupt_database_gives_a_generic_500_on_every_route(plain):
    env, client = plain
    db_of(env).write_bytes(b"this is not a database " * 200)
    for path, body in (("/score", valid_body()), ("/score", valid_body(transaction_id=1)),
                       ("/decisions", {"prediction_id": 1, "decision": "fraud"})):
        response = post(client, path, body)
        assert response.status_code == 500, path
        assert_clean_error(response)
    assert client.get("/health").status_code == 200


def test_a_database_that_refuses_writes_gives_a_generic_500_and_keeps_old_rows(plain):
    env, client = plain
    pid = post(client, "/score", valid_body()).get_json()["prediction_id"]
    with closing(sqlite3.connect(db_of(env))) as conn:
        with conn:
            conn.execute("CREATE TRIGGER no_insert BEFORE INSERT ON predictions_log "
                         "BEGIN SELECT RAISE(ABORT, 'secret-internal-detail'); END")
            conn.execute("CREATE TRIGGER no_update BEFORE UPDATE ON predictions_log "
                         "BEGIN SELECT RAISE(ABORT, 'secret-internal-detail'); END")
    before = predictions(env)
    for path, body in (("/score", valid_body()), ("/decisions", {"prediction_id": pid, "decision": "fraud"})):
        response = post(client, path, body)
        assert response.status_code == 500
        assert_clean_error(response)
        assert "secret-internal-detail" not in response.get_data(as_text=True)
    assert predictions(env) == before


def test_a_read_only_database_file_gives_a_generic_500(plain):
    import os
    env, client = plain
    if hasattr(os, "geteuid") and os.geteuid() == 0:  # os.geteuid does not exist on Windows
        pytest.skip("root ignores file permissions")
    db_of(env).chmod(0o444)
    try:
        response = post(client, "/score", valid_body())
        assert response.status_code == 500
        assert_clean_error(response)
    finally:
        db_of(env).chmod(0o644)


def test_a_database_without_the_transactions_table_gives_clean_500s_for_every_score(plain):
    env, client = plain
    with closing(sqlite3.connect(db_of(env))) as conn:
        with conn:
            conn.execute("DROP TABLE fraud_labels")
            conn.execute("DROP TABLE transactions")
    response = post(client, "/score", valid_body(transaction_id=1))
    assert response.status_code == 500
    assert_clean_error(response)
    # even a typed-in transaction fails: the insert checks the foreign key to the missing parent table
    response = post(client, "/score", valid_body())
    assert response.status_code == 500
    assert_clean_error(response)
    assert predictions(env) == []


def test_a_database_without_predictions_log_breaks_both_write_routes_cleanly(plain):
    env, client = plain
    with closing(sqlite3.connect(db_of(env))) as conn:
        with conn:
            conn.execute("DROP TABLE predictions_log")
    for path, body in (("/score", valid_body()), ("/score", stored_bodies(env)[0]),
                       ("/decisions", {"prediction_id": 1, "decision": "fraud"})):
        response = post(client, path, body)
        assert response.status_code == 500
        assert_clean_error(response)


def test_a_locked_database_gives_a_clean_answer_not_a_hang(plain, monkeypatch):
    """Another writer holds the lock longer than SQLite waits: the caller must get a JSON 500."""
    env, client = plain
    import shubha.web.app as app_module
    real_connect = sqlite3.connect
    monkeypatch.setattr(app_module.sqlite3, "connect", lambda *a, **k: real_connect(*a, **{**k, "timeout": 0.05}))
    blocker = sqlite3.connect(db_of(env))
    try:
        blocker.execute("BEGIN EXCLUSIVE")
        response = post(client, "/score", valid_body())
        assert response.status_code == 500
        assert_clean_error(response)
        response = post(client, "/decisions", {"prediction_id": 1, "decision": "fraud"})
        assert response.status_code == 500
        assert_clean_error(response)
    finally:
        blocker.rollback()
        blocker.close()
    assert predictions(env) == []


# ---------------------------------------------------------------------------------------------------------
# 6. Settings matrix
# ---------------------------------------------------------------------------------------------------------

def write_garbage(path, text="{ not json at all"):
    path.write_text(text, encoding="utf-8")
    return str(path)


def settings_options(tmp_path):
    """Named option -> value for each variable (None = leave the variable unset)."""
    valid_db = tmp_path / "ok.db"
    schema = (ROOT / "src" / "shubha" / "db" / "schema.sql").read_text(encoding="utf-8")
    with closing(sqlite3.connect(valid_db)) as conn:
        conn.executescript(schema)
    other_db = tmp_path / "other.db"
    with closing(sqlite3.connect(other_db)) as conn:
        conn.execute("CREATE TABLE something_else (a INTEGER)")
    (tmp_path / "empty.db").write_bytes(b"")
    (tmp_path / "folder").mkdir()
    return {
        "SHUBHA_MODEL": {"unset": None, "blank": "  ", "missing": str(tmp_path / "gone.json"),
                         "folder": str(tmp_path / "folder"), "garbage": write_garbage(tmp_path / "bad.json"),
                         # old format: no saved threshold
                         "v1": str(write_v1_model(tmp_path / "nb_v1.json", version="nb-v1")),
                         "v2": str(old_style_model(tmp_path)),    # old format: threshold 0.5 saved inside
                         "v3": str(MODELS / "nb_v3.json")},
        "SHUBHA_THRESHOLD": {"unset": None, "blank": " ", "word": "abc", "comma": "0,5", "nan": "nan", "inf": "inf",
                             "negative": "-0.1", "above": "1.01", "zero": "0", "one": "1", "spaced": " 0.4 "},
        "SHUBHA_DB": {"unset": None, "blank": "  ", "missing": str(tmp_path / "gone.db"),
                      "folder": str(tmp_path / "folder"), "garbage": write_garbage(tmp_path / "junk.db", "x" * 500),
                      "empty file": str(tmp_path / "empty.db"), "no predictions_log": str(other_db),
                      "valid": str(valid_db)},
        "SHUBHA_TRUE_PRIOR": {"unset": None, "blank": " ", "word": "abc", "nan": "nan", "zero": "0", "one": "1",
                              "negative": "-0.5", "above": "1.5", "inf": "inf", "valid": "0.001"},
        "SHUBHA_API_KEY": {"unset": None, "blank": "   ", "short": "abc-short-1", "spaces": "has a space in it 1234",
                           "non-ascii": "ключ-secret-0123456789", "control": "abcdefghijklmnop\x07q",
                           "valid": KEY},
        "SHUBHA_ALLOW_NO_AUTH": {"unset": None, "one": "1", "zero": "0", "true": "true", "yes": "yes", "blank": ""},
    }


def expected_failure(env, tmp_path):
    """The variable named by the first check that must fail, mirroring the documented order of checks;
    None when the settings are valid."""
    def get(name):
        return env.get(name)

    model, threshold, db = get("SHUBHA_MODEL"), get("SHUBHA_THRESHOLD"), get("SHUBHA_DB")
    prior, key, allow = get("SHUBHA_TRUE_PRIOR"), get("SHUBHA_API_KEY"), get("SHUBHA_ALLOW_NO_AUTH")
    model_text = (model or "").strip()
    if not model_text or not Path(model_text).is_file():
        return "SHUBHA_MODEL"
    model_file = Path(model_text)
    model_loads = model_file.name in ("nb_v1.json", "nb_v2.json", "nb_v3.json")
    has_saved_threshold = model_file.name != "nb_v1.json"
    if not (threshold or "").strip():
        if not model_loads:
            return "SHUBHA_MODEL"
        if not has_saved_threshold:
            return "SHUBHA_THRESHOLD"
    else:
        try:
            value = float(threshold.strip())
        except ValueError:
            return "SHUBHA_THRESHOLD"
        if not 0 <= value <= 1:  # nan fails every comparison
            return "SHUBHA_THRESHOLD"
    db_text = (db or "").strip()
    if db_text and not Path(db_text).is_file():
        return "SHUBHA_DB"
    if not db_text:
        return "SHUBHA_DB"  # the default data/shubha.db does not exist in the temporary working folder
    if not db_text.endswith("ok.db"):
        return "SHUBHA_DB"
    if (prior or "").strip():
        try:
            value = float(prior.strip())
        except ValueError:
            return "SHUBHA_TRUE_PRIOR"
        if not 0 < value < 1:
            return "SHUBHA_TRUE_PRIOR"
    if (allow or "").strip() not in ("", "1"):
        return "SHUBHA_ALLOW_NO_AUTH"
    key_text = (key or "").strip()
    if not key_text:
        return None if (allow or "").strip() == "1" else "SHUBHA_API_KEY"
    if len(key_text) < 16 or any(ch.isspace() or not ch.isprintable() or ord(ch) > 126 for ch in key_text):
        return "SHUBHA_API_KEY"
    if not model_loads:
        return "SHUBHA_MODEL"
    return None


def build_settings_env(choice, options):
    env = {}
    for name, option in choice.items():
        value = options[name][option]
        if value is not None:
            env[name] = value
    return env


def check_settings_combination(env, tmp_path):
    expected = expected_failure(env, tmp_path)
    secrets = [env[name] for name in ("SHUBHA_API_KEY",) if env.get(name, "").strip()]
    if expected is None:
        app = app_from_env(env)
        assert app.test_client().get("/health").status_code == 200
        return
    with pytest.raises(ConfigError) as caught:
        app_from_env(env)
    message = str(caught.value)
    assert expected in message, (expected, message, env)
    for secret in secrets:
        assert secret.strip() not in message
    assert "Traceback" not in message


def test_every_single_setting_changed_from_a_working_baseline_is_reported_by_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    options = settings_options(tmp_path)
    baseline = {"SHUBHA_MODEL": "v2", "SHUBHA_THRESHOLD": "unset", "SHUBHA_DB": "valid", "SHUBHA_TRUE_PRIOR": "unset",
                "SHUBHA_API_KEY": "valid", "SHUBHA_ALLOW_NO_AUTH": "unset"}
    check_settings_combination(build_settings_env(baseline, options), tmp_path)
    for name, variants in options.items():
        for option in variants:
            check_settings_combination(build_settings_env({**baseline, name: option}, options), tmp_path)


@pytest.mark.parametrize("seed", [21, 22, 23, 24])
def test_random_combinations_of_all_six_settings_name_the_first_wrong_one(tmp_path, monkeypatch, seed):
    monkeypatch.chdir(tmp_path)
    options = settings_options(tmp_path)
    rng = random.Random(seed)
    for _ in range(100):
        choice = {name: rng.choice(sorted(variants)) for name, variants in options.items()}
        check_settings_combination(build_settings_env(choice, options), tmp_path)


def test_the_api_key_never_appears_in_any_settings_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    options = settings_options(tmp_path)
    secret = "the-very-secret-key-987654321"
    for name in ("SHUBHA_MODEL", "SHUBHA_THRESHOLD", "SHUBHA_DB", "SHUBHA_TRUE_PRIOR"):
        for option, value in options[name].items():
            env = build_settings_env({"SHUBHA_MODEL": "v2", "SHUBHA_THRESHOLD": "unset", "SHUBHA_DB": "valid",
                                      "SHUBHA_TRUE_PRIOR": "unset", "SHUBHA_API_KEY": "valid",
                                      "SHUBHA_ALLOW_NO_AUTH": "unset", name: option}, options)
            env["SHUBHA_API_KEY"] = secret
            try:
                app_from_env(env)
            except ConfigError as exc:
                assert secret not in str(exc) and secret not in repr(exc)


@pytest.mark.parametrize("bad_key", ["short", "x" * 15, "has space in the key 123", "tab\tin-the-key-0123456789",
                                     "new\nline-0123456789012", "é" * 20])
def test_unusable_keys_are_refused_even_when_no_auth_is_allowed_and_are_not_echoed(tmp_path, bad_key):
    env = make_env(tmp_path, SHUBHA_API_KEY=bad_key, SHUBHA_ALLOW_NO_AUTH="1")
    with pytest.raises(ConfigError) as caught:
        app_from_env(env)
    assert "SHUBHA_API_KEY" in str(caught.value) and bad_key.strip() not in str(caught.value)


def test_a_key_of_exactly_16_characters_is_accepted_and_15_is_not(tmp_path):
    ok = make_env(tmp_path, SHUBHA_API_KEY="k" * 16)
    assert app_from_env(ok).test_client().post("/score", json=valid_body(),
                                               headers={"Authorization": "Bearer " + "k" * 16}).status_code == 200
    with pytest.raises(ConfigError, match="SHUBHA_API_KEY"):
        app_from_env({**ok, "SHUBHA_API_KEY": "k" * 15})


def test_an_over_long_key_works_end_to_end(tmp_path):
    key = "K" * 500
    env = make_env(tmp_path, SHUBHA_API_KEY=key)
    client = app_from_env(env).test_client()
    assert client.post("/score", json=valid_body(), headers={"Authorization": f"Bearer {key}"}).status_code == 200
    assert client.post("/score", json=valid_body(), headers={"Authorization": f"Bearer {key[:-1]}"}).status_code == 401


def test_threshold_edges_zero_and_one_are_accepted_and_decide_the_verdict(tmp_path):
    for threshold in ("0", "1"):
        sub = tmp_path / f"t{threshold}"
        sub.mkdir()
        client = app_from_env(make_env(sub, SHUBHA_THRESHOLD=threshold)).test_client()
        data = client.post("/score", json=valid_body(type="PAYMENT", amount=1.0), headers=AUTH).get_json()
        assert data["verdict"] == ("FRAUD" if data["probability"] >= float(threshold) else "NOT_FRAUD")
        if threshold == "0":
            assert data["verdict"] == "FRAUD" and any(r.startswith("Model: ") for r in data["reasons"])


# ---------------------------------------------------------------------------------------------------------
# 7. Model behaviour through the API
# ---------------------------------------------------------------------------------------------------------

def random_transaction(rng):
    kind = rng.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"])
    old = rng.choice([0.0, rng.uniform(0, 1000), rng.uniform(0, 5e6)])
    amount = rng.choice([old, rng.uniform(0, 1e6), 0.0, rng.uniform(0, 100)])
    new = max(old - amount, 0.0) if rng.random() < 0.7 else rng.uniform(0, 1e6)
    return valid_body(step=rng.randint(1, 743), type=kind, amount=amount, oldbalanceOrg=old, newbalanceOrig=new,
                      oldbalanceDest=rng.choice([0.0, rng.uniform(0, 1e6)]),
                      newbalanceDest=rng.choice([0.0, rng.uniform(0, 1e6)]),
                      nameOrig=rng.choice(["C1", "M2", "C999999999"]), nameDest=rng.choice(["C3", "M4", "C1"]))


def test_an_account_emptying_transfer_scores_higher_than_a_small_payment(env, client):
    emptying = post(client, "/score", valid_body(type="TRANSFER", amount=181.0, oldbalanceOrg=181.0,
                                                 newbalanceOrig=0.0)).get_json()
    payment = post(client, "/score", valid_body(type="PAYMENT", amount=25.0, oldbalanceOrg=5000.0,
                                                newbalanceOrig=4975.0, nameDest="M123")).get_json()
    assert emptying["probability"] > payment["probability"]
    assert emptying["verdict"] == "FRAUD"
    assert payment["verdict"] == "NOT_FRAUD"


def test_an_account_emptying_cash_out_scores_higher_than_a_cash_in(env, client):
    cash_out = post(client, "/score", valid_body(type="CASH_OUT", amount=90000.0, oldbalanceOrg=90000.0,
                                                 newbalanceOrig=0.0)).get_json()
    cash_in = post(client, "/score", valid_body(type="CASH_IN", amount=90000.0, oldbalanceOrg=0.0,
                                                newbalanceOrig=90000.0)).get_json()
    assert cash_out["probability"] > cash_in["probability"]


@pytest.mark.parametrize("seed", [31, 32])
def test_random_transactions_obey_the_response_contract(env, client, seed):
    rng = random.Random(seed)
    with open(env["SHUBHA_MODEL"], encoding="utf-8") as handle:
        threshold = json.load(handle)["threshold"]
    seen = set()
    for _ in range(120):
        response = post(client, "/score", random_transaction(rng))
        assert response.status_code == 200
        data = response.get_json()
        assert 0.0 <= data["probability"] <= 1.0
        assert data["verdict"] == ("FRAUD" if data["probability"] >= threshold else "NOT_FRAUD")
        assert isinstance(data["reasons"], list) and all(isinstance(r, str) for r in data["reasons"])
        for reason in data["reasons"]:
            assert reason.startswith(("Rule: ", "Model: ")) and len(reason) > len("Rule: ")
        if data["verdict"] == "FRAUD":
            assert data["reasons"], "a FRAUD verdict must always carry at least one reason"
            assert any(r.startswith("Model: ") for r in data["reasons"])
        assert data["model_version"] in ("nb-v2", "nb-v3")
        seen.add(data["verdict"])
    assert seen == {"FRAUD", "NOT_FRAUD"}


def test_the_same_transaction_always_gets_the_same_probability(env, client):
    first = [post(client, "/score", valid_body()).get_json()["probability"] for _ in range(5)]
    assert len(set(first)) == 1


def test_account_names_and_step_do_not_change_the_score_for_the_shipped_models(env, client):
    base = post(client, "/score", valid_body()).get_json()["probability"]
    other = post(client, "/score", valid_body(nameOrig="C42", nameDest="M7", step=700)).get_json()["probability"]
    assert base == other


def test_a_true_prior_lowers_probabilities_but_never_changes_the_verdict_on_random_transactions(tmp_path, model_name):
    (tmp_path / "a").mkdir()
    plain_env = make_env(tmp_path / "a", model_name)
    prior_dir = tmp_path / "b"
    prior_dir.mkdir()
    prior_env = make_env(prior_dir, model_name, SHUBHA_TRUE_PRIOR="0.00129")
    plain_client = app_from_env(plain_env).test_client()
    prior_client = app_from_env(prior_env).test_client()
    with open(plain_env["SHUBHA_MODEL"], encoding="utf-8") as handle:
        threshold = json.load(handle)["threshold"]
    rng = random.Random(41)
    for _ in range(100):
        body = random_transaction(rng)
        a = post(plain_client, "/score", body).get_json()
        b = post(prior_client, "/score", body).get_json()
        assert b["probability"] <= a["probability"] + 1e-12
        if abs(a["probability"] - threshold) > 1e-9:
            assert a["verdict"] == b["verdict"]


# ---------------------------------------------------------------------------------------------------------
# 8. Odd encodings and enormous numbers
# ---------------------------------------------------------------------------------------------------------

def test_a_number_with_thousands_of_digits_is_a_400_not_a_crash(plain):
    env, client = plain
    for digits in (400, 5000):
        raw = json.dumps(valid_body()).replace('"amount": 181.0', '"amount": 1' + "0" * digits)
        response = post(client, "/score", raw)
        assert response.status_code == 400
        assert_clean_error(response)
    raw = '{"prediction_id": 1' + "0" * 5000 + ', "decision": "fraud"}'
    assert post(client, "/decisions", raw).status_code == 400
    assert predictions(env) == []


@pytest.mark.parametrize("raw", [b"\xff\xfe{}", b"{\"step\": \xc3(}", b"\x00", b"\xef\xbb\xbf" + b"{",
                                 "\ufeff{}".encode("utf-8"), "{\"a\": \"\ud800\"}".encode("utf-8", "surrogatepass")])
def test_bytes_that_are_not_valid_utf8_json_are_a_clean_400(plain, raw):
    env, client = plain
    for path in ("/score", "/decisions"):
        response = post(client, path, raw)
        assert response.status_code == 400
        assert_clean_error(response)
    assert predictions(env) == []


def test_a_utf8_byte_order_mark_before_valid_json_never_causes_a_500(plain):
    env, client = plain
    response = post(client, "/score", b"\xef\xbb\xbf" + json.dumps(valid_body()).encode("utf-8"))
    assert response.status_code in (200, 400)


def test_a_lone_surrogate_in_any_text_field_never_causes_a_500(plain):
    env, client = plain
    for field in ("nameOrig", "nameDest", "type"):
        response = post(client, "/score", valid_body(**{field: "C\ud800x"}))
        assert response.status_code in (200, 400), field
        if response.status_code != 200:
            assert_clean_error(response)
    assert post(client, "/decisions", {"prediction_id": 1, "decision": "\ud800"}).status_code == 400
