"""Scoring API: analyst pages (M4) POST a transaction to /score and get a verdict back.

The model contract: ``create_app(db_path, model, ...)`` receives the model as a parameter and only needs
these members from it (``shubha.web.scorer.ScoringModel`` is the real implementation):

- ``.model_name``  (str): stored in predictions_log with every prediction.
- ``.model_version`` (str): stored in predictions_log and returned to the caller.
- ``.threshold`` (float from 0 to 1): a probability at or above it gives the verdict FRAUD.
- ``.score_transaction(tx)`` -> ``(probability, reasons)``: ``tx`` is the validated transaction dict,
  ``probability`` a finite number from 0 to 1 and ``reasons`` a list of text.
"""

import hmac
import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

MAX_BODY_BYTES = 16 * 1024  # a real request is under 1 KB
MAX_STEP = 720  # Shubha-Sim has 720 hourly steps (docs/sim_spec.md)
MAX_AMOUNT = 1e12
ALLOWED_TYPES = ("PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "BILL_PAY", "AIRTIME")
LOCATION_CHANGES = ("same_city", "other_city", "foreign")
CHANNELS = ("app", "ussd", "agent")
KYC_LEVELS = ("basic", "verified")
# (field, smallest, largest) for the whole-number fields; new_device and new_recipient are 0 or 1
WHOLE_NUMBER_FIELDS = (
    ("sender_account_age_days", 0, 100_000),
    ("recipient_account_age_days", 0, 100_000),
    ("tx_count_1h", 0, 10_000),
    ("recipient_reports", 0, 10_000),
    ("failed_logins_24h", 0, 10_000),
)
FLAG_FIELDS = ("new_device", "new_recipient")
CHOICE_FIELDS = (("location_change", LOCATION_CHANGES), ("channel", CHANNELS), ("kyc_level", KYC_LEVELS))
MAX_AMOUNT_VS_AVG = 1e6
# every field that describes a transaction (the 14 fields the model and rules read); extra fields are ignored
TRANSACTION_FIELDS = ("step", "type", "amount", "sender_account_age_days", "recipient_account_age_days",
                      "new_device", "location_change", "tx_count_1h", "amount_vs_avg", "new_recipient",
                      "recipient_reports", "failed_logins_24h", "channel", "kyc_level")
NUMBER_FIELDS = ("amount", "amount_vs_avg")  # compared with a small tolerance against the stored row

INSERT_SQL = (
    "INSERT INTO predictions_log "
    "(transaction_id, model_name, model_version, fraud_probability, verdict, reasons, "
    "analyst_decision, reviewed_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)

DECISIONS = ("fraud", "legitimate")
MAX_ID = 2**63 - 1  # the largest SQLite integer

DECIDE_SQL = (
    "UPDATE predictions_log SET analyst_decision = ?, reviewed_at = ? "
    "WHERE prediction_id = ? AND analyst_decision IS NULL"
)
FIND_PREDICTION_SQL = "SELECT model_version FROM predictions_log WHERE prediction_id = ?"

FIND_TRANSACTION_SQL = (
    "SELECT t.step, tt.type_name, t.amount, t.sender_account_age_days, t.recipient_account_age_days, "
    "t.new_device, t.location_change, t.tx_count_1h, t.amount_vs_avg, t.new_recipient, t.recipient_reports, "
    "t.failed_logins_24h, t.channel, t.kyc_level "
    "FROM transactions t "
    "JOIN transaction_types tt ON tt.type_id = t.type_id "
    "WHERE t.transaction_id = ?"
)


class ModelOutputError(Exception):
    """The model answered, but with something the API cannot use."""


def _is_number(value):
    """True for a real, finite int/float. bool is rejected because True is an int in Python."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer too big to convert to float
        return False


def validate(body):
    """Return (clean_transaction, None) if the body is fine, or (None, error_sentence)."""
    if not isinstance(body, dict):
        return None, "The request body must be a JSON object."

    tx = {}

    if "step" not in body:
        return None, "Field 'step' is missing."
    step = body["step"]
    if not isinstance(step, int) or isinstance(step, bool) or not 1 <= step <= MAX_STEP:
        return None, f"Field 'step' must be a whole number from 1 to {MAX_STEP}."
    tx["step"] = step

    if "type" not in body:
        return None, "Field 'type' is missing."
    if not isinstance(body["type"], str) or body["type"] not in ALLOWED_TYPES:
        return None, "Field 'type' must be one of: " + ", ".join(ALLOWED_TYPES) + "."
    tx["type"] = body["type"]

    if "amount" not in body:
        return None, "Field 'amount' is missing."
    if not _is_number(body["amount"]) or not 0 <= body["amount"] <= MAX_AMOUNT:
        return None, "Field 'amount' must be a finite number of 0 or more."
    tx["amount"] = body["amount"]

    if "amount_vs_avg" not in body:
        return None, "Field 'amount_vs_avg' is missing."
    if not _is_number(body["amount_vs_avg"]) or not 0 <= body["amount_vs_avg"] <= MAX_AMOUNT_VS_AVG:
        return None, "Field 'amount_vs_avg' must be a finite number of 0 or more."
    tx["amount_vs_avg"] = body["amount_vs_avg"]

    for name, low, high in WHOLE_NUMBER_FIELDS:
        if name not in body:
            return None, f"Field '{name}' is missing."
        value = body[name]
        if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
            return None, f"Field '{name}' must be a whole number from {low} to {high}."
        tx[name] = value

    for name in FLAG_FIELDS:
        if name not in body:
            return None, f"Field '{name}' is missing."
        value = body[name]
        if not isinstance(value, int) or isinstance(value, bool) or value not in (0, 1):
            return None, f"Field '{name}' must be 0 or 1."
        tx[name] = value

    for name, allowed in CHOICE_FIELDS:
        if name not in body:
            return None, f"Field '{name}' is missing."
        if not isinstance(body[name], str) or body[name] not in allowed:
            return None, f"Field '{name}' must be one of: " + ", ".join(allowed) + "."
        tx[name] = body[name]

    if "transaction_id" in body:  # optional: the id of a stored transaction this request is about
        transaction_id = body["transaction_id"]
        if not isinstance(transaction_id, int) or isinstance(transaction_id,
                                                             bool) or not 1 <= transaction_id <= 2**63 - 1:
            return None, "Field 'transaction_id' must be a whole number that is 1 or more."
        tx["transaction_id"] = transaction_id

    return tx, None


def find_stored_transaction(db_path, transaction_id):
    """Return the stored transaction as a dict in the same field names the API uses, or None if there is none.
    The database is opened read-only; the id goes in through a ? placeholder."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        row = conn.execute(FIND_TRANSACTION_SQL, (transaction_id,)).fetchone()
    if row is None:
        return None
    return dict(zip(TRANSACTION_FIELDS, row))


def matches_stored(tx, stored):
    """True when the request describes exactly the stored transaction (numbers within rounding noise).
    This stops an analyst decision about one transaction from being filed under another one's id."""
    for name, expected in stored.items():
        value = tx[name]
        if expected is None:  # a stored row without the Shubha-Sim features cannot be matched
            return False
        if name in NUMBER_FIELDS:
            if not math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-6):
                return False
        elif value != expected:
            return False
    return True


def check_model_output(probability, reasons):
    """Make sure the model's answer is usable. Raises ModelOutputError if not."""
    if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not math.isfinite(probability):
        raise ModelOutputError("the probability is not a finite number")
    if not 0 <= probability <= 1:
        raise ModelOutputError("the probability is outside 0..1")
    if not isinstance(reasons, (list, tuple)) or not all(isinstance(r, str) for r in reasons):
        raise ModelOutputError("the reasons are not a list of text")
    return float(probability), list(reasons)


def save_prediction(db_path, model_name, model_version, probability, verdict, reasons, transaction_id=None):
    """Insert one row into predictions_log and return its prediction_id.
    ? placeholders: values never get glued into the SQL text."""
    values = (
        transaction_id,        # id of the stored transaction, or None for a transaction typed by the user
        model_name,
        model_version,
        probability,
        verdict,
        json.dumps(reasons),   # list -> JSON text
        None,                  # analyst_decision: filled later by the analyst
        None,                  # reviewed_at: filled later
    )
    # mode=rw: open an existing file only; a missing database is an error, never a new empty file
    uri = Path(db_path).resolve().as_uri() + "?mode=rw"
    with closing(sqlite3.connect(uri, uri=True)) as conn:  # closing(): the connection is always closed
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:  # commits on success, rolls back on error
            cursor = conn.execute(INSERT_SQL, values)
            return cursor.lastrowid


def is_authorized(header_value, api_key):
    """True when the Authorization header is `Bearer <api_key>`. The comparison takes the same time
    wherever the first wrong character is, so the key cannot be guessed one character at a time."""
    scheme, _, token = (header_value or "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return False
    return hmac.compare_digest(token.strip().encode("utf-8"), api_key.encode("utf-8"))


def validate_decision(body):
    """Return (prediction_id, decision, None) if the body is fine, or (None, None, error_sentence)."""
    if not isinstance(body, dict):
        return None, None, "The request body must be a JSON object."
    for name in ("prediction_id", "decision"):
        if name not in body:
            return None, None, f"Field '{name}' is missing."
    if set(body) != {"prediction_id", "decision"}:
        return None, None, "Only the fields 'prediction_id' and 'decision' are allowed."
    prediction_id = body["prediction_id"]
    if not isinstance(prediction_id, int) or isinstance(prediction_id, bool) or not 1 <= prediction_id <= MAX_ID:
        return None, None, "Field 'prediction_id' must be a whole number that is 1 or more."
    decision = body["decision"]
    if not isinstance(decision, str) or decision not in DECISIONS:
        return None, None, "Field 'decision' must be 'fraud' or 'legitimate'."
    return prediction_id, decision, None


def save_decision(db_path, prediction_id, decision):
    """Store the analyst's decision once. Returns ("saved", reviewed_at, model_version),
    ("missing", None, None) when no such prediction exists, or ("decided", None, None) when it already has
    a decision (the stored decision is never changed). Everything runs in one transaction."""
    # same format and clock as created_at (SQLite CURRENT_TIMESTAMP, UTC), so the two columns compare correctly
    reviewed_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    uri = Path(db_path).resolve().as_uri() + "?mode=rw"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            cursor = conn.execute(DECIDE_SQL, (decision, reviewed_at, prediction_id))
            row = conn.execute(FIND_PREDICTION_SQL, (prediction_id,)).fetchone()
    if cursor.rowcount == 1:
        return "saved", reviewed_at, row[0]
    if row is None:
        return "missing", None, None
    return "decided", None, None


def create_app(db_path, model, api_key=None):
    """api_key=None means no check (tests and local use of the library). settings.app_from_env always
    passes one unless SHUBHA_ALLOW_NO_AUTH=1 is set. /health never needs the key."""
    if api_key is not None and (not isinstance(api_key, str) or not api_key.strip()):
        raise ValueError("api_key must be a non-empty text or None")
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES

    @app.errorhandler(HTTPException)
    def http_error(error):
        # 404, 405, 413 ...: always a short JSON answer, never an HTML page
        response = jsonify({"error": error.name})
        response.status_code = error.code
        for name, value in error.get_headers():  # keep headers such as Allow (405)
            if name.lower() not in ("content-type", "content-length"):
                response.headers[name] = value
        return response

    @app.errorhandler(Exception)
    def unexpected_error(error):
        app.logger.exception("Unhandled error")
        return jsonify({"error": "The request could not be processed."}), 500

    def reject_unauthorized():
        """Return the 401 answer when a key is required and the request does not carry it, else None.
        Called first by every protected route: no body is read, nothing is validated or saved."""
        if api_key is None or is_authorized(request.headers.get("Authorization"), api_key):
            return None
        response = jsonify({"error": "Unauthorized"})
        response.status_code = 401
        response.headers["WWW-Authenticate"] = "Bearer"
        return response

    def read_json_body():
        """The parsed JSON body, or None if it is empty, invalid or absurdly nested."""
        try:
            return request.get_json(silent=True)
        except RecursionError:  # absurdly nested JSON: treat it as invalid JSON
            return None

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok"}), 200

    @app.route("/score", methods=["POST"])
    def score():
        denied = reject_unauthorized()
        if denied is not None:
            return denied

        body = read_json_body()  # None if the body is empty or not valid JSON
        if body is None:
            return jsonify({"error": "The request body must be valid JSON."}), 400

        tx, error = validate(body)
        if error:
            return jsonify({"error": error}), 400

        transaction_id = tx.pop("transaction_id", None)  # not a model input
        if transaction_id is not None:
            try:
                stored = find_stored_transaction(db_path, transaction_id)
            except sqlite3.Error:
                app.logger.exception("Could not read the transactions table")
                return jsonify({"error": "The transaction could not be looked up."}), 500
            if stored is None:
                return jsonify({"error": "No stored transaction has this transaction_id."}), 404
            if not matches_stored(tx, stored):
                return jsonify({"error": "The request does not match the stored transaction with this "
                                         "transaction_id."}), 400

        try:
            probability, reasons = check_model_output(*model.score_transaction(tx))
        except ModelOutputError as exc:
            app.logger.error("Unusable model output: %s", exc)
            return jsonify({"error": "The model returned an invalid answer."}), 500
        except Exception:
            app.logger.exception("The model failed while scoring")
            return jsonify({"error": "The model failed to score this transaction."}), 500

        verdict = "FRAUD" if probability >= model.threshold else "NOT_FRAUD"

        try:
            prediction_id = save_prediction(db_path, model.model_name, model.model_version, probability, verdict,
                                            reasons, transaction_id)
        except sqlite3.Error:
            app.logger.exception("Could not write to predictions_log")
            return jsonify({"error": "The prediction could not be saved."}), 500

        return jsonify({
            "prediction_id": prediction_id,
            "probability": probability,
            "verdict": verdict,
            "reasons": reasons,
            "model_version": model.model_version,
        }), 200

    @app.route("/decisions", methods=["POST"])
    def decisions():
        denied = reject_unauthorized()
        if denied is not None:
            return denied

        body = read_json_body()
        if body is None:
            return jsonify({"error": "The request body must be valid JSON."}), 400

        prediction_id, decision, error = validate_decision(body)
        if error:
            return jsonify({"error": error}), 400

        try:
            outcome, reviewed_at, model_version = save_decision(db_path, prediction_id, decision)
        except sqlite3.Error:
            app.logger.exception("Could not write the analyst decision")
            return jsonify({"error": "The decision could not be saved."}), 500

        if outcome == "missing":
            return jsonify({"error": "No prediction has this prediction_id."}), 404
        if outcome == "decided":
            return jsonify({"error": "This prediction already has a decision."}), 409
        return jsonify({
            "prediction_id": prediction_id,
            "decision": decision,
            "reviewed_at": reviewed_at,
            "model_version": model_version,
        }), 200

    return app
