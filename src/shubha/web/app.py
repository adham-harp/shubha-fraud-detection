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
from pathlib import Path

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

MAX_BODY_BYTES = 16 * 1024  # a real request is under 1 KB
MAX_NAME_LENGTH = 100  # PaySim account names are about 11 characters
ALLOWED_TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
TEXT_FIELDS = ("nameOrig", "nameDest")
NUMBER_FIELDS = ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest")

INSERT_SQL = (
    "INSERT INTO predictions_log "
    "(transaction_id, model_name, model_version, fraud_probability, verdict, reasons, "
    "analyst_decision, reviewed_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)


FIND_TRANSACTION_SQL = (
    "SELECT t.step, tt.type_name, t.amount, s.account_name, t.old_balance_orig, t.new_balance_orig, "
    "r.account_name, t.old_balance_dest, t.new_balance_dest "
    "FROM transactions t "
    "JOIN transaction_types tt ON tt.type_id = t.type_id "
    "JOIN accounts s ON s.account_id = t.sender_id "
    "JOIN accounts r ON r.account_id = t.receiver_id "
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
    if not isinstance(step, int) or isinstance(step, bool) or step < 1:
        return None, "Field 'step' must be a whole number that is 1 or more."
    tx["step"] = step

    if "type" not in body:
        return None, "Field 'type' is missing."
    if body["type"] not in ALLOWED_TYPES:
        return None, "Field 'type' must be one of: " + ", ".join(ALLOWED_TYPES) + "."
    tx["type"] = body["type"]

    for name in TEXT_FIELDS:
        if name not in body:
            return None, f"Field '{name}' is missing."
        if not isinstance(body[name], str) or not body[name].strip():
            return None, f"Field '{name}' must be a non-empty text."
        if len(body[name]) > MAX_NAME_LENGTH:
            return None, f"Field '{name}' must be at most {MAX_NAME_LENGTH} characters."
        tx[name] = body[name]

    for name in NUMBER_FIELDS:
        if name not in body:
            return None, f"Field '{name}' is missing."
        if not _is_number(body[name]):
            return None, f"Field '{name}' must be a finite number."
        if body[name] < 0:
            return None, f"Field '{name}' must be 0 or more."
        tx[name] = body[name]

    if "transaction_id" in body:  # optional: the id of a stored transaction this request is about
        transaction_id = body["transaction_id"]
        if not isinstance(transaction_id, int) or isinstance(transaction_id, bool) or not 1 <= transaction_id <= 2**63 - 1:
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
    names = ("step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
             "oldbalanceDest", "newbalanceDest")
    return dict(zip(names, row))


def matches_stored(tx, stored):
    """True when the request describes exactly the stored transaction (numbers within rounding noise).
    This stops an analyst decision about one transaction from being filed under another one's id."""
    for name, expected in stored.items():
        value = tx[name]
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
    """Insert one row into predictions_log. ? placeholders: values never get glued into the SQL text."""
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
            conn.execute(INSERT_SQL, values)


def is_authorized(header_value, api_key):
    """True when the Authorization header is `Bearer <api_key>`. The comparison takes the same time
    wherever the first wrong character is, so the key cannot be guessed one character at a time."""
    scheme, _, token = (header_value or "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return False
    return hmac.compare_digest(token.strip().encode("utf-8"), api_key.encode("utf-8"))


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

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok"}), 200

    @app.route("/score", methods=["POST"])
    def score():
        if api_key is not None and not is_authorized(request.headers.get("Authorization"), api_key):
            response = jsonify({"error": "Unauthorized"})
            response.status_code = 401
            response.headers["WWW-Authenticate"] = "Bearer"
            return response  # checked first: no body is read, nothing is validated or saved

        try:
            body = request.get_json(silent=True)  # None if the body is empty or not valid JSON
        except RecursionError:  # absurdly nested JSON: treat it as invalid JSON
            body = None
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
            save_prediction(db_path, model.model_name, model.model_version, probability, verdict, reasons,
                            transaction_id)
        except sqlite3.Error:
            app.logger.exception("Could not write to predictions_log")
            return jsonify({"error": "The prediction could not be saved."}), 500

        return jsonify({
            "probability": probability,
            "verdict": verdict,
            "reasons": reasons,
            "model_version": model.model_version,
        }), 200

    return app
