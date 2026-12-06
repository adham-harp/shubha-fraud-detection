# AGREEMENT WITH NASR (confirm in the group chat): the web app only needs, from the model object it is given:
# .model_name (str), .model_version (str), .threshold (float 0-1) and .score_transaction(tx: dict) -> (probability, reasons).
"""Scoring API: analyst pages (M4) POST a transaction to /score and get a verdict back."""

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

    return tx, None


def check_model_output(probability, reasons):
    """Make sure the model's answer is usable. Raises ModelOutputError if not."""
    if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not math.isfinite(probability):
        raise ModelOutputError("the probability is not a finite number")
    if not 0 <= probability <= 1:
        raise ModelOutputError("the probability is outside 0..1")
    if not isinstance(reasons, (list, tuple)) or not all(isinstance(r, str) for r in reasons):
        raise ModelOutputError("the reasons are not a list of text")
    return float(probability), list(reasons)


def save_prediction(db_path, model_name, model_version, probability, verdict, reasons):
    """Insert one row into predictions_log. ? placeholders: values never get glued into the SQL text."""
    values = (
        None,                  # transaction_id: typed-in transaction, not a loaded row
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
            save_prediction(db_path, model.model_name, model.model_version, probability, verdict, reasons)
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
