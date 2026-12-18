"""The analyst console app: login, the alert queue and the analyst's decision.

Layers: the console reads the database read-only (queries.py) and saves a decision only by calling the API's
POST /decisions. The console never reads the fraud labels of the database: the Dashboard and Evidence pages draw only
a saved JSON file (statistics.json) and the experiment log. The API key and the console secret stay on the server.
The console never imports the model.
Every message shown to the analyst is a fixed sentence: nothing from the API, the database or an exception
is ever put into a page.
"""
import hmac
import mimetypes
import secrets
import sqlite3
import time
from datetime import timedelta

from flask import Flask, abort, flash, get_flashed_messages, redirect, render_template, request, session, url_for
from werkzeug.exceptions import HTTPException
from werkzeug.routing import IntegerConverter

from shubha.console import (
    casefile,
    chat,
    dashboard,
    investigate,
    live,
    overview,
    queries,
    review,
    statistics_page,
    try_ai,
)
from shubha.replay_score import CONNECTION_ERRORS, ApiAnswerError, make_opener, request_json

# Python reads the type table of the operating system (the registry on Windows, which has no .woff2 entry), so the
# font type is registered here: the static route then sends font/woff2 on every system.
mimetypes.add_type("font/woff2", ".woff2")

MAX_BODY_BYTES = 8 * 1024
MAX_ID = 2**63 - 1
SESSION_HOURS = 8
DECISIONS = ("fraud", "legitimate")
VERSION_PATTERN = queries.VERSION_PATTERN
MESSAGES = {
    200: ("ok", "Decision saved."),
    404: ("bad", "This alert is not in the queue any more."),
    409: ("bad", "Someone else already decided this alert."),
}
SAVE_FAILED = ("bad", "The decision could not be saved. Try again in a moment.")
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; "
       "connect-src 'self'; "
       "form-action 'self'; frame-ancestors 'none'; base-uri 'none'")


class AsciiIntConverter(IntegerConverter):
    """Like werkzeug's int converter, but only the digits 0 to 9: Arabic-Indic or full-width digits are a plain 404."""
    regex = r"[0-9]+"


def create_console(db_path, api_url, api_key, secret_key, password, *, opener=None, secure_cookie=True,
                   login_delay=1.0, runs_log=None, demo=False):
    """opener is for tests; the default never uses a proxy and never follows a redirect (the key must not leave).

    runs_log is the experiment log the Dashboard reads (SHUBHA_RUNS_LOG, default experiments/runs.jsonl).
    demo=True puts the banner "DEMO DATA" on every page (the Docker demo database is invented).
    """
    for name, value in (("api_url", api_url), ("api_key", api_key), ("secret_key", secret_key),
                        ("password", password)):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty text")
    opener = opener or make_opener()
    app = Flask(__name__)
    app.url_map.converters["ascii_int"] = AsciiIntConverter
    app.config["RUNS_LOG_PATH"] = runs_log
    app.config.update(
        SECRET_KEY=secret_key,
        MAX_CONTENT_LENGTH=MAX_BODY_BYTES,
        SESSION_COOKIE_NAME="shubha_console",
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Strict",
        SESSION_COOKIE_SECURE=bool(secure_cookie),
        PERMANENT_SESSION_LIFETIME=timedelta(hours=SESSION_HOURS),
    )

    def error_page(status, text):
        try:
            return render_template("error.html", status=status, text=text), status
        except Exception:   # for example a Host header Flask cannot build URLs for: answer in plain text instead
            app.logger.warning("The error page could not be rendered (status %s)", status)
            return f"{status} {text}", status, {"Content-Type": "text/plain; charset=utf-8"}

    @app.errorhandler(HTTPException)
    def http_error(error):
        return error_page(error.code, error.name)

    @app.errorhandler(sqlite3.Error)
    def database_error(error):
        app.logger.warning("Database error while reading: %s", type(error).__name__)
        return error_page(503, "The database is busy or not readable. Try again in a moment.")

    @app.errorhandler(Exception)
    def unexpected_error(error):
        app.logger.exception("Unhandled error")
        return error_page(500, "Something went wrong.")

    @app.after_request
    def add_headers(response):
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.endpoint != "static":
            response.headers["Cache-Control"] = "no-store"
        return response

    def logged_in():
        return session.get("user") is True

    def csrf_token():
        if "csrf" not in session:
            session["csrf"] = secrets.token_urlsafe(32)
        return session["csrf"]

    def csrf_ok():
        sent, saved = request.form.get("csrf_token", ""), session.get("csrf", "")
        return bool(saved) and hmac.compare_digest(sent.encode("utf-8"), saved.encode("utf-8"))

    def csrf_matches(sent):
        saved = session.get("csrf", "")
        return (bool(saved) and isinstance(sent, str)
                and hmac.compare_digest(sent.encode("utf-8"), saved.encode("utf-8")))

    app.jinja_env.globals["csrf_token"] = csrf_token
    app.jinja_env.globals["chat_intents"] = chat.INTENTS
    app.jinja_env.globals["chat_honesty"] = chat.HONESTY
    app.jinja_env.globals["demo_mode"] = bool(demo)

    def needs_login(view):
        def wrapped(*args, **kwargs):
            if not logged_in():
                return redirect(url_for("login"))
            return view(*args, **kwargs)
        wrapped.__name__ = view.__name__
        return wrapped

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            sent = request.form.get("password", "")
            if hmac.compare_digest(sent.encode("utf-8"), password.encode("utf-8")):
                session.clear()                      # a new session after login: no fixation
                session["user"] = True
                session.permanent = True
                csrf_token()
                return redirect(url_for("review"))
            time.sleep(login_delay)                  # slows guessing without locking real analysts out
            flash("Wrong password.")
            return render_template("login.html", messages=get_flashed_messages()), 401
        if logged_in():
            return redirect(url_for("review"))
        return render_template("login.html", messages=get_flashed_messages())

    @app.route("/logout", methods=["POST"])
    def logout():
        if logged_in() and csrf_ok():
            session.clear()
        return redirect(url_for("login"))

    @app.route("/")
    @needs_login
    def home():
        return redirect(url_for("review"))

    def read_version():
        """The ?version= value: valid text, or the newest model version, or None when nothing is logged yet."""
        version = request.args.get("version")
        if version is None:
            return queries.latest_version(db_path)
        if not VERSION_PATTERN.fullmatch(version):
            abort(400)
        return version

    @app.route("/queue")
    @needs_login
    def queue():
        version = read_version()
        newest = request.args.getlist("sort") == ["new"]     # one sort value, exactly "new"; anything else = default
        rows, total = queries.alerts(db_path, version, newest=newest) if version else ([], 0)
        return render_template("queue.html", version=version, alerts=rows, total=total, limit=queries.QUEUE_LIMIT,
                               newest=newest, messages=get_flashed_messages(with_categories=True))

    overview.register(app, db_path, needs_login)
    live.register(app, db_path, needs_login)
    try_ai.register(app, api_url, api_key, opener, needs_login, csrf_ok)
    dashboard.register(app, needs_login)
    statistics_page.register(app, needs_login)

    @app.route("/about")
    @needs_login
    def about():
        return render_template("about.html")

    casefile.register(app, db_path, needs_login, error_page, MESSAGES[404][1])
    investigate.register(app, db_path, needs_login, error_page, MESSAGES[404][1])
    chat.register(app, db_path, needs_login, csrf_matches, MESSAGES[404][1])

    def save_decision(prediction_id):
        """Check and save one decision through the API; flash a fixed sentence. Returns (version, None) when it
        went through the checks (saved or not), or (None, response) when the request is refused (404 page)."""
        if not csrf_ok():
            abort(400)
        decision = request.form.get("decision", "")
        version = request.form.get("version", "")
        if decision not in DECISIONS or not VERSION_PATTERN.fullmatch(version):
            abort(400)
        if not 1 <= prediction_id <= MAX_ID or not queries.is_open_alert(db_path, prediction_id, version):
            return None, error_page(404, MESSAGES[404][1])  # also stops a decision on a typed, decided or other row
        try:
            status, _ = request_json(opener, "POST", api_url + "/decisions", api_key,
                                    {"prediction_id": prediction_id, "decision": decision})
        except (ApiAnswerError, ValueError) + CONNECTION_ERRORS:
            status = None
        category, text = MESSAGES.get(status, SAVE_FAILED)
        overview.clear_cache()                       # the counts must show this decision at once
        flash(text, category)
        return version, None

    @app.route("/queue/<ascii_int:prediction_id>/decision", methods=["POST"])
    @needs_login
    def decide(prediction_id):
        version, refused = save_decision(prediction_id)
        if refused is not None:
            return refused
        if request.form.get("sort") == "new":        # keep the order the analyst was working in (only this one value)
            return redirect(url_for("queue", version=version, sort="new"))
        return redirect(url_for("queue", version=version))

    review.register(app, db_path, needs_login, read_version, error_page, save_decision)

    return app
