"""Score the stored console-range transactions through the real API and link each prediction to its row.

Why this file exists
- The analyst console needs real predictions, each one saved in predictions_log with the id of the stored
  transaction, so the analyst's decision can later be joined to the fraud label.
- Every score goes through POST /score over HTTP, so the API's checks, logging and model are the real ones.

Safety
- The API key is read only from the environment variable SHUBHA_API_KEY and is never printed.
- The database is opened read-only, one short connection per step, closed before any request is sent.
- Only steps 1 to 240 (the console range, docs/data_split.md) are ever sent. A database that holds a
  held-out row (step above 240) is refused before anything is sent.
- No proxy is used and no redirect is followed, so the key can only go to the address you gave.
- Run ONE copy at a time: nothing in the database stops two parallel runs from logging the same row twice.
  A rerun is safe: rows that already have a prediction of the same --model-version are skipped.

Usage (from the project root; the API must be running on the SAME database):
    python -m shubha.replay_score --db data/console.db --api-url http://127.0.0.1:5000 \
        --model-version nb-v3 --steps 1-24

Slow replay for a live demo: add --pace 0.2 to wait 0.2 seconds after each scored transaction (0 to 5, default 0),
so the Overview and Alerts pages of the console visibly fill while the run goes on.

Exit codes: 0 done, 1 stopped during the run, 2 bad arguments, missing key or API not reachable at the start.
"""

import argparse
import http.client
import json
import os
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from contextlib import closing
from pathlib import Path
from urllib.parse import urlparse

from shubha.replay import CONSOLE_LAST_STEP

CONSOLE_FIRST_STEP = 1
TIMEOUT_SECONDS = 10
MAX_ANSWER_BYTES = 64 * 1024
MAX_MESSAGE_CHARS = 200
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
STEPS_PATTERN = re.compile(r"([0-9]{1,3})(?:-([0-9]{1,3}))?", re.ASCII)
MIN_FRAUD_LABELS = 10
ID_CHUNK = 500
MAX_PACE_SECONDS = 5.0
PACE_PATTERN = re.compile(r"[0-9]{1,2}(?:\.[0-9]{1,6})?", re.ASCII)

STEP_ROWS_SQL = (
    "SELECT t.transaction_id, t.step, tt.type_name, t.amount, t.sender_account_age_days, "
    "t.recipient_account_age_days, t.new_device, t.location_change, t.tx_count_1h, t.amount_vs_avg, "
    "t.new_recipient, t.recipient_reports, t.failed_logins_24h, t.channel, t.kyc_level "
    "FROM transactions t "
    "JOIN transaction_types tt ON tt.type_id = t.type_id "
    "WHERE t.step = ? ORDER BY t.transaction_id"
)
SCORED_IDS_SQL = (
    "SELECT DISTINCT p.transaction_id FROM predictions_log p "
    "JOIN transactions t ON t.transaction_id = p.transaction_id "
    "WHERE t.step = ? AND p.model_version = ?"
)
HELD_OUT_COUNT_SQL = "SELECT COUNT(*) FROM transactions WHERE step < ? OR step > ?"
API_FIELDS = ("step", "type", "amount", "sender_account_age_days", "recipient_account_age_days", "new_device",
              "location_change", "tx_count_1h", "amount_vs_avg", "new_recipient", "recipient_reports",
              "failed_logins_24h", "channel", "kyc_level")


class UsageError(Exception):
    """A bad argument or setting (exit code 2)."""


class StopRun(Exception):
    """The run must stop now (exit code 1); the message says why."""


class ApiAnswerError(Exception):
    """The API answered with something that is not a small JSON object."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect, so the key is never forwarded to another address."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Never follow a redirect (the console key must only go to the configured API address)."""
        return None


def parse_steps(text: str) -> tuple:
    """Return (first, last) from '5' or '1-24'; only steps 1 to 240 in order are allowed. Raises UsageError."""
    match = STEPS_PATTERN.fullmatch(text or "")
    if match is None:
        raise UsageError("--steps must look like 5 or 1-24.")
    first = int(match.group(1))
    last = int(match.group(2)) if match.group(2) is not None else first
    if not CONSOLE_FIRST_STEP <= first <= last <= CONSOLE_LAST_STEP:
        raise UsageError(f"--steps must be within {CONSOLE_FIRST_STEP} to {CONSOLE_LAST_STEP}, "
                         "with the first step not above the last.")
    return first, last


def parse_pace(text: str) -> float:
    """Return the pause in seconds from '0.2' or '1'; only plain numbers from 0 to 5 are allowed. Raises UsageError."""
    if not isinstance(text, str) or PACE_PATTERN.fullmatch(text) is None or float(text) > MAX_PACE_SECONDS:
        raise UsageError(f"--pace must be a plain number of seconds from 0 to {MAX_PACE_SECONDS:g}, like 0.2.")
    return float(text)


def check_model_version(text: str) -> str:
    """Return the model version if it is 1 to 100 characters. Raises UsageError."""
    if not isinstance(text, str) or not text.strip() or len(text) > 100:
        raise UsageError("--model-version must be 1 to 100 characters.")
    return text


def check_api_url(url: str, allow_remote: bool) -> str:
    """Return the API base address without a trailing slash. Raises UsageError for an unsafe address."""
    try:
        parsed = urlparse(url)
        parsed.port  # raises ValueError for a bad port
    except ValueError:
        raise UsageError("--api-url is not a valid address.") from None
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise UsageError("--api-url must start with http:// or https:// and name a host.")
    if parsed.username is not None or parsed.password is not None:
        raise UsageError("--api-url must not contain a user name or password.")
    if parsed.query or parsed.fragment or parsed.params:
        raise UsageError("--api-url must be a plain address without parameters.")
    if parsed.scheme == "http" and parsed.hostname not in LOCAL_HOSTS and not allow_remote:
        raise UsageError("The API key would travel in clear text to a remote host. Use https://, "
                         "or add --allow-remote if you accept that.")
    return url.rstrip("/")


def clean_message(value, limit: int = MAX_MESSAGE_CHARS) -> str:
    """Make text from the API safe to print: no control characters, at most `limit` characters."""
    text = "".join(ch if ch.isprintable() else " " for ch in str(value))
    return text[:limit]


def make_opener():
    """An opener that never uses a proxy and never follows a redirect."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect)


def request_json(opener, method: str, url: str, api_key=None, body=None, timeout=None) -> tuple:
    """Send one request and return (status, parsed JSON object). Raises ApiAnswerError for a bad answer
    and OSError / HTTPException subclasses for connection problems. The key is never part of an error."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    if api_key is not None:
        request.add_header("Authorization", "Bearer " + api_key)
    try:
        with opener.open(request, timeout=TIMEOUT_SECONDS if timeout is None else timeout) as response:
            status, raw = response.status, response.read(MAX_ANSWER_BYTES + 1)
    except urllib.error.HTTPError as exc:  # 3xx (not followed), 4xx, 5xx
        status = exc.code
        try:
            raw = exc.read(MAX_ANSWER_BYTES + 1)
        finally:
            exc.close()
    if len(raw) > MAX_ANSWER_BYTES:
        raise ApiAnswerError("The API's answer is too large.")
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, RecursionError):
        raise ApiAnswerError(f"The API's answer (status {status}) is not JSON.") from None
    if not isinstance(parsed, dict):
        raise ApiAnswerError(f"The API's answer (status {status}) is not a JSON object.")
    return status, parsed


CONNECTION_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError)


def check_api_health(opener, base_url: str) -> None:
    """GET /health must answer 200. Raises UsageError (exit 2) otherwise."""
    try:
        status, _ = request_json(opener, "GET", base_url + "/health")
    except (ApiAnswerError, ValueError) + CONNECTION_ERRORS:
        raise UsageError("API not reachable at the given --api-url.") from None
    if status != 200:
        raise UsageError(f"API not reachable: /health answered status {status}.")


def db_uri(db_path) -> str:
    """Read-only SQLite address: a wrong path is an error, never a new empty database."""
    return Path(db_path).resolve().as_uri() + "?mode=ro"


def check_database(db_path) -> None:
    """The file must exist (UsageError) and must hold no step outside 1..240 (StopRun)."""
    if not Path(db_path).is_file():
        raise UsageError(f"Database file {db_path} does not exist.")
    try:
        with closing(sqlite3.connect(db_uri(db_path), uri=True)) as conn:
            outside = conn.execute(HELD_OUT_COUNT_SQL, (CONSOLE_FIRST_STEP, CONSOLE_LAST_STEP)).fetchone()[0]
    except sqlite3.Error:
        raise UsageError(f"{db_path} is not a readable Shubha database.") from None
    if outside:
        raise StopRun("The database holds transactions outside steps "
                      f"{CONSOLE_FIRST_STEP}-{CONSOLE_LAST_STEP} (held-out range). Nothing was sent. "
                      "Load a database made from console_range.csv.")


def to_api_body(row) -> dict:
    """Turn a query row into the request body: the 14 API fields plus transaction_id. Never a fraud label."""
    body = dict(zip(API_FIELDS, row[1:]))
    body["transaction_id"] = row[0]
    return body


def read_step(db_path, step: int, model_version: str) -> tuple:
    """Return (request bodies of this step, set of transaction_ids already scored with this model_version).
    The connection is closed before this function returns."""
    with closing(sqlite3.connect(db_uri(db_path), uri=True)) as conn:
        rows = [to_api_body(row) for row in conn.execute(STEP_ROWS_SQL, (step,))]
        scored = {r[0] for r in conn.execute(SCORED_IDS_SQL, (step, model_version))}
    return rows, scored


def count_fraud_labels(db_path, ids) -> int:
    """How many of these transactions have is_fraud = 1 (read-only)."""
    ids, total = list(ids), 0
    with closing(sqlite3.connect(db_uri(db_path), uri=True)) as conn:
        for start in range(0, len(ids), ID_CHUNK):
            part = ids[start:start + ID_CHUNK]
            marks = ",".join("?" * len(part))
            total += conn.execute(
                f"SELECT COUNT(*) FROM fraud_labels WHERE is_fraud = 1 AND transaction_id IN ({marks})", part
            ).fetchone()[0]  # only "?" marks are built into the text, never a value
    return total


def score_one(opener, base_url: str, api_key: str, body: dict, model_version: str) -> str:
    """POST one transaction. Returns the verdict. Raises StopRun on any problem."""
    if not CONSOLE_FIRST_STEP <= body["step"] <= CONSOLE_LAST_STEP:
        raise StopRun("A row outside the console range was about to be sent; stopped before sending it.")
    try:
        status, answer = request_json(opener, "POST", base_url + "/score", api_key, body)
    except ApiAnswerError as exc:
        raise StopRun(str(exc)) from None
    except CONNECTION_ERRORS + (ValueError,) as exc:  # ValueError: a value http.client refuses to send
        raise StopRun(f"Connection to the API failed ({type(exc).__name__}).") from None
    if status != 200:
        error_text = str(answer.get("error", "")).replace(api_key, "[key]")  # mask before cutting
        message = f"The API answered status {status}: {clean_message(error_text)}"
        if status in (400, 404):
            message += (" Check that the API's SHUBHA_DB is this same console database"
                        " (the one given to --db).")
        raise StopRun(message)
    if answer.get("model_version") != model_version:
        raise StopRun("The API scored with model version "
                      f"{clean_message(answer.get('model_version'), 100)!r}, not {model_version!r}. "
                      "One row was logged under the API's version. Stopped.")
    verdict = answer.get("verdict")
    if verdict not in ("FRAUD", "NOT_FRAUD"):
        raise StopRun("The API answered with an unknown verdict.")
    return verdict


def run(db_path, base_url: str, api_key: str, model_version: str, first: int, last: int, opener, stats: dict,
        pace: float = 0.0) -> None:
    """Score steps first..last. `stats` is updated as the run goes, so it is complete if the run stops.

    pace is a pause in seconds after each scored transaction (0 = none); the pause is not counted in the timing.
    """
    for step in range(first, last + 1):
        rows, already = read_step(db_path, step, model_version)  # connection closed before any request
        stats["read"] += len(rows)
        for body in rows:
            if body["transaction_id"] in already:
                stats["skipped"] += 1
                continue
            started = time.perf_counter()
            verdict = score_one(opener, base_url, api_key, body, model_version)
            stats["seconds"] += time.perf_counter() - started
            stats["scored"] += 1
            stats[verdict] += 1
            stats["scored_ids"].append(body["transaction_id"])
            if pace > 0:
                time.sleep(pace)
        stats["steps_done"] += 1


def print_summary(db_path, stats: dict, stopped: bool) -> None:
    """Print the counts of this run (also when it stopped early)."""
    try:
        labels = count_fraud_labels(db_path, stats["scored_ids"])
    except sqlite3.Error:
        labels = None
    print("Stopped early." if stopped else "Done.")
    print(f"steps done: {stats['steps_done']}")
    print(f"transactions read: {stats['read']}")
    print(f"scored: {stats['scored']}")
    print(f"skipped (already scored with this model version): {stats['skipped']}")
    print(f"FRAUD: {stats['FRAUD']}")
    print(f"NOT_FRAUD: {stats['NOT_FRAUD']}")
    if labels is not None:
        print(f"fraud labels among scored rows: {labels}")
        if labels < MIN_FRAUD_LABELS:
            print(f"Warning: fewer than {MIN_FRAUD_LABELS} fraud labels in the scored rows; "
                  "threshold-slider numbers from this slice would be unreliable.")
    if stats["scored"]:
        print(f"seconds: {stats['seconds']:.2f}, mean ms per scored transaction: "
              f"{1000 * stats['seconds'] / stats['scored']:.1f}")


def main(argv=None) -> int:
    """Command line entry point; returns the exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog="The API key comes only from the environment variable SHUBHA_API_KEY. "
               "Run one copy at a time: parallel runs could log the same transaction twice.")
    parser.add_argument("--db", required=True, help="the console database (the API must use the same file)")
    parser.add_argument("--api-url", required=True, help="API address, for example http://127.0.0.1:5000")
    parser.add_argument("--model-version", required=True, help="the model version the API runs, for example nb-v3")
    parser.add_argument("--steps", required=True, help="steps to score, for example 5 or 1-24 (1 to 240)")
    parser.add_argument("--pace", default="0", help="seconds to wait after each scored transaction, 0 to 5 "
                                                    "(default 0); use 0.2 for a live demo")
    parser.add_argument("--allow-remote", action="store_true", help="allow plain http to a non-local host")
    args = parser.parse_args(argv)

    try:
        first, last = parse_steps(args.steps)
        version = check_model_version(args.model_version)
        pace = parse_pace(args.pace)
        base_url = check_api_url(args.api_url, args.allow_remote)
        api_key = os.environ.get("SHUBHA_API_KEY", "").strip()
        if not api_key:
            raise UsageError("Set the environment variable SHUBHA_API_KEY.")
        if any(ch.isspace() or not ch.isprintable() or ord(ch) > 126 for ch in api_key):
            raise UsageError("SHUBHA_API_KEY must be letters, digits or symbols only, with no spaces "
                             "(the same rule as the API).")
        opener = make_opener()
        try:
            check_database(args.db)
        except StopRun as exc:
            print(f"Stopped: {exc}", file=sys.stderr)
            return 1
        check_api_health(opener, base_url)
    except UsageError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    stats = {"steps_done": 0, "read": 0, "scored": 0, "skipped": 0, "FRAUD": 0, "NOT_FRAUD": 0,
             "seconds": 0.0, "scored_ids": []}
    stopped = False
    try:
        run(args.db, base_url, api_key, version, first, last, opener, stats, pace)
    except StopRun as exc:
        stopped = True
        print(f"Stopped: {exc}", file=sys.stderr)
    except sqlite3.Error:
        stopped = True
        print("Stopped: the database could not be read.", file=sys.stderr)
    print_summary(args.db, stats, stopped)
    return 1 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
