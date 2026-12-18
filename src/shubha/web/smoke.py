"""Smoke test of a RUNNING API: plays the main scenarios over HTTP and prints PASS / FAIL for each.

Start the API first (see the README), then in a second terminal:

    python -m shubha.web.smoke --url http://127.0.0.1:5000 --db data/shubha.db

The key is read from SHUBHA_API_KEY (never from the command line, so it does not end up in the shell history).
--db is optional and only READ: it picks one stored transaction to test the transaction_id link.
Every passing /score call writes a row to predictions_log and the decision scenarios store decisions,
so run it against a development database, not one with real analyst work in it.
Proxies (HTTP_PROXY, the Windows system proxy) are ignored and redirects are never followed, so the key only
ever goes to --url. Exit codes: 0 every scenario passed, 1 a scenario failed, 2 no key, API unreachable or
unreadable --db.
"""

import argparse
import http.client
import json
import os
import sqlite3
import sys
import urllib.error
import urllib.request
from contextlib import closing
from pathlib import Path

from shubha.web.app import find_stored_transaction

# a takeover-like transaction (new device, another country, failed sign-ins, burst, large amount, reported receiver)
FRAUD_LIKE = {"step": 3, "type": "TRANSFER", "amount": 2400.0, "sender_account_age_days": 300,
              "recipient_account_age_days": 12, "new_device": 1, "location_change": "foreign", "tx_count_1h": 3,
              "amount_vs_avg": 3.1, "new_recipient": 1, "recipient_reports": 3, "failed_logins_24h": 2,
              "channel": "app", "kyc_level": "basic"}
# an everyday payment: known device, same city, usual amount, long-standing receiver
NORMAL = {"step": 14, "type": "PAYMENT", "amount": 180.0, "sender_account_age_days": 600,
          "recipient_account_age_days": 900, "new_device": 0, "location_change": "same_city", "tx_count_1h": 0,
          "amount_vs_avg": 0.9, "new_recipient": 0, "recipient_reports": 0, "failed_logins_24h": 0,
          "channel": "app", "kyc_level": "verified"}
SCORE_KEYS = {"prediction_id", "probability", "verdict", "reasons", "model_version"}
TIMEOUT_S = 10


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: a 3xx comes back as an HTTPError with its own code, so the scenario fails."""

    def redirect_request(self, *args, **kwargs):
        return None


# No proxy (the key must never go anywhere but --url) and no redirects.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def call(base_url, method, path, body=None, key=None, raw=None):
    """Send one request; return (status, parsed JSON or None). Never raises for HTTP error codes."""
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode("utf-8"))
    request = urllib.request.Request(base_url.rstrip("/") + path, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    if key is not None:
        request.add_header("Authorization", f"Bearer {key}")
    try:
        with _OPENER.open(request, timeout=TIMEOUT_S) as response:
            status, text = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, text = error.code, error.read()
    try:
        return status, json.loads(text)
    except ValueError:
        return status, None


def first_stored_transaction(db_path):
    """Return (lowest transaction_id, that transaction as a dict, highest transaction_id), or three Nones."""
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        row = conn.execute("SELECT MIN(transaction_id), MAX(transaction_id) FROM transactions").fetchone()
    if row is None or row[0] is None:
        return None, None, None
    return row[0], find_stored_transaction(db_path, row[0]), row[1]


def run_scenarios(base_url, key, db_path=None):
    """Run every scenario and return a list of (name, passed, detail)."""
    results = []

    def check(name, passed, detail=""):
        results.append((name, bool(passed), detail))

    status, body = call(base_url, "GET", "/health")
    check("GET /health answers 200 without a key", status == 200 and body == {"status": "ok"}, f"got {status}")

    status, _ = call(base_url, "POST", "/score", FRAUD_LIKE)
    check("POST /score without a key is 401", status == 401, f"got {status}")
    status, _ = call(base_url, "POST", "/score", FRAUD_LIKE, key="wrong-key-0123456789")
    check("POST /score with a wrong key is 401", status == 401, f"got {status}")
    status, _ = call(base_url, "POST", "/score", key=key, raw=b"not json")
    check("POST /score with invalid JSON is 400", status == 400, f"got {status}")
    status, body = call(base_url, "POST", "/score", {k: v for k, v in NORMAL.items() if k != "amount"}, key=key)
    check("POST /score with a missing field is 400", status == 400 and "amount" in (body or {}).get("error", ""),
          f"got {status}")
    status, _ = call(base_url, "GET", "/score", key=key)
    check("GET /score is 405", status == 405, f"got {status}")

    status, fraud = call(base_url, "POST", "/score", FRAUD_LIKE, key=key)
    ok = status == 200 and isinstance(fraud, dict) and set(fraud) == SCORE_KEYS
    check("A takeover-like transfer is scored (200, five keys)", ok, f"got {status}")
    check("  ... and flagged as FRAUD with reasons", ok and fraud["verdict"] == "FRAUD" and fraud["reasons"],
          f"verdict {fraud.get('verdict') if ok else '-'}")
    status, normal = call(base_url, "POST", "/score", NORMAL, key=key)
    check("An everyday payment is scored NOT_FRAUD", status == 200 and (normal or {}).get("verdict") == "NOT_FRAUD",
          f"got {status} {(normal or {}).get('verdict')}")

    if ok:
        pid = fraud["prediction_id"]
        status, _ = call(base_url, "POST", "/decisions", {"prediction_id": pid, "decision": "fraud"})
        check("POST /decisions without a key is 401", status == 401, f"got {status}")
        status, body = call(base_url, "POST", "/decisions", {"prediction_id": pid, "decision": "fraud"}, key=key)
        check("The analyst's decision is saved (200)", status == 200 and (body or {}).get("decision") == "fraud",
              f"got {status}")
        status, _ = call(base_url, "POST", "/decisions", {"prediction_id": pid, "decision": "legitimate"}, key=key)
        check("A second decision on the same prediction is 409", status == 409, f"got {status}")
    status, _ = call(base_url, "POST", "/decisions", {"prediction_id": 2**62, "decision": "fraud"}, key=key)
    check("A decision on an unknown prediction is 404", status == 404, f"got {status}")
    status, _ = call(base_url, "POST", "/decisions", {"prediction_id": 1, "decision": "maybe"}, key=key)
    check("A decision that is not fraud/legitimate is 400", status == 400, f"got {status}")

    if db_path:
        transaction_id, stored, max_id = first_stored_transaction(db_path)
        if transaction_id is None:
            check("A stored transaction can be linked (needs a loaded --db)", False, "no transactions in --db")
        else:
            status, _ = call(base_url, "POST", "/score", {**stored, "transaction_id": transaction_id}, key=key)
            check("A stored transaction is scored with its transaction_id (200)", status == 200, f"got {status}")
            changed = {**stored, "amount": stored["amount"] + 1, "transaction_id": transaction_id}
            status, _ = call(base_url, "POST", "/score", changed, key=key)
            check("A request that does not match the stored row is 400", status == 400, f"got {status}")
            status, _ = call(base_url, "POST", "/score", {**stored, "transaction_id": max_id + 1}, key=key)
            check("An unknown transaction_id is 404", status == 404, f"got {status}")
    return results


def main(argv=None) -> int:
    """Command line entry point; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:5000", help="base URL of the running API")
    parser.add_argument("--db", default=None, help="optional: the API's database, read only, to test the link")
    args = parser.parse_args(argv)
    key = os.environ.get("SHUBHA_API_KEY", "").strip()
    if not key:
        print("Set SHUBHA_API_KEY to the key the API was started with.", file=sys.stderr)
        return 2
    if args.db and not Path(args.db).is_file():  # checked before any request, so nothing is written for nothing
        print(f"--db {args.db} is not an existing file.", file=sys.stderr)
        return 2
    try:
        results = run_scenarios(args.url, key, args.db)
    except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
        print(f"Could not reach the API at {args.url}: {type(error).__name__}", file=sys.stderr)
        return 2
    except sqlite3.Error:
        print(f"--db {args.db} could not be read as the API's SQLite database.", file=sys.stderr)
        return 2
    for name, passed, detail in results:
        print(f"{'PASS' if passed else 'FAIL'}  {name}" + ("" if passed else f"  ({detail})"))
    failed = sum(1 for _, passed, _ in results if not passed)
    print(f"\n{len(results) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
