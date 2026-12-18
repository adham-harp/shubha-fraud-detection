"""Small Shubha-Sim rows for tests: 22-column CSV rows and API bodies, with everyday defaults."""

from shubha.db.load import SIM_COLUMNS

CSV_COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
               "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"] + SIM_COLUMNS
API_FIELDS = ["step", "type", "amount"] + SIM_COLUMNS

# an everyday transaction: known device, same city, usual amount, long-standing receiver
EVERYDAY = {"sender_account_age_days": 600, "recipient_account_age_days": 900, "new_device": 0,
            "location_change": "same_city", "tx_count_1h": 0, "amount_vs_avg": 0.9, "new_recipient": 0,
            "recipient_reports": 0, "failed_logins_24h": 0, "channel": "app", "kyc_level": "verified"}
# an account-takeover-like transaction (fires the account_takeover_signs rule)
TAKEOVER = {"sender_account_age_days": 300, "recipient_account_age_days": 12, "new_device": 1,
            "location_change": "foreign", "tx_count_1h": 3, "amount_vs_avg": 3.1, "new_recipient": 1,
            "recipient_reports": 3, "failed_logins_24h": 2, "channel": "app", "kyc_level": "basic"}


def sim_row(step, kind, amount, fraud=0, orig="C0000001", dest="M0000001", features=None, **changes):
    """One CSV row (list in CSV_COLUMNS order). `features` is EVERYDAY or TAKEOVER; `changes` override one column."""
    values = {**(features or (TAKEOVER if fraud else EVERYDAY)), **changes}
    return [step, kind, amount, orig, 1000.0, 1000.0 - amount, dest, 500.0, 500.0 + amount, fraud, 0] + [
        values[name] for name in SIM_COLUMNS]


def sim_body(step=3, kind="TRANSFER", amount=2400.0, features=None, **changes):
    """One /score request body (takeover-like unless `features` says otherwise)."""
    return {"step": step, "type": kind, "amount": amount, **(features or TAKEOVER), **changes}


def stored_api_body(db, step):
    """The /score body (with transaction_id) of the first stored transaction at `step`, read from a database file."""
    import sqlite3
    from contextlib import closing

    columns = ", ".join("t." + name for name in API_FIELDS[3:])
    with closing(sqlite3.connect(db)) as conn:
        row = conn.execute(f"SELECT t.transaction_id, t.step, tt.type_name, t.amount, {columns} FROM transactions t "
                           "JOIN transaction_types tt ON tt.type_id = t.type_id WHERE t.step = ? "
                           "ORDER BY t.transaction_id LIMIT 1", (step,)).fetchone()
    return {"transaction_id": row[0], "step": row[1], "type": row[2], "amount": row[3],
            **dict(zip(API_FIELDS[3:], row[4:]))}


def give_everyday_features(db_path):
    """Fill the Shubha-Sim columns of every stored transaction that has none with the EVERYDAY values (for test
    databases built by hand without them), so the rows can be sent to the API with their transaction_id."""
    import sqlite3
    from contextlib import closing

    assignments = ", ".join(f"{name} = ?" for name in EVERYDAY)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute(f"UPDATE transactions SET {assignments} WHERE new_device IS NULL", tuple(EVERYDAY.values()))


def api_body_of(db_path, transaction_id):
    """The /score body (with transaction_id) of one stored transaction."""
    import sqlite3
    from contextlib import closing

    columns = ", ".join("t." + name for name in API_FIELDS[3:])
    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute(f"SELECT t.step, tt.type_name, t.amount, {columns} FROM transactions t "
                           "JOIN transaction_types tt ON tt.type_id = t.type_id WHERE t.transaction_id = ?",
                           (transaction_id,)).fetchone()
    return {"transaction_id": transaction_id, **dict(zip(API_FIELDS, row))}
