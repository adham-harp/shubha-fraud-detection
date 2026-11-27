"""Replay mode: play stored transactions in `step` order (1 step = 1 hour), as if they were live."""

import sqlite3

QUERY = """
SELECT t.transaction_id, t.step, tt.type_name, t.amount,
       t.old_balance_orig, t.new_balance_orig, t.old_balance_dest, t.new_balance_dest
FROM transactions t JOIN transaction_types tt ON tt.type_id = t.type_id
WHERE t.step BETWEEN ? AND ?
ORDER BY t.step, t.transaction_id
"""


def replay(db_path, start_step: int = 1, end_step: int = 743):
    """Yield one dict per transaction, from start_step to end_step, oldest first."""
    if start_step > end_step:
        raise ValueError("start_step must not be greater than end_step")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        for row in conn.execute(QUERY, (start_step, end_step)):
            yield dict(row)
    finally:
        conn.close()


def replay_by_step(db_path, start_step: int = 1, end_step: int = 743):
    """Yield (step, [transactions of that hour]) so a console can refresh once per simulated hour."""
    current, batch = None, []
    for tx in replay(db_path, start_step, end_step):
        if current is not None and tx["step"] != current:
            yield current, batch
            batch = []
        current = tx["step"]
        batch.append(tx)
    if batch:
        yield current, batch
