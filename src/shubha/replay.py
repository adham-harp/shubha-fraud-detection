"""Replay mode: play stored transactions in `step` order (1 step = 1 hour), as if they were live."""

import sqlite3
from pathlib import Path

# docs/data_split.md: steps 1-250 are the console / replay range; 251-743 is held out for the final evaluation
CONSOLE_LAST_STEP = 250
LAST_STEP = 743

QUERY = """
SELECT t.transaction_id, t.step, tt.type_name, t.amount,
       t.old_balance_orig, t.new_balance_orig, t.old_balance_dest, t.new_balance_dest
FROM transactions t JOIN transaction_types tt ON tt.type_id = t.type_id
WHERE t.step BETWEEN ? AND ?
ORDER BY t.step, t.transaction_id
"""


def replay(db_path, start_step: int = 1, end_step: int = CONSOLE_LAST_STEP):
    """Yield one dict per transaction, from start_step to end_step, oldest first.

    The default stops at the console range; the held-out steps are only replayed if asked for explicitly.
    """
    if start_step > end_step:
        raise ValueError("start_step must not be greater than end_step")
    # mode=ro: open an existing file read-only; a wrong path is an error, never a new empty database
    conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        for row in conn.execute(QUERY, (start_step, end_step)):
            yield dict(row)
    finally:
        conn.close()


def replay_by_step(db_path, start_step: int = 1, end_step: int = CONSOLE_LAST_STEP):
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
