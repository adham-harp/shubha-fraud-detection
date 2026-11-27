"""A tiny experiment log: one JSON line per training/evaluation run (no extra libraries).

Every run records WHEN it happened, WHAT it was (name, parameters such as the balancing
strategy, the seed, the threshold) and HOW it did (metrics). Because the file only grows,
any result in a report can be traced back to the run that produced it.

    log_run("nb-balanced", {"strategy": "balanced", "seed": 42}, {"recall": 0.97})
    for run in load_runs(): print(run["name"], run["metrics"])
"""

import json
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATH = Path("experiments") / "runs.jsonl"


def log_run(name: str, params: dict, metrics: dict, path=DEFAULT_PATH, model_version: str = "") -> dict:
    """Append one run to the log and return it."""
    if not name:
        raise ValueError("name must not be empty")
    run = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "name": name,
        "model_version": model_version,
        "params": dict(params),
        "metrics": dict(metrics),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(run, ensure_ascii=False) + "\n")
    return run


def load_runs(path=DEFAULT_PATH) -> list:
    """Return all runs in the order they were logged (empty list if the file does not exist)."""
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def best_run(metric: str, path=DEFAULT_PATH):
    """Return the run with the highest value of `metric`, or None if no run has it."""
    runs = [r for r in load_runs(path) if metric in r["metrics"]]
    return max(runs, key=lambda r: r["metrics"][metric]) if runs else None
