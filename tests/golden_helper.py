"""Canonical form of a pipeline output, for the golden test: floats rounded to 9 digits, then hashed."""
import hashlib
import json


def _round(obj):
    if isinstance(obj, float):
        return round(obj, 9)
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v) for v in obj]
    return obj


def canonical_hash(path, drop=()):
    """SHA-256 of the JSON file with rounded floats and without the keys in drop."""
    data = json.loads(open(path, encoding="utf-8").read())
    for key in drop:
        data.pop(key, None)
    return hashlib.sha256(json.dumps(_round(data), sort_keys=True).encode()).hexdigest()
