"""Starts the API: `flask --app shubha.web.wsgi run`.

Settings come from environment variables, so nothing is hard-coded:
  SHUBHA_DB         path to the SQLite file (default data/shubha.db)
  SHUBHA_MODEL      path to the trained NaiveBayes JSON file (required)
  SHUBHA_THRESHOLD  the agreed fraud threshold, a number from 0 to 1 (required)
"""

import os

from shubha.ai.naive_bayes import NaiveBayes
from shubha.web.app import create_app
from shubha.web.scorer import ScoringModel


def _required(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Set the environment variable {name} before starting the API.")
    return value


model = ScoringModel(NaiveBayes.load(_required("SHUBHA_MODEL")), float(_required("SHUBHA_THRESHOLD")))
app = create_app(os.environ.get("SHUBHA_DB", "data/shubha.db"), model)
