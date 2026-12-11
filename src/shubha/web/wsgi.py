"""Starts the API: `flask --app shubha.web.wsgi run`.

Settings come from environment variables, so nothing is hard-coded:
  SHUBHA_DB         path to an existing SQLite file (default data/shubha.db); never created here
  SHUBHA_MODEL      path to the trained NaiveBayes JSON file (required)
  SHUBHA_THRESHOLD  optional override of the threshold saved in the model file, a number from 0 to 1
                    (required for an older model file that has no saved threshold)
  SHUBHA_TRUE_PRIOR optional fraud rate for the prior correction of probabilities
  SHUBHA_API_KEY    required secret for POST /score (callers send "Authorization: Bearer <key>");
                    SHUBHA_ALLOW_NO_AUTH=1 turns the check off for local development only
The checks live in shubha.web.settings; a wrong setting stops the start with a clear message.
"""

import os

from shubha.web.settings import app_from_env

app = app_from_env(os.environ)
