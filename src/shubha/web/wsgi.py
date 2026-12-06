"""Starts the API: `flask --app shubha.web.wsgi run`.

Settings come from environment variables, so nothing is hard-coded:
  SHUBHA_DB         path to an existing SQLite file (default data/shubha.db); never created here
  SHUBHA_MODEL      path to the trained NaiveBayes JSON file (required)
  SHUBHA_THRESHOLD  optional override of the threshold saved in the model file, a number from 0 to 1
                    (required for nb-v1, which has no saved threshold)
  SHUBHA_TRUE_PRIOR optional fraud rate for the prior correction of probabilities
The checks live in shubha.web.settings; a wrong setting stops the start with a clear message.
"""

import os

from shubha.web.settings import app_from_env

app = app_from_env(os.environ)
