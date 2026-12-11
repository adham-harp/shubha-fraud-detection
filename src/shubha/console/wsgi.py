"""Starts the console: `flask --app shubha.console.wsgi run --port 5001` (settings: see shubha.console.settings)."""
import os

from shubha.console.settings import app_from_env

app = app_from_env(os.environ)
