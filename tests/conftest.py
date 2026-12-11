"""Shared pytest set-up."""

import logging

import pytest


@pytest.fixture(autouse=True)
def quiet_werkzeug():
    """werkzeug's request log can write to a stderr stream that capsys has already closed, which prints
    '--- Logging error ---' and breaks output checks when pytest runs with -p no:logging."""
    # also the API's own error log (Flask names it after the module): in-process servers in the tests
    # write expected server-side tracebacks there, which are not the client's output
    loggers = [logging.getLogger("werkzeug"), logging.getLogger("shubha.web.app"),
               logging.getLogger("shubha.console.app")]
    old = [logger.disabled for logger in loggers]
    for logger in loggers:
        logger.disabled = True
    yield
    for logger, was in zip(loggers, old):
        logger.disabled = was
