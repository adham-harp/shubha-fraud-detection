"""The About page (FR12): how the model works, its limits and the synthetic data, in a few plain paragraphs.

The page is fixed text. It shows no numbers, no thresholds and no metrics, so it can never go out of date.
"""
from flask import render_template


def register(app, needs_login):
    """Add the /about route (fixed text; login required)."""
    @app.route("/about")
    @needs_login
    def about():
        return render_template("about.html")
