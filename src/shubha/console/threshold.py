"""The threshold page (FR10): move a slider and see how many alerts a threshold gives and how many are real.

The server does all the counting (metrics.py, one query); the page has no chart data and no fetch call. The only
script is static/slider.js, which sends the form when the slider is released.
"""
import re

from flask import abort, render_template, request, url_for

from shubha.console import metrics

GRID_PATTERN = re.compile(r"0|1|0\.\d{1,2}|1\.0{1,2}", re.ASCII)
DEFAULT_T = "0.5"


def read_threshold():
    """The ?t= text, checked against the 0.00 to 1.00 grid, and its float. Anything else is a 400."""
    values = request.args.getlist("t")
    if len(values) > 1:
        abort(400)
    text = values[0] if values else DEFAULT_T
    if not GRID_PATTERN.fullmatch(text):
        abort(400)
    return text, float(text)


def register(app, db_path, needs_login, read_version):
    """Add the /threshold route (login required; counts only steps 1 to 250)."""
    @app.route("/threshold")
    @needs_login
    def threshold():
        if len(request.args.getlist("version")) > 1:
            abort(400)
        version = read_version()
        text, value = read_threshold()
        if not version:
            return render_template("threshold.html", version=None, empty=True)
        grid = [value, *metrics.PRESETS]
        found = metrics.counts(db_path, version, grid)
        if found["rows"] == 0:
            return render_template("threshold.html", version=version, empty=True, t=text,
                                   first_step=metrics.CONSOLE_STEPS[0],
                                   last_step=metrics.CONSOLE_STEPS[1])

        def row(alerts, true_alerts):
            return metrics.summarize(found["fraud"], found["steps"], alerts, true_alerts)

        chosen = row(*found["at"][0])
        presets = [{"t": f"{p:g}", "link": url_for("threshold", t=f"{p:g}", version=version),
                    **row(*found["at"][i + 1])} for i, p in enumerate(metrics.PRESETS)]
        return render_template(
            "threshold.html", version=version, empty=False, t=text, rows=found["rows"], fraud=found["fraud"],
            steps=found["steps"], chosen=chosen, presets=presets, stored=row(*found["stored"]),
            few_fraud=found["fraud"] < 10, min_steps=metrics.MIN_STEPS_PER_DAY, first_step=metrics.CONSOLE_STEPS[0],
            last_step=metrics.CONSOLE_STEPS[1])
