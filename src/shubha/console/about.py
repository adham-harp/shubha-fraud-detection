"""The About page (FR12): what Shubha does and what an analyst should not trust, in plain words.

The page is fixed text. It shows no numbers, no thresholds and no metrics, so it can never go out of date.
The pipeline diagram is fixed too: its labels are plain words and its coordinates are constants worked out here.
"""
from flask import render_template

# (label, caption, kind): kind picks the colour by meaning: data (a file or a step on data), model, human
PIPELINE = (
    ("Raw CSV", "PaySim transactions", "data"),
    ("Clean", "drop broken rows", "data"),
    ("Split", "test set cut first", "data"),
    ("Model and rules", "train data only", "model"),
    ("API", "scores and explains", "model"),
    ("Console", "alerts for analysts", "data"),
    ("Analyst decision", "fraud or legitimate", "human"),
    ("Next model version", "trained on decisions", "model"),
)
PER_ROW, NODE_W, NODE_H, GAP_X, ROW_Y, MARGIN = 4, 140, 64, 20, (14, 134), 10
VIEW_W, VIEW_H = 640, 212


def pipeline():
    """The nodes, the arrows and the sizes of the pipeline diagram (every number is a constant, so always finite)."""
    nodes = []
    for index, (label, caption, kind) in enumerate(PIPELINE):
        column, row = index % PER_ROW, index // PER_ROW
        x, y = MARGIN + column * (NODE_W + GAP_X), ROW_Y[row]
        nodes.append({"x": x, "y": y, "width": NODE_W, "height": NODE_H, "label": label, "caption": caption,
                      "kind": kind, "text_x": x + NODE_W // 2, "label_y": y + 28, "caption_y": y + 48})
    arrows = []
    for row in range(len(ROW_Y)):                      # straight arrows between neighbours of one row
        for column in range(PER_ROW - 1):
            x = MARGIN + column * (NODE_W + GAP_X) + NODE_W
            y = ROW_Y[row] + NODE_H // 2
            arrows.append({"d": f"M{x + 2} {y} H{x + GAP_X - 2}"})
    last = MARGIN + (PER_ROW - 1) * (NODE_W + GAP_X) + NODE_W // 2         # centre of the last column
    first = MARGIN + NODE_W // 2
    top_bottom, bottom_top = ROW_Y[0] + NODE_H, ROW_Y[1]
    middle = (top_bottom + bottom_top) // 2
    elbow = {"d": f"M{last - 30} {top_bottom + 2} V{middle} H{first} V{bottom_top - 3}"}      # row one to row two
    loop = {"d": f"M{last + 30} {bottom_top - 2} V{top_bottom + 3}"}                          # the learning loop
    return {"nodes": nodes, "arrows": arrows, "elbow": elbow, "loop": loop, "width": VIEW_W, "height": VIEW_H,
            "steps": [{"label": label, "caption": caption} for label, caption, _ in PIPELINE]}


def register(app, needs_login):
    """Add the /about route (fixed text; login required)."""
    @app.route("/about")
    @needs_login
    def about():
        return render_template("about.html", pipeline=pipeline())
