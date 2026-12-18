"""Ask about this alert: short template answers over data that is already stored. No language model, no network.

Every answer is built from the evidence list and the points of console/investigate.py (the points rules are reused,
never copied) and from the stored reasons and probability of the alert. The module reads the database only through
the connection the caller holds (opened by queries.connect, which refuses fraud_labels) and never writes. It
explains; it does not decide, and it never claims certainty or accuracy. Every factual sentence ends with a citation
[E<n>] of an evidence item that exists on the alert. Missing or non-finite data reads "not available".
"""
import json
import re
from contextlib import closing

from flask import jsonify, request

from shubha.console import casefile, investigate, queries

MAX_BODY = 2048
MAX_TEXT = 200
MAX_ANSWER = 600
HONESTY = "Explains from stored signals. Not a language model. It does not decide; you do."
BAD_INPUT = "The question could not be read."
INTENTS = {
    "why_flagged": "Why flagged?",
    "looks_like_fraud": "Does it look like fraud?",
    "what_would_clear": "What would clear it?",
    "strongest_signal": "Strongest signal",
    "compare_usual": "Compare to usual",
    "check_next": "What to check next",
    "recipient": "The recipient",
    "customer_history": "Customer history",
    "help": "Help",
}
SUGGESTIONS = {
    "why_flagged": ("looks_like_fraud", "strongest_signal", "check_next"),
    "looks_like_fraud": ("what_would_clear", "check_next", "strongest_signal"),
    "what_would_clear": ("looks_like_fraud", "check_next"),
    "strongest_signal": ("what_would_clear", "compare_usual", "check_next"),
    "compare_usual": ("customer_history", "looks_like_fraud"),
    "check_next": ("recipient", "customer_history", "looks_like_fraud"),
    "recipient": ("customer_history", "check_next"),
    "customer_history": ("compare_usual", "check_next"),
    "help": ("why_flagged", "looks_like_fraud", "check_next"),
}
# keyword -> intent, first match wins (most specific first)
KEYWORDS = (
    ("what_would_clear", ("clear", "lower", "dismiss", "innocent")),
    ("looks_like_fraud", ("fraud", "legit", "genuine", "scam", "real")),
    ("strongest_signal", ("strong", "biggest", "main", "important")),
    ("compare_usual", ("usual", "normal", "typical", "average", "compare")),
    ("recipient", ("recipient", "receiver", "payee", "beneficiary")),
    ("customer_history", ("history", "customer", "sender", "before", "earlier")),
    ("check_next", ("next", "check", "verify", "should i", "todo")),
    ("why_flagged", ("why", "flag", "reason", "alert")),
)
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")
_CITE = re.compile(r"\[E(\d+)\]")
_TRAIL = re.compile(r"\s*\[E\d+\]\s*$")


def clean_text(text):
    """The free text, stripped, control characters removed and cut to MAX_TEXT; None when it is not text."""
    if not isinstance(text, str):
        return None
    return _CONTROL.sub(" ", text).strip()[:MAX_TEXT]


def intent_from_text(text):
    """Map free text to an intent by keyword; anything unknown is help."""
    low = (clean_text(text) or "").lower()
    for intent, words in KEYWORDS:
        if any(w in low for w in words):
            return intent
    return "help"


def _strip(sentence):
    return _TRAIL.sub("", sentence).rstrip(" .")


def _cite(sentence, n):
    return f"{_strip(sentence)}. [E{n}]"


def _item(view, n):
    for item in view["evidence"]:
        if item["n"] == n:
            return item["text"]
    return None


def _evidence_sentence(view, n):
    text = _item(view, n)
    return _cite(text if text is not None else "This evidence is not available", n if text is not None else 1)


def _finish(view, intent, sentences):
    """Join whole sentences up to MAX_ANSWER characters and collect the citations that are really in the text."""
    out = ""
    for s in sentences:
        nxt = (out + " " + s).strip()
        if len(nxt) > MAX_ANSWER:
            if not out:
                nxt = s[:MAX_ANSWER - 8].rstrip() + "... [E1]"
            else:
                break
        out = nxt
    numbers = {n["n"] for n in view["evidence"]}
    cites = sorted({int(c) for c in _CITE.findall(out) if int(c) in numbers})
    return {"answer": out, "cites": cites, "intent": intent, "suggestions": list(SUGGESTIONS[intent])}


def _build(view, intent):
    points = view["points"]
    if intent == "help":
        names = ", ".join(INTENTS[i].lower() for i in INTENTS if i != "help")
        return [f"I can answer from the stored signals of this alert: {names}.", HONESTY]
    if intent == "why_flagged":
        return [_evidence_sentence(view, 7), _evidence_sentence(view, 8),
                "The stored probability and reasons come from the model flag and give no points. [E8]"]
    if intent == "looks_like_fraud":
        s, c, score = view["suggestion"], view["confidence"], view["score"]
        return [f"Heuristic suggestion: {s} (confidence {c}, {score} points over {view['usable']} usable evidence "
                f"items). [E8]",
                "Heuristic, not validated; no accuracy is claimed, and it repeats the model's own signals. [E8]",
                "It is not proof either way: you decide in the queue. [E8]"]
    if intent == "what_would_clear":
        plus = [p for p in points if p[1] > 0]
        if not plus:
            return ["No signal adds points to this alert, so removing a signal would not lower the score. [E8]",
                    "That does not mean the model would change its mind. [E8]"]
        out = [_cite(f"If this signal were absent the score would be {p[1]} lower: {_strip(p[2])}", p[0])
               for p in plus]
        out.append("This only recounts the points; it does not say the model would change its mind. [E8]")
        return out
    if intent == "strongest_signal":
        plus = sorted((p for p in points if p[1] > 0), key=lambda p: (-p[1], p[0]))
        if not plus:
            return ["No signal adds points here; the alert rests only on the model flag. [E8]"]
        p = plus[0]
        return [_cite(f"Strongest point-giving signal: {_strip(p[2])}", p[0]),
                f"Total score is {view['score']}; the stored probability gives no points. [E8]"]
    if intent == "compare_usual":
        p = next(p for p in points if p[0] == 4)
        return [_cite(_item(view, 4) or "Amount is not available", 4), _cite(p[2], 4)]
    if intent == "recipient":
        p = next(p for p in points if p[0] == 2)
        return [_cite(_item(view, 2) or "Recipient is not available", 2), _cite(p[2], 2)]
    if intent == "customer_history":
        p = next(p for p in points if p[0] == 6)
        return [_cite(_item(view, 6) or "History is not available", 6), _cite(p[2], 6)]
    # check_next
    out = []
    unknown = [p[0] for p in points if "not available" in p[2] and p[0] != 5]
    for p in points:
        if p[0] in unknown:
            out.append(_cite("Find out the missing item: " + _strip(p[2]), p[0]))
    for p in points:
        if p[1] > 0 and p[0] not in unknown:
            out.append(_cite("Check with the customer or the other side: " + _strip(p[2]), p[0]))
    if not out:
        out.append("No signal stands out; look at the sender history and the recipient. [E6]")
    out.append("These are suggestions to look at, not findings. [E8]")
    return out


def answer(conn, prediction_id, intent, text=None, *, version):
    """The answer for one open alert, or None when it is not one. intent must be in INTENTS or None with text."""
    if intent is None or intent == "":
        intent = intent_from_text(text)
    if intent not in INTENTS:
        raise ValueError("unknown intent")
    view = investigate.investigation_on(conn, prediction_id, version)
    if view is None:
        return None
    return _finish(view, intent, _build(view, intent))


def register(app, db_path, needs_login, csrf_matches, not_found_text):
    """Add POST /alerts/<prediction_id>/chat (login required, CSRF checked, JSON in and out, nothing stored)."""

    def refuse(status, message):
        return jsonify({"error": message}), status

    @app.route("/alerts/<ascii_int:prediction_id>/chat", methods=["POST"])
    @needs_login
    def chat(prediction_id):
        sent = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token", "")
        if not csrf_matches(sent):
            return refuse(400, BAD_INPUT)
        if request.content_length is None or request.content_length > MAX_BODY:
            return refuse(400, BAD_INPUT)
        raw = request.get_data(cache=False)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError, RecursionError):
            return refuse(400, BAD_INPUT)
        if not isinstance(body, dict):
            return refuse(400, BAD_INPUT)
        intent, text = body.get("intent"), body.get("text")
        if text is not None and not isinstance(text, str):
            return refuse(400, BAD_INPUT)
        if isinstance(text, str) and len(text) > MAX_TEXT:
            return refuse(400, BAD_INPUT)
        if intent is None:
            if not (clean_text(text) or ""):
                return refuse(400, BAD_INPUT)
        elif not isinstance(intent, str) or intent not in INTENTS:
            return refuse(400, BAD_INPUT)
        if not 1 <= prediction_id <= casefile.MAX_ID:
            return refuse(404, not_found_text)
        version = casefile.read_version(db_path)
        if not version:
            return refuse(404, not_found_text)
        with closing(queries.connect(db_path)) as conn:
            result = answer(conn, prediction_id, intent, text, version=version)
        if result is None:
            return refuse(404, not_found_text)
        return jsonify(result)
