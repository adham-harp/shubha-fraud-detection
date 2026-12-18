"""The "Try the AI" page (FR7): type one transaction in plain words and see what the scoring API says.

The console sends the transaction to POST /score with the console's API key, like every other call to the API.
It never imports the model or the API app. The page sends no transaction_id, so the API logs the check with
transaction_id NULL and it can never appear in the alert queue or in the threshold counts.

Safety: numbers are parsed with a strict ASCII pattern, the form has a fixed set of fields, and every message
is a fixed sentence: nothing typed by the user, nothing from the API and no exception text is put into a page.
The small result is kept in the signed session for one page view (Post/Redirect/Get), so a refresh never
sends the form again.
"""
import math
import re
from decimal import Decimal

from flask import abort, flash, get_flashed_messages, redirect, render_template, request, session, url_for

from shubha.console.queries import VERSION_PATTERN
from shubha.replay_score import CONNECTION_ERRORS, ApiAnswerError, request_json

# The six Shubha-Sim types. Duplicated here on purpose (the console must not import shubha.web);
# a test checks that this list equals shubha.web.app.ALLOWED_TYPES.
TYPES = ("PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "BILL_PAY", "AIRTIME")
TYPE_LABELS = {
    "PAYMENT": "Payment (paying a shop or service)",
    "TRANSFER": "Transfer (sending money to another account)",
    "CASH_OUT": "Cash out (money taken out of the wallet)",
    "CASH_IN": "Cash in (money put into the wallet)",
    "BILL_PAY": "Bill payment (electricity, water, phone line)",
    "AIRTIME": "Airtime (a phone top-up)",
}
DEFAULT_TYPE = "PAYMENT"
# Fixed values the API needs but this page does not ask for. The names say where the request came from.
PLACEHOLDER_STEP = 1
PLACEHOLDER_SENDER = "TRY_PAGE_SENDER"
PLACEHOLDER_RECEIVER = "TRY_PAGE_RECEIVER"

FIELDS = ("type", "amount", "sender_before", "receiver_before")
NUMBER_PATTERN = re.compile(r"[0-9]{1,11}(?:\.[0-9]{1,2})?", re.ASCII)
MAX_NUMBER_CHARS = 14
MAX_NUMBER = Decimal("10000000000")
TWO_PLACES = Decimal("0.01")
TIMEOUT_SECONDS = 5
MAX_REASONS = 5           # the result lives in a cookie of about 4 KB: keep it small
MAX_REASON_CHARS = 200

EXAMPLES = {
    "normal": {"type": "PAYMENT", "amount": "250.00", "sender_before": "8000.00", "receiver_before": "0"},
    "emptying": {"type": "TRANSFER", "amount": "25000.00", "sender_before": "25000.00", "receiver_before": "0"},
}
EMPTY_FORM = {"type": DEFAULT_TYPE, "amount": "", "sender_before": "", "receiver_before": "0"}

NUMBER_ERROR = ("Enter digits only, for example 250 or 250.50: no commas, spaces or signs, at most 2 decimals "
                "and not more than 10,000,000,000.")
AMOUNT_ERROR = "The amount must be more than zero. " + NUMBER_ERROR
TYPE_ERROR = "Choose one of the listed transaction types."
FIELD_ERRORS = {"type": TYPE_ERROR, "amount": AMOUNT_ERROR, "sender_before": NUMBER_ERROR,
                "receiver_before": NUMBER_ERROR}
API_MESSAGES = {
    "unauthorized": "The console is not allowed to use the scoring service. Ask the person who runs it to check "
                    "the API key.",
    "rejected": "The scoring service did not accept this transaction.",
    "failed": "The scoring service had a problem. Try again in a moment.",
    "unreachable": "The scoring service cannot be reached. Try again in a moment.",
    "unusable": "The scoring service sent an answer this page cannot use.",
}
REASON_LABELS = (("Rule: ", "A screening rule fired: "), ("Model: ", "The model noticed: "))


def parse_number(text):
    """The Decimal for a plain non-negative number such as 250 or 250.50, or None for anything else."""
    if not isinstance(text, str):
        return None
    text = text.strip(" ")
    if len(text) > MAX_NUMBER_CHARS or not NUMBER_PATTERN.fullmatch(text):
        return None
    value = Decimal(text)
    return value if value <= MAX_NUMBER else None


def sender_balance_after(amount, before):
    """max(before - amount, 0), the sender's balance after the transaction."""
    return max(before - amount, Decimal(0))


def read_form(form):
    """Return (values, errors): the cleaned form values as Decimals and text, and a fixed sentence per bad field."""
    values, errors = {}, {}
    kind = form.get("type", "")
    if kind in TYPES:
        values["type"] = kind
    else:
        errors["type"] = TYPE_ERROR
    for name in ("amount", "sender_before", "receiver_before"):
        number = parse_number(form.get(name, ""))
        if number is None or (name == "amount" and number == 0):
            errors[name] = FIELD_ERRORS[name]
        else:
            values[name] = number.quantize(TWO_PLACES)
    return values, errors


# STAGE 4 (the console pages): this form still asks for the PaySim balances. Until the page is redesigned for the
# Shubha-Sim features, the API request carries only the type and the amount and says "everyday" for every causal
# feature, so the model sees a plain transaction. The balance inputs are not sent.
EVERYDAY_FEATURES = {"sender_account_age_days": 600, "recipient_account_age_days": 900, "new_device": 0,
                     "location_change": "same_city", "tx_count_1h": 0, "amount_vs_avg": 1.0, "new_recipient": 0,
                     "recipient_reports": 0, "failed_logins_24h": 0, "channel": "app", "kyc_level": "verified"}


def api_body(values):
    """The POST /score body for the parsed form values."""
    amount = values["amount"]
    return {"step": PLACEHOLDER_STEP, "type": values["type"], "amount": float(amount), **EVERYDAY_FEATURES}


def plain_reason(reason):
    """One reason from the API as a plain sentence: the prefix 'Rule: ' or 'Model: ' becomes words."""
    text = "".join(c for c in reason if c.isascii() and c.isprintable())[:MAX_REASON_CHARS]   # real reasons are ASCII
    for prefix, words in REASON_LABELS:
        if text.startswith(prefix):
            return words + text[len(prefix):]
    return text


def clean_answer(answer):
    """The API's 200 answer reduced to what the page shows, or None if it does not have the expected shape."""
    probability, reasons = answer.get("probability"), answer.get("reasons")
    version = answer.get("model_version")
    if (isinstance(probability, bool) or not isinstance(probability, (int, float))
            or not math.isfinite(probability) or not 0 <= probability <= 1):
        return None
    if not isinstance(reasons, list) or len(reasons) > MAX_REASONS or not all(isinstance(r, str) for r in reasons):
        return None
    if answer.get("verdict") not in ("FRAUD", "NOT_FRAUD") or not isinstance(version, str) \
            or not VERSION_PATTERN.fullmatch(version):
        return None
    return {"verdict": answer["verdict"], "probability": float(probability), "version": version,
            "reasons": [plain_reason(r) for r in reasons]}


def ask_api(opener, api_url, api_key, values):
    """Return (clean answer, None) or (None, key of a fixed sentence in API_MESSAGES)."""
    try:
        status, answer = request_json(opener, "POST", api_url + "/score", api_key, api_body(values),
                                      timeout=TIMEOUT_SECONDS)
    except ApiAnswerError:
        return None, "unusable"
    except (ValueError,) + CONNECTION_ERRORS:
        return None, "unreachable"
    if status == 401:
        return None, "unauthorized"
    if status == 400:
        return None, "rejected"
    if status != 200:
        return None, "failed"
    cleaned = clean_answer(answer)
    return (cleaned, None) if cleaned else (None, "unusable")


def register(app, api_url, api_key, opener, needs_login, csrf_ok):
    """Add the /try route (login and CSRF required); it sends the form to the API and shows a fixed-text result."""
    @app.route("/try", methods=["GET", "POST"])
    @needs_login
    def try_ai():
        if request.method == "POST":
            return submit()
        examples = request.args.getlist("example")
        if len(examples) > 1 or (examples and examples[0] not in EXAMPLES):
            abort(400)
        result = session.pop("try_result", None)
        if examples:                                    # an example only fills the form: it drops a waiting result
            return render_page(dict(EXAMPLES[examples[0]]), {}, None)
        if result:
            return render_page(dict(result["form"]), {}, result["answer"])
        return render_page(dict(EMPTY_FORM), {}, None)

    def render_page(form, errors, result, status=200):
        messages = get_flashed_messages(with_categories=True)
        page = render_template("try.html", form=form, errors=errors, result=result, types=TYPES,
                               type_labels=TYPE_LABELS, messages=messages)
        return page, status

    def submit():
        if not csrf_ok():
            abort(400)
        if any(len(request.form.getlist(name)) > 1 for name in FIELDS + ("csrf_token",)):
            abort(400)
        values, errors = read_form(request.form)
        if errors:
            form = {"type": values.get("type", DEFAULT_TYPE)}
            for name in ("amount", "sender_before", "receiver_before"):
                form[name] = f"{values[name]:.2f}" if name in values else ""
            return render_page(form, errors, None, 400)
        answer, problem = ask_api(opener, api_url, api_key, values)
        form = {"type": values["type"], "amount": f"{values['amount']:.2f}",
                "sender_before": f"{values['sender_before']:.2f}",
                "receiver_before": f"{values['receiver_before']:.2f}"}
        if problem:
            flash(API_MESSAGES[problem], "bad")
            session["try_result"] = {"form": form, "answer": None}   # the form comes back filled in
        else:
            after = sender_balance_after(values["amount"], values["sender_before"])
            session["try_result"] = {"form": form, "answer": {**answer, "sender_after": f"{after:,.2f}"}}
        return redirect(url_for("try_ai"))
