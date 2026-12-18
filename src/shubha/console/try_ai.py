"""The "Try the AI" page (FR7): type one transaction in plain words and see what the scoring API says.

The console sends the transaction to POST /score with the console's API key, like every other call to the API.
It never imports the model or the API app. The page sends no transaction_id, so the API logs the check with
transaction_id NULL and it can never appear in the alert queue or in the threshold counts. The form asks for the
Shubha-Sim features in plain words; the hour of the day becomes the step (hour plus one).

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
YES_NO = (("0", "No"), ("1", "Yes"))
LOCATIONS = (("same_city", "In the usual city"), ("other_city", "In another city"), ("foreign", "Abroad"))
CHANNELS = (("app", "Mobile app"), ("ussd", "USSD"), ("agent", "At an agent"))
KYC_LEVELS = (("basic", "Basic identity check"), ("verified", "Verified identity"))
# (field, largest value) of the whole-number fields; the largest values are the API's own limits
WHOLE_FIELDS = (("tx_count_1h", 10_000), ("recipient_reports", 10_000), ("failed_logins_24h", 10_000),
                ("sender_account_age_days", 100_000), ("recipient_account_age_days", 100_000))
CHOICES = {"new_device": [v for v, _ in YES_NO], "new_recipient": [v for v, _ in YES_NO],
           "location_change": [v for v, _ in LOCATIONS], "channel": [v for v, _ in CHANNELS],
           "kyc_level": [v for v, _ in KYC_LEVELS]}
DECIMAL_FIELDS = ("amount", "amount_vs_avg")
FIELDS = ("type", "hour", "amount", "amount_vs_avg", *CHOICES, *[name for name, _ in WHOLE_FIELDS])
NUMBER_PATTERN = re.compile(r"[0-9]{1,11}(?:\.[0-9]{1,2})?", re.ASCII)
WHOLE_PATTERN = re.compile(r"[0-9]{1,6}", re.ASCII)
MAX_NUMBER_CHARS = 14
MAX_NUMBER = Decimal("10000000000")
MAX_RATIO = Decimal("1000")
TWO_PLACES = Decimal("0.01")
TIMEOUT_SECONDS = 5
# the API sends at most 3 rules and 3 model reasons; the result lives in a cookie of about 4 KB
MAX_REASONS = 6
MAX_REASON_CHARS = 200

EXAMPLES = {
    "normal": {"type": "PAYMENT", "hour": "14", "amount": "250.00", "amount_vs_avg": "1.00", "new_device": "0",
               "location_change": "same_city", "tx_count_1h": "0", "new_recipient": "0", "recipient_reports": "0",
               "failed_logins_24h": "0", "sender_account_age_days": "600", "recipient_account_age_days": "900",
               "channel": "app", "kyc_level": "verified"},
    "takeover": {"type": "TRANSFER", "hour": "3", "amount": "9000.00", "amount_vs_avg": "6.00", "new_device": "1",
                 "location_change": "foreign", "tx_count_1h": "4", "new_recipient": "1", "recipient_reports": "2",
                 "failed_logins_24h": "3", "sender_account_age_days": "300", "recipient_account_age_days": "10",
                 "channel": "app", "kyc_level": "basic"},
}
EMPTY_FORM = dict(EXAMPLES["normal"], amount="", amount_vs_avg="1.00")

NUMBER_ERROR = ("Enter digits only, for example 250 or 250.50: no commas, spaces or signs, at most 2 decimals "
                "and not more than 10,000,000,000.")
FIELD_ERRORS = {
    "type": "Choose one of the listed transaction types.",
    "hour": "The hour must be a whole number from 0 to 23.",
    "amount": "The amount must be more than zero. " + NUMBER_ERROR,
    "amount_vs_avg": "Enter how many times bigger than usual the amount is, for example 1 or 2.5 (0 to 1,000).",
}
CHOICE_ERROR = "Choose one of the listed answers."
WHOLE_ERROR = "Enter a whole number in digits, for example 0 or 3, not larger than {limit:,}."
API_MESSAGES = {
    "unauthorized": "The console is not allowed to use the scoring service. Ask the person who runs it to check "
                    "the API key.",
    "rejected": "The scoring service did not accept this transaction.",
    "failed": "The scoring service had a problem. Try again in a moment.",
    "unreachable": "The scoring service cannot be reached. Try again in a moment.",
    "unusable": "The scoring service sent an answer this page cannot use.",
}
REASON_LABELS = (("Rule: ", "A screening rule fired: "), ("Model: ", "The model noticed: "))


def parse_number(text, limit=MAX_NUMBER):
    """The Decimal for a plain non-negative number such as 250 or 250.50, or None for anything else."""
    if not isinstance(text, str):
        return None
    text = text.strip(" ")
    if len(text) > MAX_NUMBER_CHARS or not NUMBER_PATTERN.fullmatch(text):
        return None
    value = Decimal(text)
    return value if value <= limit else None


def parse_whole(text, limit):
    """The int for a plain whole number from 0 to limit, or None."""
    if not isinstance(text, str):
        return None
    text = text.strip(" ")
    if not WHOLE_PATTERN.fullmatch(text):
        return None
    value = int(text)
    return value if value <= limit else None


def read_form(form):
    """Return (values, errors): the cleaned form values (text, Decimal or int) and a fixed sentence per bad field."""
    values, errors = {}, {}
    kind = form.get("type", "")
    if kind in TYPES:
        values["type"] = kind
    else:
        errors["type"] = FIELD_ERRORS["type"]
    hour = parse_whole(form.get("hour", ""), 23)
    if hour is None:
        errors["hour"] = FIELD_ERRORS["hour"]
    else:
        values["hour"] = hour
    for name, limit in (("amount", MAX_NUMBER), ("amount_vs_avg", MAX_RATIO)):
        number = parse_number(form.get(name, ""), limit)
        if number is None or (name == "amount" and number == 0):
            errors[name] = FIELD_ERRORS[name]
        else:
            values[name] = number.quantize(TWO_PLACES)
    for name, allowed in CHOICES.items():
        sent = form.get(name, "")
        if sent in allowed:
            values[name] = sent
        else:
            errors[name] = CHOICE_ERROR
    for name, limit in WHOLE_FIELDS:
        number = parse_whole(form.get(name, ""), limit)
        if number is None:
            errors[name] = WHOLE_ERROR.format(limit=limit)
        else:
            values[name] = number
    return values, errors


def form_text(values):
    """The form as the page shows it again: every value as text (a missing one as an empty text)."""
    shown = {}
    for name in FIELDS:
        value = values.get(name)
        if isinstance(value, Decimal):
            shown[name] = f"{value:.2f}"
        else:
            shown[name] = "" if value is None else str(value)
    shown["type"] = values.get("type", DEFAULT_TYPE)
    return shown


def api_body(values):
    """The POST /score body for the parsed form values. The step is the hour of day plus one (step 1 is hour 0)."""
    body = {"step": values["hour"] + 1, "type": values["type"], "amount": float(values["amount"]),
            "amount_vs_avg": float(values["amount_vs_avg"])}
    for name in ("new_device", "new_recipient"):
        body[name] = int(values[name])
    for name in ("location_change", "channel", "kyc_level"):
        body[name] = values[name]
    for name, _limit in WHOLE_FIELDS:
        body[name] = values[name]
    return body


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
                               type_labels=TYPE_LABELS, yes_no=YES_NO, locations=LOCATIONS, channels=CHANNELS,
                               kyc_levels=KYC_LEVELS, messages=messages)
        return page, status

    def submit():
        if not csrf_ok():
            abort(400)
        if any(len(request.form.getlist(name)) > 1 for name in FIELDS + ("csrf_token",)):
            abort(400)
        values, errors = read_form(request.form)
        if errors:
            return render_page(form_text(values), errors, None, 400)
        answer, problem = ask_api(opener, api_url, api_key, values)
        form = form_text(values)
        if problem:
            flash(API_MESSAGES[problem], "bad")
            session["try_result"] = {"form": form, "answer": None}   # the form comes back filled in
        else:
            session["try_result"] = {"form": form, "answer": answer}
        return redirect(url_for("try_ai"))
