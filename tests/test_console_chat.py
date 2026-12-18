"""Ask about this alert: every intent, citations, the route, the panel."""
import ast
import hashlib
import re
from pathlib import Path

import pytest

from shubha.console import chat, queries
from tests.test_console_casefile import get, make

ROOT = Path(__file__).resolve().parents[1]
URL = "/alerts/1/chat"


def token(client, path="/alerts/1"):
    return re.search(r'data-csrf="([^"]+)"', client.get(path).get_data(as_text=True)).group(1)


def queue_token(client):
    from tests.test_console import token as plain
    return plain(client)


def ask(client, body, tok=None, url=URL, **kw):
    headers = {"X-CSRF-Token": tok if tok is not None else token(client)}
    return client.post(url, json=body, headers=headers, **kw)


@pytest.fixture
def env(tmp_path):
    path, client = make(tmp_path)
    return path, client


def evidence_numbers(client):
    html = client.get("/alerts/1/investigation").get_data(as_text=True)
    return {int(n) for n in re.findall(r'<li id="E(\d+)">', html)}


@pytest.mark.parametrize("intent", list(chat.INTENTS))
def test_every_intent_answers_with_real_citations(env, intent):
    _, client = env
    r = ask(client, {"intent": intent})
    assert r.status_code == 200
    data = r.get_json()
    assert data["intent"] == intent and 0 < len(data["answer"]) <= 640
    numbers = evidence_numbers(client)
    for n in re.findall(r"\[E(\d+)\]", data["answer"]):
        assert int(n) in numbers
    assert set(data["cites"]) <= numbers
    assert all(s in chat.INTENTS for s in data["suggestions"])
    low = data["answer"].lower()
    assert "fraud_labels" not in low and "sqlite" not in low


def test_every_sentence_has_a_citation_except_help(env):
    _, client = env
    for intent in chat.INTENTS:
        if intent == "help":
            continue
        answer = ask(client, {"intent": intent}).get_json()["answer"]
        for s in re.split(r"(?<=\])\s+", answer):
            assert re.search(r"\[E\d+\]$", s), (intent, s)


def test_looks_like_fraud_reuses_the_suggestion_and_disclaimer(env):
    _, client = env
    a = ask(client, {"intent": "looks_like_fraud"}).get_json()["answer"]
    assert "Heuristic" in a and "no accuracy is claimed" in a
    page = client.get("/alerts/1/investigation").get_data(as_text=True)
    sug = re.search(r"Suggestion: ([a-z ]+) \(confidence: (\w+), points: (-?\d+)\)", page)
    assert f"{sug.group(1)} (confidence {sug.group(2)}, {sug.group(3)} points" in a


def test_what_would_clear_does_not_promise(env):
    _, client = env
    a = ask(client, {"intent": "what_would_clear"}).get_json()["answer"]
    assert "lower" in a and "change its mind" in a


def test_no_certainty_words(env):
    _, client = env
    for intent in chat.INTENTS:
        a = ask(client, {"intent": intent}).get_json()["answer"].lower()
        for word in ("certain", "guarantee", "definitely", "proven", "100%"):
            assert word not in a


@pytest.mark.parametrize("text,intent", [
    ("Why was it flagged?", "why_flagged"), ("is this fraud", "looks_like_fraud"),
    ("is it legit", "looks_like_fraud"), ("what is usual here", "compare_usual"),
    ("tell me about the recipient", "recipient"), ("customer history", "customer_history"),
    ("what next", "check_next"), ("what would clear it", "what_would_clear"),
    ("blah blah", "help"), ("", "help"),
])
def test_keyword_mapping(text, intent):
    assert chat.intent_from_text(text) == intent


def test_free_text_route_and_help_lists_topics(env):
    _, client = env
    d = ask(client, {"text": "xyzzy"}).get_json()
    assert d["intent"] == "help" and "why flagged" in d["answer"].lower() and "xyzzy" not in d["answer"]
    d = ask(client, {"text": "why?"}).get_json()
    assert d["intent"] == "why_flagged"


def test_clean_text():
    assert chat.clean_text("  a\x00b\x1f  ") == "a b"
    assert len(chat.clean_text("x" * 500)) == 200 and chat.clean_text(5) is None


def test_missing_data_says_not_available(tmp_path):
    none = {c: None for c in ("new_device", "location_change", "failed_logins_24h", "recipient_reports",
                              "new_recipient", "tx_count_1h", "amount_vs_avg")}
    _, client = make(tmp_path, rows=[{"p": 0.9, "sender": "A", "receiver": "B", "step": 5, "features": none}])
    a = ask(client, {"intent": "compare_usual"}).get_json()["answer"]
    assert "not available" in a
    assert "not available" in ask(client, {"intent": "check_next"}).get_json()["answer"]


def test_decided_alert_is_404(tmp_path):
    _, client = make(tmp_path, rows=[{"p": 0.9, "decision": "fraud"}])
    assert ask(client, {"intent": "help"}, tok="x").status_code == 400
    assert ask(client, {"intent": "help"}, tok=queue_token(client)).status_code == 404


def test_panel_is_in_both_pages_without_inline_script(env):
    _, client = env
    for path in ("/alerts/1", "/alerts/1/investigation"):
        html = get(client, path)
        assert 'id="chat"' in html and "Ask about this alert" in html
        assert "Explains from stored signals. Not a language model. It does not decide; you do." in html
        assert html.count("chat.js") == 1 and "chat.css" in html and "data-chat-url" in html
        assert 'aria-live="polite"' in html
        for script in re.findall(r"<script\b([^>]*)>(.*?)</script>", html, re.S):
            assert "src=" in script[0] and not script[1].strip()
        assert not re.search(r"\son\w+=", html)


def test_static_files_are_clean():
    base = ROOT / "src/shubha/console/static"
    js = (base / "chat.js").read_text(encoding="utf-8")
    css = (base / "chat.css").read_text(encoding="utf-8")
    assert "innerHTML" not in js and "eval(" not in js and "insertAdjacentHTML" not in js
    assert "gradient" not in css and "text-transform" not in css
    for text in (js, css, (ROOT / "src/shubha/console/templates/_chat.html").read_text(encoding="utf-8")):
        assert not re.search(r"[\u0600-\u06ff]", text)


def test_module_does_not_import_ai_or_touch_labels():
    src = (ROOT / "src/shubha/console/chat.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("shubha.ai")
        if isinstance(node, ast.Import):
            assert not any(a.name.startswith("shubha.ai") for a in node.names)
    code = re.sub(r'""".*?"""', "", src, flags=re.S)
    assert "fraud_labels" not in code and "sqlite3" not in code
    for verb in ("INSERT", "UPDATE", "DELETE", "execute"):
        assert verb not in code


def test_database_unchanged_after_chats(env):
    path, client = env
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    tok = token(client)
    for intent in chat.INTENTS:
        ask(client, {"intent": intent}, tok=tok)
    ask(client, {"text": "hello"}, tok=tok)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_answer_function_directly(env):
    path, _ = env
    from contextlib import closing
    with closing(queries.connect(path)) as conn:
        out = chat.answer(conn, 1, "why_flagged", version="nb-t1")
        assert out["intent"] == "why_flagged" and "[E7]" in out["answer"]
        assert chat.answer(conn, 99, "help", version="nb-t1") is None
        with pytest.raises(ValueError):
            chat.answer(conn, 1, "nope", version="nb-t1")
