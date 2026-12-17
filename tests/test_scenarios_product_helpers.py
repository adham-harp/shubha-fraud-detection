"""Shared helpers for the tests/test_scenarios_product_*.py files (no scenario of its own).

What is here
- DbBuilder: builds a small invented database from the project's real schema (or a "loose" copy of it without
  NOT NULL / CHECK, to put damaged values where the real schema would refuse them).
- Page readers: every number a page shows (Overview figures, /live.json, the Performance funnel, the sidebar
  sparkline, the queue count, the case file) is read back from the HTML with plain regular expressions.
- PageRules: an HTML parser that collects the layout facts (headings, landmarks, aria-current, scripts, inline
  styles, SVG numbers) so one function can check them on every page.
- The "analyst day" template: the project's demo data -> loader -> the real API with models/nb_v3.json ->
  replay_score, all inside tmp_path.
Nothing here reads data/, no step above 250 is ever scored, and no .db file outside tmp_path is touched.
"""
import contextlib
import io
import json
import math
import re
import shutil
import sqlite3
from contextlib import closing
from html.parser import HTMLParser
from pathlib import Path

from shubha.console import overview, queries
from tests.test_scenarios_final_helpers import (  # noqa: F401  (re-exported for the product scenario files)
    KEY,
    PASSWORD,
    SECRET,
    VERSION,
    Served,
    build_scored_database,
    csrf,
    login,
    make_console,
    real_api,
    sql,
    text,
)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "src" / "shubha" / "db" / "schema.sql"
CONSOLE = ROOT / "src" / "shubha" / "console"
TYPES = ("PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT")
SECURITY_HEADERS = ("Content-Security-Policy", "X-Content-Type-Options", "X-Frame-Options", "Referrer-Policy",
                    "Cache-Control")
ALL_PAGES = ("/queue", "/dashboard", "/threshold", "/statistics", "/try")


def loose_schema():
    """The real schema with NOT NULL and CHECK removed, so damaged values can be stored."""
    schema = SCHEMA.read_text(encoding="utf-8")
    schema = re.sub(r"CHECK \((?:[^()]|\([^()]*\))*\)", "", schema)
    return schema.replace("NOT NULL", "")


class DbBuilder:
    """Fill a fresh database row by row. Ids are returned so a test can refer to them."""

    def __init__(self, path, loose=False):
        self.path = Path(path)
        self.conn = sqlite3.connect(self.path)
        self.conn.executescript(loose_schema() if loose else SCHEMA.read_text(encoding="utf-8"))
        self.conn.executemany("INSERT INTO transaction_types (type_name) VALUES (?)", [(t,) for t in TYPES])
        self.accounts = {}

    def account(self, name):
        """The id of an account (created on first use)."""
        if name not in self.accounts:
            self.accounts[name] = self.conn.execute("INSERT INTO accounts (account_name) VALUES (?)",
                                                    (name,)).lastrowid
        return self.accounts[name]

    def tx(self, step=1, type="TRANSFER", amount=100.0, sender=None, receiver=None, old_o=100.0, new_o=0.0,
           old_d=0.0, new_d=100.0, label=0):
        """Insert a transaction (and its label); returns transaction_id."""
        n = self.conn.execute("SELECT COALESCE(MAX(transaction_id), 0) + 1 FROM transactions").fetchone()[0]
        sender_id = self.account(sender if sender is not None else f"C{n}")
        receiver_id = self.account(receiver if receiver is not None else f"D{n}")
        type_id = self.conn.execute("SELECT type_id FROM transaction_types WHERE type_name = ?", (type,)).fetchone()
        tid = self.conn.execute(
            "INSERT INTO transactions (step, type_id, amount, sender_id, receiver_id, old_balance_orig, "
            "new_balance_orig, old_balance_dest, new_balance_dest) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (step, type_id[0] if type_id else None, amount, sender_id, receiver_id, old_o, new_o, old_d, new_d)
        ).lastrowid
        if label is not None:
            self.conn.execute("INSERT INTO fraud_labels (transaction_id, is_fraud) VALUES (?, ?)", (tid, label))
        return tid

    def pred(self, tid, p=0.95, verdict="auto", version=VERSION, reasons="auto", decision=None):
        """Insert a prediction; returns prediction_id. verdict 'auto' = FRAUD from 0.9 up."""
        if verdict == "auto":
            verdict = "FRAUD" if isinstance(p, (int, float)) and p >= 0.9 else "NOT_FRAUD"
        if reasons == "auto":
            reasons = json.dumps(["Rule: account emptied", "Model: the amount is high"] if verdict == "FRAUD" else [])
        return self.conn.execute(
            "INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, verdict, "
            "reasons, analyst_decision, reviewed_at) VALUES (?, 'naive_bayes', ?, ?, ?, ?, ?, ?)",
            (tid, version, p, verdict, reasons, decision, "2026-12-01 10:00:00" if decision else None)).lastrowid

    def scored(self, step=1, p=0.95, decision=None, version=VERSION, **fields):
        """A transaction and one prediction of it. Returns (transaction_id, prediction_id)."""
        tid = self.tx(step=step, **fields)
        return tid, self.pred(tid, p=p, decision=decision, version=version)

    def fk_off(self):
        """Stop enforcing foreign keys (the pragma only works outside a transaction, so commit first)."""
        self.conn.commit()
        self.conn.execute("PRAGMA foreign_keys = OFF")

    def done(self):
        """Commit and close; returns the path."""
        self.conn.commit()
        self.conn.close()
        return self.path


def bulk_database(path, rows, alert_every=10, steps=250, version=VERSION):
    """A big database made with executemany (for the size matrix): rows scored transactions, steps 1..steps."""
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
        conn.executemany("INSERT INTO transaction_types (type_name) VALUES (?)", [(t,) for t in TYPES])
        conn.executemany("INSERT INTO accounts (account_name) VALUES (?)",
                         [(f"C{n}",) for n in range(1, rows + 1)] + [(f"D{n % 997}x",) for n in range(1, 998)])
        conn.executemany(
            "INSERT INTO transactions (step, type_id, amount, sender_id, receiver_id, old_balance_orig, "
            "new_balance_orig, old_balance_dest, new_balance_dest) VALUES (?, ?, ?, ?, ?, 500, 0, 0, 500)",
            [(1 + n % steps, 1 + n % 5, 10.0 + n, n + 1, rows + 1 + n % 997) for n in range(rows)])
        conn.executemany("INSERT INTO fraud_labels (transaction_id, is_fraud) VALUES (?, ?)",
                         [(n + 1, 1 if n % alert_every == 0 else 0) for n in range(rows)])
        reasons = json.dumps(["Rule: account emptied"])
        conn.executemany(
            "INSERT INTO predictions_log (transaction_id, model_name, model_version, fraud_probability, verdict, "
            "reasons) VALUES (?, 'naive_bayes', ?, ?, ?, ?)",
            [(n + 1, version, 0.97 if n % alert_every == 0 else (n % 20) / 100,
              "FRAUD" if n % alert_every == 0 else "NOT_FRAUD", reasons) for n in range(rows)])
        conn.commit()
    return Path(path)


def fresh_cache(monkeypatch):
    """Generator for a module's autouse fixture: every test sees its own writes at once (the 3 second cache has its
    own tests elsewhere)."""
    monkeypatch.setattr(overview, "CACHE_SECONDS", 0.0)
    overview.clear_cache()
    yield
    overview.clear_cache()


def build_unscored(folder):
    """A loaded database of 4,000 invented rows (steps 1-250) with no prediction yet."""
    from shubha import demo_data
    from shubha.db.load import load_csv
    csv = folder / "demo.csv"
    demo_data.write_demo(csv, 4000, 11)
    db = folder / "template.db"
    load_csv(csv, db)
    return db


def console_client(db, runs_log=None, api_url="http://127.0.0.1:1", tmp=None, **kw):
    """A logged-in test client of a console on db. runs_log defaults to a missing file (never the repository's)."""
    if runs_log is None:
        runs_log = Path(tmp or Path(db).parent) / "no-runs.jsonl"
    app = make_console(db, api_url, runs_log=runs_log, **kw)
    client = app.test_client()
    login(client)
    return client


def body(client, path, status=200):
    """The text of a page; the status must be the expected one."""
    response = client.get(path)
    assert response.status_code == status, (path, response.status_code)
    return response.get_data(as_text=True)


# ------------------------------------------------------------------ readers of the numbers on the pages

def num(text_value):
    """'1,234' -> 1234 (also a '%' tail is removed)."""
    return int(text_value.replace(",", ""))


def overview_figures(client, query=""):
    """The counts, the decisions collected and the strip of one version, as ints (share stays text).

    The Overview page was removed; these numbers now come straight from the shared helper that Review, Performance
    and the sidebar use (overview.overview_view), for the model version of the query (default: the newest)."""
    from urllib.parse import parse_qs

    db = client.application.shubha_db
    version = (parse_qs(query.lstrip("?")).get("version") or [None])[0] or queries.newest_version(db)
    found = {"scored": None, "alerts": None, "decided": None, "share": None, "fraud": None, "legitimate": None,
             "bars": 0, "caps": 0, "table_rows": 0}
    if not version:
        return found
    view = overview.overview_view(db, version)
    if view["scored"] == 0 and not view["items"]:
        return found
    found.update(scored=view["scored"], alerts=view["alerts"], decided=view["decided"], share=view["share"],
                 fraud=view["fraud"], legitimate=view["legitimate"], bars=len(view["bars"]),
                 caps=sum(1 for bar in view["bars"] if bar["cap"]), table_rows=len(view["table"]))
    return found


def spark(html):
    """(bars, alerts) of the sidebar sparkline caption 'Last N scored, M alerts', or None when there is none."""
    match = re.search(r"<figcaption>Last (\d+) scored, (\d+) alerts?</figcaption>", html)
    if not match:
        return None
    bars = re.search(r'<figure class="spark">.*?</figure>', html, re.S)
    return int(match.group(1)), int(match.group(2)), len(re.findall(r'<rect class="bar ', bars.group(0)))


def queue_total(html):
    match = re.search(r"(\d+) open alerts?", html)
    return int(match.group(1)) if match else None


def queue_ids(html):
    return [int(x) for x in re.findall(r"<span>Alert</span> #(\d+),", html)]


def funnel(html):
    """{'scored','alerts','decided','fraud'} from the Performance funnel table, or None."""
    rows = dict(re.findall(r"<tr><td>(Transactions scored|Alerts raised|Alerts decided by an analyst|"
                           r"Decisions that confirmed fraud)</td><td>([\d,]+)</td>", html))
    if not rows:
        return None
    keys = {"Transactions scored": "scored", "Alerts raised": "alerts", "Alerts decided by an analyst": "decided",
            "Decisions that confirmed fraud": "fraud"}
    return {keys[k]: num(v) for k, v in rows.items()}


def timeline(html):
    """[(step, scored, alerts)] from the 'per step' table of the Performance page."""
    table = re.search(r"<caption>Scored transactions and alerts per step.*?</table>", html, re.S)
    if not table:
        return []
    return [(int(a), int(b), int(c)) for a, b, c in re.findall(r"<tr><td>(\d+)</td><td>(\d+)</td><td>(\d+)</td></tr>",
                                                               table.group(0))]


def histogram_total(html):
    table = re.search(r"<caption>Logged fraud probabilities.*?</table>", html, re.S)
    if not table:
        return 0
    return sum(int(c) for c in re.findall(r"<td>\d\.\d\d to \d\.\d\d[^<]*</td><td>(\d+)</td>", table.group(0)))


def rate_rows(html):
    """[(type, scored, fraud)] from the fraud-rate table."""
    return [(t, int(n), int(f)) for t, n, f in re.findall(
        r"<tr><td>([A-Z_]+)</td><td>(\d+)</td><td>(\d+)</td><td>[^<]*</td><td>[^<]*</td></tr>", html)]


def live(client, query=""):
    response = client.get("/live.json" + query)
    assert response.status_code == 200, (query, response.status_code)
    return json.loads(response.get_data(as_text=True))


def snapshot(client, version=None):
    """Every number the console shows for one version, from every page that shows it."""
    q = f"?version={version}" if version else ""
    side, perf, que = body(client, "/statistics" + q), body(client, "/dashboard" + q), body(client, "/queue" + q)
    data = live(client, q)
    return {
        "overview": overview_figures(client, q), "live": data, "funnel": funnel(perf), "timeline": timeline(perf),
        "histogram": histogram_total(perf), "rates": rate_rows(perf),
        "queue_total": queue_total(que), "queue_ids": queue_ids(que),
        "spark": {"overview": spark(side), "queue": spark(que), "dashboard": spark(perf)},
    }


def check_agreement(snap):
    """Assert that every page tells the same story (clean data: every probability is usable).

    Returns the agreed numbers (scored, alerts, decided)."""
    ov, lv = snap["overview"], snap["live"]
    scored, alerts, decided = ov["scored"], ov["alerts"], ov["decided"]
    assert (lv["scored"], lv["alerts"], lv["decided"]) == (scored, alerts, decided), "live.json vs the shared counts"
    assert snap["funnel"] is not None
    assert (snap["funnel"]["scored"], snap["funnel"]["alerts"], snap["funnel"]["decided"]) == (scored, alerts, decided)
    assert snap["funnel"]["fraud"] == ov["fraud"], "confirmed fraud: funnel vs decisions collected"
    assert ov["fraud"] + ov["legitimate"] == decided, "confirmed + legitimate add up to alerts decided"
    assert sum(s for _, s, _ in snap["timeline"]) == scored, "alerts-over-time scored column"
    assert sum(a for _, _, a in snap["timeline"]) == alerts, "alerts-over-time alerts column"
    assert snap["histogram"] == scored, "probability histogram"
    assert sum(n for _, n, _ in snap["rates"]) == scored, "fraud-rate table rows"
    assert snap["queue_total"] == alerts - decided, "queue = alerts - decided"
    assert len(snap["queue_ids"]) == min(alerts - decided, 50)
    assert ov["bars"] == ov["table_rows"] == min(scored, 150), "pulse strip bars"
    assert ov["caps"] == sum(1 for item in lv["recent"] if item["alert"]) or lv["scored"] > 150
    assert len(lv["recent"]) <= 150 and lv["scored"] >= len(lv["recent"])
    assert lv["scored"] > 0 or lv["recent"] == []
    for name, found in snap["spark"].items():
        assert found is not None, f"no sparkline on {name}"
    assert len({found for found in snap["spark"].values()}) == 1, "the sparkline differs between pages"
    bars, spark_alerts, drawn = snap["spark"]["overview"]
    assert bars == drawn == min(scored, 60) and spark_alerts <= alerts
    return scored, alerts, decided


def api_with_version(db, folder, version):
    """The real API on db with a copy of models/nb_v3.json that only differs in its model_version."""
    from shubha.web.settings import app_from_env
    from tests.test_scenarios_final_helpers import MODEL_V3
    model = json.loads(Path(MODEL_V3).read_text(encoding="utf-8"))
    model["model_version"] = version
    path = Path(folder) / f"{version}.json"
    path.write_text(json.dumps(model), encoding="utf-8")
    return app_from_env({"SHUBHA_DB": str(db), "SHUBHA_MODEL": str(path), "SHUBHA_API_KEY": KEY})


def copy_db(source, folder, name="work.db"):
    target = Path(folder) / name
    shutil.copy(source, target)
    return target


def quiet_replay(args):
    """replay_score.main with its output swallowed; returns the exit code."""
    import os

    from shubha import replay_score
    old = os.environ.get("SHUBHA_API_KEY")
    os.environ["SHUBHA_API_KEY"] = KEY
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return replay_score.main(args)
    finally:
        if old is None:
            os.environ.pop("SHUBHA_API_KEY", None)
        else:
            os.environ["SHUBHA_API_KEY"] = old


# ------------------------------------------------------------------ layout facts of a page

class PageRules(HTMLParser):
    """Collect the layout facts of one page."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.headings = []          # (level, text) in page order
        self.h1 = 0
        self.landmarks = {"main": 0, "nav": 0, "header": 0}
        self.aria_current = []
        self.scripts = []           # src of every <script>; "" for an inline one
        self.styles = 0             # style attributes plus <style> tags
        self.handlers = []          # on*= attributes
        self.tables = []            # (inside .scroll or .chart-scroll region, ...)
        self.svg_bad = []           # svg attribute values that are not finite numbers where numbers are expected
        self.ids = []
        self.demo = 0
        self.links = []
        self.first_in_body = None
        self._stack = []
        self._heading = None
        self._in_body = False

    NUMERIC = ("x", "y", "width", "height", "x1", "x2", "y1", "y2", "cx", "cy", "r", "rx", "ry")

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if tag == "body":
            self._in_body = True
        elif self._in_body and self.first_in_body is None:
            self.first_in_body = (tag, classes)
        if "style" in attrs or tag == "style":
            self.styles += 1
        self.handlers += [name for name in attrs if name.startswith("on")]
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "script":
            self.scripts.append(attrs.get("src") or "")
        if tag in self.landmarks:
            self.landmarks[tag] += 1
        if attrs.get("aria-current"):
            self.aria_current.append((tag, attrs.get("aria-current"), attrs.get("href")))
        if "demo-banner" in classes:
            self.demo += 1
        if tag == "a" and attrs.get("href") is not None:
            self.links.append(attrs["href"])
        if re.fullmatch(r"h[1-6]", tag):
            self._heading = [int(tag[1]), ""]
            self.h1 += tag == "h1"
        if tag == "table":
            region = any(t == "div" and ({"scroll", "chart-scroll"} & set(c)) for t, c in self._stack)
            self.tables.append(region)
        if tag in ("svg", "rect", "line", "circle", "path", "polyline", "text", "g"):
            for name in self.NUMERIC:
                value = attrs.get(name)
                if value is None:
                    continue
                if not re.fullmatch(r"-?\d+(\.\d+)?", value) or not math.isfinite(float(value)):
                    self.svg_bad.append((tag, name, value))
        if tag not in ("meta", "link", "br", "img", "input", "hr", "line", "rect", "circle", "path", "polyline"):
            self._stack.append((tag, classes))

    def handle_endtag(self, tag):
        if re.fullmatch(r"h[1-6]", tag) and self._heading:
            self.headings.append((self._heading[0], self._heading[1].strip()))
            self._heading = None
        for index in range(len(self._stack) - 1, -1, -1):
            if self._stack[index][0] == tag:
                del self._stack[index:]
                break

    def handle_data(self, data):
        if self._heading is not None:
            self._heading[1] += data


def rules(html):
    parser = PageRules()
    parser.feed(html)
    parser.close()
    return parser


def test_helpers_import():
    assert VERSION == "nb-v3" and len(ALL_PAGES) == 5
