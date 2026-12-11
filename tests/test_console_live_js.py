"""static/live.js run under node against a small fake page: polling, pausing, stopping, bars, figures, the pill."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
ROOT = Path(__file__).resolve().parents[1]
LIVE_JS = ROOT / "src" / "shubha" / "console" / "static" / "live.js"
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

HARNESS = r"""
const fs = require('fs'), vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const scenario = JSON.parse(process.argv[3]);

class Node {
  constructor(tag, ns) { this.tag = tag; this.namespaceURI = ns || 'html'; this.children = []; this.attrs = {};
                         this._text = ''; this.hidden = false; this.parent = null; }
  setAttribute(n, v) { this.attrs[n] = String(v); }
  getAttribute(n) { return n in this.attrs ? this.attrs[n] : null; }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(''); }
  set textContent(v) { this._text = String(v); this.children = []; }
  get firstChild() { return this.children[0] || null; }
  appendChild(c) { c.parent = this; this.children.push(c); return c; }
  removeChild(c) { this.children = this.children.filter(x => x !== c); return c; }
  insertBefore(c, ref) { c.parent = this; const i = ref ? this.children.indexOf(ref) : -1;
                         if (i < 0) this.children.push(c); else this.children.splice(i, 0, c); return c; }
  all(pred, out = []) { for (const c of this.children) { if (pred(c)) out.push(c); c.all(pred, out); } return out; }
  hasClass(name) { return (this.attrs['class'] || '').split(' ').includes(name); }
  querySelectorAll(sel) {
    const parts = sel.split(',').map(s => s.trim());
    return this.all(n => parts.some(p => match(n, p)));
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}
function match(n, sel) {
  let m;
  if ((m = /^(\w+)\.(\w+)$/.exec(sel))) return n.tag === m[1] && n.hasClass(m[2]);
  if ((m = /^\[data-live=(\w+)\] (\w+)(?::not\(\.sub\)|\.sub)?$/.exec(sel))) {
    return false;                       // handled by the page object below
  }
  if ((m = /^\.([\w-]+) span$/.exec(sel))) return n.tag === 'span' && n.parent && n.parent.hasClass(m[1]);
  if ((m = /^(\w+)$/.exec(sel))) return n.tag === m[1];
  return false;
}
const doc = new Node('document');
const ids = {};
function el(tag, id, attrs, parent) {
  const n = new Node(tag); if (id) { ids[id] = n; n.attrs.id = id; }
  Object.assign(n.attrs, attrs || {}); if (parent) parent.appendChild(n); return n;
}
const page = scenario.page;
let pulse = null, pill = null;
const figures = {};
if (page === 'overview') {
  pulse = el('section', 'pulse', {'data-live-version': 'nb-t1'});
  el('h2', 'pulse-title', {}, pulse);
  const svg = el('svg', 'pulse-svg', {}, pulse); svg.namespaceURI = 'svgns';
  el('line', null, {'class': 'base'}, svg);
  for (const b of scenario.initialBars || []) el('rect', null, {'class': 'bar r0'}, svg);
  el('tbody', 'pulse-rows', {}, pulse);
  el('table', null, {}, pulse).appendChild(new Node('caption'));
  const axis = el('p', null, {'class': 'pulse-axis'}, pulse);
  el('span', null, {}, axis); el('span', null, {}, axis);
  for (const k of ['scored', 'alerts', 'decided', 'share']) {
    const d = new Node('dd'); const sub = new Node('dd'); sub.attrs['class'] = 'sub';
    figures[k] = {dd: d, sub}; if (k === 'share') figures[k].sub = sub;
  }
  el('p', 'live-note', {}, pulse).hidden = true;
  doc.appendChild(pulse);
} else if (page === 'alerts') {
  const line = el('p', 'live-line', {'data-live-version': 'nb-t1'}, doc);
  pill = el('a', 'live-pill', {}, line); pill.hidden = true;
  el('span', 'live-note', {}, line).hidden = true;
}
const note = ids['live-note'];

const fetches = [];
const timers = [];
const listeners = {};
let hiddenFlag = false;
let queue = (scenario.answers || []).slice();
const window = {matchMedia: () => ({matches: scenario.motion !== false}), fetch: true};
const context = {
  document: {
    getElementById: id => ids[id] || null,
    // the figures are NOT inside #pulse on the real page, so only the document can find them
    querySelector: sel => {
      let m;
      if ((m = /^\[data-live=(\w+)\] dd:not\(\.sub\)$/.exec(sel))) return figures[m[1]] ? figures[m[1]].dd : null;
      if ((m = /^\[data-live=(\w+)\] dd\.sub$/.exec(sel))) return figures[m[1]] ? figures[m[1]].sub : null;
      return null;
    },
    createElementNS: (ns, tag) => new Node(tag, ns),
    createElement: tag => new Node(tag),
    addEventListener: (n, f) => { listeners[n] = f; },
    get hidden() { return hiddenFlag; },
  },
  window,
  fetch: (url, opts) => {
    fetches.push({url, opts});
    const next = queue.length > 1 ? queue.shift() : queue[0];
    if (next.reject) return Promise.reject(new Error('network'));
    return Promise.resolve({
      status: next.status === undefined ? 200 : next.status,
      headers: {get: () => next.type === undefined ? 'application/json' : next.type},
      json: () => next.badJson ? Promise.reject(new Error('json')) : Promise.resolve(next.body),
    });
  },
  setTimeout: (f, ms) => { timers.push({f, ms}); return timers.length; },
  clearTimeout: () => { timers.length = 0; },
  Math, Number, String, Array, isFinite, encodeURIComponent, Object, Error, Promise,
};
context.window.matchMedia = window.matchMedia;
vm.createContext(context);
vm.runInContext(src, context);

const flush = () => new Promise(r => setImmediate(r));
(async () => {
  const log = [];
  await flush(); await flush();
  for (const step of scenario.steps || []) {
    if (step === 'timer') { const t = timers.shift(); if (t) t.f(); }
    if (step === 'hide') { hiddenFlag = true; }
    if (step === 'show') { hiddenFlag = false; if (listeners.visibilitychange) listeners.visibilitychange(); }
    await flush(); await flush(); await flush();
  }
  const svg = ids['pulse-svg'];
  const bars = svg ? svg.children.filter(c => c.tag === 'rect' && c.hasClass('bar')) : [];
  const caps = svg ? svg.children.filter(c => c.tag === 'rect' && c.hasClass('cap')) : [];
  console.log(JSON.stringify({
    fetches: fetches.map(f => f.url), options: fetches.map(f => f.opts),
    timers: timers.map(t => t.ms),
    note: note ? note.textContent : null, noteHidden: note ? note.hidden : null,
    pill: pill ? {text: pill.textContent, hidden: pill.hidden} : null,
    figures: Object.fromEntries(Object.entries(figures).map(([k, v]) => [k, [v.dd.textContent, v.sub.textContent]])),
    bars: bars.map(b => b.attrs), caps: caps.map(b => b.attrs),
    title: ids['pulse-title'] ? ids['pulse-title'].textContent : null,
    label: svg ? svg.attrs['aria-label'] : null,
    rows: ids['pulse-rows'] ? ids['pulse-rows'].children.map(tr => tr.children.map(td => td.textContent)) : null,
    baseLast: svg ? svg.children[svg.children.length - 1].tag : null,
  }));
})();
"""


def run(tmp_path, **scenario):
    harness = tmp_path / "harness.js"
    harness.write_text(HARNESS, encoding="utf-8")
    done = subprocess.run([NODE, str(harness), str(LIVE_JS), json.dumps(scenario)], capture_output=True, text=True,
                          timeout=60, cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def answer(scored=3, alerts=1, decided=0, latest=3, recent=()):
    return {"body": {"latest_id": latest, "scored": scored, "alerts": alerts, "decided": decided,
                     "recent": list(recent)}}


def item(n, p=0.5, alert=False, step=None):
    return {"id": n, "step": step if step is not None else n, "p": p, "alert": alert}


# ---------------------------------------------------------------- Overview

def test_the_first_answer_fills_the_strip_the_figures_and_the_table(tmp_path):
    first = answer(scored=1234, alerts=61, decided=5, latest=3,
                   recent=[item(1, 0.1), item(2, 0.7), item(3, 0.99, True, 9)])
    out = run(tmp_path, page="overview", answers=[first], steps=[])
    assert out["fetches"] == ["/live.json?version=nb-t1"]
    assert out["figures"]["scored"][0] == "1,234" and out["figures"]["alerts"][0] == "61"
    assert out["figures"]["decided"][0] == "5" and out["figures"]["share"][0] == "4.9%"
    assert out["figures"]["share"][1] == "61 alerts ÷ 1,234 scored"
    assert [b["class"] for b in out["bars"]] == ["bar r0", "bar r2", "bar hit"]        # first fill: not animated
    assert len(out["caps"]) == 1 and out["baseLast"] == "line"                         # the base line stays on top
    assert out["rows"] == [["3", "9", "99.0%", "Alert"], ["2", "2", "70.0%", "No alert"],
                           ["1", "1", "10.0%", "No alert"]]
    assert out["title"] == "The latest 3 scored transactions"
    assert "3 scored transactions of model version nb-t1: 1 alerts and 2 without an alert" in out["label"]
    assert out["note"] == "Live: this page updates every 4 seconds." and out["noteHidden"] is False
    assert out["timers"] == [4000]


def test_every_number_put_into_a_bar_is_finite_and_inside_the_strip(tmp_path):
    recent = [item(n, p) for n, p in enumerate([0, 0.0004, 0.25, 0.6, 1, 0.999], start=1)]
    out = run(tmp_path, page="overview", answers=[answer(recent=recent, latest=6)])
    for bar in out["bars"]:
        x, y, w, h = (float(bar[k]) for k in ("x", "y", "width", "height"))
        assert 0 <= x and x + w <= 900.01 and 0 <= y and y + h <= 170.01 and h >= 3
    assert [b["class"] for b in out["bars"]] == ["bar r0", "bar r0", "bar r1", "bar r2", "bar r2", "bar r2"]


def test_the_next_poll_asks_after_the_latest_id_and_appends_only_the_new_bars(tmp_path):
    first = answer(latest=2, recent=[item(1, 0.1), item(2, 0.2)])
    second = answer(scored=4, alerts=2, latest=4, recent=[item(3, 0.3), item(4, 0.98, True)])
    out = run(tmp_path, page="overview", answers=[first, second], steps=["timer"])
    assert out["fetches"] == ["/live.json?version=nb-t1", "/live.json?version=nb-t1&after=2"]
    assert len(out["bars"]) == 4 and [b["class"] for b in out["bars"]][2:] == ["bar r1 new", "bar hit new"]
    assert len(out["caps"]) == 1 and out["caps"][0]["class"] == "cap new"
    assert out["figures"]["scored"][0] == "4" and out["figures"]["alerts"][0] == "2"
    assert [r[0] for r in out["rows"]] == ["4", "3", "2", "1"]


def test_new_bars_are_not_animated_when_the_person_prefers_reduced_motion(tmp_path):
    first = answer(latest=1, recent=[item(1, 0.1)])
    second = answer(latest=2, recent=[item(2, 0.5)])
    out = run(tmp_path, page="overview", answers=[first, second], steps=["timer"], motion=False)
    assert [b["class"] for b in out["bars"]] == ["bar r0", "bar r1"]


def test_the_strip_keeps_150_bars_and_drops_the_oldest(tmp_path):
    first = answer(latest=150, recent=[item(n) for n in range(1, 151)])
    second = answer(latest=153, recent=[item(n) for n in range(151, 154)])
    out = run(tmp_path, page="overview", answers=[first, second], steps=["timer"])
    assert len(out["bars"]) == 150 and out["rows"][0][0] == "150" and out["rows"][-1][1] == "4"


def test_a_poll_without_news_leaves_the_bars_alone_but_updates_the_numbers(tmp_path):
    first = answer(scored=5, latest=1, recent=[item(1, 0.1)])
    second = answer(scored=6, alerts=3, latest=1, recent=[])
    out = run(tmp_path, page="overview", answers=[first, second], steps=["timer"])
    assert len(out["bars"]) == 1 and out["bars"][0]["class"] == "bar r0" and out["figures"]["scored"][0] == "6"


def test_a_share_of_zero_scored_reads_na(tmp_path):
    out = run(tmp_path, page="overview", answers=[answer(scored=0, alerts=0, latest=0)])
    assert out["figures"]["share"][0] == "n/a"


# ---------------------------------------------------------------- Alerts

def test_the_pill_appears_only_when_alerts_grow_and_counts_from_the_first_answer(tmp_path):
    answers = [answer(alerts=10), answer(alerts=10), answer(alerts=11), answer(alerts=13)]
    out = run(tmp_path, page="alerts", answers=answers, steps=[])
    assert out["pill"] == {"text": "", "hidden": True}
    out = run(tmp_path, page="alerts", answers=answers, steps=["timer", "timer"])
    assert out["pill"] == {"text": "1 new alert", "hidden": False}
    out = run(tmp_path, page="alerts", answers=answers, steps=["timer", "timer", "timer"])
    assert out["pill"] == {"text": "3 new alerts", "hidden": False}
    assert all("after=" not in url for url in out["fetches"])


def test_the_pill_never_shows_a_negative_or_zero_count(tmp_path):
    out = run(tmp_path, page="alerts", answers=[answer(alerts=10), answer(alerts=7)], steps=["timer"])
    assert out["pill"] == {"text": "", "hidden": True}


# ---------------------------------------------------------------- pausing and stopping

def test_five_failed_polls_in_a_row_stop_the_polling_with_a_fixed_sentence(tmp_path):
    out = run(tmp_path, page="alerts", answers=[{"reject": True}], steps=["timer"] * 8)
    assert len(out["fetches"]) == 5 and out["timers"] == []
    assert out["note"] == "Live updates stopped. Reload the page to start them again." and out["noteHidden"] is False


@pytest.mark.parametrize("bad", [
    {"status": 302}, {"status": 401}, {"status": 400}, {"status": 503}, {"type": "text/html"}, {"badJson": True},
    {"body": None}, {"body": {}}, {"body": {"latest_id": "1", "scored": 1, "alerts": 1, "decided": 1, "recent": []}},
    {"body": {"latest_id": 1, "scored": -1, "alerts": 1, "decided": 1, "recent": []}},
    {"body": {"latest_id": 1, "scored": 1, "alerts": 1, "decided": 1, "recent": "x"}},
])
def test_an_answer_of_the_wrong_kind_counts_as_a_failure(tmp_path, bad):
    out = run(tmp_path, page="overview", answers=[bad], steps=["timer"] * 8)
    assert len(out["fetches"]) == 5 and "stopped" in out["note"]
    assert out["figures"]["scored"][0] == ""


def test_a_success_resets_the_failure_count(tmp_path):
    answers = [{"reject": True}] * 4 + [answer(latest=0)] + [{"reject": True}] * 4 + [answer(latest=0)]
    out = run(tmp_path, page="alerts", answers=answers, steps=["timer"] * 9)
    assert len(out["fetches"]) == 10 and "stopped" not in (out["note"] or "")


def test_a_hidden_tab_does_not_poll_and_the_poll_resumes_when_it_is_shown(tmp_path):
    out = run(tmp_path, page="alerts", answers=[answer(alerts=1)], steps=["hide", "timer", "timer"])
    assert len(out["fetches"]) == 1                                   # the first poll, then paused
    out = run(tmp_path, page="alerts", answers=[answer(alerts=1)], steps=["hide", "timer", "show", "timer"])
    assert len(out["fetches"]) == 2


def test_the_request_is_a_same_site_get_without_a_redirect_or_a_cache(tmp_path):
    out = run(tmp_path, page="alerts", answers=[answer()])
    options = out["options"][0]
    assert options == {"credentials": "same-origin", "cache": "no-store", "redirect": "error"}
    assert out["fetches"][0].startswith("/live.json?")


def test_hostile_values_in_an_answer_are_ignored_or_written_as_text(tmp_path):
    recent = [{"id": 1, "step": 1, "p": 0.5, "alert": "<img src=x onerror=1>"}, {"id": "2", "step": 2, "p": 0.5},
              {"id": 3, "step": 3, "p": 7, "alert": True}, {"id": 4, "step": 4, "p": -1, "alert": True},
              {"id": 5, "step": "5", "p": 0.5}, None, "x", {"id": 6, "step": 6, "p": 0.4, "alert": True}]
    out = run(tmp_path, page="overview", answers=[answer(latest=6, recent=recent)])
    assert [b["class"] for b in out["bars"]] == ["bar r1", "bar hit"]
    assert out["rows"] == [["2", "6", "40.0%", "Alert"], ["1", "1", "50.0%", "No alert"]]


def test_without_the_expected_page_parts_the_script_does_nothing(tmp_path):
    out = run(tmp_path, page="none", answers=[answer()])
    assert out["fetches"] == [] and out["timers"] == []
