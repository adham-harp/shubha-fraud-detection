// Keeps the Overview and the Alerts page moving. Every 4 seconds it asks the console for /live.json (same site, login
// cookie, no key) and updates numbers and bars on the page. Everything it shows is a number or a fixed sentence set with
// textContent or setAttribute; nodes are built one by one, never from text.
// - The first poll always runs (it is the baseline), even in a hidden tab; later polls pause while the tab is hidden
//   and one runs at once when the tab becomes visible again.
// - A failed poll (network, 5xx, wrong answer) backs off 8, 16, 30 seconds (30 at most) and keeps trying. An answer
//   that says the login ended (a redirect) or any 4xx stops it for good, with a fixed sentence.
// - On a page with nothing to show yet (no predictions) it waits; when the first predictions arrive it reloads the
//   page so the real page replaces the empty one. Its first poll comes after one interval, so the server's answers
//   are never older than the page it would replace and the reload cannot repeat faster than the polling does.
(function () {
  "use strict";
  var POLL_MS = 4000;
  var MAX_DELAY_MS = 30000;
  var MAX_BARS = 150;
  // the same geometry and colour bands as overview.py (a test keeps them equal)
  var WIDTH = 900, BASE = 170, PLOT = 148, MIN_HEIGHT = 3, CAP = 6, LOW = 0.25, MID = 0.6;
  var LIVE_TEXT = "Live: this page updates every 4 seconds.";
  var WAIT_TEXT = "Live: this page checks every 4 seconds and reloads when the first rows are scored.";
  var RETRY_TEXT = "Live: the last update failed. Trying again soon.";
  var STOPPED_TEXT = "Live updates stopped. Reload the page to start them again.";

  var pulse = document.getElementById("pulse");
  var line = document.getElementById("live-line");
  var emptyBox = document.getElementById("live-empty");
  var root = pulse || line || emptyBox;
  var note = document.getElementById("live-note");
  if (!root || !window.fetch) { return; }
  var version = root.getAttribute("data-live-version") || "";
  var emptyMode = root.getAttribute("data-live-mode") === "empty";     // nothing scored yet: wait for the first rows

  var items = [];            // the bars now on the strip, oldest first: {id, step, p, alert}
  var latest = null;         // the newest prediction id seen; null until the first answer
  var baseline = null;       // the alerts count of the first answer (Alerts page)
  var failures = 0, stopped = false, busy = false, started = false, timer = null;

  function isCount(value) { return typeof value === "number" && isFinite(value) && value >= 0; }
  function format(value) { return Number(value).toLocaleString("en-US"); }
  function fixed(value) { return (isFinite(value) ? value : 0).toFixed(2); }

  function checked(data) {
    if (!data || !isCount(data.latest_id) || !isCount(data.scored) || !isCount(data.alerts) ||
        !isCount(data.decided) || !Array.isArray(data.recent)) { return null; }
    var recent = [];
    for (var i = 0; i < data.recent.length && recent.length < MAX_BARS; i++) {
      var r = data.recent[i];
      if (r && isCount(r.id) && isCount(r.tx) && isCount(r.step) && typeof r.p === "number" && isFinite(r.p) &&
          r.p >= 0 && r.p <= 1) {
        recent.push({ id: r.id, tx: r.tx, step: r.step, p: r.p, alert: r.alert === true });
      }
    }
    return { latest: data.latest_id, scored: data.scored, alerts: data.alerts, decided: data.decided, recent: recent };
  }

  function setText(element, text) { if (element) { element.textContent = text; } }

  function showFigures(data) {
    var figure = function (name) { return document.querySelector("[data-live=" + name + "] dd:not(.sub)"); };
    setText(figure("scored"), format(data.scored));
    setText(figure("alerts"), format(data.alerts));
    setText(figure("decided"), format(data.decided));
    setText(figure("share"), data.scored ? (data.alerts / data.scored * 100).toFixed(1) + "%" : "n/a");
    setText(document.querySelector("[data-live=share] dd.sub"),
            format(data.alerts) + " alerts ÷ " + format(data.scored) + " scored");
  }

  function band(item) {
    if (item.alert) { return "hit"; }
    return item.p < LOW ? "r0" : item.p < MID ? "r1" : "r2";
  }

  function drawBars(svg) {
    var old = svg.querySelectorAll("rect.bar, rect.cap");
    for (var i = 0; i < old.length; i++) { svg.removeChild(old[i]); }
    var base = svg.querySelector("line.base");
    var pitch = WIDTH / MAX_BARS, barWidth = pitch * 0.72;
    var motion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: no-preference)").matches;
    items.forEach(function (item, index) {
      var height = Math.max(MIN_HEIGHT, item.p * PLOT);
      var x = WIDTH - (items.length - index) * pitch + (pitch - barWidth) / 2;
      var fresh = motion && item.fresh === true;
      var rect = document.createElementNS(svg.namespaceURI, "rect");
      rect.setAttribute("class", "bar " + band(item) + (fresh ? " new" : ""));
      rect.setAttribute("x", fixed(x));
      rect.setAttribute("y", fixed(BASE - height));
      rect.setAttribute("width", fixed(barWidth));
      rect.setAttribute("height", fixed(height));
      svg.insertBefore(rect, base);
      if (item.alert) {
        var cap = document.createElementNS(svg.namespaceURI, "rect");
        cap.setAttribute("class", "cap" + (fresh ? " new" : ""));
        cap.setAttribute("x", fixed(x));
        cap.setAttribute("y", fixed(BASE - height - CAP - 1));
        cap.setAttribute("width", fixed(barWidth));
        cap.setAttribute("height", fixed(CAP));
        svg.insertBefore(cap, base);
      }
    });
    items.forEach(function (item) { item.fresh = false; });     // each bar is animated once, when it first appears
  }

  function drawTable(rows) {
    if (!rows) { return; }
    while (rows.firstChild) { rows.removeChild(rows.firstChild); }
    for (var i = items.length - 1; i >= 0; i--) {
      var item = items[i];
      var tr = document.createElement("tr");
      [String(i + 1), String(item.step), (item.p * 100).toFixed(1) + "%", item.alert ? "Alert" : "No alert"]
        .forEach(function (text) {
          var td = document.createElement("td");
          td.textContent = text;
          tr.appendChild(td);
        });
      rows.appendChild(tr);
    }
  }

  function showPulse() {
    var svg = document.getElementById("pulse-svg");
    if (!svg) { return; }
    drawBars(svg);
    drawTable(document.getElementById("pulse-rows"));
    var count = items.length;
    var alerts = items.filter(function (item) { return item.alert; }).length;
    setText(document.getElementById("pulse-title"), "The latest " + count + " scored transactions");
    svg.setAttribute("aria-label", "Pulse strip of the latest " + count + " scored transactions of model version " +
                     version + ": " + alerts + " alerts and " + (count - alerts) +
                     " without an alert. Alerts are the tall bars with a cap.");
    var caption = pulse.querySelector("caption");
    setText(caption, "The latest " + count + " scored transactions, newest first (position 1 is the leftmost bar)");
    var axis = pulse.querySelectorAll(".pulse-axis span");
    if (axis.length === 2 && count) {
      var steps = items.map(function (item) { return item.step; });
      setText(axis[0], "Step " + Math.min.apply(null, steps));
      setText(axis[1], "Step " + Math.max.apply(null, steps));
    }
  }

  function showPill(data) {
    var pill = document.getElementById("live-pill");
    if (!pill) { return; }
    if (baseline === null || data.alerts < baseline) { baseline = data.alerts; }   // a re-score may remove alerts
    var fresh = data.alerts - baseline;
    if (fresh > 0) {
      pill.textContent = fresh + (fresh === 1 ? " new alert" : " new alerts") + " - open the queue";
      pill.hidden = false;
    }
  }

  function apply(data) {
    if (emptyMode) {
      if (data.scored > 0 || data.latest > 0) {
        stopped = true;                                        // the page is replaced; nothing more to poll
        window.location.reload();
        return;
      }
      if (note && failures === 0) { note.textContent = WAIT_TEXT; note.hidden = false; }
      return;
    }
    if (pulse) {
      var first = latest === null;
      data.recent.forEach(function (item) { item.fresh = !first; });
      var known = {};
      data.recent.forEach(function (item) { known[item.tx] = true; });
      // a re-scored transaction keeps one bar only: the newest prediction replaces the older one
      items = (first ? [] : items.filter(function (item) { return known[item.tx] !== true; }))
        .concat(data.recent).slice(-MAX_BARS);
      showFigures(data);
      if (first || data.recent.length) { showPulse(); }
    } else {
      showPill(data);
    }
    latest = Math.max(latest === null ? 0 : latest, data.latest);
    if (note && failures === 0 && !stopped) { note.textContent = LIVE_TEXT; note.hidden = false; }
  }

  function address() {
    var query = [];
    if (version) { query.push("version=" + encodeURIComponent(version)); }
    if (pulse && latest !== null) { query.push("after=" + String(latest)); }
    return "/live.json" + (query.length ? "?" + query.join("&") : "");
  }

  function stop() {
    stopped = true;
    if (note) { note.textContent = STOPPED_TEXT; note.hidden = false; }
  }

  // resolves to true when the poll worked, false when it failed and should be retried later
  function poll() {
    busy = true;
    return fetch(address(), { credentials: "same-origin", cache: "no-store", redirect: "manual" })
      .then(function (response) {
        if (response.type === "opaqueredirect" || (response.status >= 300 && response.status < 400)) {
          stop();                                              // the login ended
          return false;
        }
        if (response.status >= 400 && response.status < 500) {
          stop();                                              // a request the server refuses will not get better
          return false;
        }
        var type = response.headers.get("Content-Type") || "";
        if (response.status !== 200 || type.indexOf("application/json") !== 0) { throw new Error("bad answer"); }
        return response.json().then(function (data) {
          var good = checked(data);
          if (!good) { throw new Error("bad shape"); }
          failures = 0;
          apply(good);
          return true;
        });
      })
      .catch(function () {
        failures += 1;
        if (note && !stopped) { note.textContent = RETRY_TEXT; note.hidden = false; }
        return false;
      })
      .then(function (ok) { busy = false; return ok; });
  }

  function delay() {
    return failures === 0 ? POLL_MS : Math.min(MAX_DELAY_MS, POLL_MS * Math.pow(2, failures));
  }

  function schedule(ms) {
    clearTimeout(timer);
    timer = setTimeout(tick, ms);
  }

  function tick() {
    if (stopped || busy) { return; }
    if (started && document.hidden) { return; }                // paused; the visibilitychange handler resumes
    started = true;
    poll().then(function () { if (!stopped) { schedule(delay()); } });
  }

  document.addEventListener("visibilitychange", function () {
    if (!document.hidden && started && !stopped && !busy) { schedule(0); }
  });
  if (emptyMode) {
    started = true;                                            // nothing to baseline: wait one interval, pause if hidden
    schedule(POLL_MS);
  } else {
    tick();
  }
})();
