// The alert workbench on the Alerts page: a list on the left, the selected alert on the right.
// The server already renders every alert card with its own decision form and CSRF token; this script only chooses
// which card is shown, filters the list and presses the existing buttons. Without it the page is the plain card list.
(function () {
  "use strict";
  var wb = document.getElementById("wb");
  if (!wb) { return; }
  var rows = Array.prototype.slice.call(wb.querySelectorAll(".wb-row"));
  var cards = {};
  Array.prototype.forEach.call(wb.querySelectorAll(".wb-detail > section.alert"), function (card) {
    cards[card.id.replace("a-", "")] = card;
  });
  var search = document.getElementById("wb-search");
  var count = document.getElementById("wb-count");
  var none = document.getElementById("wb-none");
  var clear = document.getElementById("wb-clear");
  var back = document.getElementById("wb-back");
  var chat = document.getElementById("chat");
  var chatTitle = document.getElementById("chat-title");
  var chatLog = document.getElementById("chat-log");
  var confirmBar = null, armed = null, armTimer = null;
  var selected = null;
  var seen = {};
  var chips = Array.prototype.slice.call(wb.querySelectorAll(".chip"));
  var filters = { type: {}, top: false, unopened: false };

  try { seen = JSON.parse(window.sessionStorage.getItem("shubha-seen") || "{}") || {}; } catch (e) { seen = {}; }
  function remember(id) {
    seen[id] = 1;
    try { window.sessionStorage.setItem("shubha-seen", JSON.stringify(seen)); } catch (e) { /* ignore */ }
  }

  function visibleRows() { return rows.filter(function (row) { return !row.hidden; }); }

  function select(id, focusRow, keepUrl) {
    if (!cards[id]) { return; }
    selected = id;
    rows.forEach(function (row) {
      var on = row.getAttribute("data-id") === id;
      row.classList.toggle("is-selected", on);
      if (on) { row.setAttribute("aria-current", "location"); row.classList.add("is-seen"); } else { row.removeAttribute("aria-current"); }
    });
    Object.keys(cards).forEach(function (key) { cards[key].classList.toggle("is-selected", key === id); });
    remember(id);
    disarm();
    if (chat) {
      chat.hidden = false;
      chat.setAttribute("data-chat-url", cards[id].getAttribute("data-chat-url") || "");
      var token = cards[id].querySelector('input[name="csrf_token"]');       // the page's own token, set by the server
      chat.setAttribute("data-csrf", token ? token.value : "");
      if (chatTitle) { chatTitle.textContent = "Ask about alert #" + id; }
      while (chatLog && chatLog.firstChild) { chatLog.removeChild(chatLog.firstChild); }
    }
    wb.setAttribute("data-pane", "detail");
    if (!keepUrl && window.history && window.history.replaceState) { window.history.replaceState(null, "", "#a-" + id); }
    if (focusRow) {
      var row = rows.filter(function (r) { return r.getAttribute("data-id") === id; })[0];
      var box = document.getElementById("wb-items");      // scroll the list only: the page itself must not jump
      if (row && box) {
        if (row.offsetTop < box.scrollTop) { box.scrollTop = row.offsetTop; }
        else if (row.offsetTop + row.offsetHeight > box.scrollTop + box.clientHeight) {
          box.scrollTop = row.offsetTop + row.offsetHeight - box.clientHeight;
        }
      }
    }
  }

  function apply() {
    var query = search ? search.value.trim().toLowerCase() : "";
    var types = Object.keys(filters.type);
    var shown = 0;
    rows.forEach(function (row) {
      var ok = true;
      if (query && row.getAttribute("data-search").toLowerCase().indexOf(query) === -1) { ok = false; }
      if (ok && types.length && !filters.type[row.getAttribute("data-type")]) { ok = false; }
      if (ok && filters.top && row.getAttribute("data-top") !== "1") { ok = false; }
      if (ok && filters.unopened && seen[row.getAttribute("data-id")]) { ok = false; }
      row.hidden = !ok;
      if (ok) { shown += 1; }
    });
    if (count) { count.textContent = shown === rows.length ? rows.length + " alerts" : shown + " of " + rows.length; }
    if (none) { none.hidden = shown !== 0; }
    var current = rows.filter(function (row) { return row.getAttribute("data-id") === selected; })[0];
    if ((!current || current.hidden) && shown) {
      var first = visibleRows()[0];
      select(first.getAttribute("data-id"), true, true);
      wb.setAttribute("data-pane", "list");
    }
  }

  chips.forEach(function (chip) {
    chip.addEventListener("click", function () {
      var on = chip.getAttribute("aria-pressed") !== "true";
      chip.setAttribute("aria-pressed", on ? "true" : "false");
      var kind = chip.getAttribute("data-filter"), value = chip.getAttribute("data-value");
      if (kind === "type") { if (on) { filters.type[value] = true; } else { delete filters.type[value]; } }
      else if (kind === "risk") { filters.top = on; }
      else if (kind === "unopened") { filters.unopened = on; }
      apply();
    });
  });
  if (search) { search.addEventListener("input", apply); }
  if (clear) {
    clear.addEventListener("click", function () {
      if (search) { search.value = ""; }
      filters = { type: {}, top: false, unopened: false };
      chips.forEach(function (chip) { chip.setAttribute("aria-pressed", "false"); });
      apply();
    });
  }
  rows.forEach(function (row) {
    row.addEventListener("click", function (event) {
      event.preventDefault();
      select(row.getAttribute("data-id"), false);
    });
  });
  if (back) { back.addEventListener("click", function () { wb.setAttribute("data-pane", "list"); }); }

  // ---- keys: J and K move, F and L press the decision buttons of the shown alert after a second press
  function move(step) {
    var list = visibleRows();
    if (!list.length) { return; }
    var at = -1;
    list.forEach(function (row, i) { if (row.getAttribute("data-id") === selected) { at = i; } });
    var next = list[Math.max(0, Math.min(list.length - 1, at + step))];
    select(next.getAttribute("data-id"), true);
  }
  function showConfirm(text) {
    if (!confirmBar) {
      confirmBar = document.createElement("div");
      confirmBar.className = "wb-confirm";
      confirmBar.setAttribute("role", "status");
      document.body.appendChild(confirmBar);
    }
    confirmBar.textContent = text;
    confirmBar.hidden = false;
  }
  function disarm() {
    armed = null;
    window.clearTimeout(armTimer);
    if (confirmBar) { confirmBar.hidden = true; }
    Array.prototype.forEach.call(wb.querySelectorAll("button.armed"), function (b) { b.classList.remove("armed"); });
  }
  function decide(value, word) {
    var card = selected ? cards[selected] : null;
    var button = card ? card.querySelector('button[name="decision"][value="' + value + '"]') : null;
    if (!button || button.disabled) { return; }
    if (armed === value) {
      disarm();
      button.click();
      return;
    }
    disarm();
    armed = value;
    button.classList.add("armed");
    showConfirm("Press " + value.charAt(0).toUpperCase() + " again within 2 seconds to mark #" + selected + " as " + word + ".");
    armTimer = window.setTimeout(disarm, 2000);
  }
  document.addEventListener("keydown", function (event) {
    if (event.repeat || event.isComposing || event.ctrlKey || event.altKey || event.metaKey || event.shiftKey) { return; }
    var t = event.target;
    if (t && (/^(input|textarea|select)$/i.test(t.tagName || "") || t.isContentEditable)) { return; }
    var sheet = document.getElementById("help-sheet");
    if (sheet && !sheet.hidden) { return; }
    var key = typeof event.key === "string" ? event.key.toLowerCase() : "";
    if (key === "j") { event.preventDefault(); move(1); }
    else if (key === "k") { event.preventDefault(); move(-1); }
    else if (key === "f") { event.preventDefault(); decide("fraud", "fraud"); }
    else if (key === "l") { event.preventDefault(); decide("legitimate", "legitimate"); }
    else if (key === "escape") { disarm(); }
  });
  Array.prototype.forEach.call(wb.querySelectorAll('form button[type="submit"]'), function (button) {
    button.form.addEventListener("submit", function () {
      window.setTimeout(function () {
        var all = button.form.querySelectorAll("button");
        for (var i = 0; i < all.length; i += 1) { all[i].disabled = true; }
      }, 0);
    });
  });
  window.addEventListener("pageshow", function () {
    Array.prototype.forEach.call(wb.querySelectorAll("form button"), function (b) { b.disabled = false; });
  });

  var fromHash = /^#a-([0-9]+)$/.exec(window.location.hash || "");
  var start = fromHash && cards[fromHash[1]] ? fromHash[1] : (rows[0] ? rows[0].getAttribute("data-id") : null);
  if (start) { select(start, true, true); }   // the first choice leaves the address alone: no jump to the card
  wb.setAttribute("data-pane", fromHash ? "detail" : "list");
  if (window.matchMedia && !window.matchMedia("(max-width: 56rem)").matches) { wb.setAttribute("data-pane", "detail"); }
  apply();
})();
