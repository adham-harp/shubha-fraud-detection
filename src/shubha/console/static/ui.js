// Shell behaviour for every page: theme, rail, toasts, copy, the shortcut sheet, the jump box and the live status.
// Everything is an enhancement: the pages work without it. Text is set with textContent, nodes are built one by one.
(function () {
  "use strict";
  var root = document.documentElement;
  root.classList.add("js");

  function store(key, value) {
    try {
      if (value === undefined) { return window.localStorage.getItem(key); }
      window.localStorage.setItem(key, value);
    } catch (e) { /* storage may be blocked: the choice then lasts for this page only */ }
    return null;
  }
  function typing(target) {
    return !!target && (/^(input|textarea|select)$/i.test(target.tagName || "") || target.isContentEditable === true);
  }

  // ---- toasts: one place for short messages (also used by queue.js through window.shubhaToast)
  var toasts = document.getElementById("toasts");
  function toast(text, kind) {
    if (!toasts || !text) { return; }
    var node = document.createElement("div");
    node.className = "toast" + (kind === "bad" ? " bad" : "");
    node.textContent = String(text);
    toasts.appendChild(node);
    while (toasts.children.length > 3) { toasts.removeChild(toasts.firstChild); }
    window.setTimeout(function () { if (node.parentNode) { node.parentNode.removeChild(node); } }, 4000);
  }
  window.shubhaToast = toast;
  // a saved decision arrives as a fixed sentence in the page: show it as a toast and keep the page tidy
  var flashes = document.querySelectorAll(".msg.ok");
  for (var f = 0; f < flashes.length; f += 1) {
    toast(flashes[f].textContent.trim(), "ok");
    flashes[f].hidden = true;
  }

  // ---- theme: system, light or dark, remembered
  var themeButton = document.getElementById("theme-toggle");
  var ORDER = ["system", "light", "dark"];
  function applyTheme(pref) {
    if (pref === "light" || pref === "dark") { root.setAttribute("data-theme", pref); }
    else { pref = "system"; root.removeAttribute("data-theme"); }
    if (themeButton) {
      themeButton.setAttribute("data-pref", pref);
      themeButton.setAttribute("aria-label", "Theme: " + pref + " (press to change)");
      themeButton.title = "Theme: " + pref;
    }
    return pref;
  }
  var pref = applyTheme(store("shubha-theme"));
  function cycleTheme() {
    pref = applyTheme(ORDER[(ORDER.indexOf(pref) + 1) % ORDER.length]);
    store("shubha-theme", pref);
    toast("Theme: " + pref, "ok");
  }
  if (themeButton) { themeButton.addEventListener("click", cycleTheme); }

  // ---- rail: wide or icons only, remembered
  var railButton = document.getElementById("rail-toggle");
  function applyRail(min) {
    root.classList.toggle("rail-min", min);
    if (railButton) {
      railButton.setAttribute("aria-pressed", min ? "true" : "false");
      railButton.setAttribute("aria-label", min ? "Expand the navigation" : "Collapse the navigation");
    }
    var links = document.querySelectorAll(".nav a");
    for (var i = 0; i < links.length; i += 1) {
      var label = links[i].querySelector("span");
      if (min && label) { links[i].title = label.textContent; } else { links[i].removeAttribute("title"); }
    }
  }
  applyRail(store("shubha-rail") === "min");
  if (railButton) {
    railButton.addEventListener("click", function () {
      var min = !root.classList.contains("rail-min");
      applyRail(min);
      store("shubha-rail", min ? "min" : "wide");
    });
  }

  // ---- copy: an id marked data-copy copies itself when it is clicked or when Enter is pressed on it
  function copyText(text) {
    var done = function () { toast("Copied " + text, "ok"); };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done, function () { toast("Copy is not allowed here.", "bad"); });
    } else { toast("Copy is not allowed here.", "bad"); }
  }
  var copyables = document.querySelectorAll("[data-copy]");
  for (var c = 0; c < copyables.length; c += 1) {
    copyables[c].setAttribute("tabindex", "0");
    copyables[c].setAttribute("role", "button");
    copyables[c].setAttribute("title", "Click to copy");
  }
  document.addEventListener("click", function (event) {
    var node = event.target && event.target.closest ? event.target.closest("[data-copy]") : null;
    if (node) { copyText(node.textContent.trim()); }
  });
  document.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && event.target && event.target.hasAttribute && event.target.hasAttribute("data-copy")) {
      copyText(event.target.textContent.trim());
    }
  });

  // ---- the shortcut sheet
  var sheet = document.getElementById("help-sheet");
  var lastFocus = null;
  function sheetOpen() { return !!sheet && !sheet.hidden; }
  function toggleSheet(show) {
    if (!sheet) { return; }
    if (show) {
      lastFocus = document.activeElement;
      sheet.hidden = false;
      var close = document.getElementById("help-close");
      if (close) { close.focus(); }
    } else {
      sheet.hidden = true;
      if (lastFocus && lastFocus.focus) { lastFocus.focus(); }
    }
  }
  var helpButton = document.getElementById("help-toggle");
  if (helpButton) { helpButton.addEventListener("click", function () { toggleSheet(true); }); }
  var helpClose = document.getElementById("help-close");
  if (helpClose) { helpClose.addEventListener("click", function () { toggleSheet(false); }); }
  if (sheet) {
    sheet.addEventListener("click", function (event) { if (event.target === sheet) { toggleSheet(false); } });
  }

  // ---- the jump box: an alert number opens that alert's case file
  var jumpForm = document.getElementById("jump-form");
  var jump = document.getElementById("jump");
  if (jumpForm && jump) {
    jumpForm.addEventListener("submit", function (event) {
      event.preventDefault();
      var text = jump.value.trim().replace(/^#/, "");
      if (/^[0-9]{1,18}$/.test(text)) { window.location.assign("/alerts/" + text); }
      else { toast("Type an alert number, for example 1371.", "bad"); }
    });
  }

  document.addEventListener("keydown", function (event) {
    if (event.defaultPrevented || event.isComposing || event.ctrlKey || event.altKey || event.metaKey) { return; }
    if (event.key === "Escape" && sheetOpen()) { toggleSheet(false); return; }
    if (typing(event.target)) { return; }
    if (sheetOpen()) {
      if (event.key === "Tab") { event.preventDefault(); if (helpClose) { helpClose.focus(); } }
      return;
    }
    if (event.key === "?") { event.preventDefault(); toggleSheet(true); }
    else if (event.key === "/" ) {
      var box = document.getElementById("wb-search") || jump;
      if (box) { event.preventDefault(); box.focus(); box.select(); }
    } else if ((event.key === "t" || event.key === "T") && !event.shiftKey && themeButton) { cycleTheme(); }
  });

  // ---- the live status of the top bar: how many are scored and how many are still open
  var scoredNode = document.getElementById("status-scored");
  var openNode = document.getElementById("status-open");
  function whole(value) { return typeof value === "number" && isFinite(value) && value >= 0; }
  function refresh() {
    if (!scoredNode || !openNode || !window.fetch || document.hidden) { return; }
    var version = document.body.getAttribute("data-version");
    var url = "/live.json" + (version ? "?version=" + encodeURIComponent(version) : "");
    window.fetch(url, { credentials: "same-origin", cache: "no-store", redirect: "manual" }).then(function (response) {
      if (response.status !== 200) { throw new Error("status"); }
      return response.json();
    }).then(function (data) {
      if (!data || !whole(data.scored) || !whole(data.alerts) || !whole(data.decided)) { return; }
      scoredNode.textContent = Number(data.scored).toLocaleString("en-US");
      openNode.textContent = Number(Math.max(data.alerts - data.decided, 0)).toLocaleString("en-US");
    }).catch(function () { /* the status is a convenience: stay quiet */ });
  }
  if (scoredNode) {
    refresh();
    window.setInterval(refresh, 20000);
    document.addEventListener("visibilitychange", refresh);
  }
})();
