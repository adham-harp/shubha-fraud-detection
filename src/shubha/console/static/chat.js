(function () {
  "use strict";
  var panel = document.getElementById("chat");
  if (!panel) { return; }
  var log = document.getElementById("chat-log");
  var form = document.getElementById("chat-form");
  var input = document.getElementById("chat-input");
  var chips = panel.querySelectorAll(".chat-chip");
  var send = form.querySelector(".chat-send");
  var busy = false;

  function setBusy(on) {
    busy = on;
    input.disabled = on;
    send.disabled = on;
    for (var i = 0; i < chips.length; i += 1) { chips[i].disabled = on; }
    panel.setAttribute("aria-busy", on ? "true" : "false");
  }

  function bubble(kind) {
    var node = document.createElement("div");
    node.className = "chat-bubble chat-" + kind;
    log.appendChild(node);
    log.scrollTop = log.scrollHeight;
    return node;
  }

  function highlight(number) {
    var target = document.getElementById("E" + number);
    if (!target) { return; }
    target.scrollIntoView({ behavior: "smooth", block: "center" });
    target.classList.add("chat-flash");
    window.setTimeout(function () { target.classList.remove("chat-flash"); }, 2000);
  }

  function fill(node, text) {
    var parts = String(text).split(/(\[E\d+\])/);
    for (var i = 0; i < parts.length; i += 1) {
      var m = /^\[E(\d+)\]$/.exec(parts[i]);
      if (m && document.getElementById("E" + m[1])) {
        var badge = document.createElement("button");
        badge.type = "button";
        badge.className = "chat-cite";
        badge.textContent = "E" + m[1];
        badge.setAttribute("aria-label", "Show evidence " + m[1]);
        badge.addEventListener("click", highlight.bind(null, m[1]));
        node.appendChild(badge);
      } else if (parts[i]) {
        node.appendChild(document.createTextNode(parts[i]));
      }
    }
  }

  function ask(body, shown) {
    var url = panel.getAttribute("data-chat-url");   // read at the time of the question: the Alerts page changes it
    if (busy || !url) { return; }
    var mine = bubble("me");
    mine.textContent = shown;
    var wait = bubble("wait");
    wait.textContent = "Looking at the stored signals...";
    setBusy(true);
    fetch(url, {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", "X-CSRF-Token": panel.getAttribute("data-csrf") || "" },
      body: JSON.stringify(body)
    }).then(function (response) {
      if (!response.ok) { throw new Error("status"); }
      return response.json();
    }).then(function (data) {
      wait.className = "chat-bubble chat-bot";
      wait.textContent = "";
      fill(wait, data.answer);
      showSuggestions(data.suggestions || []);
    }).catch(function () {
      wait.className = "chat-bubble chat-error";
      wait.textContent = "The answer could not be loaded. Try again in a moment.";
    }).then(function () {
      setBusy(false);
      input.focus();
      log.scrollTop = log.scrollHeight;
    });
  }

  function showSuggestions(ids) {
    for (var i = 0; i < chips.length; i += 1) {
      var on = ids.indexOf(chips[i].getAttribute("data-intent")) !== -1;
      chips[i].classList.toggle("chat-suggested", on);
    }
  }

  for (var i = 0; i < chips.length; i += 1) {
    chips[i].addEventListener("click", function (event) {
      var button = event.currentTarget;
      ask({ intent: button.getAttribute("data-intent") }, button.textContent);
    });
  }
  form.addEventListener("submit", function (event) {
    event.preventDefault();
    var text = input.value.trim();
    if (!text) { input.focus(); return; }
    input.value = "";
    ask({ text: text.slice(0, 200) }, text);
  });
})();
