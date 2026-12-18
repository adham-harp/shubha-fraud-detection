// Value tooltips for the server-drawn charts and the live what-if threshold control of the Dashboard.
// A bar or a dot already carries its value as a <title> child; this script shows that text in a tooltip that follows
// the pointer or the keyboard focus. No library, no HTML building: textContent only.
(function () {
  "use strict";
  var tip = null;

  function ensureTip() {
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "tip";
      tip.setAttribute("role", "tooltip");
      tip.hidden = true;
      document.body.appendChild(tip);
    }
    return tip;
  }
  function place(x, y) {
    var box = ensureTip();
    var pad = 12;
    var left = Math.min(x + pad, window.innerWidth - box.offsetWidth - 8);
    var top = y - box.offsetHeight - pad;
    if (top < 8) { top = y + pad; }
    box.style.left = Math.max(8, left) + "px";
    box.style.top = top + "px";
  }
  function show(node, x, y) {
    var text = node.getAttribute("data-tip");
    if (!text) { return; }
    var box = ensureTip();
    box.textContent = text;
    box.hidden = false;
    node.classList.add("on");
    place(x, y);
  }
  function hide(node) {
    if (tip) { tip.hidden = true; }
    if (node) { node.classList.remove("on"); }
  }

  var shapes = document.querySelectorAll("svg.chart rect.bar, svg.chart circle.dot, svg.chart circle.pt");
  Array.prototype.forEach.call(shapes, function (node) {
    var title = node.querySelector("title");
    if (!title || !title.textContent) { return; }
    node.setAttribute("data-tip", title.textContent);
    node.removeChild(title);                       // the tooltip replaces the slower browser tooltip
    node.setAttribute("tabindex", "0");
    node.addEventListener("mouseenter", function (e) { show(node, e.clientX, e.clientY); });
    node.addEventListener("mousemove", function (e) { place(e.clientX, e.clientY); });
    node.addEventListener("mouseleave", function () { hide(node); });
    node.addEventListener("focus", function () {
      var r = node.getBoundingClientRect();
      show(node, r.left + r.width / 2, r.top);
    });
    node.addEventListener("blur", function () { hide(node); });
  });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") { hide(null); } });

  // ---- what-if threshold: the saved table has every threshold; choosing one only copies its row into the figures
  var form = document.getElementById("whatif-form");
  var select = document.getElementById("whatif-i");
  var range = document.getElementById("whatif-range");
  var figures = document.querySelector("#what-if .figures-row");
  var table = document.getElementById("whatif-table");
  if (form && select && figures && table) {
    var rows = table.querySelectorAll("tbody tr");
    var cells = figures.querySelectorAll("dd");
    var button = form.querySelector('button[type="submit"]');
    if (button) { button.hidden = true; }
    var update = function (index) {
      var row = rows[index];
      if (!row) { return; }
      var data = row.querySelectorAll("td");
      for (var i = 0; i < cells.length && i + 1 < data.length; i += 1) { cells[i].textContent = data[i + 1].textContent; }
      select.value = String(index);
      if (range) { range.value = String(index); }
      if (window.history && window.history.replaceState) {
        window.history.replaceState(null, "", "?i=" + index + "#what-if");
      }
    };
    select.addEventListener("change", function () { update(parseInt(select.value, 10)); });
    if (range) { range.addEventListener("input", function () { update(parseInt(range.value, 10)); }); }
  }
})();
