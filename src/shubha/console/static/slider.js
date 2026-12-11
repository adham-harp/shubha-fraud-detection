// Shows the slider value while it moves and sends the form when it is released. No network calls, no HTML building.
(function () {
  var form = document.getElementById("threshold-form");
  if (!form) { return; }
  var slider = form.elements["t"];
  var out = document.getElementById("t-out");
  if (!slider || !out) { return; }
  slider.addEventListener("input", function () { out.textContent = Number(slider.value).toFixed(2); });
  slider.addEventListener("change", function () { form.submit(); });
})();
