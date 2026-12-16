// Review mode keys: F fraud, L legitimate, S skip, O case file. A key only clicks the visible control, so the
// form, the CSRF token and the server checks stay exactly as without a script. No network calls, no HTML building.
(function () {
  var form = document.querySelector("form.review-actions");
  if (!form) { return; }
  var targets = { f: "review-fraud", l: "review-legit", s: "review-skip", o: "review-case" };
  var typing = /^(input|textarea|select)$/i;
  form.addEventListener("submit", function () {
    // after the browser has taken the clicked value: a second post would only show a false "already decided"
    window.setTimeout(function () {
      var buttons = form.querySelectorAll("button");
      for (var i = 0; i < buttons.length; i += 1) { buttons[i].disabled = true; }
    }, 0);
  });
  window.addEventListener("pageshow", function () {
    // a back navigation may restore the page from the cache with the buttons still disabled
    var buttons = form.querySelectorAll("button");
    for (var i = 0; i < buttons.length; i += 1) { buttons[i].disabled = false; }
  });
  document.addEventListener("keydown", function (event) {
    if (event.repeat || event.isComposing || event.ctrlKey || event.altKey || event.metaKey || event.shiftKey) { return; }
    var t = event.target;
    if (t && (typing.test(t.tagName || "") || t.isContentEditable)) { return; }
    var id = typeof event.key === "string" ? targets[event.key.toLowerCase()] : null;
    var control = id ? document.getElementById(id) : null;
    if (control && !control.disabled) {
      event.preventDefault();
      control.click();
    }
  });
})();
