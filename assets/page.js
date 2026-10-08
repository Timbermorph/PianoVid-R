document.querySelectorAll(".seg").forEach(function (group) {
    var v = document.getElementById(group.dataset.target);
    var buttons = group.querySelectorAll("button");
    buttons.forEach(function (b) {
      b.addEventListener("click", function () {
        var t = v.currentTime, playing = !v.paused || v.autoplay;
        v.muted = false;
        if (b.getAttribute("aria-pressed") !== "true") {
          v.src = b.dataset.src;
          v.addEventListener("loadedmetadata", function once() {
            v.removeEventListener("loadedmetadata", once);
            v.currentTime = t; if (playing) v.play().catch(function(){});
          });
          buttons.forEach(function (o) { o.setAttribute("aria-pressed", o === b ? "true" : "false"); });
        } else if (v.paused) { v.play().catch(function(){}); }
      });
    });
  });
  var reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reducedMotion) {
    document.querySelectorAll("video").forEach(function(v) { v.autoplay = false; v.pause(); });
  }
  // play the other clips when they scroll into view, pause when they leave
  if (!reducedMotion && "IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { e.target.play().catch(function(){}); } else { e.target.pause(); } });
    }, { threshold: 0.4 });
    document.querySelectorAll("video:not(#v-hero)").forEach(function (v) { io.observe(v); });
  }
