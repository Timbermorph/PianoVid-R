// audio toggle: switch the soundtrack file, keep the playback position
document.querySelectorAll(".seg").forEach(function (group) {
  var v = document.getElementById(group.dataset.target);
  var buttons = group.querySelectorAll("button");
  buttons.forEach(function (b) {
    b.addEventListener("click", function () {
      var t = v.currentTime, playing = !v.paused;
      v.muted = false;
      if (b.getAttribute("aria-pressed") !== "true") {
        v.src = b.dataset.src;
        v.addEventListener("loadedmetadata", function once() {
          v.removeEventListener("loadedmetadata", once);
          v.currentTime = t; if (playing) v.play().catch(function(){});
        });
        buttons.forEach(function (o) { o.setAttribute("aria-pressed", o === b ? "true" : "false"); });
      }
    });
  });
});
// carousels: one slide visible, arrows and named tabs, videos pause when their slide is left
document.querySelectorAll(".carousel").forEach(function (c) {
  var slides = c.querySelectorAll(".slide"), dots = c.querySelectorAll(".tabs button"), i = 0;
  function show(k) {
    slides[i].querySelectorAll("video").forEach(function (v) { v.pause(); });
    i = (k + slides.length) % slides.length;
    slides.forEach(function (s, j) { s.classList.toggle("active", j === i); });
    dots.forEach(function (d, j) { d.setAttribute("aria-pressed", j === i ? "true" : "false"); });
  }
  c.querySelector(".arrow.prev").addEventListener("click", function () { show(i - 1); });
  c.querySelector(".arrow.next").addEventListener("click", function () { show(i + 1); });
  dots.forEach(function (d, j) { d.addEventListener("click", function () { show(j); }); });
});
// centre play button: shown while a video is paused, hidden while it plays
document.querySelectorAll(".player").forEach(function (p) {
  var v = p.querySelector("video"), b = p.querySelector(".play");
  b.addEventListener("click", function () { v.play().catch(function(){}); });
  v.addEventListener("play", function () { p.classList.add("playing"); });
  v.addEventListener("pause", function () { p.classList.remove("playing"); });
  v.addEventListener("ended", function () { p.classList.remove("playing"); });
});
