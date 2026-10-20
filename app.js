"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const mobile = matchMedia("(max-width: 640px)");
const clipInfo = {
  hero: ["Moonlight Sonata", "Beethoven · I. Adagio sostenuto"],
  rhapsody: ["Hungarian Rhapsody No. 2", "Liszt · opening"],
  traumerei: ["Träumerei", "Schumann · Kinderszenen"],
  train_1: ["Measured", "Training set · recorded notes and finger labels"],
  train_2: ["Flowing", "Training set · recorded notes and finger labels"],
  train_3: ["Fast", "Training set · recorded notes and finger labels"]
};
const noteName = m => ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"][m % 12] + (Math.floor(m / 12) - 1);
const time = t => `${Math.floor(Math.max(0, t) / 60)}:${String(Math.floor(Math.max(0, t) % 60)).padStart(2, "0")}`;
const clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));
const icons = {
  play: '<svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path d="m6 3 11 7-11 7z"/></svg>',
  pause: '<svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path d="M5 3h3v14H5zm7 0h3v14h-3z"/></svg>',
  sound: '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M2 7h4l5-4v14l-5-4H2zM14 6q5 4 0 8"/></svg>',
  muted: '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M2 7h4l5-4v14l-5-4H2zM14 7l4 6m0-6-4 6"/></svg>'
};
const studios = [];
// clip notes come with the page (assets/clips-data.js); the JSON files are the fallback
async function clipData(id) {
  if (window.CLIP_DATA && window.CLIP_DATA[id]) return window.CLIP_DATA[id];
  const response = await fetch(`assets/${id}.json`);
  if (!response.ok) throw new Error("Clip data unavailable");
  return response.json();
}
let activeAudioOwner = null;
function claimAudio(owner) {
  if (activeAudioOwner && activeAudioOwner !== owner) activeAudioOwner.silence();
  activeAudioOwner = owner;
}
class Studio {
  constructor(el) {
    this.el = el;
    this.ids = el.dataset.clips.split(",");
    this.training = el.dataset.training === "true";
    this.focused = mobile.matches;
    this.fingers = true;
    this.reference = false;
    this.userPaused = reduced.matches;
    this.visible = false;
    this.sound = false;
    this.track = this.training ? "refpedal" : "pred";
    this.loadToken = 0;
    this.ready = false;
    this.selected = null;
    this.noteRects = [];
    const tracks = this.training ? [["refpedal", "Recorded MIDI + pedal"]] : [["pred", "Predicted notes"], ["ref", "Recorded MIDI"], ["refpedal", "Recorded MIDI + pedal"]];
    el.innerHTML = `
      <div class="studio-tabs" role="group" aria-label="${this.training ? "Training performance" : "Choose a performance"}">
        ${this.ids.map((id, i) => `<button data-id="${id}" aria-pressed="${i === 0}"><strong>${clipInfo[id][0]}</strong><span>${clipInfo[id][1]}</span></button>`).join("")}
      </div>
      <div class="studio-controls">
        <div class="control-group"><span class="control-label">Show</span><button class="pill fingers-button" aria-pressed="true">Fingers</button><button class="pill focus-button" aria-pressed="${this.focused}">Zoom to the played keys</button>${this.training ? "" : '<button class="pill reference-toggle" aria-pressed="false">Reference notes</button>'}</div>
        <div class="control-group audio-seg" role="group" aria-label="Sound source"><span class="control-label">Sound</span>${tracks.map(([k, label]) => `<button class="pill" data-track="${k}" aria-pressed="${k === this.track}">${label}</button>`).join("")}</div>
      </div>
      <div class="video-viewport"><video muted playsinline loop preload="metadata" aria-label="Silent piano performance"></video><svg class="key-overlay" aria-hidden="true"></svg><span class="video-badge">Silent input</span></div>
      <div class="roll-section">
        <div class="roll-top"><span class="eyebrow">${this.training ? "Recorded notes and finger labels" : "Predicted notes"}</span><div class="roll-legend"><span><i class="dot"></i>Left hand</span><span><i class="dot right"></i>Right hand</span><span class="ref-legend" hidden><i class="dot ref"></i>Reference</span></div></div>
        <canvas class="roll" tabindex="0" role="img" aria-label="Interactive piano roll. Click a note to inspect it. Use left and right arrows to move through the performance."></canvas>
        <div class="roll-detail"><span class="note-inspect">Loading…</span><span class="roll-hint">Click a note to inspect it</span></div>
      </div>
      <div class="transport"><button class="play-button" aria-label="Play performance" disabled>${icons.play}</button><span class="time-label">0:00 / 0:20</span><input class="seek" type="range" min="0" max="20" step="0.01" value="0" aria-label="Playback position in seconds"><button class="sound-button" aria-pressed="false">${icons.muted}<span>Sound off</span></button></div>`;
    this.video = $("video", el);
    this.video.muted = true;
    this.video.volume = .8;
    this.viewport = $(".video-viewport", el);
    this.overlay = $(".key-overlay", el);
    this.canvas = $(".roll", el);
    this.ctx = this.canvas.getContext("2d");
    this.playBtn = $(".play-button", el);
    this.seek = $(".seek", el);
    this.readout = $(".note-inspect", el);
    this.soundBtn = $(".sound-button", el);
    this.bind();
    this.load(this.ids[0]);
    this.observer = new IntersectionObserver(([entry]) => {
      this.visible = entry.isIntersecting;
      if (this.visible && !this.userPaused && !document.hidden) this.play();
      else this.pause(false);
    }, { threshold: .15 });
    this.observer.observe(el);
    new ResizeObserver(() => { this.resize(); this.draw(); }).observe(this.canvas);
    this.lastPaint = 0;
    const frame = now => {
      if (this.visible && this.ready && now - this.lastPaint > 32) {
        this.draw();
        this.lastPaint = now;
      }
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  }
  bind() {
    $$(".studio-tabs button", this.el).forEach(btn => btn.addEventListener("click", () => this.load(btn.dataset.id)));
    this.playBtn.addEventListener("click", () => {
      if (this.video.paused) { this.userPaused = false; this.selected = null; this.play(); }
      else this.pause(true);
    });
    $(".focus-button", this.el).addEventListener("click", e => {
      this.focused = !this.focused;
      e.currentTarget.setAttribute("aria-pressed", String(this.focused));
      this.layoutVideo();
    });
    $(".fingers-button", this.el).addEventListener("click", e => {
      this.fingers = !this.fingers;
      e.currentTarget.setAttribute("aria-pressed", String(this.fingers));
      this.lastOverlay = null;
      this.draw();
    });
    $(".reference-toggle", this.el)?.addEventListener("click", e => {
      this.reference = !this.reference;
      e.currentTarget.setAttribute("aria-pressed", String(this.reference));
      $(".ref-legend", this.el).hidden = !this.reference;
      this.lastOverlay = null;
      this.draw();
    });
    this.seek.addEventListener("input", () => this.seekTo(Number(this.seek.value)));
    this.soundBtn.addEventListener("click", () => {
      if (this.sound) this.silence();
      else {
        claimAudio(this);
        this.sound = true;
        this.updateSound();
        this.video.muted = false;
        this.userPaused = false;
        this.play();
      }
    });
    $$(".audio-seg button", this.el).forEach(btn => btn.addEventListener("click", () => {
      if (btn.dataset.track === this.track) return;
      this.track = btn.dataset.track;
      $$(".audio-seg button", this.el).forEach(b => b.setAttribute("aria-pressed", String(b === btn)));
      this.switchMedia(this.video.currentTime, !this.video.paused);
    }));
    this.video.addEventListener("play", () => {
      this.playBtn.innerHTML = icons.pause;
      this.playBtn.setAttribute("aria-label", "Pause performance");
    });
    this.video.addEventListener("pause", () => {
      this.playBtn.innerHTML = icons.play;
      this.playBtn.setAttribute("aria-label", "Play performance");
      this.draw();
    });
    this.video.addEventListener("seeked", () => {
      this.draw();
    });
    this.video.addEventListener("error", () => { this.readout.textContent = "This clip could not load. Choose another performance or reload."; });
    this.canvas.addEventListener("click", e => {
      if (!this.ready) return;
      const r = this.canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      const hit = this.noteRects.find(n => x >= n.x - 3 && x <= n.x + n.w + 3 && y >= n.y - 4 && y <= n.y + n.h + 4);
      this.pause(true);
      if (hit) {
        this.seekTo(Math.max(0, hit.note.on + .04));
        this.selected = hit.note;
        this.draw();
      } else if (x > 34) this.seekTo(this.windowStart + (x - 34) / (this.width - 50) * this.windowDuration);
    });
    this.canvas.addEventListener("keydown", e => {
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault(); this.pause(true);
        this.seekTo(this.video.currentTime + (e.key === "ArrowRight" ? .25 : -.25));
      }
      if (e.key === " ") { e.preventDefault(); this.playBtn.click(); }
    });
  }
  async load(id) {
    const token = ++this.loadToken;
    this.ready = false;
    this.video.pause();
    this.selected = null;
    this.id = id;
    this.playBtn.disabled = true;
    this.readout.textContent = "Loading…";
    $$(".studio-tabs button", this.el).forEach(b => b.setAttribute("aria-pressed", String(b.dataset.id === id)));
    this.video.poster = `assets/${id}.jpg`;
    try {
      const data = await clipData(id);
      if (token !== this.loadToken) return;
      this.data = data;
      this.seek.max = data.duration;
      this.seek.value = 0;
      this.lastOverlay = null;
      const pitches = [...data.notes, ...data.reference].map(n => n.m);
      this.minPitch = Math.min(...pitches) - 2;
      this.maxPitch = Math.max(...pitches) + 2;
      this.layoutVideo();
      this.ready = true;
      this.switchMedia(0, this.visible && !this.userPaused && !document.hidden);
      this.playBtn.disabled = false;
      this.resize();
      this.draw();
    } catch (e) {
      if (token !== this.loadToken) return;
      this.readout.textContent = "The performance could not load. Choose a performance to retry.";
    }
  }
  layoutVideo() {
    if (!this.data) return;
    const [left, right] = this.focused ? this.data.crop : [0, 800];
    const w = right - left;
    this.viewport.style.aspectRatio = `${w} / 126`;
    this.video.style.width = `${800 / w * 100}%`;
    this.video.style.left = `${-left / w * 100}%`;
    this.overlay.setAttribute("viewBox", `${left} 0 ${w} 126`);
    this.lastOverlay = null;
    this.draw();
  }
  switchMedia(position, resume) {
    const path = `assets/${this.id}-${this.track}.mp4`;
    const version = this.mediaVersion = (this.mediaVersion || 0) + 1;
    this.video.pause();
    this.seek.disabled = true;
    this.video.onloadedmetadata = () => {
      if (version !== this.mediaVersion) return;
      this.video.currentTime = position;
      this.seek.disabled = false;
      if (resume && this.visible && !document.hidden) this.play();
      this.draw();
    };
    this.video.src = path;
    this.video.muted = !this.sound;
    this.video.load();
  }
  play() {
    if (!this.ready) return;
    this.video.play().catch(() => {
      this.playBtn.innerHTML = icons.play;
      this.playBtn.setAttribute("aria-label", "Play performance");
    });
  }
  pause(user = false) {
    if (user) this.userPaused = true;
    this.video.pause();
  }
  silence() {
    this.sound = false;
    this.video.muted = true;
    this.updateSound();
  }
  updateSound() {
    this.soundBtn.setAttribute("aria-pressed", String(this.sound));
    this.soundBtn.innerHTML = `${this.sound ? icons.sound : icons.muted}<span>Sound ${this.sound ? "on" : "off"}</span>`;
  }
  seekTo(t) {
    if (!this.ready) return;
    const pos = clamp(t, 0, this.data.duration - .04);
    this.selected = null;
    this.video.currentTime = pos;
    this.seek.value = pos;
    this.draw();
  }
  resize() {
    const r = this.canvas.getBoundingClientRect();
    this.width = r.width;
    this.height = r.height;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(r.width * dpr);
    this.canvas.height = Math.round(r.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  draw() {
    if (!this.ready || !this.width) return;
    const t = this.video.currentTime || 0, ctx = this.ctx, w = this.width, h = this.height;
    const left = 34, right = w - 16, top = 12, bottom = h - 24;
    this.windowDuration = mobile.matches ? 5 : 8;
    this.windowStart = clamp(t - this.windowDuration * .3, 0, Math.max(0, this.data.duration - this.windowDuration));
    const x = v => left + (v - this.windowStart) / this.windowDuration * (right - left);
    const row = (bottom - top) / (this.maxPitch - this.minPitch + 1);
    const y = m => top + (this.maxPitch - m) * row;
    ctx.clearRect(0, 0, w, h);
    ctx.font = "9px Arial";
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    for (let pitch = this.minPitch; pitch <= this.maxPitch; pitch++) {
      if (pitch % 12 === 0) {
        ctx.fillStyle = "#9fb6b8"; ctx.fillText(noteName(pitch), left - 8, y(pitch) + row / 2);
        ctx.strokeStyle = "#ffffff16"; ctx.beginPath(); ctx.moveTo(left, y(pitch) + row / 2); ctx.lineTo(right, y(pitch) + row / 2); ctx.stroke();
      }
    }
    ctx.textAlign = "center";
    for (let second = Math.ceil(this.windowStart); second <= this.windowStart + this.windowDuration; second++) {
      const sx = x(second);
      ctx.strokeStyle = "#ffffff0a"; ctx.beginPath(); ctx.moveTo(sx, top); ctx.lineTo(sx, bottom); ctx.stroke();
      ctx.fillStyle = "#93abad"; ctx.fillText(`${second}s`, sx, h - 9);
    }
    ctx.save();
    ctx.beginPath(); ctx.rect(left, top, right - left, bottom - top); ctx.clip();
    if (this.reference && !this.training) {
      this.data.reference.forEach(n => {
        if (n.off < this.windowStart || n.on > this.windowStart + this.windowDuration) return;
        ctx.strokeStyle = n.match ? "#e6eee78c" : "#e9e8db";
        ctx.lineWidth = 1;
        ctx.strokeRect(x(n.on), y(n.m) + .5, Math.max(2, x(n.off) - x(n.on)), Math.max(3, row - 1));
      });
    }
    this.noteRects = [];
    this.data.notes.forEach(n => {
      if (n.off < this.windowStart || n.on > this.windowStart + this.windowDuration) return;
      const nx = x(n.on), ny = y(n.m) + 1.5, nw = Math.max(3, x(n.off) - nx), nh = Math.max(3, row - 3);
      const active = n.on <= t && n.off > t;
      const wrong = this.reference && (n.match === false || n.refFinger && (n.refFinger !== n.f || n.refHand !== n.h));
      ctx.fillStyle = wrong ? "#d5a4ed" : n.h === 0 ? "#55c1bc" : n.h === 1 ? "#efb38b" : "#bbc9c4";
      ctx.globalAlpha = active || n === this.selected ? 1 : .66;
      ctx.beginPath(); ctx.roundRect(nx, ny, nw, nh, Math.min(2, nh / 2)); ctx.fill();
      if (active || n === this.selected) { ctx.strokeStyle = "#ffffffb3"; ctx.lineWidth = 1; ctx.stroke(); }
      ctx.globalAlpha = 1;
      this.noteRects.push({ x: nx, y: ny, w: nw, h: nh, note: n });
    });
    ctx.restore();
    const px = x(t);
    ctx.strokeStyle = "#eff9f1"; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(px, top - 3); ctx.lineTo(px, bottom + 1); ctx.stroke();
    ctx.fillStyle = "#eff9f1"; ctx.beginPath(); ctx.moveTo(px - 3, top - 4); ctx.lineTo(px + 3, top - 4); ctx.lineTo(px, top + 1); ctx.fill();
    this.seek.value = t;
    this.seek.setAttribute("aria-valuetext", `${t.toFixed(1)} of ${this.data.duration} seconds`);
    $(".time-label", this.el).textContent = `${time(t)} / ${time(this.data.duration)}`;
    const active = this.data.notes.filter(n => n.on <= t && n.off > t);
    this.drawOverlay(active);
    this.drawReadout(active);
  }
  drawOverlay(active) {
    const key = JSON.stringify([this.fingers, this.reference, active.map(n => [n.on, n.m])]);
    if (this.lastOverlay === key) return;
    this.lastOverlay = key;
    if (!this.fingers) { this.overlay.innerHTML = ""; return; }
    this.overlay.innerHTML = active.map(n => {
      const box = this.data.geometry[String(n.m)];
      if (!box || !n.f) return "";
      const black = [1, 3, 6, 8, 10].includes(n.m % 12);
      const color = this.reference && n.refFinger && (n.refFinger !== n.f || n.refHand !== n.h) ? "#d5a4ed" : n.h === 0 ? "#55c1bc" : "#efb38b";
      const center = (box[0] + box[1]) / 2;
      return `<g><rect x="${box[0]}" y="${black ? 2 : 58}" width="${box[1] - box[0]}" height="${black ? 50 : 42}" rx="1.5" fill="${color}" fill-opacity=".24" stroke="${color}" stroke-width="1.2"/><circle cx="${center}" cy="${black ? 47 : 108}" r="7" fill="${color}"/><text x="${center}" y="${black ? 47 : 108}" dy=".35em" text-anchor="middle" fill="#132b30" font-family="Arial,sans-serif" font-size="9" font-weight="bold">${n.f || "·"}</text></g>`;
    }).join("");
  }
  drawReadout(active) {
    if (this.selected) {
      const n = this.selected, hand = n.h === 0 ? "Left" : n.h === 1 ? "Right" : "Unlabelled";
      const ref = n.refFinger && this.reference ? ` · reference: ${n.refHand === 0 ? "L" : "R"}${n.refFinger}` : "";
      this.readout.innerHTML = `${noteName(n.m)} <span class="note-hand ${n.h === 1 ? "right" : ""}">${hand}${n.f ? ` ${n.f}` : ""}</span> · ${(n.off - n.on).toFixed(2)} s${ref}`;
    } else {
      this.readout.innerHTML = active.length ? active.slice(0, 5).map(n => `<span class="note-hand ${n.h === 1 ? "right" : ""}">${noteName(n.m)} · ${n.h === 0 ? "L" : n.h === 1 ? "R" : ""}${n.f || "unlabelled"}</span>`).join(" &nbsp; ") : "No key pressed.";
    }
  }
}
$$(".studio").forEach(el => studios.push(new Studio(el)));
document.addEventListener("visibilitychange", () => studios.forEach(s => {
  if (document.hidden) s.pause(false);
  else if (s.visible && !s.userPaused) s.play();
}));
reduced.addEventListener("change", e => { if (e.matches) studios.forEach(s => s.pause(true)); });

// A small, explicit schematic. The animation explains the architecture, not model inference.
const scene = $(".method-visual");
// Two octaves of the Moonlight clip at 2.6 s, strips on the measured key boxes, pressed keys highlighted.
clipData("hero").then(data => {
  const lo = 46, hi = 70, t = 2.6, pad = 3;
  const left = data.geometry[String(lo)][0] - pad, right = data.geometry[String(hi)][1] + pad, w = right - left;
  const stack = $(".frame-stack"), img = $("img", stack);
  stack.style.aspectRatio = `${w} / 100`;
  img.style.width = `${800 / w * 100}%`;
  img.style.left = `${-left / w * 100}%`;
  const active = data.notes.filter(n => n.on <= t && n.off > t && n.m >= lo && n.m <= hi);
  const pressed = new Set(active.map(n => n.m));
  const keys = [];
  for (let m = lo; m <= hi; m++) keys.push(m);
  const black = m => [1, 3, 6, 8, 10].includes(m % 12);
  $(".key-strips").innerHTML = keys.map(m => {
    const [a, b] = data.geometry[String(m)];
    return `<i class="${black(m) ? "black" : ""}${pressed.has(m) ? " on" : ""}" style="left:${(a - left) / w * 100}%;width:${(b - a) / w * 100}%"></i>`;
  }).join("");
  const grid = $(".token-grid");
  grid.style.setProperty("--n", keys.length);
  grid.innerHTML = Array.from({ length: 3 }, () => keys.map((m, i) => `<i class="${pressed.has(m) ? "on" : ""}" style="--i:${i}"></i>`).join("")).join("");
  const shown = active.filter(n => n.h === 1).sort((a, b) => b.m - a.m)[0] || active[0];
  if (shown) {
    $("#method-note").textContent = noteName(shown.m);
    $("#method-finger").textContent = `${shown.h === 0 ? "L" : "R"} · ${shown.f}`;
  }
}).catch(() => {});
const methodText = [
  ["One token for every key", "Each rectified frame is cut into strips aligned with the piano keys. Every strip becomes one token."],
  ["Context across keys and time", "Cross-key blocks attend to neighboring keys within a frame; temporal blocks follow each key over successive frames."],
  ["Two heads, the same features", "One head predicts onset, hold, offset and velocity for every key; the other predicts the finger pressing it."]
];
let stage = 0, methodPaused = reduced.matches, methodVisible = false;
function setStage(i) {
  stage = i; scene.dataset.stage = String(i);
  $$(".method-step").forEach((b, j) => { b.classList.toggle("active", i === j); b.setAttribute("aria-pressed", String(i === j)); });
  $("#method-label").textContent = methodText[i][0];
  $("#method-description").textContent = methodText[i][1];
}
function updateMethodMotion() {
  scene.classList.toggle("paused", methodPaused || !methodVisible);
  $("#method-motion").textContent = methodPaused ? "Play animation" : "Pause animation";
  $("#method-motion").setAttribute("aria-pressed", String(methodPaused));
}
$$(".method-step").forEach(b => b.addEventListener("click", () => { methodPaused = true; setStage(Number(b.dataset.step)); updateMethodMotion(); }));
$("#method-motion").addEventListener("click", () => { methodPaused = !methodPaused; updateMethodMotion(); });
new IntersectionObserver(([e]) => { methodVisible = e.isIntersecting; updateMethodMotion(); }, { threshold: .25 }).observe(scene);
setInterval(() => { if (methodVisible && !methodPaused && !document.hidden) setStage((stage + 1) % 3); }, 6000);
updateMethodMotion();

reduced.addEventListener("change", e => { if (e.matches) { methodPaused = true; updateMethodMotion(); } });
