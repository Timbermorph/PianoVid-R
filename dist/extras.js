"use strict";
// Reader tools and result figures around the interactive demos: theme, section links, take-away tiles
// with counted numbers, result charts with one control each, BibTeX copy. Every number on this page
// comes from the tables of paper/icassp2027/main.tex; nothing is computed in the browser.
(() => {
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const nf = (v, d = 0) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });

  // ---------- theme: system setting first, a choice is remembered (applied before paint in <head>)
  const root = document.documentElement, sys = matchMedia("(prefers-color-scheme: dark)");
  const themeBtn = $("#theme-btn");
  const theme = () => root.dataset.theme || (sys.matches ? "dark" : "light");
  const themeLabel = () => {
    const next = theme() === "dark" ? "light" : "dark";
    themeBtn.setAttribute("aria-label", `Switch to ${next} mode`);
    themeBtn.title = `Switch to ${next} mode`;
    $('meta[name="theme-color"]').content = theme() === "dark" ? "#141b1c" : "#f8f9f6";
  };
  themeBtn.addEventListener("click", () => {
    root.dataset.theme = theme() === "dark" ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch (e) { /* private window */ }
    themeLabel();
  });
  sys.addEventListener("change", themeLabel);
  themeLabel();

  // ---------- small-screen menu
  const menuBtn = $("#menu-btn"), nav = $(".topbar nav");
  menuBtn.addEventListener("click", () => {
    const open = nav.classList.toggle("open");
    menuBtn.setAttribute("aria-expanded", String(open));
  });
  nav.addEventListener("click", e => { if (e.target.tagName === "A") { nav.classList.remove("open"); menuBtn.setAttribute("aria-expanded", "false"); } });

  // ---------- links that wait for a public preprint say so instead of doing nothing
  $$('a[aria-disabled="true"]').forEach(a => {
    let t;
    a.addEventListener("click", e => {
      e.preventDefault();
      a.classList.add("soon-show");
      clearTimeout(t);
      t = setTimeout(() => a.classList.remove("soon-show"), 1600);
    });
  });

  // ---------- clipboard with a fallback for plain-http previews
  async function copyText(text) {
    try { await navigator.clipboard.writeText(text); }
    catch (e) {
      const ta = document.createElement("textarea");
      ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
      document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove();
    }
  }
  function flash(btn, text, done = "Copied") {
    const label = btn.querySelector("span") || btn, old = text;
    label.textContent = done;
    btn.classList.add("done");
    clearTimeout(btn._t);
    btn._t = setTimeout(() => { label.textContent = old; btn.classList.remove("done"); }, 2200);
  }

  // every chapter heading gets a link that copies its address
  $$("main section[id] .section-heading h2, main section[id] .transfer-grid h2").forEach(h2 => {
    const id = h2.closest("section[id]").id;
    const b = document.createElement("button");
    b.type = "button"; b.className = "h-link";
    b.setAttribute("aria-label", "Copy a link to this section");
    b.title = "Copy link";
    b.innerHTML = '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true"><path d="M8.5 11.5a3.5 3.5 0 0 0 5 0l2.5-2.5a3.5 3.5 0 0 0-5-5L9.8 5.2"/><path d="M11.5 8.5a3.5 3.5 0 0 0-5 0L4 11a3.5 3.5 0 0 0 5 5l1.2-1.2"/></svg><span class="h-link-tip">Copy link</span>';
    b.addEventListener("click", async () => {
      await copyText(`${location.origin}${location.pathname}#${id}`);
      history.replaceState(null, "", `#${id}`);
      flash(b, "Copy link");
    });
    h2.appendChild(b);
  });

  // BibTeX: its own button, and the top-bar link copies on the way down
  const bib = $("#bib"), bibBtn = $("#bib-copy");
  const copyBib = () => copyText(bib.innerText.trim());
  bibBtn.addEventListener("click", async () => { await copyBib(); flash(bibBtn, "Copy"); });
  $$('a[href="#bibtex"]').forEach(a => a.addEventListener("click", async () => { await copyBib(); flash(a, a.textContent); }));

  // ---------- reveal on scroll (sections only, never the video studios)
  const io = new IntersectionObserver(entries => entries.forEach(e => {
    if (e.isIntersecting) { e.target.classList.add("on"); io.unobserve(e.target); }
  }), { threshold: .12, rootMargin: "0px 0px -6% 0px" });
  $$(".rv").forEach(el => (reduced ? el.classList.add("on") : io.observe(el)));

  // ---------- numbers that count up once, when their tile scrolls in
  const ease = k => 1 - Math.pow(1 - k, 4);
  function countUp(el, T = 1500) {
    const to = +el.dataset.to, d = +(el.dataset.dec || 0);
    el.style.minWidth = `${el.getBoundingClientRect().width}px`;
    const t0 = performance.now();
    const step = now => {
      const k = Math.min(1, (now - t0) / T);
      el.textContent = nf(to * ease(k), d);
      if (k < 1) requestAnimationFrame(step);
    };
    el.textContent = nf(0, d);
    requestAnimationFrame(step);
  }
  const tiles = $("#takeaways");
  if (tiles && !reduced) new IntersectionObserver(([e], o) => {
    if (!e.isIntersecting) return;
    o.disconnect();
    setTimeout(() => $$("[data-to]", tiles).forEach(countUp), 120);
  }, { threshold: .4 }).observe(tiles);

  // ---------- the numbers, as printed in the paper's tables
  const D = {
    // Table 1: piano performance datasets
    datasets: [["PianoVid-R", 39.6, 80, 814554, true], ["PianoMotion10M", 116, 14, 2771228, false], ["R3", 31, 2, 990213, false], ["PianoVAM", 21, 10, 527302, true], ["SKY-Piano", 11, 19, 226500, true], ["PianoYT", 20.7, 1, 411235, false]],
    // Table 2: joint transcription and fingering on the PianoVid-R test set
    metrics: ["Frame", "On50", "On100", "+Off50", "+Off100", "+Vel50", "+Vel100", "Finger acc.", "Hand acc.", "+Finger50", "+Hand50"],
    metricText: {
      "Frame": ["Frame F1", "Which keys are down in each video frame."],
      "On50": ["Onset F1, 50 ms", "A note counts when its pitch matches and its onset lies within 50 ms of the recorded one."],
      "On100": ["Onset F1, 100 ms", "The same with a 100 ms onset tolerance, the usual setting for video transcription."],
      "+Off50": ["Onset and offset F1, 50 ms", "Onset within 50 ms, and the note also has to end at the right time."],
      "+Off100": ["Onset and offset F1, 100 ms", "Onset and offset, with 100 ms tolerance."],
      "+Vel50": ["Onset and velocity F1, 50 ms", "Onset within 50 ms, and the predicted MIDI velocity has to match as well."],
      "+Vel100": ["Onset and velocity F1, 100 ms", "Onset and velocity, with 100 ms tolerance."],
      "Finger acc.": ["Finger accuracy", "The share of labeled reference onsets whose finger is predicted correctly, out of five."],
      "Hand acc.": ["Hand accuracy", "The share of labeled reference onsets assigned to the correct hand."],
      "+Finger50": ["Joint note and finger F1", "Onset within 50 ms, and the finger pressing the key has to be right too."],
      "+Hand50": ["Joint note and hand F1", "Onset within 50 ms, and the hand has to be right too."]
    },
    main: [
      ["S2S", "Koepke et al., 2020", [77.5, 70.3, 83.2, 52.4, 73.0, null, null, null, null, null, null]],
      ["V2R", "Su et al., 2020", [76.6, 59.3, 78.6, 43.4, 68.2, null, null, null, null, null, null]],
      ["PPAN", "Zivanovic et al., 2025", [80.4, 68.4, 83.8, 54.4, 75.3, null, null, null, null, null, null]],
      ["V2N", "Kim et al., 2026", [82.6, 78.4, 92.1, 75.0, 90.4, 51.9, 58.9, null, null, null, null]],
      ["Lee et al.", "2019", [52.6, 26.3, 59.8, 13.0, 51.2, null, null, 47.4, 79.8, 12.1, 21.5]],
      ["PianoLite", "ours", [86.3, 92.6, 94.6, 88.1, 92.9, 60.4, 60.6, 80.9, 95.8, 74.3, 88.7]]
    ],
    // Table 3: pretrained on PianoVid-R, tested on unseen pianos; values are Frame, On50, On100
    transfer: {
      vam: { name: "PianoVAM", stops: [["Zero-shot", "no adaptation data", { V2N: [0.4, 0.1, 0.3], PianoLite: [54.3, 24.7, 69.9] }], ["5 min", "five minutes of PianoVAM", { V2N: [15.5, 14.9, 17.1], PianoLite: [71.4, 75.9, 79.0] }], ["5.7 h", "the PianoVAM training set", { V2N: [75.8, 75.1, 82.6], PianoLite: [82.7, 87.8, 90.8] }]] },
      r3: { name: "R3s", stops: [["Zero-shot", "no adaptation data", { V2N: [2.1, 0.3, 1.4], PianoLite: [39.5, 9.6, 58.0] }]] }
    },
    // Table 4: ablations, transcription F1 for On50, +Off50, +Vel50
    ablation: [
      ["Key alignment", [["Grid patches, global pooling", 64.7, 59.3, 38.8], ["Grid patches, learned key map", 85.8, 78.4, 53.6], ["Key-aligned token, without 3 bands", 90.7, 83.6, 59.4]]],
      ["Cross-key blocks", [["No cross-key blocks", 88.5, 82.7, 56.2], ["Global attention", 92.3, 87.7, 60.0], ["Cross-key convolution", 91.5, 87.7, 60.1]]],
      ["Temporal blocks", [["No temporal blocks", 91.0, 85.2, 57.1], ["All after the cross-key blocks", 90.3, 84.1, 59.0], ["Temporal attention", 90.9, 86.9, 59.4]]],
      ["Full model", [["Cross-key conv. + temporal attention", 91.4, 87.4, 60.5], ["Transcription head only", 92.6, 88.1, 60.5], ["PianoLite, joint heads", 92.6, 88.1, 60.4]]]
    ]
  };

  // ---------- one bar list, reused by the tiles and the result figures.
  // rows: [{label, sub, value, ours, group}], values on a 0..max scale; a null value is "not reported".
  function barList(host, rows, { max = 100, dec = 1, unit = "" } = {}) {
    host.innerHTML = "";
    host.classList.add("bars");
    const items = rows.map(r => {
      if (r.group) { const g = document.createElement("div"); g.className = "bar-group"; g.textContent = r.group; host.appendChild(g); return null; }
      const row = document.createElement("div");
      row.className = `bar-row${r.ours ? " ours" : ""}`;
      row.tabIndex = 0;
      row.innerHTML = `<span class="bar-label">${r.label}${r.sub ? `<small>${r.sub}</small>` : ""}</span><span class="bar-track"><i></i></span><span class="bar-val"></span>`;
      host.appendChild(row);
      return { row, fill: $("i", row), val: $(".bar-val", row) };
    });
    const set = values => {
      let k = 0;
      rows.forEach(r => {
        if (r.group) return;
        const it = items[rows.indexOf(r)], v = values[k++];
        if (v == null) { it.fill.style.width = "0"; it.val.textContent = "not reported"; it.val.classList.add("na"); it.row.title = `${r.label}: not reported`; }
        else { it.fill.style.width = `${Math.max(0, v) / max * 100}%`; it.val.textContent = nf(v, dec) + unit; it.val.classList.remove("na"); it.row.title = `${r.label}: ${nf(v, dec)}${unit}`; }
      });
    };
    set(rows.filter(r => !r.group).map(r => r.value));
    return set;
  }

  // ---------- take-away tiles: each number with the comparison behind it
  const fig = sel => $(`.tk-fig[data-fig="${sel}"]`);
  if (fig("pianists")) barList(fig("pianists"), D.datasets.map(d => ({ label: d[0], value: d[2], ours: d[0] === "PianoVid-R" })).sort((a, b) => b.value - a.value), { max: 80, dec: 0 });
  if (fig("on50")) {
    const i = D.metrics.indexOf("On50");
    barList(fig("on50"), D.main.filter(m => m[0] !== "Lee et al.").map(m => ({ label: m[0], value: m[2][i], ours: m[1] === "ours" })).sort((a, b) => b.value - a.value), { max: 100 });
  }
  if (fig("finger")) {
    const f = D.metrics.indexOf("Finger acc."), h = D.metrics.indexOf("Hand acc.");
    const ours = D.main[5][2], lee = D.main[4][2];
    barList(fig("finger"), [
      { label: "Finger", sub: "PianoLite", value: ours[f], ours: true }, { label: "Finger", sub: "Lee et al.", value: lee[f] },
      { label: "Hand", sub: "PianoLite", value: ours[h], ours: true }, { label: "Hand", sub: "Lee et al.", value: lee[h] }
    ], { max: 100, unit: "%" });
  }

  // ---------- figure 1: every model on every metric of the main table; one row of metric toggles
  const cmp = $("#cmp-bars");
  if (cmp) {
    const order = ["PianoLite", "V2N", "PPAN", "S2S", "V2R", "Lee et al."];
    const rows = order.map(n => { const m = D.main.find(x => x[0] === n); return { label: m[0], sub: m[1] === "ours" ? "" : m[1], value: 0, ours: m[1] === "ours" }; });
    const set = barList(cmp, rows, { max: 100 });
    const toggle = $("#cmp-toggle"), title = $("#cmp-title"), text = $("#cmp-text"), gap = $("#cmp-gap");
    toggle.innerHTML = D.metrics.map((m, i) => `<button type="button" data-k="${i}" aria-pressed="${m === "On50"}"${i === 7 ? ' class="first-of-group"' : ""}>${m}</button>`).join("");
    function pick(i) {
      $$("button", toggle).forEach(b => b.setAttribute("aria-pressed", String(+b.dataset.k === i)));
      const vals = order.map(n => D.main.find(x => x[0] === n)[2][i]);
      set(vals);
      const [name, desc] = D.metricText[D.metrics[i]];
      title.textContent = name;
      text.textContent = desc;
      const others = vals.slice(1).filter(v => v != null);
      const best = Math.max(...others), who = order.slice(1)[vals.slice(1).indexOf(best)];
      gap.textContent = others.length ? `PianoLite ${nf(vals[0], 1)} · best prior model ${who} ${nf(best, 1)} · +${nf(vals[0] - best, 1)}` : "";
      cmp.classList.toggle("pct", i === 7 || i === 8);
    }
    toggle.addEventListener("click", e => { const b = e.target.closest("button"); if (b) pick(+b.dataset.k); });
    pick(D.metrics.indexOf("On50"));
  }

  // ---------- figure 2: an unseen piano, and how much of it the model has seen
  const tr = $("#tr-bars");
  if (tr) {
    const rows = [];
    ["Frame", "On50", "On100"].forEach(m => { rows.push({ group: m }); rows.push({ label: "PianoLite", value: 0, ours: true }); rows.push({ label: "V2N", value: 0 }); });
    const set = barList(tr, rows, { max: 100 });
    const range = $("#tr-range"), out = $("#tr-out"), text = $("#tr-text"), setBtns = $$("#tr-set button"), ticks = $("#tr-ticks");
    let test = "vam";
    function render() {
      const stops = D.transfer[test].stops, i = Math.min(+range.value, stops.length - 1), [label, what, v] = stops[i];
      range.max = stops.length - 1; range.value = i; range.disabled = stops.length === 1;
      ticks.innerHTML = stops.map((s, j) => `<button type="button" aria-pressed="${j === i}" data-i="${j}">${s[0]}</button>`).join("");
      set(["Frame", "On50", "On100"].flatMap((_, k) => [v.PianoLite[k], v.V2N[k]]));
      out.textContent = `${D.transfer[test].name} · ${label}`;
      text.textContent = i === 0
        ? `Trained on PianoVid-R only and applied to ${D.transfer[test].name}, a different piano, room and camera. V2N does not transfer; PianoLite finds ${nf(v.PianoLite[2], 1)} of the onsets within 100 ms.`
        : `After adapting on ${what}, PianoLite reaches ${nf(v.PianoLite[1], 1)} On50 F1, against ${nf(v.V2N[1], 1)} for V2N with the same data.`;
    }
    range.addEventListener("input", render);
    ticks.addEventListener("click", e => { const b = e.target.closest("button"); if (b) { range.value = b.dataset.i; render(); } });
    setBtns.forEach(b => b.addEventListener("click", () => { test = b.dataset.set; setBtns.forEach(x => x.setAttribute("aria-pressed", String(x === b))); range.value = 0; render(); }));
    render();
  }

  // ---------- figure 3: what the architecture needs
  const ab = $("#ab-bars");
  if (ab) {
    const rows = [];
    D.ablation.forEach(([g, vs]) => { rows.push({ group: g }); vs.forEach(v => rows.push({ label: v[0], value: 0, ours: v[0].startsWith("PianoLite") })); });
    const set = barList(ab, rows, { max: 100 });
    const toggle = $("#ab-toggle"), text = $("#ab-text");
    const notes = ["Onset F1 within 50 ms.", "Onset and offset F1 within 50 ms.", "Onset and velocity F1 within 50 ms."];
    function pick(k) {
      $$("button", toggle).forEach(b => b.setAttribute("aria-pressed", String(+b.dataset.k === k)));
      set(D.ablation.flatMap(([, vs]) => vs.map(v => v[1 + k])));
      text.textContent = notes[k];
    }
    toggle.addEventListener("click", e => { const b = e.target.closest("button"); if (b) pick(+b.dataset.k); });
    pick(0);
  }
})();
