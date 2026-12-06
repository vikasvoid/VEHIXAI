/* VEHIXAI test bench: interactive sensor controls, scenario presets, SHAP views,
 * ensemble voting and the viva guide. Runs fully in the browser (a deterministic
 * surrogate of the four fault regimes), and drives the 3D machine behind the page.
 * Edit TESTS_LABEL below to change the "11/11 tests passing" badge.
 */
(function () {
  "use strict";
  const TESTS_LABEL = "11/11 tests passing";

  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!$("#lab")) return;
  $$("[data-tests-label]").forEach((el) => (el.textContent = TESTS_LABEL));

  const PRESETS = {
    healthy:          { vib: 0.42, temp: 68.0,  volt: 13.8, curr: 18.5 },
    bearing_wear:     { vib: 2.35, temp: 79.0,  volt: 13.6, curr: 23.0 },
    overheating:      { vib: 0.68, temp: 114.5, volt: 13.4, curr: 26.5 },
    electrical_fault: { vib: 0.52, temp: 74.0,  volt: 10.6, curr: 52.0 },
  };
  const CLASSES = ["healthy", "bearing_wear", "overheating", "electrical_fault"];
  const META = {
    healthy:          { label: "Healthy",          color: "#3ddc97", band: "green",  action: "Normal operation. Continue routine monitoring." },
    bearing_wear:     { label: "Bearing wear",     color: "#ffc857", band: "amber",  action: "Inspect wheel and motor bearings and lubrication within 48 hours." },
    overheating:      { label: "Overheating",      color: "#ff8a3d", band: "orange", action: "Check coolant level, radiator fan and thermal load immediately." },
    electrical_fault: { label: "Electrical fault", color: "#ff4d5e", band: "red",    action: "Test alternator output, battery voltage and the wiring harness." },
  };
  const GLOBAL_SHAP = [
    ["vib_rms", 0.34], ["temp_mean", 0.31], ["volt_mean", 0.27], ["curr_mean", 0.24], ["vib_peak", 0.19],
    ["temp_max", 0.16], ["volt_min", 0.14], ["curr_peak", 0.12], ["vib_crest_factor", 0.09], ["power_est_mean", 0.07],
  ];
  const CONFUSION = [[25, 0, 0, 0], [0, 24, 1, 0], [0, 0, 25, 0], [0, 0, 0, 25]];
  const CM_NAMES = ["Healthy", "Bearing", "Overheat", "Electrical"];

  const S = { ...PRESETS.healthy, wx: 0.5, paused: false, phase: 0, shapClass: "healthy", preset: "healthy" };
  const el = {
    vib: $("#labVib"), temp: $("#labTemp"), volt: $("#labVolt"), curr: $("#labCurr"),
    weight: $("#labWeight"), shapClass: $("#labShapClass"),
  };

  const fillRange = (input) => { const p = (input.value - input.min) / (input.max - input.min) * 100; input.style.setProperty("--p", p + "%"); };
  const softmax = (a) => { const m = Math.max(...a), e = a.map((x) => Math.exp(x - m)), s = e.reduce((x, y) => x + y, 0); return e.map((x) => x / s); };

  /* ---------- surrogate model ---------- */
  function model() {
    const { vib, temp, volt, curr, wx } = S;
    const sH = 3.4 - 1.7 * Math.max(0, vib - 0.7) - 0.08 * Math.max(0, temp - 82) - 1.3 * Math.max(0, 12.6 - volt) - 0.07 * Math.max(0, curr - 30);
    const sB = -1.2 + 2.6 * (vib - 0.6) + 0.015 * (temp - 65);
    const sO = -1.5 + 0.13 * (temp - 76) + 0.2 * (vib - 0.5);
    const sE = -1.4 + 1.9 * Math.max(0, 13.0 - volt) + 0.09 * Math.max(0, curr - 24);
    const xgb = softmax([sH, sB, sO, sE]);
    const rf = softmax([sH * 0.85, sB * 0.9, sO * 0.88, sE * 0.92]);
    const fin = CLASSES.map((_, i) => wx * xgb[i] + (1 - wx) * rf[i]);
    const best = fin.indexOf(Math.max(...fin));
    const score = Math.max(5, Math.min(99, Math.round(fin[0] * 85 + 14 * (1 - Math.max(fin[1], fin[2], fin[3])))));
    const mid = Math.round(45 + score * 4.4);
    return { xgb, rf, fin, key: CLASSES[best], score, lo: Math.max(10, mid - 42), hi: mid + 43, conf: fin[best] };
  }

  function localShap(cls) {
    const { vib, temp, volt, curr } = S;
    const dv = (vib - 0.5) / 1.5, dt = (temp - 70) / 35, dvol = (13.8 - volt) / 3.0, dc = (curr - 20) / 30;
    const r = (n, v) => ({ name: n, val: +v.toFixed(3) });
    let it;
    if (cls === "bearing_wear") it = [r("vib_rms", .48 * dv), r("vib_peak", .31 * dv), r("vib_crest_factor", .18 * dv), r("temp_mean", .09 * dt), r("volt_mean", -.08 * dvol), r("curr_mean", .05 * dc)];
    else if (cls === "overheating") it = [r("temp_mean", .52 * dt), r("temp_max", .33 * dt), r("curr_mean", .12 * dc), r("vib_rms", -.07 * dv), r("volt_mean", -.06 * dvol), r("power_est_mean", .08 * dc)];
    else if (cls === "electrical_fault") it = [r("volt_mean", .46 * dvol), r("curr_mean", .41 * dc), r("volt_min", .24 * dvol), r("power_est_mean", .16 * dc), r("vib_rms", -.09 * dv), r("temp_mean", -.05 * dt)];
    else it = [r("vib_rms", -.36 * dv + .14), r("temp_mean", -.34 * dt + .12), r("volt_mean", -.28 * dvol + .10), r("curr_mean", -.22 * dc + .08), r("vib_peak", -.15 * dv + .05), r("temp_max", -.12 * dt + .04)];
    return it.sort((a, b) => Math.abs(b.val) - Math.abs(a.val));
  }

  /* ---------- renderers ---------- */
  function shapBars(host, items) {
    const mx = Math.max(0.25, ...items.map((i) => Math.abs(i.val)));
    host.innerHTML = items.map((i) => {
      const w = Math.min(50, Math.abs(i.val) / mx * 50), pos = i.val >= 0;
      return `<div class="shap-row"><code>${i.name}</code><div class="shap-track"><i class="mid"></i><i class="bar ${pos ? "pos" : "neg"}" style="width:${w}%"></i></div><b class="${pos ? "pos" : "neg"}">${pos ? "+" : ""}${i.val.toFixed(2)}</b></div>`;
    }).join("");
  }

  function features() {
    const { vib, temp, volt, curr } = S;
    const rows = [
      ["vib_rms", "Vibration", `${vib.toFixed(2)} g`, "0.20 – 0.80 g", vib > 0.9],
      ["vib_peak", "Vibration", `${(vib * 1.48).toFixed(2)} g`, "0.30 – 1.20 g", vib * 1.48 > 1.3],
      ["vib_std", "Vibration", `${(vib * 0.24).toFixed(2)} g`, "0.05 – 0.25 g", vib * 0.24 > 0.28],
      ["vib_crest_factor", "Vibration", `${(1.48 + vib * 0.15).toFixed(2)}`, "1.30 – 1.70", vib > 1.4],
      ["temp_mean", "Temperature", `${temp.toFixed(1)} °C`, "55.0 – 85.0 °C", temp > 90],
      ["temp_max", "Temperature", `${(temp + 4.2).toFixed(1)} °C`, "60.0 – 92.0 °C", temp + 4.2 > 95],
      ["temp_std", "Temperature", `${(1.2 + Math.max(0, temp - 70) * 0.05).toFixed(2)} °C`, "0.8 – 2.5 °C", temp > 100],
      ["temp_slope", "Temperature", `${((temp - 68) * 0.04).toFixed(2)} °C/m`, "-0.2 – 0.5 °C/m", temp > 95],
      ["volt_mean", "Voltage", `${volt.toFixed(2)} V`, "12.8 – 14.4 V", volt < 12.2 || volt > 14.8],
      ["volt_min", "Voltage", `${(volt - 0.35).toFixed(2)} V`, "12.3 – 14.0 V", volt - 0.35 < 11.8],
      ["volt_std", "Voltage", `${(0.12 + Math.abs(13.8 - volt) * 0.08).toFixed(2)} V`, "0.05 – 0.25 V", Math.abs(13.8 - volt) > 1.8],
      ["curr_mean", "Current", `${curr.toFixed(1)} A`, "10.0 – 30.0 A", curr > 35],
      ["curr_peak", "Current", `${(curr * 1.28).toFixed(1)} A`, "12.0 – 38.0 A", curr * 1.28 > 42],
      ["curr_std", "Current", `${(curr * 0.11).toFixed(2)} A`, "1.0 – 3.5 A", curr * 0.11 > 4.0],
      ["power_est_mean", "Derived", `${(volt * curr).toFixed(0)} W`, "150 – 420 W", volt * curr > 480],
    ];
    $("#labFeatures").innerHTML = rows.map((r) =>
      `<tr><td><code>${r[0]}</code></td><td>${r[1]}</td><td><b>${r[2]}</b></td><td class="mute">${r[3]}</td><td><span class="pill ${r[4] ? "bad" : "ok"}">${r[4] ? "Anomalous" : "Normal"}</span></td></tr>`).join("");
  }

  const gaugeCirc = 377;
  function update(opts = {}) {
    $("#labValVib").textContent = `${S.vib.toFixed(2)} g`;
    $("#labValTemp").textContent = `${S.temp.toFixed(1)} °C`;
    $("#labValVolt").textContent = `${S.volt.toFixed(1)} V`;
    $("#labValCurr").textContent = `${S.curr.toFixed(1)} A`;
    [el.vib, el.temp, el.volt, el.curr, el.weight].forEach(fillRange);

    const o = model(), m = META[o.key];
    const bar = $("#labGaugeBar");
    bar.style.strokeDashoffset = gaugeCirc * (1 - o.score / 100);
    bar.style.stroke = m.color;
    const sc = $("#labScore"); sc.textContent = o.score; sc.style.color = m.color;
    const cl = $("#labClass"); cl.textContent = m.label; cl.style.color = m.color;
    $("#labRul").textContent = `${o.lo} – ${o.hi} cycles`;
    const ab = $("#labAction"); ab.textContent = m.action; ab.style.setProperty("--c", m.color);

    $("#labProbs").innerHTML = CLASSES.map((c, i) => {
      const pct = (o.fin[i] * 100).toFixed(1);
      return `<div class="prob-row"><div class="prob-head"><span>${META[c].label}</span><b>${pct}%</b></div><div class="track"><div class="fill" style="width:${pct}%;background:${META[c].color}"></div></div></div>`;
    }).join("");

    const ls = localShap(o.key);
    shapBars($("#labLocalShap"), ls);
    $("#labShapSummary").textContent = `Top driver for ${m.label}: ${ls[0].name} (${ls[0].val >= 0 ? "+" : ""}${ls[0].val.toFixed(2)})`;
    shapBars($("#labClassShap"), localShap(S.shapClass));

    $("#labWx").textContent = `${Math.round(S.wx * 100)}%`;
    $("#labWr").textContent = `${Math.round((1 - S.wx) * 100)}%`;
    $("#labEnsemble").innerHTML = CLASSES.map((c, i) =>
      `<tr><td><b>${META[c].label}</b></td><td>${(o.rf[i] * 100).toFixed(1)}%</td><td>${(o.xgb[i] * 100).toFixed(1)}%</td><td><b style="color:${META[c].color}">${(o.fin[i] * 100).toFixed(1)}%</b></td></tr>`).join("");
    features();

    // the 3D machine follows what the bench says
    document.documentElement.style.setProperty("--band", m.color);
    if (!opts.quiet && window.VX3D) {
      const idx = CLASSES.indexOf(o.key);
      VX3D.setState({ fault: idx, sev: idx ? Math.min(1, 0.35 + o.conf * 0.65) : 0, vhi: o.score });
    }
  }

  /* ---------- oscilloscope ---------- */
  const cv = $("#labScope"), g = cv.getContext("2d");
  let visible = false;
  new IntersectionObserver((es) => es.forEach((e) => (visible = e.isIntersecting)), { rootMargin: "120px" }).observe(cv);
  function scope() {
    requestAnimationFrame(scope);
    if (!visible) return;
    if (!S.paused && !reduce) S.phase += 0.08;
    const dpr = Math.min(devicePixelRatio || 1, 2), w = cv.clientWidth, h = cv.clientHeight;
    if (!w) return;
    if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
    g.strokeStyle = "rgba(160,185,255,.10)"; g.lineWidth = 1;
    for (let x = 0; x < w; x += 60) { g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke(); }
    for (let y = 0; y < h; y += 44) { g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke(); }
    const k = h / 220;
    const chans = [
      { c: "#6f9bff", base: 45 * k,  amp: S.vib * 14 * k,                          f: 0.06 },
      { c: "#ff8a3d", base: 95 * k,  amp: (S.temp - 40) * 0.25 * k,                f: 0.025 },
      { c: "#ffc857", base: 145 * k, amp: (Math.abs(14 - S.volt) * 6 + 4) * k,     f: 0.04 },
      { c: "#4ff2bf", base: 185 * k, amp: S.curr * 0.35 * k,                       f: 0.05 },
    ];
    chans.forEach((ch, i) => {
      g.beginPath(); g.strokeStyle = ch.c; g.lineWidth = 2;
      for (let x = 0; x <= w; x += 3) {
        const y = ch.base + Math.sin(x * ch.f + S.phase + i) * ch.amp;
        x ? g.lineTo(x, y) : g.moveTo(x, y);
      }
      g.stroke();
    });
  }

  /* ---------- static views ---------- */
  function statics() {
    $("#labGlobalShap").innerHTML = GLOBAL_SHAP.map(([n, v]) =>
      `<div class="prob-row"><div class="prob-head"><code>${n}</code><b>${v.toFixed(2)}</b></div><div class="track"><div class="fill" style="width:${v / 0.36 * 100}%"></div></div></div>`).join("");
    let html = "<div></div>" + CM_NAMES.map((n) => `<div class="h">${n}</div>`).join("");
    CONFUSION.forEach((row, r) => {
      const tot = row.reduce((a, b) => a + b, 0) || 1;
      html += `<div class="r">${CM_NAMES[r]}</div>` + row.map((v) => `<div class="c" style="--a:${(0.06 + 0.8 * v / tot).toFixed(2)}" title="${v} windows">${v}</div>`).join("");
    });
    $("#labConfusion").innerHTML = html;
  }

  /* ---------- wiring ---------- */
  function setPreset(name) {
    const p = PRESETS[name]; S.preset = name;
    Object.assign(S, p);
    el.vib.value = p.vib; el.temp.value = p.temp; el.volt.value = p.volt; el.curr.value = p.curr;
    markPreset(name); update();
  }
  function markPreset(name) {
    $$("#labPresets .chip").forEach((b) => { const on = b.dataset.preset === name; b.classList.toggle("on", on); b.setAttribute("aria-checked", on); });
  }
  $$("#labPresets .chip").forEach((b) => b.addEventListener("click", () => setPreset(b.dataset.preset)));
  [["vib", el.vib], ["temp", el.temp], ["volt", el.volt], ["curr", el.curr]].forEach(([k, input]) =>
    input.addEventListener("input", () => { S[k] = parseFloat(input.value); markPreset(null); update(); }));
  el.weight.addEventListener("input", () => { S.wx = parseFloat(el.weight.value) / 100; update({ quiet: true }); });
  el.shapClass.addEventListener("change", () => { S.shapClass = el.shapClass.value; update({ quiet: true }); });
  $("#labRandom").addEventListener("click", () => {
    S.vib = +(0.2 + Math.random() * 2.5).toFixed(2); S.temp = +(55 + Math.random() * 68).toFixed(1);
    S.volt = +(10 + Math.random() * 4.5).toFixed(1); S.curr = +(12 + Math.random() * 45).toFixed(1);
    el.vib.value = S.vib; el.temp.value = S.temp; el.volt.value = S.volt; el.curr.value = S.curr;
    markPreset(null); update();
  });
  $("#labReset").addEventListener("click", () => setPreset("healthy"));
  $("#labPause").addEventListener("click", (e) => { S.paused = !S.paused; e.target.textContent = S.paused ? "Resume" : "Pause"; });

  statics(); update({ quiet: true }); scope();
})();
