/* VEHIXAI front end: talks to web/server.py, drives the UI and scroll effects. */
(function () {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const hasGSAP = !!(window.gsap && window.ScrollTrigger);
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (hasGSAP) gsap.registerPlugin(ScrollTrigger);

  const BAND = { green: "#3ddc97", amber: "#ffc857", orange: "#ff8a3d", red: "#ff4d5e" };
  const FRIENDLY = {
    vib_rms: "Vibration strength", vib_kurtosis: "Vibration spikiness", vib_crest: "Vibration peak-to-average",
    band60_110: "Vibration energy at 60–110 Hz", band20_30: "Vibration energy at 20–30 Hz", spec_entropy: "Spectrum disorder",
    dwt_d1: "Wavelet detail, fine", dwt_d2: "Wavelet detail, medium", dwt_d3: "Wavelet detail, coarse",
    temp_mean: "Average temperature", temp_trend: "Temperature climbing", volt_mean: "Average voltage",
    volt_std: "Voltage ripple", cur_mean: "Average current", cur_std: "Current ripple",
  };
  const FAULT_LABEL = { healthy: "Healthy", bearing_wear: "Bearing wear", overheating: "Overheating", electrical_fault: "Electrical fault" };
  const CH = [
    { k: "vib", name: "Vibration", unit: "g", mid: 0, span: 1.0, dec: 2 },
    { k: "temp", name: "Temperature", unit: "°C", mid: 62, span: 7, dec: 1 },
    { k: "volt", name: "Voltage", unit: "V", mid: 25.95, span: 0.7, dec: 2 },
    { k: "cur", name: "Current", unit: "A", mid: 10.3, span: 1.5, dec: 2 },
  ];
  const NOMINAL = [0, 60, 26, 10];

  const S = { state: 0, sev: 0.7, seed: 5, fmea: 8, cycle: 187, data: null, rul: null, meta: null };

  /* ---------- helpers ---------- */
  function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.remove("show"), 6000); }
  function setBand(band) { document.documentElement.style.setProperty("--band", BAND[band] || BAND.green); }
  function fill(input) { const p = (input.value - input.min) / (input.max - input.min) * 100; input.style.setProperty("--p", p + "%"); }
  async function getJSON(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(url + " returned " + r.status);
    return r.json();
  }
  const serverHelp = "Can't reach the VEHIXAI server. Start it with:  python web/server.py  then open http://localhost:5000";

  /* ---------- sensor scopes ---------- */
  const scopes = [];
  function buildScopes(host) {
    host.innerHTML = "";
    CH.forEach((c, i) => {
      const d = document.createElement("div"); d.className = "ch";
      d.innerHTML = `<label>${c.name}</label><output>--</output><canvas></canvas>`;
      host.appendChild(d);
      scopes.push({ cv: d.querySelector("canvas"), out: d.querySelector("output"), i, visible: false, host });
    });
  }
  function drawScope(sc, t) {
    const cv = sc.cv, c = CH[sc.i];
    const dpr = Math.min(devicePixelRatio || 1, 2), w = cv.clientWidth, h = cv.clientHeight;
    if (!w) return;
    if (cv.width !== w * dpr) { cv.width = w * dpr; cv.height = h * dpr; }
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
    const y = (v) => h / 2 - ((v - c.mid) / c.span) * (h * 0.42);
    g.setLineDash([2, 4]); g.strokeStyle = "rgba(160,185,255,.35)"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(0, y(NOMINAL[sc.i])); g.lineTo(w, y(NOMINAL[sc.i])); g.stroke(); g.setLineDash([]);
    if (!S.data) return;
    const s = S.data.window[sc.i], n = s.length, show = 200, off = Math.floor(t * 55) % n;
    const col = BAND[S.data.band] || BAND.green;
    g.strokeStyle = S.state === 0 ? "#8fb0ff" : col; g.lineWidth = 1.5; g.beginPath();
    for (let k = 0; k < show; k++) {
      const v = s[(off + k) % n], x = k / (show - 1) * w;
      k ? g.lineTo(x, y(v)) : g.moveTo(x, y(v));
    }
    g.stroke();
    sc.out.textContent = s[off % n].toFixed(c.dec) + " " + c.unit;
  }

  /* ---------- reading (calls the model) ---------- */
  let inflight = 0, debounce = 0;
  async function refresh() {
    const id = ++inflight;
    try {
      const q = new URLSearchParams({ state: S.state, severity: S.sev, seed: S.seed, fmea: S.fmea, cycle: S.cycle });
      const d = await getJSON("/api/infer?" + q);
      if (id !== inflight) return;
      S.data = d; render();
    } catch (e) { toast(serverHelp); }
  }
  function queue(ms = 90) { clearTimeout(debounce); debounce = setTimeout(refresh, ms); }

  const gaugeBar = () => $("#gaugeBar");
  function render() {
    const d = S.data; if (!d) return;
    setBand(d.band);
    // hero live
    $("#liveVhi").textContent = d.vhi.toFixed(1);
    $("#liveState").textContent = d.alarm ? (FAULT_LABEL[d.fault] + ", " + Math.round(d.confidence * 100) + "% sure") : "all clear";
    // gauge
    const gb = gaugeBar(); const circ = 377;
    gb.style.transition = "stroke-dashoffset .9s cubic-bezier(.2,.8,.2,1), stroke .4s";
    gb.style.strokeDashoffset = circ * (1 - Math.max(0, Math.min(1, d.vhi / 100)));
    tweenNum($("#vhiNum"), d.vhi, 1);
    $("#alarmOut").textContent = d.alarm ? "Raised" : "Clear";
    $("#faultOut").textContent = FAULT_LABEL[d.fault] || d.fault;
    $("#confOut").textContent = Math.round(d.confidence * 100) + "%";
    // why
    const max = Math.max(...d.explanation.map((e) => e[1]), 1e-6);
    $("#whyList").innerHTML = d.explanation.map(([n, v]) =>
      `<li><span>${FRIENDLY[n] || n}<em>${v.toFixed(2)}</em></span><div class="track"><div class="fill" data-w="${(v / max * 100).toFixed(0)}"></div></div></li>`).join("");
    requestAnimationFrame(() => $$("#whyList .fill").forEach((f) => (f.style.width = f.dataset.w + "%")));
    // ladder + risk
    $$("#ladder li").forEach((li) => li.classList.toggle("on", li.dataset.a === d.action));
    $("#riskNote").textContent = `Risk score ${d.risk.toFixed(2)} at severity ${S.fmea}/10. ` +
      (d.alarm ? "An alarm is active, so the failure chance is set high (0.8)." : "No alarm, so the failure chance is set low (0.05).");
    // 3D
    if (window.VX3D) VX3D.setState({ fault: S.state, sev: S.state ? S.sev : 0, vhi: d.vhi });
  }
  const numTweens = new WeakMap();
  function tweenNum(el, to, dec) {
    const from = parseFloat(el.textContent) || 0;
    if (!hasGSAP) { el.textContent = to.toFixed(dec); return; }
    const o = { v: from }; gsap.to(o, { v: to, duration: 0.8, ease: "power2.out", onUpdate: () => (el.textContent = o.v.toFixed(dec)) });
  }

  /* ---------- RUL chart ---------- */
  function drawRUL() {
    const cv = $("#rulChart"), r = S.rul; if (!r || !cv) return;
    const dpr = Math.min(devicePixelRatio || 1, 2), W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== W * dpr || cv.height !== H * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const m = { l: 44, r: 14, t: 14, b: 34 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
    const maxC = 330, X = (c) => m.l + c / maxC * pw, Y = (v) => m.t + (1 - v / 105) * ph;
    g.font = "12px 'Instrument Sans',system-ui,sans-serif"; g.fillStyle = "#8f9cba"; g.strokeStyle = "rgba(160,185,255,.12)"; g.lineWidth = 1;
    for (let v = 0; v <= 100; v += 20) { g.beginPath(); g.moveTo(m.l, Y(v)); g.lineTo(W - m.r, Y(v)); g.stroke(); g.textAlign = "right"; g.fillText(v, m.l - 8, Y(v) + 4); }
    for (let c = 0; c <= 300; c += 50) { g.textAlign = "center"; g.fillText(c, X(c), H - 12); }
    // end-of-life line
    g.setLineDash([6, 5]); g.strokeStyle = BAND.red; g.beginPath(); g.moveTo(m.l, Y(r.eol)); g.lineTo(W - m.r, Y(r.eol)); g.stroke(); g.setLineDash([]);
    g.fillStyle = BAND.red; g.textAlign = "left"; g.fillText("End of life", m.l + 6, Y(r.eol) - 7);
    // ghost future + solid past
    const c = S.cycle, cyc = r.cycles, v = r.vhi;
    g.lineWidth = 2; g.strokeStyle = "rgba(143,176,255,.28)"; g.beginPath();
    cyc.forEach((cc, i) => (i ? g.lineTo(X(cc), Y(v[i])) : g.moveTo(X(cc), Y(v[i])))); g.stroke();
    const grad = g.createLinearGradient(m.l, 0, X(c), 0); grad.addColorStop(0, BAND.green); grad.addColorStop(0.7, BAND.amber); grad.addColorStop(1, BAND.orange);
    g.strokeStyle = grad; g.lineWidth = 2.5; g.beginPath();
    for (let i = 0; i <= c; i++) (i ? g.lineTo(X(cyc[i]), Y(v[i])) : g.moveTo(X(cyc[i]), Y(v[i]))); g.stroke();
    // now marker
    g.strokeStyle = "rgba(233,238,251,.5)"; g.lineWidth = 1; g.beginPath(); g.moveTo(X(c), m.t); g.lineTo(X(c), m.t + ph); g.stroke();
    g.fillStyle = "#e9eefb"; g.beginPath(); g.arc(X(c), Y(v[c]), 5, 0, 7); g.fill();
    // predicted failure window
    const [lo, med, hi] = r.bands[c];
    const x1 = X(Math.min(c + lo, maxC)), x2 = X(Math.min(c + hi, maxC)), xm = X(Math.min(c + med, maxC));
    g.fillStyle = "rgba(255,77,94,.22)"; g.fillRect(x1, Y(r.eol) - 16, Math.max(2, x2 - x1), 32);
    g.strokeStyle = BAND.red; g.lineWidth = 2; g.beginPath(); g.moveTo(xm, Y(r.eol) - 22); g.lineTo(xm, Y(r.eol) + 22); g.stroke();
    // true failure
    g.fillStyle = "#e9eefb"; g.textAlign = "center"; g.fillText("actual failure", X(r.true_eol_cycle), Y(r.eol) + 40);
    g.beginPath(); g.arc(X(r.true_eol_cycle), Y(r.eol), 4, 0, 7); g.fill();
    $("#cycOut").textContent = c;
    $("#rulRead").innerHTML =
      `<div><small>Safest estimate (5%)</small><b>${lo.toFixed(0)} cycles</b></div>` +
      `<div><small>Most likely</small><b>${med.toFixed(0)} cycles</b></div>` +
      `<div><small>Latest plausible (95%)</small><b>${hi.toFixed(0)} cycles</b></div>` +
      `<div><small>Actual life left</small><b>${r.true_eol_cycle - c} cycles</b></div>`;
  }

  /* ---------- proof ---------- */
  function renderProof() {
    const m = S.meta.metrics;
    $$("#stats b").forEach((el) => {
      const k = el.dataset.k, dec = +(el.dataset.dec || 0), pct = dec === 0, val = pct ? m[k] * 100 : m[k];
      const fmt = (x) => (pct ? x.toFixed(1) + "%" : x.toFixed(dec));
      el.dataset.final = fmt(val);
      el.textContent = fmt(0);
      if (!hasGSAP) { el.textContent = el.dataset.final; return; }
      ScrollTrigger.create({ trigger: el, start: "top 88%", once: true, onEnter: () => {
        const o = { v: 0 }; gsap.to(o, { v: val, duration: 1.8, ease: "power3.out", onUpdate: () => (el.textContent = fmt(o.v)) });
      } });
    });
    const names = ["Healthy", "Bearing wear", "Overheating", "Electrical"];
    const cm = m.confusion; let html = '<div></div>' + names.map((n) => `<div class="h">${n}</div>`).join("");
    cm.forEach((row, i) => {
      const tot = row.reduce((a, b) => a + b, 0) || 1;
      html += `<div class="r">${names[i]}</div>` + row.map((v, j) => `<div class="c" style="--a:${(0.06 + 0.8 * v / tot).toFixed(2)}" title="${v} windows">${v}</div>`).join("");
    });
    $("#confusion").innerHTML = html;
  }

  /* ---------- wiring ---------- */
  function wire() {
    $$("#chips .chip").forEach((b) => b.addEventListener("click", () => {
      S.state = +b.dataset.state;
      $$("#chips .chip").forEach((x) => { const on = x === b; x.classList.toggle("on", on); x.setAttribute("aria-checked", on); });
      $("#sevWrap").classList.toggle("off", S.state === 0);
      refresh();
    }));
    const sev = $("#sev"); sev.addEventListener("input", () => { S.sev = +sev.value; $("#sevOut").textContent = S.sev.toFixed(2); fill(sev); queue(); });
    const fmea = $("#fmea"); fmea.addEventListener("input", () => { S.fmea = +fmea.value; $("#fmeaOut").textContent = S.fmea; fill(fmea); queue(); });
    const cyc = $("#cyc"); cyc.addEventListener("input", () => { S.cycle = +cyc.value; fill(cyc); drawRUL(); queue(); });
    $$('[data-action="reseed"]').forEach((b) => b.addEventListener("click", () => { S.seed = Math.floor(Math.random() * 9999); refresh(); }));
    [sev, fmea, cyc].forEach(fill);
    $("#sevWrap").classList.add("off");
    window.addEventListener("resize", drawRUL);
  }

  /* ---------- scroll + motion ---------- */
  function splitHero() {
    const h = $("#megaTitle"), txt = h.textContent; h.textContent = "";
    return txt.split("").map((ch) => { const s = document.createElement("span"); s.textContent = ch; h.appendChild(s); return s; });
  }
  function splitLead() {
    const p = $("#senseLead"), words = p.textContent.split(" "); p.textContent = "";
    return words.map((w, i) => { const s = document.createElement("span"); s.className = "w"; s.textContent = w + (i < words.length - 1 ? " " : ""); p.appendChild(s); return s; });
  }
  function motion(letters) {
    if (!hasGSAP) { letters.forEach((l) => (l.style.transform = "none")); return; }
    // one orchestrated entrance: letters rise out of a mask
    if (!reduce) {
      gsap.set(letters, { yPercent: 115, rotate: 6 });
      gsap.to(letters, { yPercent: 0, rotate: 0, duration: 1.3, ease: "expo.out", stagger: 0.06, delay: 0.35 });
      gsap.from([".hero-sub", ".hero-lede", ".live", ".scrollcue"], { opacity: 0, y: 24, duration: 1, stagger: 0.12, delay: 1.0, ease: "power3.out" });
    }
    // hero text drifts away as you leave
    gsap.to(".mega", { yPercent: -30, scrollTrigger: { trigger: "#hero", start: "top top", end: "bottom top", scrub: true } });
    // scroll-driven big words
    $$(".bigword").forEach((w) => gsap.fromTo(w, { x: "12vw" }, { x: () => "-" + (+w.dataset.speed * -0.6) + "vw", ease: "none", scrollTrigger: { trigger: w.parentElement, start: "top bottom", end: "bottom top", scrub: true } }));
    // lead paragraph lights up word by word as it crosses the screen
    const words = $$("#senseLead .w");
    gsap.set(words, { opacity: 0.18 });
    gsap.to(words, { opacity: 1, stagger: 0.5, ease: "none", scrollTrigger: { trigger: "#senseLead", start: "top 85%", end: "bottom 40%", scrub: true } });
    // horizontal pipeline
    const track = $("#pipeTrack");
    const dist = () => Math.max(0, track.scrollWidth - innerWidth + 40);
    gsap.to(track, { x: () => -dist(), ease: "none", scrollTrigger: { trigger: "#pipeline", start: "top top", end: () => "+=" + (dist() + innerHeight * 0.4), pin: true, scrub: 0.6, invalidateOnRefresh: true } });
    $$(".layer").forEach((l, i) => gsap.from(l, { yPercent: 18, opacity: 0, scrollTrigger: { trigger: "#pipeline", start: "top 70%", end: "top top", scrub: true } }));
    // panels drift slightly slower than the page for depth
    $$(".panel").forEach((p) => gsap.fromTo(p, { y: 40 }, { y: -20, ease: "none", scrollTrigger: { trigger: p, start: "top bottom", end: "bottom top", scrub: true } }));
    // progress bar
    gsap.to("#progress", { scaleX: 1, ease: "none", scrollTrigger: { scrub: 0.2, start: 0, end: "max" } });
    ScrollTrigger.addEventListener("refresh", () => window.VX3D && VX3D.measure && VX3D.measure());
    ScrollTrigger.refresh();
  }
  function cursor() {
    const el = $("#cursor"); if (!matchMedia("(hover:hover) and (pointer:fine)").matches) return;
    document.body.classList.add("cursor-on");
    let x = innerWidth / 2, y = innerHeight / 2, rx = x, ry = y;
    addEventListener("pointermove", (e) => { x = e.clientX; y = e.clientY; }, { passive: true });
    const dot = $("i", el), ring = $("b", el);
    (function loop() { rx += (x - rx) * 0.18; ry += (y - ry) * 0.18; dot.style.transform = `translate(${x}px,${y}px)`; ring.style.transform = `translate(${rx}px,${ry}px)`; requestAnimationFrame(loop); })();
    document.addEventListener("pointerover", (e) => el.classList.toggle("hot", !!e.target.closest("a,button,input,.chip")));
  }

  /* ---------- scope animation loop ---------- */
  function watchScopes() {
    const io = new IntersectionObserver((es) => es.forEach((e) => scopes.forEach((s) => { if (s.host === e.target) s.visible = e.isIntersecting; })), { rootMargin: "100px" });
    ["#scopeA", "#scopeB"].forEach((id) => io.observe($(id)));
    (function loop(ts) { const t = ts / 1000; scopes.forEach((s) => s.visible && drawScope(s, reduce ? 0 : t)); requestAnimationFrame(loop); })(0);
  }

  /* ---------- boot ---------- */
  async function boot() {
    const letters = splitHero(); splitLead();
    buildScopes($("#scopeA")); buildScopes($("#scopeB"));
    wire(); cursor(); watchScopes();

    const loaderBar = $("#loaderBar"), loaderNum = $("#loaderNum"); let shown = 0, target = 8;
    const tick = setInterval(() => { shown += (target - shown) * 0.12; loaderNum.textContent = Math.round(shown); loaderBar.style.strokeDashoffset = 339.3 * (1 - shown / 100); }, 30);

    let ok = true;
    try {
      const metaP = getJSON("/api/meta").then((m) => { S.meta = m; target = 45; });
      const rulP = getJSON("/api/rul").then((r) => { S.rul = r; target = 70; });
      await Promise.all([metaP, rulP]);
      await refresh(); target = 90;
    } catch (e) { ok = false; toast(serverHelp); }
    try { await Promise.race([document.fonts.ready, new Promise((r) => setTimeout(r, 1500))]); } catch (e) {}
    target = 100; await new Promise((r) => setTimeout(r, 650)); clearInterval(tick);
    loaderNum.textContent = "100"; loaderBar.style.strokeDashoffset = 0;

    if (ok) { renderProof(); drawRUL(); }
    $("#loader").classList.add("done");
    document.body.classList.remove("is-loading");
    setTimeout(() => { $("#loader").style.display = "none"; }, 1000);
    if (window.VX3D && VX3D.intro) VX3D.intro();
    if (!hasGSAP) document.body.classList.add("no-gsap");
    motion(letters);
  }
  boot();
})();
