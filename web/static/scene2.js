/* VEHIXAI 3D scene, raw WebGL (no libraries, works offline).
 * ~75k particles: a drivetrain that assembles out of a storm, four sensor data
 * streams flowing in, embers when it overheats, lightning on electrical faults,
 * a bearing that shakes itself apart, and particles that flee your cursor.
 * Exposes window.VX3D { setState, intro, measure }.
 */
(function () {
  "use strict";
  const canvas = document.getElementById("gl");
  const api = { ready: false, setState() {}, intro() {}, measure() {} };
  window.VX3D = api;

  const gl = canvas.getContext("webgl", { antialias: true, alpha: true, premultipliedAlpha: false }) ||
             canvas.getContext("experimental-webgl");
  if (!gl) { document.body.classList.add("no-gl"); return; }
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------- tiny matrix library (column-major) ---------- */
  const M = {
    mul(a, b) { const o = new Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; } return o; },
    persp(f, a, n, fa) { const t = 1 / Math.tan(f / 2); return [t / a, 0, 0, 0, 0, t, 0, 0, 0, 0, (fa + n) / (n - fa), -1, 0, 0, 2 * fa * n / (n - fa), 0]; },
    look(e, c) {
      let z = [e[0] - c[0], e[1] - c[1], e[2] - c[2]], l = Math.hypot(...z); z = z.map((v) => v / l);
      let x = [z[2], 0, -z[0]]; l = Math.hypot(...x); x = x.map((v) => v / l);              // up = (0,1,0)
      const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
      const d = (u) => -(u[0] * e[0] + u[1] * e[1] + u[2] * e[2]);
      return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, d(x), d(y), d(z), 1];
    },
    rx(a) { const c = Math.cos(a), s = Math.sin(a); return [1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]; },
    ry(a) { const c = Math.cos(a), s = Math.sin(a); return [c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]; },
    rz(a) { const c = Math.cos(a), s = Math.sin(a); return [c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]; },
    tr(x, y, z) { return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]; },
    sc(s) { return [s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, 0, 0, 0, 1]; },
  };

  /* ---------- shaders ---------- */
  const VERT = `
    attribute vec3 aPos; attribute vec3 aScatter; attribute float aSeed;
    uniform mat4 uVP, uModel;
    uniform float uTime,uFault,uSev,uHealth,uPart,uPixel,uAssemble,uAspect;
    uniform vec2 uMouse;
    varying vec3 vCol; varying float vAlpha;
    float hash(float n){ return fract(sin(n)*43758.5453); }
    void main(){
      vec3 p = aPos;
      float hit = (uFault>.5 && uPart>.5 && uPart<3.5) ? step(abs(uFault-uPart),.5) : 0.;
      float sev = uSev*hit;
      float size = .8+aSeed*1.1;
      float alpha = .9;
      vec3 steel = vec3(.30,.52,1.);
      vec3 col = mix(steel, vec3(.30,.88,.66), uHealth*.28);

      if(uPart<3.5){
        // assemble out of a storm
        float e = smoothstep(0.,1.,clamp(uAssemble*1.7-aSeed*.7,0.,1.));
        p = mix(aScatter, aPos, e);
        float ang = (1.-e)*4.*(.4+aSeed);
        float c = cos(ang), s = sin(ang);
        p.yz = mat2(c,-s,s,c)*p.yz;
        if(uPart==1.){             // bearing wear: shakes itself apart
          p += normalize(p+vec3(.001))*sin(uTime*45.+aSeed*50.)*.07*sev;
          p.yz += vec2(sin(aSeed*91.+uTime*60.),cos(aSeed*57.+uTime*55.))*.05*sev;
          if(hit>.5 && aSeed>.9) p += normalize(p+vec3(.001))*sev*.9*abs(sin(uTime*3.+aSeed*40.));
        }
        if(uPart==2.){             // overheating: swells and shimmers
          p *= 1.+.06*sev*sin(uTime*3.+aSeed*6.);
          p.x += sin(uTime*2.+aSeed*20.)*.06*sev;
        }
        vec3 fc = uFault<1.5 ? vec3(1.,.78,.34) : (uFault<2.5 ? vec3(1.,.33,.08) : vec3(1.,.30,.37));
        col = mix(col, fc, hit*clamp(sev*1.8,0.,1.));
        alpha = (uFault>.5 && hit<.5) ? .3 : .55;
        if(uPart==3. && hit>.5) alpha *= .3+.7*step(0.,sin(uTime*34.+aSeed*8.));
      }
      else if(uPart==5.){          // four sensor data streams
        float f = fract(aSeed*7.13+uTime*.13);
        float ch = aScatter.x;
        p = vec3(mix(-12.,-3.4,f), aPos.y*(1.-f*.92), aPos.z*(1.-f*.92));
        col = ch<.5 ? vec3(.44,.61,1.) : (ch<1.5 ? vec3(1.,.55,.25) : (ch<2.5 ? vec3(1.,.84,.3) : vec3(.3,.95,.75)));
        alpha = smoothstep(0.,.15,f)*(1.-smoothstep(.8,1.,f))*.8;
        size *= .75;
      }
      else if(uPart==6.){          // embers
        float f = fract(aSeed*5.7+uTime*.35);
        p = aPos; p.y += f*(1.2+2.4*uSev); p.z += sin(f*9.+aSeed*30.)*.25; p.x += cos(f*7.+aSeed*20.)*.25;
        col = mix(vec3(1.,.8,.3), vec3(1.,.25,.1), f);
        alpha = (abs(uFault-2.)<.5 ? uSev : 0.)*(1.-f);
        size *= 1.1;
      }
      else if(uPart==7.){          // lightning
        float k = floor(uTime*14.);
        float a0 = hash(aScatter.x*7.1+k)*6.2832, a1 = hash(aScatter.x*3.7+k+9.)*6.2832;
        vec3 s0 = vec3(2.4,1.6*cos(a0),1.6*sin(a0)), s1 = vec3(.8,.35*cos(a1),.35*sin(a1));
        vec3 j = vec3(hash(aSeed*91.+k),hash(aSeed*57.+k),hash(aSeed*33.+k))-.5;
        p = mix(s0,s1,aSeed)+j*.45*sin(aSeed*3.1416);
        col = vec3(.85,.9,1.);
        alpha = (abs(uFault-3.)<.5 ? uSev : 0.)*step(.4,hash(aScatter.x*5.+k));
        size *= 1.2;
      }
      else { col = vec3(.55,.69,1.); alpha = .4; size *= .7; }   // dust

      if(aSeed>.965){ size *= 3.6; alpha *= .22; }              // soft glow sprites
      vec4 cp = uVP*uModel*vec4(p,1.);
      // particles flee the cursor
      vec2 d = (cp.xy/cp.w-uMouse)*vec2(uAspect,1.);
      float l = length(d);
      if(uPart<8. && l>1e-4) cp.xy += (d/l/vec2(uAspect,1.))*exp(-l*l*12.)*.22*cp.w;
      gl_Position = cp;
      gl_PointSize = uPixel*size*(1.+.7*sev)/cp.w;
      vCol = col; vAlpha = alpha;
    }`;
  const FRAG = `
    precision mediump float;
    uniform float uOpacity;
    varying vec3 vCol; varying float vAlpha;
    void main(){
      float d = length(gl_PointCoord-.5);
      if(d>.5) discard;
      gl_FragColor = vec4(vCol, smoothstep(.5,.0,d)*vAlpha*uOpacity);
    }`;
  function sh(type, src) { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) { console.error(gl.getShaderInfoLog(s)); } return s; }
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, VERT)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FRAG));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { console.error(gl.getProgramInfoLog(prog)); document.body.classList.add("no-gl"); return; }
  gl.useProgram(prog);
  const L = {}; ["uVP", "uModel", "uTime", "uFault", "uSev", "uHealth", "uPart", "uPixel", "uAssemble", "uAspect", "uMouse", "uOpacity"].forEach((n) => (L[n] = gl.getUniformLocation(prog, n)));
  const A = { pos: gl.getAttribLocation(prog, "aPos"), sca: gl.getAttribLocation(prog, "aScatter"), seed: gl.getAttribLocation(prog, "aSeed") };
  gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE); gl.disable(gl.DEPTH_TEST);

  /* ---------- particle clouds ---------- */
  const TAU = Math.PI * 2, R = (a, b) => a + Math.random() * (b - a);
  const clouds = [];
  function cloud(n, part, group, fn, scatterFn) {
    const data = new Float32Array(n * 7); let i = 0, guard = 0;
    while (i < n && guard++ < n * 10) {
      const p = fn(); if (!p) continue;
      let s;
      if (scatterFn) s = scatterFn(i); else {
        const u = R(-1, 1), a = R(0, TAU), r = R(7, 17), q = Math.sqrt(1 - u * u);
        s = [r * u * 1.4, r * q * Math.cos(a) * .8, r * q * Math.sin(a)];
      }
      data.set([p[0], p[1], p[2], s[0], s[1], s[2], Math.random()], i * 7); i++;
    }
    const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    clouds.push({ buf, n: i, part, group });
  }
  function torus(x0, Rr, r, mod) {
    return () => { const u = R(0, TAU), v = R(0, TAU), rr = r * (mod ? 1 + mod * Math.cos(u * 16) : 1), k = Rr + rr * Math.cos(v); return [x0 + rr * Math.sin(v) * .8, k * Math.cos(u), k * Math.sin(u)]; };
  }
  // shaft
  cloud(6000, 0, "spin", () => { const a = R(0, TAU), r = .3 + (Math.random() < .12 ? .05 : 0); return [R(-3.5, 3.5), r * Math.cos(a), r * Math.sin(a)]; });
  // rotor with cooling fins
  cloud(26000, 2, "spin", () => { const a = R(0, TAU), rr = R(.42, 2.1); if (rr > 1.2 && Math.cos(a * 20) < -.1) return null; if (rr < .85 && Math.random() > .3) return null; const th = rr < .85 ? .26 : .09; return [.7 + R(-th, th), rr * Math.cos(a), rr * Math.sin(a)]; });
  // bearing races, balls
  cloud(10000, 1, "still", torus(-1.6, 1.15, .3));
  cloud(3500, 1, "still", torus(-1.6, .62, .13));
  for (let b = 0; b < 11; b++) {
    const ang = b * TAU / 11, cy = .88 * Math.cos(ang), cz = .88 * Math.sin(ang);
    cloud(260, 1, "orbit", () => { const x = R(-1, 1), y = R(-1, 1), z = R(-1, 1), l = Math.hypot(x, y, z) || 1; return [-1.6 + .15 * x / l, cy + .15 * y / l, cz + .15 * z / l]; });
  }
  // stator windings + harness
  cloud(14000, 3, "still", torus(2.4, 1.6, .26, .5));
  cloud(1800, 3, "still", () => { const k = Math.floor(Math.random() * 3), t = Math.random(), a = k * TAU / 3 + .4; return [2.4 + t * 3, 1.6 * Math.cos(a) * (1 - t * .6) + Math.sin(t * 6) * .08 + R(-.02, .02), 1.6 * Math.sin(a) * (1 - t * .6) + R(-.02, .02)]; });
  // outline rings
  [[.7, 2.25], [.7, 2.34], [2.4, 1.98], [-1.6, 1.62]].forEach(([x0, rad]) => cloud(1400, 4, "still", () => { const a = R(0, TAU); return [x0, rad * Math.cos(a), rad * Math.sin(a)]; }));
  // data streams
  for (let k = 0; k < 4; k++) cloud(2400, 5, "still", () => { const a = k * TAU / 4 + R(-.55, .55), r = R(.8, 2.8); return [0, r * Math.cos(a), r * Math.sin(a)]; }, () => [k, 0, 0]);
  // embers near the rotor
  cloud(3000, 6, "still", () => { const a = R(0, TAU), r = R(1.1, 2.1); return [.7 + R(-.1, .1), r * Math.cos(a), r * Math.sin(a)]; }, () => [0, 0, 0]);
  // lightning
  for (let k = 0; k < 6; k++) cloud(140, 7, "still", () => [0, 0, 0], () => [k, 0, 0]);
  // dust
  cloud(3500, 8, "world", () => { const r = R(8, 36), a = R(0, TAU), b = R(-.6, .6) * Math.PI; return [r * Math.cos(a) * Math.cos(b), r * Math.sin(b), r * Math.sin(a) * Math.cos(b)]; }, () => [0, 0, 0]);

  /* ---------- scroll choreography ---------- */
  const KF = {
    hero:     { cam: [0, .2, 10],   pos: [.6, .95, 0],  rot: [.28, -.85, 0],   sc: .8, op: 1,   as: 1 },
    sense:    { cam: [0, .6, 8.8],  pos: [1.9, -.2, 0], rot: [.15, -.80, .15],  sc: .66,  op: 1,   as: 1 },
    pipeline: { cam: [0, 0, 11],    pos: [0, 2.6, -3],  rot: [.20, .80, 0],    sc: .62,  op: .45, as: .45 },
    diagnose: { cam: [0, .3, 7.8],  pos: [1.9, 0, 0],   rot: [.12, -.75, 0],   sc: .78,  op: 1,   as: 1 },
    lab:      { cam: [0, .2, 10.5], pos: [0, 3.2, -4.5],rot: [.22, -.40, 0],   sc: .66,  op: .34, as: .5 },
    explain:  { cam: [0, 0, 11.5],  pos: [0, -3.0, -5], rot: [.18, .35, 0],    sc: .66,  op: .26, as: .35 },
    predict:  { cam: [0, 0, 12],    pos: [0, 3.3, -5],  rot: [.30, 1.20, 0],   sc: .7,   op: .28, as: .3 },
    decide:   { cam: [0, .4, 8.4],  pos: [2.0, 0, -.5], rot: [.10, .50, 0],    sc: .9,   op: .85, as: .9 },
    proof:    { cam: [0, 0, 12],    pos: [0, 3.1, -6],  rot: [.20, 1.60, 0],   sc: .7,   op: .22, as: .25 },
    ensemble: { cam: [0, 0, 11.5],  pos: [0, 3.0, -5],  rot: [.25, 2.0, 0],    sc: .66,  op: .26, as: .35 },
    viva:     { cam: [0, .1, 11],   pos: [0, -2.8, -4.5],rot: [.18, -1.4, 0],  sc: .66,  op: .3,  as: .4 },
    outro:    { cam: [0, .2, 8.4],  pos: [0, 0, 0],     rot: [.20, -2.20, 0],  sc: 1.1,  op: 1,   as: 1 },
  };
  const order = ["hero", "sense", "pipeline", "diagnose", "lab", "explain", "predict", "decide", "proof", "ensemble", "viva", "outro"];
  let centers = [];
  function measure() {
    centers = order.map((k) => {
      let el = document.querySelector('[data-key="' + k + '"]'); if (!el) return 0;
      if (el.parentElement && el.parentElement.classList.contains("pin-spacer")) el = el.parentElement;
      let y = 0, n = el; while (n) { y += n.offsetTop; n = n.offsetParent; }
      return y + el.offsetHeight / 2;
    });
  }
  api.measure = measure;
  const lerp = (a, b, t) => a + (b - a) * t, ease = (u) => u * u * (3 - 2 * u);
  function target(y) {
    let i = 0; while (i < order.length - 1 && y >= centers[i + 1]) i++;
    const a = KF[order[i]], b = KF[order[Math.min(i + 1, order.length - 1)]];
    const span = (centers[i + 1] || centers[i] + 1) - centers[i];
    const u = i >= order.length - 1 ? 0 : ease(Math.max(0, Math.min(1, (y - centers[i]) / span)));
    const mix = (k) => a[k].map((v, j) => lerp(v, b[k][j], u));
    return { cam: mix("cam"), pos: mix("pos"), rot: mix("rot"), sc: lerp(a.sc, b.sc, u), op: lerp(a.op, b.op, u), as: lerp(a.as, b.as, u) };
  }
  const cur = { cam: [0, .2, 10], pos: [0, 0, 0], rot: [.3, -.7, 0], sc: 1, op: 1, as: 1 };

  /* ---------- model-driven state, intro, input ---------- */
  let tFault = 0, tSev = 0, tHealth = 1, sev = 0, health = 1;
  api.setState = (s) => { tFault = s.fault; tSev = s.sev; tHealth = Math.max(0, Math.min(1, s.vhi / 100)); };
  let introStart = null;
  api.intro = () => { if (introStart === null) introStart = performance.now(); };
  setTimeout(api.intro, 9000);                                  // safety: never stay scattered
  let mx = 0, my = 0, mnx = 5, mny = 5, sy = window.scrollY;
  addEventListener("pointermove", (e) => { mx = e.clientX / innerWidth - .5; my = e.clientY / innerHeight - .5; mnx = e.clientX / innerWidth * 2 - 1; mny = 1 - e.clientY / innerHeight * 2; }, { passive: true });
  addEventListener("pointerleave", () => { mnx = 5; mny = 5; });
  let W = 1, H = 1, dpr = 1;
  function resize() {
    dpr = Math.min(devicePixelRatio || 1, 1.75); W = innerWidth; H = innerHeight;
    canvas.width = W * dpr; canvas.height = H * dpr; gl.viewport(0, 0, canvas.width, canvas.height);
    measure();
  }
  addEventListener("resize", resize); resize(); setTimeout(measure, 800); setTimeout(measure, 2500); addEventListener("load", measure);

  /* ---------- loop ---------- */
  const t0 = performance.now(); let running = true;
  document.addEventListener("visibilitychange", () => { running = !document.hidden; if (running) loop(); });
  let smx = 5, smy = 5;
  function loop() {
    if (!running) return; requestAnimationFrame(loop);
    const t = (performance.now() - t0) / 1000, k = reduce ? .2 : 1;
    sev += (tSev - sev) * .07; health += (tHealth - health) * .05;
    sy += (window.scrollY - sy) * .1;
    const tg = target(sy + H * .5), narrow = W / H < .9, e2 = .07;
    for (let i = 0; i < 3; i++) { cur.cam[i] += (tg.cam[i] - cur.cam[i]) * e2; cur.pos[i] += (tg.pos[i] - cur.pos[i]) * e2; cur.rot[i] += (tg.rot[i] - cur.rot[i]) * e2; }
    cur.sc += (tg.sc - cur.sc) * e2; cur.op += (tg.op - cur.op) * e2; cur.as += (tg.as - cur.as) * e2;

    let intro = 0;
    if (introStart !== null) { const u = Math.min(1, (performance.now() - introStart) / 3600); intro = 1 - Math.pow(1 - u, 3); }
    smx += ((mnx > 4 ? 5 : mnx) - smx) * .25; smy += ((mny > 4 ? 5 : mny) - smy) * .25;

    const eye = [cur.cam[0] + mx * .9, cur.cam[1] - my * .6, cur.cam[2] * (narrow ? 1.45 : 1)];
    const VP = M.mul(M.persp(.7854, W / H, .1, 100), M.look(eye, [0, 0, 0]));
    const pz = narrow ? cur.pos[0] * .15 : cur.pos[0];
    let root = M.mul(M.tr(pz, cur.pos[1], cur.pos[2]),
               M.mul(M.ry(cur.rot[1] + mx * .35 + Math.sin(t * .22) * .22 * k), M.mul(M.rx(cur.rot[0] + my * .14), M.mul(M.rz(cur.rot[2]), M.sc(cur.sc)))));
    const wob = tFault === 1 ? sev * .012 : 0;
    const spinM = M.mul(M.rx(t * 2.2 * k), M.mul(M.ry(Math.sin(t * 48) * wob), M.rz(Math.cos(t * 41) * wob)));
    const orbitM = M.rx(t * .9 * k);
    const mats = { spin: M.mul(root, spinM), orbit: M.mul(root, orbitM), still: root, world: M.mul(M.ry(t * .012 * k), M.tr(0, -sy * .0012, 0)) };

    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniformMatrix4fv(L.uVP, false, VP);
    gl.uniform1f(L.uTime, t); gl.uniform1f(L.uFault, tFault); gl.uniform1f(L.uSev, sev); gl.uniform1f(L.uHealth, health);
    gl.uniform1f(L.uPixel, H * dpr * .027); gl.uniform1f(L.uAssemble, intro * cur.as);
    gl.uniform1f(L.uAspect, W / H); gl.uniform2f(L.uMouse, smx, smy); gl.uniform1f(L.uOpacity, cur.op * (narrow ? .6 : 1));
    for (const c of clouds) {
      gl.uniformMatrix4fv(L.uModel, false, mats[c.group]); gl.uniform1f(L.uPart, c.part);
      gl.bindBuffer(gl.ARRAY_BUFFER, c.buf);
      gl.enableVertexAttribArray(A.pos); gl.vertexAttribPointer(A.pos, 3, gl.FLOAT, false, 28, 0);
      gl.enableVertexAttribArray(A.sca); gl.vertexAttribPointer(A.sca, 3, gl.FLOAT, false, 28, 12);
      gl.enableVertexAttribArray(A.seed); gl.vertexAttribPointer(A.seed, 1, gl.FLOAT, false, 28, 24);
      gl.drawArrays(gl.POINTS, 0, c.n);
    }
  }
  loop(); api.ready = true;
})();
