// The beamforming game (antenna.html): drive arrays of emitters, as the site's boundaries drive its
// light, to steer, focus and shape the light onto stations. The physics is in antenna-physics.js;
// this draws the light (WebGL2, a fragment shader summing every emitter's outgoing wave at each
// pixel), the emitters, the tools' handles and the stations over it, and runs the levels.
(function () {
  'use strict';
  const B = window.BeamPhysics;
  const $ = id => document.getElementById(id);

  const VIEW = 1600;          // nm from the middle to the stage's nearer edge (it fills the window)
  const AX = 1450;            // nm: the boundaries, where the emitters stand, at x = -AX and +AX
  const SPAN = 2500;          // nm: each boundary's row of emitters spans this
  const MAXE = 24, MAXC = 3;  // emitters and colours the shader takes
  const HIT = 16;             // CSS px: how near a pointer must be to pick up a handle
  const RATE = 0.6;           // the light's cycles per second on screen, at 540 nm (slowed down)
  const STEER_LEN = 600;      // nm: a steered beam's arrow

  const row = (x, n, span = SPAN) => Array.from({ length: n }, (_, i) => ({ x, y: -span / 2 + span * i / (n - 1) }));
  const focus = (x, y) => ({ type: 'focus', x, y, weight: 1 });
  const steer = th => ({ type: 'steer', th: th * Math.PI / 180, weight: 1 });

  // Levels: colours (nm); the emitters (4 or 12 on the left, 12 on each side, or 5 to place); the
  // hardware (phase-only, b-bit phase shifters, true time delays); the tools allowed (each unlocked
  // by doing its job by hand first: unlocks); the stations: targets, spots (x, y) or far off toward
  // far (degrees), and quiet ones. Every level has the same goal: each target reads GOAL or more
  // against the best design known for it (best: its light then, of the most the array could put
  // there, found by an optimizer with the same tools and every quiet station at QUIET or less), and
  // each quiet station QUIET or less of the most that could reach it.
  const GOAL = -1.5, QUIET = -15;
  const LEVELS = [
    { name: 'In step', lams: [540], em: 'L4', tools: {}, start: [], unlocks: 'The focus tool is unlocked.',
      targets: [{ x: -300, y: 300, best: 0 }], quiet: [],
      brief: 'Four emitters, all in phase. Click each one and turn its phase until its light reaches the receiver in step with the rest.' },
    { name: 'Focus', lams: [540], em: 'L', tools: { focus: 1 }, start: [focus(-700, -600)],
      targets: [{ x: -200, y: 300, best: 0 }], quiet: [],
      brief: 'The focus tool does that for every emitter at once. Drag it (the cross) onto the receiver.' },
    { name: 'Phase ramp', lams: [540], em: 'L4', tools: {}, start: [], unlocks: 'The steered beam tool is unlocked.',
      targets: [{ far: 30, best: 0 }], quiet: [],
      brief: 'The receiver is far off. Bring each emitter\'s light into step there by hand: each one\'s phase a step on from the last.' },
    { name: 'Steer', lams: [540], em: 'L', tools: { steer: 1 }, start: [steer(0)],
      targets: [{ far: 25, best: 0 }], quiet: [],
      brief: 'The beam tool makes that phase ramp. Turn its arrow toward the receiver.' },
    { name: 'Both sides', lams: [540], em: 'LR', tools: { focus: 1 }, start: [focus(-600, 400)],
      targets: [{ x: 300, y: -200, best: 0 }], quiet: [],
      brief: 'Both boundaries now drive the light, as on this site. Focus it on the receiver.' },
    { name: 'Two by hand', lams: [540], em: 'L4', tools: {}, start: [], unlocks: 'You can now add a second focus.',
      targets: [{ x: -600, y: 400, best: -2.34 }, { x: 0, y: -300, best: -2.34 }], quiet: [],
      brief: 'Two receivers, four emitters, by hand: find phases that bring light to both at once.' },
    { name: 'Two spots', lams: [540], em: 'LR', tools: { focus: 2 }, start: [focus(-400, 500)],
      targets: [{ x: -400, y: 500, best: -6.05 }, { x: 500, y: -400, best: -6.1 }], quiet: [],
      brief: 'Add a second focus: the two drives add, and share the power.' },
    { name: 'Cancel', lams: [540], em: 'L4', tools: { focus: 1 }, start: [focus(-200, 0)], unlocks: 'The null tool is unlocked.',
      targets: [{ x: -200, y: 0, best: -0.12 }], quiet: [{ x: -200, y: 300 }],
      brief: 'Keep the focus, but turn emitters\' phases by hand until their light cancels at the eavesdropper.' },
    { name: 'Null', lams: [540], em: 'L', tools: { focus: 1, null: 1 }, start: [focus(0, 0)],
      targets: [{ x: 0, y: 0, best: -2.87 }], quiet: [{ x: 100, y: 200 }],
      brief: 'The null tool cancels the light at its ring. Cancelling exactly costs the focus too much: nudge it.' },
    { name: 'Sparse', lams: [540], em: 'S5', place: true, tools: { steer: 1 }, start: [steer(40)],
      targets: [{ far: 40, best: 0 }], quiet: [{ far: -12.8 }],
      brief: 'Evenly spaced, sparse emitters throw a second beam onto the eavesdropper. Drag them to break the spacing.' },
    { name: 'Coarse phases', lams: [540], em: 'LR', hw: { phaseOnly: true, bits: 2 }, tools: { focus: 1, null: 1 },
      start: [focus(200, 300)], targets: [{ x: 200, y: 300, best: -3.87 }], quiet: [{ x: -400, y: 300 }],
      brief: 'Full power only, four phase settings: the rounding leaks light. Make a null that survives it.' },
    { name: 'Squint', lams: [460, 540, 620], em: 'L', hw: { pick: true }, tools: { steer: 1 }, start: [steer(50)],
      targets: [{ far: 50, best: -5.6 }], quiet: [],
      brief: 'One phase per emitter for all three colours, so they squint apart. Pick the colour and aim so all three arrive.' },
    { name: 'Delays', lams: [460, 540, 620], em: 'L', hw: { delays: true }, tools: { steer: 1 }, start: [steer(20)],
      targets: [{ far: 50, best: 0 }], quiet: [],
      brief: 'True time delays work for every colour at once. Steer to the receiver.' },
    { name: 'Draw', lams: [540], em: 'LR', tools: { focus: 3, null: 1 }, start: [focus(-500, 300)],
      targets: [{ x: -500, y: 300, best: -10.8 }, { x: 0, y: -300, best: -9.34 }, { x: 500, y: 300, best: -10.8 }],
      quiet: [{ x: 0, y: 300 }, { x: 0, y: 0 }], words: ['point to light', 'point to keep dark'],
      brief: 'Light the three points and keep the two between them dark.' },
  ];
  const emitters = (L, d) => L.em === 'L4' ? row(-AX, 4, 1500) : L.em === 'L' ? row(-AX, 12) : L.em === 'LR' ? [...row(-AX, 12), ...row(AX, 12)]
    : (d.ys || row(-AX, 5).map(e => e.y)).map(y => ({ x: -AX, y }));

  // The colour the eye sees of light at lambda nm (an approximation of the spectral colours, sRGB 0..1).
  function spectral(l) {
    let r = 0, g = 0, b = 0;
    if (l < 440) { r = -(l - 440) / 60; b = 1; }
    else if (l < 490) { g = (l - 440) / 50; b = 1; }
    else if (l < 510) { g = 1; b = -(l - 510) / 20; }
    else if (l < 580) { r = (l - 510) / 70; g = 1; }
    else if (l < 645) { r = 1; g = -(l - 645) / 65; }
    else { r = 1; }
    return [r, g, b].map(c => Math.max(0, Math.min(1, c)));
  }
  const css = c => `rgb(${c.map(v => Math.round(255 * v)).join(',')})`;
  const fmtDB = v => v < -60 ? 'dark' : (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(1) + ' dB';
  const rad = d => d * Math.PI / 180, deg = r => Math.round(r * 180 / Math.PI);
  const K = l => 2 * Math.PI / l;

  // ---------------------------------------------------------------- state
  let level = 0, design = null, sel = -1, drag = null, hot = null;
  let unlocked = 1;
  const saved = {};
  try {
    unlocked = Math.max(1, Math.min(LEVELS.length, +localStorage.getItem('beam3-unlocked') || 1));
    Object.assign(saved, JSON.parse(localStorage.getItem('beam3-designs') || '{}'));
  } catch (e) { /* not stored */ }
  const store = () => {
    try { localStorage.setItem('beam3-unlocked', String(unlocked)); localStorage.setItem('beam3-designs', JSON.stringify(saved)); } catch (e) { /* not stored */ }
  };

  // The drive and the readings now.
  let res = null;
  function solve() {
    const L = LEVELS[level], hw = L.hw || {}, em = emitters(L, design), ks = L.lams.map(K);
    const ws = B.drive(em, { beams: design.beams, nulls: design.nulls, edits: design.edits }, ks,
      { phaseOnly: hw.phaseOnly, bits: hw.bits, delays: hw.delays, designK: K(design.lam || L.lams[Math.floor(L.lams.length / 2)]) });
    const read = s => ks.map((k, c) => s.far !== undefined ? B.farReading(em, ws[c], k, rad(s.far)) : B.reading(em, ws[c], k, s.x, s.y));
    const t = L.targets.map((st, i) => read(st).map(v => v - st.best)), q = L.quiet.map(read), qm = QUIET;
    const won = t.every(v => v.every(x => x >= GOAL)) && q.every(v => v.every(x => x <= qm));
    res = { em, ws, t, q, qm, won };
    if (won && level + 1 >= unlocked && level + 1 < LEVELS.length) { unlocked = level + 2; levelButtons(); }
    saved[level] = design;
    store();
    panel();
  }

  // ---------------------------------------------------------------- the light (WebGL2)
  const fieldCanvas = $('ant-field'), overlay = $('overlay'), stage = $('stage');
  const gl = fieldCanvas.getContext('webgl2', { antialias: false });
  if (!gl) $('no-gl').classList.remove('hidden');
  const FS = `#version 300 es
precision highp float;
out vec4 o;
uniform vec2 res;
uniform float view, avg;                // view: nm per field-canvas px
uniform int ne, nc;
uniform vec2 pos[${MAXE}];
uniform vec2 cur[${MAXC * MAXE}];
uniform float k[${MAXC}], wt[${MAXC}];
uniform vec3 col[${MAXC}];
uniform int nt;                          // receivers at spots, for the pass line:
uniform vec2 tpos[3];                    //   where, and the share of the most light that just passes
uniform float tthr[3];
float J0(float x) {
  float ax = abs(x);
  if (ax < 8.0) {
    float y = x * x;
    float a = 57568490574.0 + y * (-13362590354.0 + y * (651619640.7 + y * (-11214424.18 + y * (77392.33017 + y * (-184.9052456)))));
    float b = 57568490411.0 + y * (1029532985.0 + y * (9494680.718 + y * (59272.64853 + y * (267.8532712 + y))));
    return a / b;
  }
  float z = 8.0 / ax, y = z * z, xx = ax - 0.785398164;
  float a = 1.0 + y * (-0.1098628627e-2 + y * (0.2734510407e-4 + y * (-0.2073370639e-5 + y * 0.2093887211e-6)));
  float b = -0.1562499995e-1 + y * (0.1430488765e-3 + y * (-0.6911147651e-5 + y * (0.7621095161e-6 - y * 0.934935152e-7)));
  return sqrt(0.636619772 / ax) * (cos(xx) * a - z * sin(xx) * b);
}
float Y0(float x) {
  if (x < 8.0) {
    float y = x * x;
    float a = -2957821389.0 + y * (7062834065.0 + y * (-512359803.6 + y * (10879881.29 + y * (-86327.92757 + y * 228.4622733))));
    float b = 40076544269.0 + y * (745249964.8 + y * (7189466.438 + y * (47447.26470 + y * (226.1030244 + y))));
    return a / b + 0.636619772 * J0(x) * log(x);
  }
  float z = 8.0 / x, y = z * z, xx = x - 0.785398164;
  float a = 1.0 + y * (-0.1098628627e-2 + y * (0.2734510407e-4 + y * (-0.2073370639e-5 + y * 0.2093887211e-6)));
  float b = -0.1562499995e-1 + y * (0.1430488765e-3 + y * (-0.6911147651e-5 + y * (0.7621095161e-6 - y * 0.934935152e-7)));
  return sqrt(0.636619772 / x) * (sin(xx) * a + z * cos(xx) * b);
}
void main() {
  vec2 p = (gl_FragCoord.xy - 0.5 * res) * view;   // nm from the middle, y up
  vec3 e = vec3(0.0), line = vec3(0.0);
  for (int c = 0; c < ${MAXC}; c++) {
    if (c >= nc) break;
    vec2 u = vec2(0.0);
    float m = 0.0, dm = 1e9;                         // the most light there could be: sum |H|
    for (int n = 0; n < ${MAXE}; n++) {
      if (n >= ne) break;
      dm = min(dm, length(p - pos[n]));
      float x = k[c] * max(length(p - pos[n]), ${B.NEAR.toFixed(1)});
      vec2 h = 0.25 * vec2(-Y0(x), J0(x));           // (i / 4) H0(x)
      vec2 w = cur[c * ${MAXE} + n];
      u += vec2(w.x * h.x - w.y * h.y, w.x * h.y + w.y * h.x);
      m += length(h);
    }
    float ia = dot(u, u) / (m * m), r = ia;          // of the most there could be; time-averaged
    if (avg < 0.5) { float v = u.x * cos(wt[c]) + u.y * sin(wt[c]); r = 2.0 * v * v / (m * m); }
    e += col[c] * sqrt(clamp(r, 0.0, 1.0)) * (nc > 1 ? 0.75 : 1.0);
    if (nt > 0) {                                    // the pass line: a receiver here would read
      float thr = tthr[0], dt = length(p - tpos[0]); //   just the goal (the nearest receiver's), ~1.5 px
      for (int j = 1; j < 3; j++) if (j < nt && length(p - tpos[j]) < dt) { dt = length(p - tpos[j]); thr = tthr[j]; }
      float d = log(max(ia, 1e-30) / thr);
      float a = 1.0 - smoothstep(0.75, 1.75, abs(d) / max(fwidth(d), 1e-6));
      a *= smoothstep(200.0, 300.0, dm);             // (not right by an emitter, where it alone counts)
      line = max(line, a * mix(col[c], vec3(1.0), 0.6));
    }
  }
  o = vec4(clamp(max(e, line * 0.9), 0.0, 1.0), 1.0);
}`;
  let prog = null;
  const U = {};
  if (gl) {
    const sh = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x)); return x; };
    prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, '#version 300 es\nin vec2 p;\nvoid main(){ gl_Position = vec4(p, 0.0, 1.0); }'));
    gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
    gl.bindAttribLocation(prog, 0, 'p');
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    for (const n of ['res', 'view', 'avg', 'ne', 'nc', 'pos', 'cur', 'k', 'wt', 'col', 'nt', 'tpos', 'tthr']) U[n] = gl.getUniformLocation(prog, n);
    gl.bindVertexArray(gl.createVertexArray());
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  }
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');

  function drawField(now) {
    if (!gl) return;
    const L = LEVELS[level], em = res.em, nc = Math.min(MAXC, L.lams.length), ne = Math.min(MAXE, em.length);
    gl.viewport(0, 0, fieldCanvas.width, fieldCanvas.height);
    gl.useProgram(prog);
    gl.uniform2f(U.res, fieldCanvas.width, fieldCanvas.height);
    gl.uniform1f(U.view, 1 / (scale() * fieldCanvas.width / overlay.width));
    gl.uniform1f(U.avg, reduce.matches ? 1 : 0);
    gl.uniform1i(U.ne, ne); gl.uniform1i(U.nc, nc);
    const pos = new Float32Array(2 * MAXE), cur = new Float32Array(2 * MAXC * MAXE), k = new Float32Array(MAXC), wt = new Float32Array(MAXC), col = new Float32Array(3 * MAXC);
    em.slice(0, ne).forEach((e, n) => { pos[2 * n] = e.x; pos[2 * n + 1] = e.y; });
    L.lams.slice(0, nc).forEach((lam, c) => {
      for (let n = 0; n < ne; n++) { cur[2 * (c * MAXE + n)] = res.ws[c][2 * n]; cur[2 * (c * MAXE + n) + 1] = res.ws[c][2 * n + 1]; }
      k[c] = K(lam);
      wt[c] = (2 * Math.PI * RATE * (540 / lam) * now / 1000) % (2 * Math.PI);
      col.set(spectral(lam), 3 * c);
    });
    gl.uniform2fv(U.pos, pos); gl.uniform2fv(U.cur, cur);
    gl.uniform1fv(U.k, k); gl.uniform1fv(U.wt, wt); gl.uniform3fv(U.col, col);
    const spots = L.targets.filter(st => st.far === undefined).slice(0, 3), tpos = new Float32Array(6), tthr = new Float32Array(3);
    spots.forEach((st, j) => { tpos[2 * j] = st.x; tpos[2 * j + 1] = st.y; tthr[j] = 10 ** ((st.best + GOAL) / 10); });
    gl.uniform1i(U.nt, spots.length); gl.uniform2fv(U.tpos, tpos); gl.uniform1fv(U.tthr, tthr);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  // ---------------------------------------------------------------- the emitters, tools and stations
  const ctx = overlay.getContext('2d');
  let px = 1;   // overlay px per CSS px
  const scale = () => Math.min(overlay.width, overlay.height) / (2 * VIEW);   // overlay px per nm
  const toS = (x, y) => [overlay.width / 2 + x * scale(), overlay.height / 2 - y * scale()];
  const toW = (X, Y) => [(X - overlay.width / 2) / scale(), (overlay.height / 2 - Y) / scale()];
  // Where a far station's marker goes: toward th from the middle, inside the stage's edge.
  const farAt = th => {
    const m = 34 * px, hw = overlay.width / 2 - m, hh = overlay.height / 2 - m, c = Math.cos(rad(th)), s = Math.sin(rad(th));
    const t = Math.min(c ? hw / Math.abs(c) : 1e9, s ? hh / Math.abs(s) : 1e9);
    return [overlay.width / 2 + t * c, overlay.height / 2 - t * s];
  };
  const steerBase = () => LEVELS[level].em === 'LR' ? [0, 0] : [-AX, 0];
  const handleAt = (b) => {
    if (b.type === 'steer') { const [bx, by] = steerBase(); return toS(bx + STEER_LEN * Math.cos(b.th), by + STEER_LEN * Math.sin(b.th)); }
    return toS(b.x, b.y);
  };

  function label(X, Y, values, lams, ok, dx, dy) {
    ctx.font = `${12 * px}px ui-monospace, Menlo, Consolas, monospace`;
    values.forEach((v, c) => {
      const txt = fmtDB(v), tw = ctx.measureText(txt).width, lx = X + dx - (dx < 0 ? tw + 12 * px : 0), ly = Y + dy + c * 17 * px;
      ctx.fillStyle = 'rgba(0,0,0,0.65)'; ctx.fillRect(lx - 14 * px, ly - 12 * px, tw + 18 * px, 16 * px);
      ctx.fillStyle = css(spectral(lams[c])); ctx.beginPath(); ctx.arc(lx - 7 * px, ly - 4 * px, 4 * px, 0, 2 * Math.PI); ctx.fill();
      ctx.fillStyle = ok[c] ? '#5fd35f' : '#fff'; ctx.fillText(txt, lx, ly);
    });
  }

  function drawOverlay() {
    const L = LEVELS[level], s = scale();
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    // The boundaries.
    ctx.strokeStyle = 'rgba(58,141,255,0.45)'; ctx.lineWidth = 2 * px;
    for (const bx of L.em === 'LR' ? [-AX, AX] : [-AX]) { const [X] = toS(bx, 0); ctx.beginPath(); ctx.moveTo(X, 0); ctx.lineTo(X, overlay.height); ctx.stroke(); }
    // The stations.
    const station = (st, values, ok, quiet) => {
      const [X, Y] = st.far !== undefined ? farAt(st.far) : toS(st.x, st.y);
      ctx.lineWidth = 2 * px;
      ctx.strokeStyle = ok.every(Boolean) ? '#5fd35f' : quiet ? '#ff5a5a' : '#fff';
      ctx.fillStyle = L.lams.length > 1 ? '#fff' : css(spectral(L.lams[0]));
      ctx.beginPath();
      if (quiet) { ctx.moveTo(X - 7 * px, Y - 7 * px); ctx.lineTo(X + 7 * px, Y + 7 * px); ctx.moveTo(X + 7 * px, Y - 7 * px); ctx.lineTo(X - 7 * px, Y + 7 * px); ctx.stroke(); }
      else { ctx.arc(X, Y, 8 * px, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); }
      if (st.far !== undefined) {                  // far off: an arrow outward
        const c = Math.cos(rad(st.far)), sn = -Math.sin(rad(st.far));
        ctx.beginPath(); ctx.moveTo(X + 13 * px * c, Y + 13 * px * sn); ctx.lineTo(X + 25 * px * c, Y + 25 * px * sn); ctx.stroke();
      }
      const right = X > overlay.width / 2;
      label(X, Y, values, L.lams, ok, right ? -16 * px : 16 * px, 4 * px);
    };
    L.targets.forEach((st, i) => station(st, res.t[i], res.t[i].map(v => v >= GOAL), false));
    L.quiet.forEach((st, i) => station(st, res.q[i], res.q[i].map(v => v <= res.qm), true));
    // The tools' handles.
    ctx.lineWidth = 2 * px;
    design.beams.forEach((b, i) => {
      const [X, Y] = handleAt(b), on = hot && hot.kind === 'beam' && hot.i === i;
      ctx.strokeStyle = on ? '#3a8dff' : 'rgba(255,255,255,0.9)';
      if (b.type === 'steer') {
        const [bx, by] = toS(...steerBase());
        ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(X, Y); ctx.stroke();
        const a = Math.atan2(Y - by, X - bx);
        ctx.beginPath(); ctx.moveTo(X, Y); ctx.lineTo(X - 12 * px * Math.cos(a - 0.4), Y - 12 * px * Math.sin(a - 0.4));
        ctx.moveTo(X, Y); ctx.lineTo(X - 12 * px * Math.cos(a + 0.4), Y - 12 * px * Math.sin(a + 0.4)); ctx.stroke();
      } else {
        ctx.beginPath(); ctx.arc(X, Y, 11 * px, 0, 2 * Math.PI);
        ctx.moveTo(X - 16 * px, Y); ctx.lineTo(X + 16 * px, Y); ctx.moveTo(X, Y - 16 * px); ctx.lineTo(X, Y + 16 * px); ctx.stroke();
      }
    });
    (design.nulls || []).forEach((p, i) => {
      const [X, Y] = toS(p.x, p.y), on = hot && hot.kind === 'null' && hot.i === i;
      ctx.strokeStyle = on ? '#3a8dff' : 'rgba(255,255,255,0.9)';
      ctx.beginPath(); ctx.arc(X, Y, 10 * px, 0, 2 * Math.PI); ctx.moveTo(X - 7 * px, Y + 7 * px); ctx.lineTo(X + 7 * px, Y - 7 * px); ctx.stroke();
    });
    // The emitters: brightness their amplitude, the hand their phase (the design colour's drive).
    const w = res.ws[Math.min(res.ws.length - 1, Math.floor(L.lams.length / 2))];
    res.em.forEach((e, n) => {
      const [X, Y] = toS(e.x, e.y), a = Math.hypot(w[2 * n], w[2 * n + 1]), ph = Math.atan2(w[2 * n + 1], w[2 * n]);
      ctx.fillStyle = `rgba(255,255,255,${0.15 + 0.85 * a})`;
      ctx.beginPath(); ctx.arc(X, Y, 7 * px, 0, 2 * Math.PI); ctx.fill();
      ctx.strokeStyle = '#06080c'; ctx.lineWidth = 2 * px;
      ctx.beginPath(); ctx.moveTo(X, Y); ctx.lineTo(X + 6 * px * Math.cos(ph), Y - 6 * px * Math.sin(ph)); ctx.stroke();
      if (n === sel) { ctx.strokeStyle = '#3a8dff'; ctx.beginPath(); ctx.arc(X, Y, 11 * px, 0, 2 * Math.PI); ctx.stroke(); }
    });
    ctx.lineWidth = px;
  }

  // ---------------------------------------------------------------- the panel
  const swatch = lam => `<span class="swatch" style="background:${css(spectral(lam))}"></span>`;
  const where = st => st.far !== undefined ? `far off at ${st.far}°` : `at (${st.x}, ${st.y}) nm`;
  function panel() {
    const L = LEVELS[level], hw = L.hw || {};
    const line = (st, vals, ok, need) => `<li class="${ok.every(Boolean) ? 'ok' : 'no'}">${ok.every(Boolean) ? '✓' : '·'} ${(L.words || ['receiver', 'eavesdropper'])[st.quiet ? 1 : 0]} ${where(st)}: ${vals.map((v, c) => `${swatch(L.lams[c])}${fmtDB(v)}`).join(' ')} (${need})</li>`;
    $('goals').innerHTML =
      L.targets.map((st, i) => line(st, res.t[i], res.t[i].map(v => v >= GOAL), `needs ${fmtDB(GOAL)} or more`)).join('') +
      L.quiet.map((st, i) => line({ ...st, quiet: true }, res.q[i], res.q[i].map(v => v <= res.qm), `must stay at ${fmtDB(res.qm)} or less`)).join('');
    const n = res.em.length;
    $('hardware').textContent = (L.em === 'LR' ? `${n} emitters, ${n / 2} on each boundary` : `${n} emitters on the left boundary`) +
      (L.place ? ' (drag them along it)' : '') +
      (hw.delays ? ' · true time delays' : hw.phaseOnly ? ` · full power only, ${hw.bits}-bit phase shifters` : ' · phase shifters');
    const dc = $('design-colour');
    dc.classList.toggle('hidden', !hw.pick);
    if (hw.pick) {
      const cur = design.lam || L.lams[1];
      dc.innerHTML = 'phase shifters set for ' + [460, 500, 540, 580, 620].map(l => `<button class="mode${l === cur ? ' on' : ''}" type="button" data-lam="${l}">${swatch(l)}${l} nm</button>`).join('');
      dc.querySelectorAll('button').forEach(b => b.addEventListener('click', () => { design.lam = +b.dataset.lam; solve(); }));
    }
    const count = t => t === 'null' ? (design.nulls || []).length : design.beams.filter(b => b.type === t).length;
    // (only the tools the level offers beyond the ones it starts with, which are fixed)
    const given = t => L.start.filter(b => b.type === t).length;
    $('tools').innerHTML = Object.entries(L.tools).filter(([t, m]) => m > given(t)).map(([t, m]) =>
      `<button class="mode" type="button" data-tool="${t}" ${count(t) >= m ? 'disabled' : ''}>Add ${t === 'steer' ? 'steered beam' : t} (${m - count(t)} left)</button>`).join('');
    $('tools').querySelectorAll('button').forEach(b => b.addEventListener('click', () => add(b.dataset.tool)));
    const many = design.beams.length > 1;
    $('beams').innerHTML = design.beams.map((b, i) =>
      `<div class="row"><span>${b.type === 'steer' ? `beam toward ${deg(b.th)}°` : `focus at (${Math.round(b.x)}, ${Math.round(b.y)})`}</span>` +
      (many ? `<label style="width:auto;flex:1">weight <input type="range" min="5" max="100" value="${Math.round(100 * b.weight)}" data-w="${i}"></label>` : '') +
      (b.fixed ? '' : `<button class="mode" type="button" data-rm="${i}">Remove</button>`) + '</div>').join('') +
      (design.nulls || []).map((p, i) => `<div class="row"><span>null at (${Math.round(p.x)}, ${Math.round(p.y)})</span><button class="mode" type="button" data-rmn="${i}">Remove</button></div>`).join('');
    $('beams').querySelectorAll('[data-w]').forEach(r => r.addEventListener('input', () => { design.beams[+r.dataset.w].weight = +r.value / 100; solve(); }));
    $('beams').querySelectorAll('[data-rm]').forEach(b => b.addEventListener('click', () => { design.beams.splice(+b.dataset.rm, 1); solve(); }));
    $('beams').querySelectorAll('[data-rmn]').forEach(b => b.addEventListener('click', () => { design.nulls.splice(+b.dataset.rmn, 1); solve(); }));
    const box = $('emitter');
    box.classList.toggle('hidden', sel < 0 || sel >= n);
    if (sel >= 0 && sel < n) {
      const ed = (design.edits || {})[sel] || {};
      $('emitter-title').textContent = `Emitter ${sel + 1}, by hand`;
      // How far out of step its light arrives at each station: the angle from the sum of all of it.
      const c0 = Math.min(res.ws.length - 1, Math.floor(L.lams.length / 2)), k = K(L.lams[c0]), w = res.ws[c0];
      const part = (st, m) => {
        const e = res.em[m];
        let hr, hi;
        if (st.far !== undefined) { const a = -k * (Math.cos(rad(st.far)) * e.x + Math.sin(rad(st.far)) * e.y); hr = Math.cos(a); hi = Math.sin(a); }
        else [hr, hi] = B.wave(k, Math.hypot(st.x - e.x, st.y - e.y));
        return [w[2 * m] * hr - w[2 * m + 1] * hi, w[2 * m] * hi + w[2 * m + 1] * hr];
      };
      const off = st => {
        let sr = 0, si = 0;
        for (let m = 0; m < n; m++) { const [a, b] = part(st, m); sr += a; si += b; }
        const [cr, ci] = part(st, sel), d = deg(Math.atan2(ci * sr - cr * si, cr * sr + ci * si));
        return `${d > 0 ? '+' : ''}${d}°`;
      };
      const words = L.words || ['receiver', 'eavesdropper'];
      $('emitter-arrive').innerHTML = [...L.targets.map(st => [words[0], st]), ...L.quiet.map(st => [words[1], st])]
        .map(([wd, st]) => `<div class="row muted">its light at the ${wd}: ${off(st)} from the sum</div>`).join('');
      $('emitter-phase').value = deg(ed.phase ?? 0); $('emitter-phase-v').textContent = `${deg(ed.phase ?? 0) > 0 ? '+' : ''}${deg(ed.phase ?? 0)}°`;
    }
    const last = level === LEVELS.length - 1;
    $('status').innerHTML = res.won ? `<span class="won">Level complete.${L.unlocks ? ` ${L.unlocks}` : ''}${last ? ' That was the last one.' : ''}</span>` : '';
    $('next').classList.toggle('hidden', !res.won || last);
  }
  const edit = (key, v) => {
    design.edits = design.edits || {};
    design.edits[sel] = { ...(design.edits[sel] || {}), [key]: v };
    solve();
  };
  $('emitter-phase').addEventListener('input', e => edit('phase', rad(+e.target.value)));
  $('emitter-reset').addEventListener('click', () => { if (design.edits) delete design.edits[sel]; solve(); });

  function levelButtons() {
    $('levels').innerHTML = '';
    LEVELS.forEach((L, i) => {
      const b = document.createElement('button');
      b.className = 'mode'; b.type = 'button'; b.textContent = `${i + 1}. ${L.name}`;
      b.disabled = i >= unlocked;
      b.setAttribute('aria-current', String(i === level));
      b.addEventListener('click', () => load(i));
      $('levels').appendChild(b);
    });
  }
  function load(i, fresh = false) {
    level = i; sel = -1; drag = null; hot = null;
    const L = LEVELS[i];
    design = !fresh && saved[i] ? JSON.parse(JSON.stringify(saved[i])) : { beams: JSON.parse(JSON.stringify(L.start)), nulls: [], edits: {} };
    // The level's own starting tools stay (they can be moved, not removed); a saved design missing
    // one gets it back.
    L.start.forEach((b, j) => {
      if (!design.beams[j] || design.beams[j].type !== b.type) design.beams.splice(j, 0, JSON.parse(JSON.stringify(b)));
      design.beams[j].fixed = true;
    });
    $('level-name').textContent = `${i + 1}. ${L.name}`;
    $('level-brief').textContent = L.brief;
    levelButtons();
    solve();
  }
  function add(t) {
    if (t === 'null') { design.nulls = design.nulls || []; design.nulls.push({ x: 0, y: -200 * design.nulls.length }); hot = { kind: 'null', i: design.nulls.length - 1 }; }
    else if (t === 'steer') { design.beams.push(steer(0)); hot = { kind: 'beam', i: design.beams.length - 1 }; }
    else { design.beams.push(focus(200 * design.beams.length - 200, 0)); hot = { kind: 'beam', i: design.beams.length - 1 }; }
    solve();
  }
  $('reset').addEventListener('click', () => { delete saved[level]; load(level, true); });
  $('next').addEventListener('click', () => load(Math.min(level + 1, LEVELS.length - 1)));

  // ---------------------------------------------------------------- dragging
  const pointer = e => { const b = overlay.getBoundingClientRect(); return [(e.clientX - b.left) * overlay.width / b.width, (e.clientY - b.top) * overlay.height / b.height]; };
  function hit(X, Y, slop) {
    let best = null, bd = slop * px;
    const near = (kind, i, [x, y]) => { const d = Math.hypot(x - X, y - Y); if (d < bd) { bd = d; best = { kind, i }; } };
    design.beams.forEach((b, i) => near('beam', i, handleAt(b)));
    (design.nulls || []).forEach((p, i) => near('null', i, toS(p.x, p.y)));
    res.em.forEach((e, i) => near('emitter', i, toS(e.x, e.y)));
    return best;
  }
  overlay.addEventListener('pointerdown', e => {
    const [X, Y] = pointer(e), h = hit(X, Y, e.pointerType === 'touch' ? 1.7 * HIT : HIT);
    hot = h;
    if (h && h.kind === 'emitter') sel = h.i;
    else if (!h) sel = -1;
    if (h) { drag = { id: e.pointerId }; try { overlay.setPointerCapture(e.pointerId); } catch (err) { /* (a synthetic event) */ } }
    panel();
  });
  overlay.addEventListener('pointermove', e => {
    if (!drag || e.pointerId !== drag.id || !hot) return;
    const L = LEVELS[level], [X, Y] = pointer(e);
    let [x, y] = toW(X, Y);
    if (hot.kind === 'emitter') {
      if (!L.place) return;                        // (fixed, except where placing them is the point)
      const ys = res.em.map(p => p.y);
      ys[hot.i] = Math.max(-SPAN / 2, Math.min(SPAN / 2, y));
      design.ys = ys;
    } else if (hot.kind === 'beam' && design.beams[hot.i].type === 'steer') {
      const [bx, by] = steerBase();
      design.beams[hot.i].th = Math.atan2(y - by, x - bx);
    } else {
      x = Math.max(-AX + 60, Math.min(AX - 60, x));
      const tgt = hot.kind === 'beam' ? design.beams[hot.i] : design.nulls[hot.i];
      tgt.x = x; tgt.y = y;
    }
    solve();
  });
  const endDrag = e => { if (drag && e.pointerId === drag.id) drag = null; };
  overlay.addEventListener('pointerup', endDrag);
  overlay.addEventListener('pointercancel', endDrag);

  // ---------------------------------------------------------------- size and frames
  const FIELD_RES = 0.75;     // the light is drawn at this many px per CSS px (it is smooth; this saves work)
  function resize() {
    const dpr = Math.min(2, window.devicePixelRatio || 1), b = stage.getBoundingClientRect();
    px = dpr;
    overlay.width = Math.round(b.width * dpr); overlay.height = Math.round(b.height * dpr);
    fieldCanvas.width = Math.round(b.width * FIELD_RES); fieldCanvas.height = Math.round(b.height * FIELD_RES);
  }
  new ResizeObserver(resize).observe(stage);
  resize();
  function frame(now) {
    drawField(now);
    drawOverlay();
    requestAnimationFrame(frame);
  }
  load(Math.min(unlocked - 1, LEVELS.length - 1));
  requestAnimationFrame(frame);
})();
