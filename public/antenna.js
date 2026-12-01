// The beamforming game (antenna.html): drive arrays of emitters, as the site's boundaries drive its
// light, to steer, focus and shape the light onto stations. The physics is in antenna-physics.js;
// this draws the light (WebGL2, a fragment shader summing every emitter's outgoing wave at each
// pixel), the emitters, the tools' handles and the stations over it, and runs the levels.
(function () {
  'use strict';
  const B = window.BeamPhysics, BL = window.BeamLevels;
  const { VIEW, AX, SPAN, GOAL, QUIET, MAXAUX, K, focus, steer, LEVELS, emitters, wallsFor, obstaclesFor, HW, scatterFor, makeDaily } = BL;
  const $ = id => document.getElementById(id);

  const MAXE = 24, MAXC = 3;  // emitters and colours the shader takes
  const HIT = 16;             // CSS px: how near a pointer must be to pick up a handle
  const RATE = 0.6;           // the light's cycles per second on screen, at 540 nm (slowed down)
  const STEER_LEN = 600;      // nm: a steered beam's arrow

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

  // ---------------------------------------------------------------- state
  // mode: a numbered level, today's challenge (daily) or the sandbox; LV() is what is being played.
  let mode = 'level', level = 0, design = null, sel = -1, drag = null, hot = null;
  const LV = () => mode === 'daily' ? daily.level : mode === 'sandbox' ? sandboxLevel() : LEVELS[level];
  const KEY = () => mode === 'daily' ? 'daily-' + daily.date : mode === 'sandbox' ? 'sandbox' : level;
  let unlocked = 1;
  const saved = {}, dailySolved = [];
  // The sandbox's settings: emitters, colours, hardware, walls, and the stations placed.
  const sb = { em: 'L8', lams: [540], hw: 'phase', walls: 'none', targets: [{ x: 300, y: 200 }], quiet: [] };
  try {
    unlocked = Math.max(1, Math.min(LEVELS.length, +localStorage.getItem('beam4-unlocked') || 1));
    dailySolved.push(...JSON.parse(localStorage.getItem('beam-daily-solved') || '[]'));
    Object.assign(sb, JSON.parse(localStorage.getItem('beam-sandbox') || '{}'));
    Object.assign(saved, JSON.parse(localStorage.getItem('beam4-designs') || '{}'));
  } catch (e) { /* not stored */ }
  const store = () => {
    try {
      localStorage.setItem('beam4-unlocked', String(unlocked)); localStorage.setItem('beam4-designs', JSON.stringify(saved));
      localStorage.setItem('beam-daily-solved', JSON.stringify(dailySolved.slice(-400))); localStorage.setItem('beam-sandbox', JSON.stringify(sb));
    } catch (e) { /* not stored */ }
  };

  // The drive and the readings now.
  let res = null;
  function solve() {
    const L = LV(), r = BL.evaluate(L, design), { em, ws, scs } = r;
    // The obstacles' sources' strengths for this drive: sum_n w_n A[n], per colour (for the shader).
    const aux = scs ? scs.map((sc, c) => { const a = new Float64Array(2 * sc.src.length); em.forEach((e, n) => { const wr = ws[c][2 * n], wi = ws[c][2 * n + 1], An = sc.A[n]; for (let j = 0; j < sc.src.length; j++) { a[2 * j] += wr * An[2 * j] - wi * An[2 * j + 1]; a[2 * j + 1] += wr * An[2 * j + 1] + wi * An[2 * j]; } }); return a; }) : null;
    const won = !L.sandbox && r.pass;
    res = { ...r, aux, won, qm: QUIET };
    if (mode === 'level' && won && level + 1 >= unlocked && level + 1 < LEVELS.length) { unlocked = level + 2; levelButtons(); }
    if (mode === 'daily' && won && !dailySolved.includes(daily.date)) { dailySolved.push(daily.date); levelButtons(); }
    saved[KEY()] = design;
    store();
    panel();
  }

  // ---------------------------------------------------------------- the light (WebGL2)
  const fieldCanvas = $('ant-field'), overlay = $('overlay'), stage = $('stage');
  const gl = fieldCanvas.getContext('webgl2', { antialias: false });
  if (!gl) $('no-gl').classList.remove('hidden');
  const BESSEL = `float J0(float x) {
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
`;
  const MOST_N = 256;          // the most-light map's texels a side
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
uniform int naux;                        // obstacles' sources: AUX (j, c) = x, y, strength (re, im)
uniform highp sampler2D AUX;
uniform int useMost;                     // with obstacles, the most light there could be is MOST
uniform highp sampler2D MOST;            //   (per colour, r g b) over the world rectangle mostRect
uniform vec4 mostRect;
uniform int nimg, nwall;                 // the emitters' mirror images (see images()), and the walls:
uniform vec4 img[${B.IMG_MAX}];          //   x -> img.x x + img.y, y -> img.z y + img.w,
uniform float imc[${B.IMG_MAX}];         //   times imc; walls (axis: 0 x, 1 y; where), the
uniform vec2 wall[4];                    //   room the side of each with the middle in it
uniform int nt;                          // receivers at spots, for the pass line:
uniform vec2 tpos[3];                    //   where, and the share of the most light that just passes
uniform float tthr[3];
${BESSEL}
void main() {
  vec2 p = (gl_FragCoord.xy - 0.5 * res) * view;   // nm from the middle, y up
  for (int j = 0; j < 4; j++) {                      // beyond a wall: the wall
    if (j >= nwall) break;
    float v = wall[j].x < 0.5 ? p.x : p.y;
    if ((v - wall[j].y) * (0.0 - wall[j].y) < 0.0) { o = vec4(0.11, 0.12, 0.14, 1.0); return; }
  }
  vec3 e = vec3(0.0), line = vec3(0.0);
  for (int c = 0; c < ${MAXC}; c++) {
    if (c >= nc) break;
    vec2 u = vec2(0.0);
    float m = 0.0, dm = 1e9;                         // the most light there could be: sum |H|
    for (int n = 0; n < ${MAXE}; n++) {
      if (n >= ne) break;
      dm = min(dm, length(p - pos[n]));
      vec2 h = vec2(0.0);                            // sum over images: imc (i / 4) H0(k r)
      for (int j = 0; j < ${B.IMG_MAX}; j++) {
        if (j >= nimg) break;
        vec2 q = vec2(img[j].x * pos[n].x + img[j].y, img[j].z * pos[n].y + img[j].w);
        float x = k[c] * max(length(p - q), ${B.NEAR.toFixed(1)});
        h += imc[j] * 0.25 * vec2(-Y0(x), J0(x));
      }
      vec2 w = cur[c * ${MAXE} + n];
      u += vec2(w.x * h.x - w.y * h.y, w.x * h.y + w.y * h.x);
      m += length(h);
    }
    for (int j = 0; j < ${MAXAUX}; j++) {            // the obstacles' sources
      if (j >= naux) break;
      vec4 a = texelFetch(AUX, ivec2(j, c), 0);
      float x = k[c] * max(length(p - a.xy), ${B.NEAR.toFixed(1)});
      vec2 h = 0.25 * vec2(-Y0(x), J0(x));
      u += vec2(a.z * h.x - a.w * h.y, a.z * h.y + a.w * h.x);
    }
    if (useMost == 1) { vec4 mm = texture(MOST, (p - mostRect.xy) / (mostRect.zw - mostRect.xy)); m = c == 0 ? mm.r : c == 1 ? mm.g : mm.b; }
    float ia = dot(u, u) / (m * m), r = ia;          // of the most there could be; time-averaged
    if (avg < 0.5) { float v = u.x * cos(wt[c]) + u.y * sin(wt[c]); r = 2.0 * v * v / (m * m); }
    e += col[c] * sqrt(clamp(r, 0.0, 1.0)) * (nc > 1 ? 0.75 : 1.0);
    if (nt > 0) {                                    // the pass line: a receiver here would read
      float lt = 0.0, ws = 0.0;                      //   just the goal: the receivers' marks blended
      for (int j = 0; j < 3; j++) {                  //   by 1 / distance^4 (each exact at its receiver,
        if (j >= nt) break;                          //   no seams between them), ~1.5 px wide
        float dd = max(length(p - tpos[j]), 1.0), wj = 1.0 / (dd * dd * dd * dd);
        lt += wj * log(tthr[j]); ws += wj;
      }
      float d = log(max(ia, 1e-30)) - lt / ws;
      float a = 1.0 - smoothstep(0.75, 1.75, abs(d) / max(fwidth(d), 1e-6));
      a *= smoothstep(200.0, 300.0, dm);             // (not right by an emitter, where it alone counts)
      line = max(line, a * mix(col[c], vec3(1.0), 0.6));
    }
  }
  o = vec4(clamp(max(e, line * 0.9), 0.0, 1.0), 1.0);
}`;
  // The most light there could be at each point with obstacles, sum_n |emitter n's light there|,
  // each with the obstacles' answer to it: rendered once per geometry into MOST (r g b per colour).
  const FS_MOST = `#version 300 es
precision highp float;
out vec4 o;
uniform vec2 res;
uniform vec4 rect;
uniform int ne, nc, naux;
uniform vec2 pos[${MAXE}];
uniform float k[${MAXC}];
uniform highp sampler2D AUX, AN;                  // AN (j, c * MAXE + n): emitter n's sources' strengths
${BESSEL}
void main() {
  vec2 p = mix(rect.xy, rect.zw, gl_FragCoord.xy / res);
  vec3 out3 = vec3(1.0);
  for (int c = 0; c < ${MAXC}; c++) {
    if (c >= nc) break;
    float m = 0.0;
    for (int n = 0; n < ${MAXE}; n++) {
      if (n >= ne) break;
      float x = k[c] * max(length(p - pos[n]), ${B.NEAR.toFixed(1)});
      vec2 g = 0.25 * vec2(-Y0(x), J0(x));
      for (int j = 0; j < ${MAXAUX}; j++) {
        if (j >= naux) break;
        vec2 s = texelFetch(AUX, ivec2(j, 0), 0).xy, a = texelFetch(AN, ivec2(j, c * ${MAXE} + n), 0).xy;
        float y = k[c] * max(length(p - s), ${B.NEAR.toFixed(1)});
        vec2 h = 0.25 * vec2(-Y0(y), J0(y));
        g += vec2(a.x * h.x - a.y * h.y, a.x * h.y + a.y * h.x);
      }
      m += length(g);
    }
    if (c == 0) out3.r = m; else if (c == 1) out3.g = m; else out3.b = m;
  }
  o = vec4(out3, 1.0);
}`;
  let prog = null, progMost = null, auxTex = null, anTex = null, mostTex = null, mostFbo = null, mostKey = '';
  const U = {}, UM = {};
  const canMost = !!(gl && gl.getExtension('EXT_color_buffer_float'));
  if (gl) {
    const sh = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x)); return x; };
    prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, '#version 300 es\nin vec2 p;\nvoid main(){ gl_Position = vec4(p, 0.0, 1.0); }'));
    gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
    gl.bindAttribLocation(prog, 0, 'p');
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    for (const n of ['res', 'view', 'avg', 'ne', 'nc', 'pos', 'cur', 'k', 'wt', 'col', 'nt', 'tpos', 'tthr', 'nimg', 'img', 'imc', 'nwall', 'wall', 'naux', 'AUX', 'useMost', 'MOST', 'mostRect']) U[n] = gl.getUniformLocation(prog, n);
    progMost = gl.createProgram();
    gl.attachShader(progMost, sh(gl.VERTEX_SHADER, '#version 300 es\nin vec2 p;\nvoid main(){ gl_Position = vec4(p, 0.0, 1.0); }'));
    gl.attachShader(progMost, sh(gl.FRAGMENT_SHADER, FS_MOST));
    gl.bindAttribLocation(progMost, 0, 'p');
    gl.linkProgram(progMost);
    if (!gl.getProgramParameter(progMost, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(progMost));
    for (const n of ['res', 'rect', 'ne', 'nc', 'naux', 'pos', 'k', 'AUX', 'AN']) UM[n] = gl.getUniformLocation(progMost, n);
    const tex = (w, h, ifmt, fmt, filter) => {
      const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, ifmt, w, h, 0, fmt, gl.FLOAT, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return t;
    };
    auxTex = tex(MAXAUX, MAXC, gl.RGBA32F, gl.RGBA, gl.NEAREST);
    anTex = tex(MAXAUX, MAXC * MAXE, gl.RG32F, gl.RG, gl.NEAREST);
    if (canMost) {
      mostTex = tex(MOST_N, MOST_N, gl.RGBA16F, gl.RGBA, gl.LINEAR);
      mostFbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, mostFbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, mostTex, 0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }
    gl.bindVertexArray(gl.createVertexArray());
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  }
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');

  // The obstacles' sources this frame (AUX), and the most-light map when the geometry or view changed.
  let mostFor = null;
  function obstaclesGL(L, em, nc, ne) {
    const scs = res.scs, nax = scs ? Math.min(MAXAUX, scs[0].src.length) : 0;
    if (!nax) return { nax: 0, useMost: 0 };
    const data = new Float32Array(4 * MAXAUX * MAXC);
    scs.forEach((sc, c) => { for (let j = 0; j < nax; j++) data.set([sc.src[j][0], sc.src[j][1], res.aux[c][2 * j], res.aux[c][2 * j + 1]], 4 * (c * MAXAUX + j)); });
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, auxTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, MAXAUX, MAXC, gl.RGBA, gl.FLOAT, data);
    const hw = overlay.width / 2 / scale(), hh = overlay.height / 2 / scale(), rect = [-hw, -hh, hw, hh];
    if (!canMost) return { nax, useMost: 0, rect };
    if (!mostFor || mostFor.sc !== scs[0] || mostFor.rect !== rect.join()) {
      mostFor = { sc: scs[0], rect: rect.join() };
      const an = new Float32Array(2 * MAXAUX * MAXC * MAXE);
      scs.forEach((sc, c) => sc.A.forEach((A, n) => { for (let j = 0; j < nax; j++) { an[2 * ((c * MAXE + n) * MAXAUX + j)] = A[2 * j]; an[2 * ((c * MAXE + n) * MAXAUX + j) + 1] = A[2 * j + 1]; } }));
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, anTex);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, MAXAUX, MAXC * MAXE, gl.RG, gl.FLOAT, an);
      gl.useProgram(progMost);
      gl.bindFramebuffer(gl.FRAMEBUFFER, mostFbo); gl.viewport(0, 0, MOST_N, MOST_N);
      const pos = new Float32Array(2 * MAXE), k = new Float32Array(MAXC);
      em.slice(0, ne).forEach((e, n) => { pos[2 * n] = e.x; pos[2 * n + 1] = e.y; });
      L.lams.slice(0, nc).forEach((lam, c) => { k[c] = K(lam); });
      gl.uniform2f(UM.res, MOST_N, MOST_N); gl.uniform4f(UM.rect, ...rect);
      gl.uniform1i(UM.ne, ne); gl.uniform1i(UM.nc, nc); gl.uniform1i(UM.naux, nax);
      gl.uniform2fv(UM.pos, pos); gl.uniform1fv(UM.k, k);
      gl.uniform1i(UM.AUX, 0); gl.uniform1i(UM.AN, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, mostTex);
    return { nax, useMost: 1, rect };
  }

  function drawField(now) {
    if (!gl) return;
    const L = LV(), em = res.em, nc = Math.min(MAXC, L.lams.length), ne = Math.min(MAXE, em.length);
    const ob = obstaclesGL(L, em, nc, ne);
    gl.viewport(0, 0, fieldCanvas.width, fieldCanvas.height);
    gl.useProgram(prog);
    gl.uniform1i(U.naux, ob.nax); gl.uniform1i(U.AUX, 0); gl.uniform1i(U.useMost, ob.useMost); gl.uniform1i(U.MOST, 2);
    if (ob.rect) gl.uniform4f(U.mostRect, ...ob.rect);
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
    const imgs = res.imgs, im = new Float32Array(4 * B.IMG_MAX), ic = new Float32Array(B.IMG_MAX), wl = new Float32Array(8), walls = L.walls || [];
    imgs.forEach((m, j) => { im.set([m.sx, m.tx, m.sy, m.ty], 4 * j); ic[j] = m.c; });
    walls.forEach((w, j) => { wl[2 * j] = w.axis === 'x' ? 0 : 1; wl[2 * j + 1] = w.at; });
    gl.uniform1i(U.nimg, imgs.length); gl.uniform4fv(U.img, im); gl.uniform1fv(U.imc, ic);
    gl.uniform1i(U.nwall, walls.length); gl.uniform2fv(U.wall, wl);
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
  const steerBase = () => LV().em === 'LR' ? [0, 0] : [-AX, 0];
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
    const L = LV(), s = scale();
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    // The boundaries.
    ctx.strokeStyle = 'rgba(58,141,255,0.45)'; ctx.lineWidth = 2 * px;
    for (const bx of L.em === 'LR' ? [-AX, AX] : [-AX]) { const [X] = toS(bx, 0); ctx.beginPath(); ctx.moveTo(X, 0); ctx.lineTo(X, overlay.height); ctx.stroke(); }
    // The walls: a hard mirror solid, a soft one dashed, a partial one dotted; each named.
    ctx.font = `${12 * px}px ui-monospace, Menlo, Consolas, monospace`;
    for (const w of L.walls || []) {
      const [X, Y] = toS(w.axis === 'x' ? w.at : 0, w.axis === 'y' ? w.at : 0);
      ctx.strokeStyle = '#c9d1db'; ctx.lineWidth = 3 * px;
      ctx.setLineDash(w.kind === 'soft' ? [10 * px, 6 * px] : w.kind === 'partial' ? [2 * px, 6 * px] : []);
      ctx.beginPath();
      if (w.axis === 'x') { ctx.moveTo(X, 0); ctx.lineTo(X, overlay.height); } else { ctx.moveTo(0, Y); ctx.lineTo(overlay.width, Y); }
      ctx.stroke(); ctx.setLineDash([]);
      const name = { hard: 'hard mirror', soft: 'soft mirror (flips the light)', partial: 'half mirror' }[w.kind];
      ctx.fillStyle = '#c9d1db';
      if (w.axis === 'x') { ctx.save(); ctx.translate(X + (w.at > 0 ? 16 : -6) * px, overlay.height / 2); ctx.rotate(Math.PI / 2); ctx.fillText(name, -ctx.measureText(name).width / 2, 0); ctx.restore(); }
      else ctx.fillText(name, overlay.width / 2 - ctx.measureText(name).width / 2, Y + (w.at > 0 ? -8 : 18) * px);
    }
    // Obstacles: filled, their edge by kind (hard solid, soft dashed, partial dotted, absorbing dark).
    for (const ob of L.obstacles || []) {
      ctx.beginPath();
      ob.poly.forEach(([x, y], i) => { const [X, Y] = toS(x, y); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); });
      ctx.closePath();
      ctx.fillStyle = '#1b1e23'; ctx.fill();
      ctx.strokeStyle = ob.kind === 'absorbing' ? '#5b6370' : '#c9d1db'; ctx.lineWidth = 2 * px;
      ctx.setLineDash(ob.kind === 'soft' ? [8 * px, 5 * px] : ob.kind === 'partial' ? [2 * px, 5 * px] : []);
      ctx.stroke(); ctx.setLineDash([]);
    }
    ctx.lineWidth = 2 * px;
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
    L.targets.forEach((st, i) => station(st, res.t[i], res.t[i].map(v => v >= st.best + GOAL), false));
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
    const L = LV(), hw = L.hw || {};
    const line = (st, vals, ok, need) => `<li class="${ok.every(Boolean) ? 'ok' : 'no'}">${ok.every(Boolean) ? '✓' : '·'} ${(L.words || ['receiver', 'eavesdropper'])[st.quiet ? 1 : 0]} ${where(st)}: ${vals.map((v, c) => `${swatch(L.lams[c])}${fmtDB(v)}`).join(' ')} (${need})</li>`;
    if (L.sandbox) {
      const one = (st, vals, kind, i) => `<li>${kind} at (${Math.round(st.x)}, ${Math.round(st.y)}): ${vals.map((v, c) => `${swatch(L.lams[c])}${fmtDB(v)}`).join(' ')} <button class="mode" type="button" data-rmst="${kind === 'receiver' ? 't' : 'q'}${i}">Remove</button></li>`;
      $('goals').innerHTML = L.targets.map((st, i) => one(st, res.t[i], 'receiver', i)).join('') + L.quiet.map((st, i) => one(st, res.q[i], 'eavesdropper', i)).join('');
      $('goals').querySelectorAll('[data-rmst]').forEach(b => b.addEventListener('click', () => {
        const k = b.dataset.rmst; (k[0] === 't' ? sb.targets : sb.quiet).splice(+k.slice(1), 1); solve();
      }));
    } else $('goals').innerHTML =
      L.targets.map((st, i) => line(st, res.t[i], res.t[i].map(v => v >= st.best + GOAL), `needs ${fmtDB(st.best + GOAL)} or more`)).join('') +
      L.quiet.map((st, i) => line({ ...st, quiet: true }, res.q[i], res.q[i].map(v => v <= res.qm), `must stay at ${fmtDB(res.qm)} or less`)).join('');
    const n = res.em.length;
    $('hardware').textContent = (L.em === 'LR' ? `${n} emitters, ${n / 2} on each boundary` : `${n} emitters on the left boundary`) +
      (L.place ? ' (drag them along it)' : '') +
      (hw.delays ? ' · true time delays' : hw.phaseOnly ? ` · full power only, ${hw.bits}-bit phase shifters` : ' · phase shifters') +
      (L.obstacles && L.obstacles.length ? ' · obstacles: ' + [...new Set(L.obstacles.map(o => ({ hard: 'hard (solid edge)', soft: 'soft (dashed)', partial: 'half-reflecting (dotted)', absorbing: 'absorbing (dark edge)' })[o.kind]))].join(', ') : '');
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
      const gs = new Map();
      const part = (st, m) => {
        const e = res.em[m];
        let hr, hi;
        if (st.far !== undefined) { const a = -k * (Math.cos(rad(st.far)) * e.x + Math.sin(rad(st.far)) * e.y); hr = Math.cos(a); hi = Math.sin(a); }
        else { if (!gs.has(st)) gs.set(st, res.gfun(st, c0)); const g = gs.get(st); hr = g[2 * m]; hi = g[2 * m + 1]; }   // (walls, obstacles)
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
    const last = mode !== 'level' || level === LEVELS.length - 1;
    $('status').innerHTML = !res.won ? '' : mode === 'daily' ? '<span class="won">Today\'s challenge solved. A new one comes tomorrow.</span>'
      : `<span class="won">Level complete.${L.unlocks ? ` ${L.unlocks}` : ''}${level === LEVELS.length - 1 ? ' That was the last one.' : ''}</span>`;
    $('next').classList.toggle('hidden', !res.won || last);
    $('sandbox').classList.toggle('hidden', mode !== 'sandbox');
    // The leaderboard: this design's score (the weakest receiver), valid if every eavesdropper holds.
    $('board').classList.toggle('hidden', !boardId());
    $('my-score').textContent = `your score ${fmtDB(res.score)}${res.valid ? '' : ' (an eavesdropper hears too much)'}`;
    $('lb-submit').disabled = !res.valid;
  }
  const edit = (key, v) => {
    design.edits = design.edits || {};
    design.edits[sel] = { ...(design.edits[sel] || {}), [key]: v };
    solve();
  };
  $('emitter-phase').addEventListener('input', e => edit('phase', rad(+e.target.value)));
  $('emitter-reset').addEventListener('click', () => { if (design.edits) delete design.edits[sel]; solve(); });

  const DAILY_AFTER = LEVELS.findIndex(L => L.name === 'Cancel') + 1;   // the daily opens once Cancel is done: every tool unlocked
  function levelButtons() {
    $('levels').innerHTML = '';
    const button = (text, on, disabled, go, title) => {
      const b = document.createElement('button');
      b.className = 'mode'; b.type = 'button'; b.textContent = text; b.disabled = disabled;
      if (title) b.title = title;
      b.setAttribute('aria-current', String(on));
      b.addEventListener('click', go);
      $('levels').appendChild(b);
    };
    LEVELS.forEach((L, i) => button(`${i + 1}. ${L.name}`, mode === 'level' && i === level, i >= unlocked, () => { mode = 'level'; load(i); }));
    const today = dateKey();
    button(`Daily${dailySolved.includes(today) ? ' ✓' : ''}`, mode === 'daily', unlocked <= DAILY_AFTER, startDaily, unlocked <= DAILY_AFTER ? `Opens after level ${DAILY_AFTER}` : '');
    button('Sandbox', mode === 'sandbox', false, () => { mode = 'sandbox'; load(0); });
  }
  // The page's address names what is shown (#daily, #sandbox, #level-N), so it can be shared.
  const hashNow = () => mode === 'daily' ? '#daily' : mode === 'sandbox' ? '#sandbox' : `#level-${level + 1}`;
  function load(i, fresh = false) {
    setTimeout(() => { if (location.hash !== hashNow()) history.replaceState(null, '', hashNow()); });
    if (mode === 'level') level = i;
    sel = -1; drag = null; hot = null;
    const L = LV(), k = KEY();
    design = !fresh && saved[k] ? JSON.parse(JSON.stringify(saved[k])) : { beams: JSON.parse(JSON.stringify(L.start)), nulls: [], edits: {} };
    // The level's own starting tools stay (they can be moved, not removed); a saved design missing
    // one gets it back.
    L.start.forEach((b, j) => {
      if (!design.beams[j] || design.beams[j].type !== b.type) design.beams.splice(j, 0, JSON.parse(JSON.stringify(b)));
      design.beams[j].fixed = true;
    });
    $('level-name').textContent = mode === 'level' ? `${i + 1}. ${L.name}` : L.name;
    $('level-brief').textContent = L.brief;
    if (mode === 'sandbox') sbControls();
    $('lb-msg').textContent = ''; $('lb-list').innerHTML = '';
    fetchBoard();
    levelButtons();
    solve();
  }
  function add(t) {
    if (t === 'null') { design.nulls = design.nulls || []; design.nulls.push({ x: 0, y: -200 * design.nulls.length }); hot = { kind: 'null', i: design.nulls.length - 1 }; }
    else if (t === 'steer') { design.beams.push(steer(0)); hot = { kind: 'beam', i: design.beams.length - 1 }; }
    else { design.beams.push(focus(200 * design.beams.length - 200, 0)); hot = { kind: 'beam', i: design.beams.length - 1 }; }
    solve();
  }
  $('reset').addEventListener('click', () => { delete saved[KEY()]; load(level, true); });
  $('next').addEventListener('click', () => load(Math.min(level + 1, LEVELS.length - 1)));

  // ---------------------------------------------------------------- leaderboard (leaderboard/server.mjs)
  // A board per level (by name) and per day's challenge; the server works the score out itself. It
  // runs on fly.io (the page's leaderboard-api meta), or locally on port 8790 when the page is local.
  const API = /^(localhost|127\.0\.0\.1)$/.test(location.hostname) ? 'http://127.0.0.1:8790'
    : (document.querySelector('meta[name="leaderboard-api"]') || {}).content || '';
  const boardId = () => mode === 'level' ? 'level:' + LEVELS[level].name : mode === 'daily' && daily ? 'daily:' + daily.date : null;
  let myName = '';
  try { myName = localStorage.getItem('beam-name') || ''; } catch (e) { /* none */ }
  $('lb-name').value = myName;
  function showBoard(top) {
    $('lb-list').innerHTML = top.length ? top.map(e => `<li class="${e.name === myName ? 'me' : ''}">${e.name.replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c])} · ${fmtDB(e.score)}</li>`).join('')
      : '<li class="muted">No scores yet.</li>';
  }
  async function fetchBoard() {
    const b = boardId();
    if (!b) return;
    try {
      const r = await fetch(API + '/api/board?b=' + encodeURIComponent(b));
      if (!r.ok) throw new Error(r.status);
      const j = await r.json();
      if (boardId() === b) showBoard(j.top);
    } catch (e) { $('lb-list').innerHTML = ''; $('lb-msg').textContent = 'The leaderboard is unavailable here.'; }
  }
  $('lb-submit').addEventListener('click', async () => {
    const b = boardId(), name = $('lb-name').value.trim();
    if (!b) return;
    if (!name) { $('lb-msg').textContent = 'Enter a name first.'; return; }
    myName = name;
    try { localStorage.setItem('beam-name', name); } catch (e) { /* not stored */ }
    const clean = JSON.parse(JSON.stringify(design));
    clean.beams = clean.beams.map(({ fixed, ...bm }) => bm);
    $('lb-msg').textContent = 'Checking your design…';
    try {
      const r = await fetch(API + '/api/score', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ board: b, name, design: clean }) });
      const j = await r.json();
      if (!r.ok) { $('lb-msg').textContent = j.error || 'Not accepted.'; return; }
      $('lb-msg').textContent = `Scored ${fmtDB(j.score)}. Your best here: ${fmtDB(j.best)}, rank ${j.rank}.`;
      fetchBoard();
    } catch (e) { $('lb-msg').textContent = 'The leaderboard is unavailable here.'; }
  });

  // ---------------------------------------------------------------- sandbox and daily challenge
  function sandboxLevel() {
    return { name: 'Sandbox', sandbox: true, lams: sb.lams, em: sb.em, place: sb.em === 'S5', hw: HW[sb.hw](sb.lams), walls: wallsFor(sb.walls, sb.em), obstacles: obstaclesFor(sb.walls),
      tools: { focus: 4, steer: 2, null: 3 }, start: [], targets: sb.targets.map(t => ({ ...t, best: 0 })), quiet: sb.quiet,
      brief: 'Anything goes. Readings are the light at each station of the most this array could put there.' };
  }
  const sbSet = (k, v) => { sb[k] = v; design.ys = undefined; design.edits = {}; sel = -1; solve(); };
  $('sb-em').addEventListener('change', e => sbSet('em', e.target.value));
  $('sb-hw').addEventListener('change', e => sbSet('hw', e.target.value));
  $('sb-walls').addEventListener('change', e => sbSet('walls', e.target.value));
  document.querySelectorAll('[data-sb-lam]').forEach(c => c.addEventListener('change', () => {
    const lams = [...document.querySelectorAll('[data-sb-lam]')].filter(x => x.checked).map(x => +x.dataset.sbLam);
    if (!lams.length) { c.checked = true; return; }   // (at least one colour)
    sbSet('lams', lams);
  }));
  $('sb-add-t').addEventListener('click', () => { sb.targets.push({ x: 200, y: -200 + 150 * sb.targets.length }); solve(); });
  $('sb-add-q').addEventListener('click', () => { sb.quiet.push({ x: 400, y: 300 - 150 * sb.quiet.length }); solve(); });
  const sbControls = () => {
    $('sb-em').value = sb.em; $('sb-hw').value = sb.hw; $('sb-walls').value = sb.walls;
    document.querySelectorAll('[data-sb-lam]').forEach(x => { x.checked = sb.lams.includes(+x.dataset.sbLam); });
  };

  // The daily challenge: made from the date (the same for everyone), then its best worked out here
  // by the same kind of optimizer the levels were calibrated with, seeded from the date too.
  const dateKey = () => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`; };
  let daily = null;
  let making = false;
  async function startDaily() {
    const date = dateKey();
    if (making) return;
    if (!daily || daily.date !== date) {
      let cached = null;
      try { cached = JSON.parse(localStorage.getItem('beam-daily2-level') || 'null'); } catch (e) { /* none */ }
      if (cached && cached.date === date) daily = cached;
      else {
        $('level-name').textContent = 'Daily'; $('level-brief').textContent = 'Working out today\'s challenge…';
        making = true;
        const made = { date, level: await makeDaily(date) };   // (the current level stays on meanwhile)
        making = false;
        daily = made;
        try { localStorage.setItem('beam-daily2-level', JSON.stringify(daily)); } catch (e) { /* not stored */ }
      }
    }
    mode = 'daily';
    load(0);
  }

  // ---------------------------------------------------------------- dragging
  const pointer = e => { const b = overlay.getBoundingClientRect(); return [(e.clientX - b.left) * overlay.width / b.width, (e.clientY - b.top) * overlay.height / b.height]; };
  function hit(X, Y, slop) {
    let best = null, bd = slop * px;
    const near = (kind, i, [x, y]) => { const d = Math.hypot(x - X, y - Y); if (d < bd) { bd = d; best = { kind, i }; } };
    design.beams.forEach((b, i) => near('beam', i, handleAt(b)));
    (design.nulls || []).forEach((p, i) => near('null', i, toS(p.x, p.y)));
    res.em.forEach((e, i) => near('emitter', i, toS(e.x, e.y)));
    if (mode === 'sandbox') { sb.targets.forEach((p, i) => near('target', i, toS(p.x, p.y))); sb.quiet.forEach((p, i) => near('quiet', i, toS(p.x, p.y))); }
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
    const L = LV(), [X, Y] = pointer(e);
    let [x, y] = toW(X, Y);
    if (hot.kind === 'emitter') {
      if (!L.place) return;                        // (fixed, except where placing them is the point)
      const ys = res.em.map(p => p.y);
      ys[hot.i] = Math.max(-SPAN / 2, Math.min(SPAN / 2, y));
      design.ys = ys;
    } else if (hot.kind === 'target' || hot.kind === 'quiet') {     // (the sandbox's stations)
      const p = (hot.kind === 'target' ? sb.targets : sb.quiet)[hot.i];
      p.x = Math.max(-AX + 100, Math.min(AX - 60, x)); p.y = Math.max(-VIEW + 50, Math.min(VIEW - 50, y));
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
  // Start where the address says: #daily (open to anyone with the link: the daily brings its own
  // tools), #sandbox, #level-N (if unlocked); else the furthest level reached.
  function fromHash() {
    const h = location.hash.slice(1), m = /^level-(\d+)$/.exec(h);
    if (h === 'daily') { if (mode !== 'daily') startDaily(); return; }
    if (h === 'sandbox') { mode = 'sandbox'; load(0); return; }
    mode = 'level';
    load(m && +m[1] >= 1 && +m[1] <= unlocked ? +m[1] - 1 : Math.min(unlocked - 1, LEVELS.length - 1));
  }
  addEventListener('hashchange', () => { if (location.hash !== hashNow()) fromHash(); });
  if (location.hash === '#daily') load(Math.min(unlocked - 1, LEVELS.length - 1));   // (something to show while it is made)
  fromHash();
  requestAnimationFrame(frame);
})();
