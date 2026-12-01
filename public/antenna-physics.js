// The beamforming game's physics: emitters (line sources of the site's 2D scalar light, standing
// out of the screen) driven by ideal current sources, so each one's current is what the drive sets
// (no coupling between them changes it). Emitter n with current w_n sends w_n (i/4) H0(k r) into
// the plane (H0 = J0 + i Y0, the outgoing 2D wave; time e^{-i omega t}), and the light at a point
// is the sum. Every emitter's amplifier is capped at |w_n| <= 1, so the most light the array can
// put at a point is (sum_n |(i/4) H0(k r_n)|)^2, all of it arriving in step: each reading is the
// light there relative to that, in dB (0 dB: the best this array can do there).
//
// The drive is built from beamforming tools, each a standard technique:
//   focus at a point: w_n = e^{-i k d_n} (d_n its distance from emitter n): the path delays undone,
//     so the light from every emitter arrives in step (time reversal);
//   steer toward a direction u: w_n = e^{i k u.r_n}: a plane wave's phase ramp (focus far off);
//   several at once: their drives added, each with its weight;
//   nulls: the drive projected so that no light arrives at each null point;
//   then scaled so the strongest emitter is at full amplitude (the cap), and per-emitter phase
//   edits applied; phase-only arrays keep only each emitter's phase; b-bit phase shifters
//   round it to 2^b steps.
// Phase shifters give an emitter the same phase at every colour, so a drive worked out for one
// colour (the design colour) is wrong for the others: their beams land elsewhere (beam squint).
// True time delays give each colour the phase k_c tau of a delay tau (a path, in nm), so a drive
// made of delays works for every colour at once.
(function (root) {
  'use strict';

  // Bessel functions J0, Y0 (Numerical Recipes' rational approximations, error ~1e-8).
  function J0(x) {
    const ax = Math.abs(x);
    if (ax < 8) {
      const y = x * x;
      const a = 57568490574.0 + y * (-13362590354.0 + y * (651619640.7 + y * (-11214424.18 + y * (77392.33017 + y * (-184.9052456)))));
      const b = 57568490411.0 + y * (1029532985.0 + y * (9494680.718 + y * (59272.64853 + y * (267.8532712 + y))));
      return a / b;
    }
    const z = 8 / ax, y = z * z, xx = ax - 0.785398164;
    const a = 1 + y * (-0.1098628627e-2 + y * (0.2734510407e-4 + y * (-0.2073370639e-5 + y * 0.2093887211e-6)));
    const b = -0.1562499995e-1 + y * (0.1430488765e-3 + y * (-0.6911147651e-5 + y * (0.7621095161e-6 - y * 0.934935152e-7)));
    return Math.sqrt(0.636619772 / ax) * (Math.cos(xx) * a - z * Math.sin(xx) * b);
  }
  function Y0(x) {
    if (x < 8) {
      const y = x * x;
      const a = -2957821389.0 + y * (7062834065.0 + y * (-512359803.6 + y * (10879881.29 + y * (-86327.92757 + y * 228.4622733))));
      const b = 40076544269.0 + y * (745249964.8 + y * (7189466.438 + y * (47447.26470 + y * (226.1030244 + y))));
      return a / b + 0.636619772 * J0(x) * Math.log(x);
    }
    const z = 8 / x, y = z * z, xx = x - 0.785398164;
    const a = 1 + y * (-0.1098628627e-2 + y * (0.2734510407e-4 + y * (-0.2073370639e-5 + y * 0.2093887211e-6)));
    const b = -0.1562499995e-1 + y * (0.1430488765e-3 + y * (-0.6911147651e-5 + y * (0.7621095161e-6 - y * 0.934935152e-7)));
    return Math.sqrt(0.636619772 / x) * (Math.sin(xx) * a + z * Math.cos(xx) * b);
  }
  function J1(x) {
    const ax = Math.abs(x);
    if (ax < 8) {
      const y = x * x;
      const a = x * (72362614232.0 + y * (-7895059235.0 + y * (242396853.1 + y * (-2972611.439 + y * (15704.48260 + y * (-30.16036606))))));
      const b = 144725228442.0 + y * (2300535178.0 + y * (18583304.74 + y * (99447.43394 + y * (376.9991397 + y))));
      return a / b;
    }
    const z = 8 / ax, y = z * z, xx = ax - 2.356194491;
    const a = 1 + y * (0.183105e-2 + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * (-0.240337019e-6))));
    const b = 0.04687499995 + y * (-0.2002690873e-3 + y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)));
    const r = Math.sqrt(0.636619772 / ax) * (Math.cos(xx) * a - z * Math.sin(xx) * b);
    return x < 0 ? -r : r;
  }
  function Y1(x) {
    if (x < 8) {
      const y = x * x;
      const a = x * (-0.4900604943e13 + y * (0.1275274390e13 + y * (-0.5153438139e11 + y * (0.7349264551e9 + y * (-0.4237922726e7 + y * 0.8511937935e4)))));
      const b = 0.2499580570e14 + y * (0.4244419664e12 + y * (0.3733650367e10 + y * (0.2245904002e8 + y * (0.1020426050e6 + y * (0.3549632885e3 + y)))));
      return a / b + 0.636619772 * (J1(x) * Math.log(x) - 1 / x);
    }
    const z = 8 / x, y = z * z, xx = x - 2.356194491;
    const a = 1 + y * (0.183105e-2 + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * (-0.240337019e-6))));
    const b = 0.04687499995 + y * (-0.2002690873e-3 + y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)));
    return Math.sqrt(0.636619772 / x) * (Math.sin(xx) * a + z * Math.cos(xx) * b);
  }
  const NEAR = 10;   // nm: closer to an emitter than this the light is taken as at this distance
  // (i/4) H0(k r) as [re, im].
  function wave(k, r) { const x = k * Math.max(NEAR, r); return [-Y0(x) / 4, J0(x) / 4]; }

  // Walls: straight lines x = at or y = at, each a mirror: hard (the light reflected in step, +1:
  // its slope across the wall is zero), soft (reflected with its sign flipped, -1: the light is zero
  // on the wall) or partial (a fraction R reflected, the same at every angle: an approximation; a
  // real wall's reflection depends on the angle). By the method of images the light with walls is
  // that of each emitter and its mirror images (reflected across the walls, over and over, each
  // reflection multiplying by the wall's factor), exact for straight walls; the images are kept
  // while their factor is at least IMG_MIN (all of them, for walls that meet at a corner).
  const FACTOR = { hard: 1, soft: -1, partial: 0.5 }, IMG_MIN = 0.01, IMG_MAX = 16;
  // The images, as maps x -> sx x + tx, y -> sy y + ty with factor c (the first is the emitter itself).
  function images(walls) {
    const out = [{ sx: 1, tx: 0, sy: 1, ty: 0, c: 1, last: -1 }];
    for (let i = 0; i < out.length && out.length < IMG_MAX; i++) {
      const m = out[i];
      (walls || []).forEach((w, j) => {
        if (j === m.last || out.length >= IMG_MAX) return;   // (the same wall twice is the identity)
        const c = m.c * FACTOR[w.kind];
        if (Math.abs(c) < IMG_MIN) return;
        // Reflect the image's place across the wall: v -> 2 at - v.
        const n = w.axis === 'x' ? { ...m, sx: -m.sx, tx: 2 * w.at - m.tx } : { ...m, sy: -m.sy, ty: 2 * w.at - m.ty };
        n.c = c; n.last = j;
        if (!out.some(o => o.sx === n.sx && Math.abs(o.tx - n.tx) < 1e-6 && o.sy === n.sy && Math.abs(o.ty - n.ty) < 1e-6)) out.push(n);
      });
    }
    return out;
  }
  // Emitter e's light at (x, y), with its images: [re, im] of sum c (i/4) H0(k r).
  function green(k, e, x, y, imgs) {
    let gr = 0, gi = 0;
    for (const m of imgs || ID) {
      const [hr, hi] = wave(k, Math.hypot(x - (m.sx * e.x + m.tx), y - (m.sy * e.y + m.ty)));
      gr += m.c * hr; gi += m.c * hi;
    }
    return [gr, gi];
  }
  const ID = [{ sx: 1, tx: 0, sy: 1, ty: 0, c: 1 }];
  // The light at (x, y) from emitters em ([{ x, y }]) driven with w (Float64Array, [re, im] pairs).
  function field(em, w, k, x, y, imgs) {
    let ur = 0, ui = 0;
    em.forEach((e, n) => {
      const [hr, hi] = green(k, e, x, y, imgs);
      ur += w[2 * n] * hr - w[2 * n + 1] * hi;
      ui += w[2 * n] * hi + w[2 * n + 1] * hr;
    });
    return [ur, ui];
  }
  // The most light the array can put at (x, y) with every |w_n| <= 1.
  function most(em, k, x, y, imgs) {
    let s = 0;
    for (const e of em) { const [hr, hi] = green(k, e, x, y, imgs); s += Math.hypot(hr, hi); }
    return s * s;
  }
  // The reading at (x, y), dB: the light there over the most there could be.
  function reading(em, w, k, x, y, imgs) {
    const [ur, ui] = field(em, w, k, x, y, imgs);
    return 10 * Math.log10(Math.max(1e-12, (ur * ur + ui * ui) / most(em, k, x, y, imgs)));
  }

  // The reading far off toward th (radians), dB: |sum_n w_n e^{-i k u.r_n}|^2 over its most, N^2.
  function farReading(em, w, k, th) {
    const ux = Math.cos(th), uy = Math.sin(th);
    let fr = 0, fi = 0;
    em.forEach((e, n) => {
      const a = -k * (ux * e.x + uy * e.y), c = Math.cos(a), s = Math.sin(a);
      fr += w[2 * n] * c - w[2 * n + 1] * s; fi += w[2 * n] * s + w[2 * n + 1] * c;
    });
    return 10 * Math.log10(Math.max(1e-12, (fr * fr + fi * fi) / (em.length * em.length)));
  }
  // One tool's drive at wavenumber k: focus at (x, y), or steer toward th (radians).
  function tool(em, b, k) {
    const w = new Float64Array(2 * em.length);
    em.forEach((e, n) => {
      const ph = b.type === 'focus' ? -k * Math.hypot(b.x - e.x, b.y - e.y) : k * (Math.cos(b.th) * e.x + Math.sin(b.th) * e.y);
      w[2 * n] = Math.cos(ph); w[2 * n + 1] = Math.sin(ph);
    });
    return w;
  }
  // The drive for each colour (ks: wavenumbers). design: { beams: [{ type, x, y, th, weight }],
  // nulls: [{ x, y }], edits: { [n]: { phase } } per emitter }; opts: { delays (true time delays),
  // designK (the design colour's k, for phase shifters), phaseOnly, bits }.
  function drive(em, design, ks, opts) {
    const n = em.length;
    // The hardware's settings: per emitter a complex weight at the design colour (phase shifters),
    // or per colour from the delays.
    const at = k => {
      const w = new Float64Array(2 * n);
      if (!design.beams.length) for (let i = 0; i < n; i++) w[2 * i] = 1;   // (no tools: all in phase)
      for (const b of design.beams) {
        const t = tool(em, b, k), g = b.weight ?? 1;
        for (let i = 0; i < 2 * n; i++) w[i] += g * t[i];
      }
      // Nulls: project out conj(h) for each null point h (Gram-Schmidt), so h^T w = 0 at each.
      const basis = [];
      for (const p of design.nulls || []) {
        const v = new Float64Array(2 * n);
        em.forEach((e, i) => { const [hr, hi] = wave(k, Math.hypot(p.x - e.x, p.y - e.y)); v[2 * i] = hr; v[2 * i + 1] = -hi; });
        for (const q of basis) {                   // v -= q (q^H v)
          let cr = 0, ci = 0;
          for (let i = 0; i < n; i++) { cr += q[2 * i] * v[2 * i] + q[2 * i + 1] * v[2 * i + 1]; ci += q[2 * i] * v[2 * i + 1] - q[2 * i + 1] * v[2 * i]; }
          for (let i = 0; i < n; i++) { v[2 * i] -= cr * q[2 * i] - ci * q[2 * i + 1]; v[2 * i + 1] -= cr * q[2 * i + 1] + ci * q[2 * i]; }
        }
        let m = 0; for (let i = 0; i < 2 * n; i++) m += v[i] * v[i];
        if (m < 1e-24) continue;
        m = Math.sqrt(m); for (let i = 0; i < 2 * n; i++) v[i] /= m;
        basis.push(v);
      }
      for (const q of basis) {                     // w -= q (q^H w)
        let cr = 0, ci = 0;
        for (let i = 0; i < n; i++) { cr += q[2 * i] * w[2 * i] + q[2 * i + 1] * w[2 * i + 1]; ci += q[2 * i] * w[2 * i + 1] - q[2 * i + 1] * w[2 * i]; }
        for (let i = 0; i < n; i++) { w[2 * i] -= cr * q[2 * i] - ci * q[2 * i + 1]; w[2 * i + 1] -= cr * q[2 * i + 1] + ci * q[2 * i]; }
      }
      return w;
    };
    const finish = w => {
      let m = 0; for (let i = 0; i < n; i++) m = Math.max(m, Math.hypot(w[2 * i], w[2 * i + 1]));
      const out = new Float64Array(2 * n);
      for (let i = 0; i < n; i++) {
        let a = m > 0 ? Math.hypot(w[2 * i], w[2 * i + 1]) / m : 0, ph = Math.atan2(w[2 * i + 1], w[2 * i]);
        const ed = design.edits && design.edits[i];
        if (ed) ph += ed.phase ?? 0;                // (by hand: phase only; no emitter can be turned down or off)
        if (opts.phaseOnly && a > 0) a = 1;
        if (opts.bits) { const s = 2 * Math.PI / (1 << opts.bits); ph = Math.round(ph / s) * s; }
        out[2 * i] = a * Math.cos(ph); out[2 * i + 1] = a * Math.sin(ph);
      }
      return out;
    };
    if (opts.delays) return ks.map(k => finish(at(k)));
    const w = finish(at(opts.designK ?? ks[0]));
    return ks.map(() => w);
  }

  // ---- Obstacles of any shape: closed polygons ([[x, y], ...], counterclockwise) of a kind: soft
  // (u = 0 on them), hard (du/dn = 0), or an impedance du/dn = -i k alpha u (partial: alpha = 1/3,
  // reflecting half the light head on, absorbing: alpha = 1, none head on; both reflect more at
  // grazing angles, as real walls do). Their light is found by the method of auxiliary sources:
  // line sources a little inside each obstacle, whose strengths are fitted (least squares) so that
  // the condition holds at points all round its outline, two per source. Outside, the light is
  // then the emitters' and these sources' outgoing waves, exactly; the only error is how well the
  // condition holds between the fitted points, which scatter() measures (err: the condition's
  // rms there, of the light arriving's).
  const ALPHA = { partial: 1 / 3, absorbing: 1 };
  // Boundary points: [x, y, nx, ny] (outward normals), spaced at most h; and auxiliary sources,
  // each inset d along the inward normal of every second point.
  function outline(poly, h) {
    const pts = [];
    for (let i = 0; i < poly.length; i++) {
      const [x1, y1] = poly[i], [x2, y2] = poly[(i + 1) % poly.length], L = Math.hypot(x2 - x1, y2 - y1);
      const n = Math.max(2, Math.ceil(L / h)), nx = (y2 - y1) / L, ny = -(x2 - x1) / L;
      for (let j = 0; j < n; j++) { const t = (j + 0.5) / n; pts.push([x1 + t * (x2 - x1), y1 + t * (y2 - y1), nx, ny]); }
    }
    return pts;
  }
  // The boundary condition's value at boundary point p of the light (i/4) H0 from a source at s.
  function bcRow(k, kind, p, s) {
    const dx = p[0] - s[0], dy = p[1] - s[1], r = Math.max(NEAR, Math.hypot(dx, dy)), x = k * r;
    const ur = -Y0(x) / 4, ui = J0(x) / 4;                           // (i/4) H0
    if (kind === 'soft') return [ur, ui];
    const c = -k * (dx * p[2] + dy * p[3]) / r;                       // d/dn (i/4) H0 = -(i/4) k H1 r.n / r
    const dr = -c * Y1(x) / 4, di = c * J1(x) / 4;                    // c (i/4) H1 = c (-Y1 + i J1) / 4
    if (kind === 'hard') return [dr, di];
    const al = ALPHA[kind];                                           // du/dn + i k alpha u (n out of the obstacle:
    return [dr - k * al * ui, di + k * al * ur];                      // head on, R = (1 - alpha) / (1 + alpha))
  }
  // Complex least squares, several right-hand sides: min |A x - b| for A (m x n rows), B (m x q).
  // Normal equations, lightly regularized, by Gaussian elimination. Returns X (n x q) as [re, im].
  function lsq(A, Bs, m, n, q) {
    const N = new Float64Array(2 * n * n), R = new Float64Array(2 * n * q);
    for (let i = 0; i < n; i++) for (let j = i; j < n; j++) {
      let sr = 0, si = 0;
      for (let r = 0; r < m; r++) { const ar = A[2 * (r * n + i)], ai = -A[2 * (r * n + i) + 1], br = A[2 * (r * n + j)], bi = A[2 * (r * n + j) + 1]; sr += ar * br - ai * bi; si += ar * bi + ai * br; }
      N[2 * (i * n + j)] = sr; N[2 * (i * n + j) + 1] = si; N[2 * (j * n + i)] = sr; N[2 * (j * n + i) + 1] = -si;
    }
    let tr = 0; for (let i = 0; i < n; i++) tr += N[2 * (i * n + i)];
    for (let i = 0; i < n; i++) N[2 * (i * n + i)] += 1e-10 * tr / n;
    for (let i = 0; i < n; i++) for (let c = 0; c < q; c++) {
      let sr = 0, si = 0;
      for (let r = 0; r < m; r++) { const ar = A[2 * (r * n + i)], ai = -A[2 * (r * n + i) + 1], br = Bs[2 * (r * q + c)], bi = Bs[2 * (r * q + c) + 1]; sr += ar * br - ai * bi; si += ar * bi + ai * br; }
      R[2 * (i * q + c)] = sr; R[2 * (i * q + c) + 1] = si;
    }
    // Gaussian elimination with partial pivoting on N X = R.
    for (let c = 0; c < n; c++) {
      let p = c, best = -1;
      for (let r = c; r < n; r++) { const v = N[2 * (r * n + c)] ** 2 + N[2 * (r * n + c) + 1] ** 2; if (v > best) { best = v; p = r; } }
      if (p !== c) {
        for (let j = 0; j < 2 * n; j++) { const t = N[2 * c * n + j]; N[2 * c * n + j] = N[2 * p * n + j]; N[2 * p * n + j] = t; }
        for (let j = 0; j < 2 * q; j++) { const t = R[2 * c * q + j]; R[2 * c * q + j] = R[2 * p * q + j]; R[2 * p * q + j] = t; }
      }
      const pr = N[2 * (c * n + c)], pi = N[2 * (c * n + c) + 1], pd = pr * pr + pi * pi;
      for (let r = c + 1; r < n; r++) {
        const ar = N[2 * (r * n + c)], ai = N[2 * (r * n + c) + 1];
        if (!ar && !ai) continue;
        const fr = (ar * pr + ai * pi) / pd, fi = (ai * pr - ar * pi) / pd;
        for (let j = c; j < n; j++) { const cr = N[2 * (c * n + j)], ci = N[2 * (c * n + j) + 1]; N[2 * (r * n + j)] -= fr * cr - fi * ci; N[2 * (r * n + j) + 1] -= fr * ci + fi * cr; }
        for (let j = 0; j < q; j++) { const cr = R[2 * (c * q + j)], ci = R[2 * (c * q + j) + 1]; R[2 * (r * q + j)] -= fr * cr - fi * ci; R[2 * (r * q + j) + 1] -= fr * ci + fi * cr; }
      }
    }
    for (let r = n - 1; r >= 0; r--) for (let j = 0; j < q; j++) {
      let sr = R[2 * (r * q + j)], si = R[2 * (r * q + j) + 1];
      for (let c = r + 1; c < n; c++) { const ar = N[2 * (r * n + c)], ai = N[2 * (r * n + c) + 1], xr = R[2 * (c * q + j)], xi = R[2 * (c * q + j) + 1]; sr -= ar * xr - ai * xi; si -= ar * xi + ai * xr; }
      const pr = N[2 * (r * n + r)], pi = N[2 * (r * n + r) + 1], pd = pr * pr + pi * pi;
      R[2 * (r * q + j)] = (sr * pr + si * pi) / pd; R[2 * (r * q + j) + 1] = (si * pr - sr * pi) / pd;
    }
    return R;
  }
  // The obstacles' answer to each emitter, at wavenumber k: auxiliary sources src ([x, y]) and, per
  // emitter n, their strengths A[n] (Float64Array, [re, im] per source): emitter n driven with 1
  // has the light (i/4) H0 from itself plus sum_j A[n]_j (i/4) H0 from source j. h: point spacing.
  function scatter(obstacles, em, k, h) {
    const pts = [], src = [];
    for (const ob of obstacles || []) {
      // (sources no further apart than their inset, which stays inside even a thin wall's ends)
      const d = Math.min(h, 0.6 * (ob.thin ?? 1e9) / 2), o = outline(ob.poly, d / 2);
      o.forEach((p, i) => { pts.push({ p, kind: ob.kind }); if (i % 2 === 0) src.push([p[0] - d * p[2], p[1] - d * p[3]]); });
    }
    const m = pts.length, n = src.length, q = em.length;
    if (!n) return { src, A: em.map(() => new Float64Array(0)), err: 0 };
    const A = new Float64Array(2 * m * n), Bs = new Float64Array(2 * m * q);
    pts.forEach(({ p, kind }, r) => {
      src.forEach((s, j) => { const [vr, vi] = bcRow(k, kind, p, s); A[2 * (r * n + j)] = vr; A[2 * (r * n + j) + 1] = vi; });
      em.forEach((e, c) => { const [vr, vi] = bcRow(k, kind, p, [e.x, e.y]); Bs[2 * (r * q + c)] = -vr; Bs[2 * (r * q + c) + 1] = -vi; });
    });
    const X = lsq(A, Bs, m, n, q);
    const As = em.map((_, c) => { const a = new Float64Array(2 * n); for (let j = 0; j < n; j++) { a[2 * j] = X[2 * (j * q + c)]; a[2 * j + 1] = X[2 * (j * q + c) + 1]; } return a; });
    // The error: the condition's rms between the fitted points (outline shifted half a spacing), over
    // the incoming light's, for every emitter at once.
    let num = 0, den = 0;
    for (const ob of obstacles || []) {
      const o = outline(ob.poly, Math.min(h, 0.6 * (ob.thin ?? 1e9) / 2) / 2);
      o.forEach((p, i) => {
        const nx = o[(i + 1) % o.length];
        if (Math.hypot(nx[0] - p[0], nx[1] - p[1]) > 2 * h) return;  // (across a corner)
        const c = [(p[0] + nx[0]) / 2, (p[1] + nx[1]) / 2, p[2], p[3]];
        em.forEach((e, q2) => {
          const [ir, ii] = bcRow(k, ob.kind, c, [e.x, e.y]);
          let ur = ir, ui = ii;
          src.forEach((s, j) => { const [vr, vi] = bcRow(k, ob.kind, c, s), ar = As[q2][2 * j], ai = As[q2][2 * j + 1]; ur += ar * vr - ai * vi; ui += ar * vi + ai * vr; });
          num += ur * ur + ui * ui; den += ir * ir + ii * ii;
        });
      });
    }
    return { src, A: As, err: Math.sqrt(num / Math.max(den, 1e-30)) };
  }
  // Each emitter's light at (x, y) with the obstacles' answer: [re, im] per emitter.
  function greensAt(em, k, x, y, sc) {
    const g = new Float64Array(2 * em.length);
    const hs = sc ? sc.src.map(s => wave(k, Math.hypot(x - s[0], y - s[1]))) : [];
    em.forEach((e, n) => {
      let [gr, gi] = wave(k, Math.hypot(x - e.x, y - e.y));
      if (sc) hs.forEach(([hr, hi], j) => { const ar = sc.A[n][2 * j], ai = sc.A[n][2 * j + 1]; gr += ar * hr - ai * hi; gi += ar * hi + ai * hr; });
      g[2 * n] = gr; g[2 * n + 1] = gi;
    });
    return g;
  }
  // A reading from emitter greens g and drive w, dB of the most there could be.
  function readingG(g, w) {
    let ur = 0, ui = 0, m = 0;
    for (let n = 0; n < g.length / 2; n++) { ur += w[2 * n] * g[2 * n] - w[2 * n + 1] * g[2 * n + 1]; ui += w[2 * n] * g[2 * n + 1] + w[2 * n + 1] * g[2 * n]; m += Math.hypot(g[2 * n], g[2 * n + 1]); }
    return 10 * Math.log10(Math.max(1e-12, (ur * ur + ui * ui) / (m * m)));
  }
  // Shapes: a wall from (x1, y1) to (x2, y2), t thick, its ends rounded (a capsule); a pillar of radius r.
  function wall(x1, y1, x2, y2, t, kind) {
    const L = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / L, uy = (y2 - y1) / L, r = t / 2, poly = [], n = 10;
    for (let i = 0; i <= n; i++) { const a = -Math.PI / 2 + Math.PI * i / n, c = Math.cos(a), s = Math.sin(a); poly.push([x2 + r * (c * ux - s * uy), y2 + r * (c * uy + s * ux)]); }
    for (let i = 0; i <= n; i++) { const a = Math.PI / 2 + Math.PI * i / n, c = Math.cos(a), s = Math.sin(a); poly.push([x1 + r * (c * ux - s * uy), y1 + r * (c * uy + s * ux)]); }
    return { poly, kind, thin: t };
  }
  function pillar(x, y, r, kind) {
    return { poly: Array.from({ length: 48 }, (_, i) => [x + r * Math.cos(2 * Math.PI * i / 48), y + r * Math.sin(2 * Math.PI * i / 48)]), kind };
  }
  // Whether (x, y) is inside a polygon.
  function inside(poly, x, y) {
    let c = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j];
      if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) c = !c;
    }
    return c;
  }

  root.BeamPhysics = { J0, Y0, J1, Y1, NEAR, ALPHA, scatter, greensAt, readingG, inside, wall, pillar, FACTOR, IMG_MAX, wave, images, green, field, most, reading, farReading, tool, drive };
})(typeof window !== 'undefined' ? window : globalThis);
