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
  const NEAR = 10;   // nm: closer to an emitter than this the light is taken as at this distance
  // (i/4) H0(k r) as [re, im].
  function wave(k, r) { const x = k * Math.max(NEAR, r); return [-Y0(x) / 4, J0(x) / 4]; }

  // The light at (x, y) from emitters em ([{ x, y }]) driven with w (Float64Array, [re, im] pairs).
  function field(em, w, k, x, y) {
    let ur = 0, ui = 0;
    em.forEach((e, n) => {
      const [hr, hi] = wave(k, Math.hypot(x - e.x, y - e.y));
      ur += w[2 * n] * hr - w[2 * n + 1] * hi;
      ui += w[2 * n] * hi + w[2 * n + 1] * hr;
    });
    return [ur, ui];
  }
  // The most light the array can put at (x, y) with every |w_n| <= 1.
  function most(em, k, x, y) {
    let s = 0;
    for (const e of em) { const [hr, hi] = wave(k, Math.hypot(x - e.x, y - e.y)); s += Math.hypot(hr, hi); }
    return s * s;
  }
  // The reading at (x, y), dB: the light there over the most there could be.
  function reading(em, w, k, x, y) {
    const [ur, ui] = field(em, w, k, x, y);
    return 10 * Math.log10(Math.max(1e-12, (ur * ur + ui * ui) / most(em, k, x, y)));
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

  root.BeamPhysics = { J0, Y0, NEAR, wave, field, most, reading, farReading, tool, drive };
})(typeof window !== 'undefined' ? window : globalThis);
