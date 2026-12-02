// The beamforming game's levels and scoring (antenna.html), shared by the page (antenna.js) and the
// leaderboard's Worker (src/worker.js), so a score is worked out the same way in both: the levels,
// their emitters, walls and obstacles, the daily challenge's generator and optimizer, and evaluate():
// a design's readings. Needs antenna-physics.js loaded first.
(function (root) {
  'use strict';
  const B = root.BeamPhysics;
  const K = l => 2 * Math.PI / l, rad = d => d * Math.PI / 180;
  const MAXAUX = 512;          // obstacle sources the shaders take (a daily stays within it)
  const VIEW = 1600;          // nm from the middle to the stage's nearer edge (it fills the window)
  const AX = 1450;            // nm: the boundaries, where the emitters stand, at x = -AX and +AX
  const SPAN = 2500;          // nm: each boundary's row of emitters spans this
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
    { name: 'Two by hand', lams: [540], em: 'L4', tools: {}, start: [], unlocks: 'You can now add multiple foci.',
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
    { name: 'Mirror', lams: [540], em: 'L8', walls: [{ axis: 'y', at: 900, kind: 'hard' }], tools: { focus: 2 }, start: [focus(-500, 700)],
      targets: [{ x: -500, y: 700, best: -0.53 }], quiet: [],
      brief: 'A hard mirror reflects the light in step, and your tools don\'t know it\'s there. Reach the receiver anyway.' },
    { name: 'Corner', lams: [540], em: 'L8', walls: [{ axis: 'y', at: 900, kind: 'hard' }, { axis: 'x', at: 1200, kind: 'soft' }],
      tools: { focus: 2, null: 1 }, start: [focus(700, 500)], targets: [{ x: 800, y: 500, best: -5.42 }], quiet: [{ x: 200, y: 500 }],
      brief: 'A hard mirror above, and a soft one on the right, which flips the light. The null tool doesn\'t know about either.' },
    { name: 'Echo', lams: [540], em: 'L8', walls: [{ axis: 'y', at: 900, kind: 'partial' }, { axis: 'y', at: -900, kind: 'partial' }],
      tools: { focus: 2, null: 1 }, start: [focus(600, 0)], targets: [{ x: 600, y: 0, best: -1.95 }], quiet: [{ x: 600, y: 450 }],
      brief: 'Two half mirrors, each reflecting half the light, make echoes between them.' },
    { name: 'Slit', lams: [540], em: 'L8', tools: { focus: 1 }, start: [focus(700, 900)],
      obstacles: [B.wall(0, 250, 0, 1500, 120, 'absorbing'), B.wall(0, -1500, 0, -250, 120, 'absorbing')],
      targets: [{ x: 700, y: 900, best: -0.12 }], quiet: [],
      brief: 'An absorbing screen: light only gets past through the slit. Aim for the opening.' },
  ];
  const emitters = (L, d) => L.em === 'L4' ? row(-AX, 4, 1500) : L.em === 'L8' ? row(-AX, 8, 1400) : L.em === 'L' ? row(-AX, 12) : L.em === 'LR' ? [...row(-AX, 12), ...row(AX, 12)]
    : (d.ys || row(-AX, 5).map(e => e.y)).map(y => ({ x: -AX, y }));

  // Walls by name, kept clear of the emitters (whose rows span HALF[em] either side of the middle).
  const HALF = { L4: 750, L8: 700, L: 1250, LR: 1250, S5: 1250 };
  function wallsFor(name, em) {
    const at = Math.max(900, HALF[em] + 150);
    return name === 'hard' ? [{ axis: 'y', at, kind: 'hard' }] : name === 'soft' ? [{ axis: 'y', at, kind: 'soft' }]
      : name === 'corner' ? [{ axis: 'y', at, kind: 'hard' }, ...(em === 'LR' ? [] : [{ axis: 'x', at: 1200, kind: 'soft' }])]
      : name === 'half' ? [{ axis: 'y', at, kind: 'partial' }, { axis: 'y', at: -at, kind: 'partial' }] : [];
  }
  // Obstacles by name (sandbox).
  function obstaclesFor(name) {
    return name === 'slit' ? [B.wall(0, 250, 0, 1500, 120, 'absorbing'), B.wall(0, -1500, 0, -250, 120, 'absorbing')]
      : name === 'pillars' ? [B.pillar(100, 350, 200, 'hard'), B.pillar(500, -400, 160, 'hard')]
      : name === 'plate' ? [B.wall(200, -500, 700, 400, 110, 'soft')] : [];
  }
  const HW = { phase: lams => ({ pick: lams.length > 1 }), delays: () => ({ delays: true }), '2bit': () => ({ phaseOnly: true, bits: 2 }) };
  // The obstacles' answer (see scatter() in the physics), per obstacles, emitters and colour, kept.
  const scCache = new Map();
  const SC_H = 460 / 16;      // nm: their sources' spacing (finer where walls are thin): field ~1e-3
  function scatterFor(obstacles, em, lam) {
    const key = JSON.stringify([obstacles.map(o => [o.kind, o.poly.length, o.poly[0], o.poly[1]]), em.map(e => [Math.round(e.x), Math.round(e.y)]), lam]);
    if (!scCache.has(key)) { if (scCache.size > 12) scCache.clear(); scCache.set(key, B.scatter(obstacles, em, K(lam), SC_H)); }
    return scCache.get(key);
  }

  const hashStr = t => { let h = 2166136261; for (const c of t) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return h >>> 0; };
  const mulberry32 = a => () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const tick = () => new Promise(r => setTimeout(r, 0));   // (lets the page draw meanwhile)
  // Best min target reading (every colour; quiet ones held at QUIET or less) with the level's tools;
  // seeded. Each station's emitter lights (with the obstacles' answer) are worked out once.
  async function optimize(L, rnd) {
    const em = emitters(L, {}), ks = L.lams.map(K), hw = L.hw || {};
    const opts = { phaseOnly: hw.phaseOnly, bits: hw.bits, delays: hw.delays, designK: ks[0] };
    const scs = L.obstacles && L.obstacles.length ? L.lams.map(l => scatterFor(L.obstacles, em, l)) : null;
    await tick();
    const G = ks.map((k, c) => [...L.targets, ...L.quiet].map(p => scs ? B.greensAt(em, k, p.x, p.y, scs[c]) : B.greensAt(em, k, p.x, p.y, null)));
    const nT = L.targets.length;
    const ev = d => {
      const ws = B.drive(em, d, ks, opts), t = [], q = [];
      G[0].forEach((_, i) => { const v = ks.map((k, c) => B.readingG(G[c][i], ws[c])); if (i < nT) t.push(Math.min(...v)); else q.push(Math.max(...v)); });
      return { t, q };
    };
    const sc = r => Math.min(...r.t) - 3 * r.q.reduce((a, v) => a + Math.max(0, v - QUIET), 0);
    let g = null;
    for (let rs = 0; rs < 3; rs++) {
      let cur = { beams: L.targets.map(p => focus(p.x, p.y)).slice(0, L.tools.focus), nulls: [] }, cr = ev(cur), cs = sc(cr);
      for (let it = 0; it < 2400; it++) {
        if (it % 200 === 0) await tick();
        const d = JSON.parse(JSON.stringify(cur)), c = rnd();
        if (c < 0.4) { const b = d.beams[Math.floor(rnd() * d.beams.length)]; b.x = Math.max(-AX + 60, Math.min(AX - 60, b.x + 180 * (rnd() - 0.5))); b.y = Math.max(-VIEW, Math.min(VIEW, b.y + 180 * (rnd() - 0.5))); }
        else if (c < 0.6 && d.beams.length > 1) { const b = d.beams[Math.floor(rnd() * d.beams.length)]; b.weight = Math.max(0.05, Math.min(1, b.weight + 0.2 * (rnd() - 0.5))); }
        else if (c < 0.66 && d.beams.length < L.tools.focus) d.beams.push(focus(2400 * rnd() - 1100, 2600 * rnd() - 1300));
        else if (c < 0.7 && d.beams.length > 1) d.beams.splice(Math.floor(rnd() * d.beams.length), 1);
        else if (c < 0.8 && (L.tools.null || 0) > d.nulls.length) d.nulls.push(L.quiet[d.nulls.length] ? { ...L.quiet[d.nulls.length] } : { x: 2000 * rnd() - 1000, y: 2400 * rnd() - 1200 });
        else if (c < 0.84 && d.nulls.length) d.nulls.pop();
        else if (d.nulls.length) { const nn = d.nulls[Math.floor(rnd() * d.nulls.length)]; nn.x += 180 * (rnd() - 0.5); nn.y += 180 * (rnd() - 0.5); }
        const r = ev(d), s2 = sc(r);
        if (s2 >= cs) { cur = d; cr = r; cs = s2; }
      }
      if (!g || cs > g.cs) g = { cs, r: cr };
    }
    return g.r;
  }
  // Today's geometry: two shapes from a screen with one or two slits, pillars, a slanted plate and
  // an L-shaped corner, each of a random kind, kept clear of the emitters and of each other.
  const KINDS = ['soft', 'hard', 'partial', 'absorbing'];
  const KIND_NAME = { soft: 'soft', hard: 'hard', partial: 'half-reflecting', absorbing: 'absorbing' };
  const an = w => (/^[aeiou]/.test(w) ? 'an ' : 'a ') + w;
  function shapes(rnd, xmax) {
    const pick = a => a[Math.floor(rnd() * a.length)], between = (a, b) => a + (b - a) * rnd();
    const kinds = ['screen', 'pillars', 'plate', 'corner'], chosen = [];
    while (chosen.length < 2) { const kd = pick(kinds); if (!chosen.includes(kd)) chosen.push(kd); }
    const obs = [], words = [];
    for (const kd of chosen) {
      const kind = pick(KINDS), t = Math.round(between(100, 140));
      if (kd === 'screen') {
        const x0 = Math.round(between(-500, 300)), n = rnd() < 0.5 ? 1 : 2, gaps = [];
        while (gaps.length < n) { const c = Math.round(between(-700, 700)); if (gaps.every(g => Math.abs(g - c) > 600)) gaps.push(c); }
        gaps.sort((a, b) => a - b);
        let y = -1600;
        for (const c of gaps) { const w = between(320, 460) / 2; if (c - w - y > 200) obs.push(B.wall(x0, y, x0, c - w, t, kind)); y = c + w; }
        if (1600 - y > 200) obs.push(B.wall(x0, y, x0, 1600, t, kind));
        words.push(`${an(KIND_NAME[kind])} screen with ${n === 1 ? 'a slit' : 'two slits'}`);
      } else if (kd === 'pillars') {
        const n = 1 + Math.floor(rnd() * 3);
        for (let i = 0; i < n; i++) obs.push(B.pillar(Math.round(between(-600, xmax - 200)), Math.round(between(-1000, 1000)), Math.round(between(120, 260)), kind));
        words.push(`${n === 1 ? an(KIND_NAME[kind]) : (n === 2 ? 'two ' : 'three ') + KIND_NAME[kind]} pillar${n > 1 ? 's' : ''}`);
      } else if (kd === 'plate') {
        const cx = between(-400, xmax - 300), cy = between(-800, 800), L = between(800, 1400), a = between(0, Math.PI);
        obs.push(B.wall(cx - L / 2 * Math.cos(a), cy - L / 2 * Math.sin(a), cx + L / 2 * Math.cos(a), cy + L / 2 * Math.sin(a), t, kind));
        words.push(`a slanted ${KIND_NAME[kind]} plate`);
      } else {
        const cx = between(-300, xmax - 400), cy = between(-700, 700), a = between(0, 2 * Math.PI), L1 = between(700, 1100), L2 = between(700, 1100);
        obs.push(B.wall(cx, cy, cx + L1 * Math.cos(a), cy + L1 * Math.sin(a), t, kind), B.wall(cx, cy, cx + L2 * Math.cos(a + Math.PI / 2), cy + L2 * Math.sin(a + Math.PI / 2), t, kind));
        words.push(`${an(KIND_NAME[kind])} corner`);
      }
    }
    return { obs, words };
  }
  // A point clear of every obstacle by at least m (nm).
  const clear = (obs, p, m) => obs.every(o => !B.inside(o.poly, p.x, p.y) && o.poly.every(([x, y]) => Math.hypot(x - p.x, y - p.y) > m));
  // The daily challenge's version: a new one (new rules or generator) makes a fresh board and cache.
  const DAILY_V = 3;
  async function makeDaily(date) {
    const rnd = mulberry32(hashStr(`beamforming daily v${DAILY_V} ` + date));
    const pick = a => a[Math.floor(rnd() * a.length)];
    for (let attempt = 0; ; attempt++) {
      const two = rnd() < 0.25, lams = two ? pick([[460, 620], [460, 540], [540, 620]]) : [pick([460, 540, 620])];
      const hwName = two ? 'delays' : rnd() < 0.3 ? '2bit' : 'phase', em = pick(['L8', 'L', 'LR']), xmax = em === 'LR' ? 1000 : 1300;
      const { obs, words } = shapes(rnd, xmax);
      // (clear of the emitters, each other, and the stage's edge; few enough sources for the shaders)
      const pts = obs.flatMap(o => o.poly);
      const overlap = obs.some((o, i) => obs.some((q, j) => j > i && (o.poly.some(([x, y]) => B.inside(q.poly, x, y)) || q.poly.some(([x, y]) => B.inside(o.poly, x, y)))));
      if (overlap || pts.some(([x]) => x < -1100 || x > xmax + 200)) continue;
      const L = { lams, em, hw: HW[hwName](lams), obstacles: obs, start: [] };
      const nsrc = scatterFor(obs, emitters(L, {}), lams[0]).src.length;
      if (nsrc > MAXAUX) continue;
      const nT = 2 + (rnd() < 0.35 ? 1 : 0), nQ = 1 + (rnd() < 0.35 ? 1 : 0), targets = [], quiet = [];
      const inRoom = () => ({ x: Math.round(-900 + (xmax + 900) * rnd()), y: Math.round(-1300 + 2600 * rnd()) });
      for (let tries = 0; targets.length < nT && tries < 2000; tries++) { const p = inRoom(); if (clear(obs, p, 150) && targets.every(t => Math.hypot(t.x - p.x, t.y - p.y) > 500)) targets.push(p); }
      for (let tries = 0; quiet.length < nQ && tries < 2000; tries++) {
        const p = inRoom(), d = Math.min(...targets.map(t => Math.hypot(t.x - p.x, t.y - p.y)));
        if (clear(obs, p, 150) && d > 300 && d < 900 && quiet.every(q => Math.hypot(q.x - p.x, q.y - p.y) > 400)) quiet.push(p);
      }
      if (targets.length < nT) continue;
      Object.assign(L, { name: `Daily · ${date}`, tools: { focus: Math.min(4, nT + 1), null: quiet.length }, targets, quiet });
      {
        L.daily = true;
        const recv = nT === 2 ? 'Two receivers' : 'Three receivers', eav = quiet.length === 0 ? '' : quiet.length === 1 ? ' and an eavesdropper' : ' and two eavesdroppers';
        const arr = em === 'LR' ? '12 emitters on each side' : em === 'L' ? '12 emitters' : '8 emitters';
        const hwd = hwName === 'delays' ? ', true time delays' : hwName === '2bit' ? ', full power with 2-bit phases' : '';
        L.brief = `${recv}${eav}; ${lams.join(' and ')} nm light, ${arr}${hwd}; ${words.join(' and ')}. Score as high as you can.`;
        return L;
      }
    }
  }

  // The score: how much gets through securely, in bits per symbol (secrecy capacity). Each station's
  // reading becomes the rate it could receive, log2(1 + SNR), with the noise NOISE dB below the most
  // light the array could put there; the score is the weakest receiver's rate (every colour) less
  // the strongest eavesdropper's. Both always count, smoothly: about 10 bits for a receiver at 0 dB
  // alone, 4.9 with an eavesdropper at -15 dB, 9 with it at -30 dB.
  const NOISE = -30;
  const rate = db => Math.log2(1 + 10 ** ((db - NOISE) / 10));
  const secrecy = (t, q) => rate(Math.min(...t.flat())) - (q.length ? rate(Math.max(...q.flat())) : 0);
  // A design's readings: per target and per colour the light there, dB of the most there could be
  // (physical: 0 dB is every emitter at full power, all arriving in step), the same for the quiet
  // stations; whether it passes (a level, not the daily: each target at least its best known + GOAL,
  // each quiet one QUIET or less); and its score (secrecy, above).
  function evaluate(L, design) {
    const hw = L.hw || {}, em = emitters(L, design), ks = L.lams.map(K);
    const ws = B.drive(em, { beams: design.beams || [], nulls: design.nulls || [], edits: design.edits || {} }, ks,
      { phaseOnly: hw.phaseOnly, bits: hw.bits, delays: hw.delays, designK: K(design.lam || L.lams[Math.floor(L.lams.length / 2)]) });
    const imgs = B.images(L.walls), scs = L.obstacles && L.obstacles.length ? L.lams.map(l => scatterFor(L.obstacles, em, l)) : null;
    // Each emitter's light at a station (with the walls' images, or the obstacles' answer).
    const gfun = (st, c) => {
      if (scs) return B.greensAt(em, ks[c], st.x, st.y, scs[c]);
      const g = new Float64Array(2 * em.length);
      em.forEach((e, n) => { const [a, b] = B.green(ks[c], e, st.x, st.y, imgs); g[2 * n] = a; g[2 * n + 1] = b; });
      return g;
    };
    const read = st => ks.map((k, c) => st.far !== undefined ? B.farReading(em, ws[c], k, rad(st.far)) : B.readingG(gfun(st, c), ws[c]));
    const t = L.targets.map(read), q = L.quiet.map(read);
    const valid = q.every(v => v.every(x => x <= QUIET));
    const pass = !L.daily && t.every((v, i) => v.every(x => x >= L.targets[i].best + GOAL)) && q.every(v => v.every(x => x <= QUIET));
    return { em, ws, ks, imgs, scs, gfun, t, q, pass, valid, score: secrecy(t, q) };
  }
  // A board's level: a numbered level by name, or the daily for a date (made with makeDaily).
  const levelByName = name => LEVELS.find(L => L.name === name);

  root.BeamLevels = { VIEW, AX, SPAN, GOAL, QUIET, MAXAUX, K, row, focus, steer, LEVELS, emitters, HALF, wallsFor, obstaclesFor, HW,
    scatterFor, hashStr, mulberry32, optimize, makeDaily, evaluate, levelByName, secrecy, NOISE, DAILY_V };
})(typeof window !== 'undefined' ? window : globalThis);
