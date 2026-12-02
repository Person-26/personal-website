// The beamforming game's leaderboard (public/antenna.html), served on fly.io. Scores are never taken
// from the browser: it sends its design, and the score is worked out here with the same code the
// game runs (public/antenna-physics.js, public/antenna-levels.js). Plain Node: node:http, node:sqlite.
//   GET  /api/board?b=<board>    the top scores ('level:<name>' or 'daily<version>:<YYYY-MM-DD>')
//   POST /api/score              { board, name, design } -> { score, best, rank }
import http from 'node:http';
import { DatabaseSync } from 'node:sqlite';
import '../public/antenna-physics.js';
import '../public/antenna-levels.js';

const BL = globalThis.BeamLevels;
const PORT = +(process.env.PORT || 8080);
const DB_PATH = process.env.DB_PATH || 'leaderboard.db';
const ORIGINS = (process.env.ALLOW_ORIGINS || 'https://perrycai.dev,https://www.perrycai.dev').split(',');
const TOP = 20;              // entries a board lists
const NAME_MAX = 24;         // characters in a name
const BODY_MAX = 65536;      // bytes in a request
const RATE = 30;             // score submissions per minute per address

const db = new DatabaseSync(DB_PATH);
db.exec(`
  CREATE TABLE IF NOT EXISTS scores (
    board TEXT NOT NULL, name TEXT NOT NULL, score REAL NOT NULL, design TEXT NOT NULL, created INTEGER NOT NULL,
    PRIMARY KEY (board, name));
  CREATE INDEX IF NOT EXISTS scores_by_board ON scores (board, score DESC);
  CREATE TABLE IF NOT EXISTS dailies (date TEXT PRIMARY KEY, level TEXT NOT NULL);`);
const q = {
  top: db.prepare('SELECT name, score FROM scores WHERE board = ? ORDER BY score DESC, created ASC LIMIT ?'),
  daily: db.prepare('SELECT level FROM dailies WHERE date = ?'),
  addDaily: db.prepare('INSERT OR IGNORE INTO dailies (date, level) VALUES (?, ?)'),
  upsert: db.prepare(`INSERT INTO scores (board, name, score, design, created) VALUES (?, ?, ?, ?, ?)
    ON CONFLICT (board, name) DO UPDATE SET score = excluded.score, design = excluded.design, created = excluded.created
    WHERE excluded.score > scores.score`),
  best: db.prepare('SELECT score FROM scores WHERE board = ? AND name = ?'),
  above: db.prepare('SELECT COUNT(*) AS n FROM scores WHERE board = ? AND score > ?'),
};

// A date within a day of today (UTC), so every time zone's "today" is accepted.
function dateOk(d) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(d)) return false;
  const t = Date.parse(d + 'T12:00:00Z');
  return Number.isFinite(t) && Math.abs(t - Date.now()) < 1.6 * 86400e3;
}
// The level a board is for: a numbered level by name, or a day's challenge (made once, then kept).
const making = new Map();
async function boardLevel(board) {
  const i = board.indexOf(':'), kind = board.slice(0, i), arg = board.slice(i + 1);
  if (kind === 'level') return BL.levelByName(arg) || null;
  if (kind !== 'daily' + BL.DAILY_V || !dateOk(arg)) return null;   // (only this version's daily)
  const key = `${arg}#v${BL.DAILY_V}`, row = q.daily.get(key);
  if (row) return JSON.parse(row.level);
  if (!making.has(key)) making.set(key, BL.makeDaily(arg).then(L => { q.addDaily.run(key, JSON.stringify(L)); making.delete(key); return L; }));
  return making.get(key);
}
const num = v => typeof v === 'number' && Number.isFinite(v) && Math.abs(v) < 1e5;
// The design, checked against the level: only its tools, as many as it allows, finite numbers.
function cleanDesign(L, d) {
  if (!d || typeof d !== 'object') return null;
  const beams = Array.isArray(d.beams) ? d.beams : [], nulls = Array.isArray(d.nulls) ? d.nulls : [];
  const count = t => beams.filter(b => b && b.type === t).length;
  for (const t of ['focus', 'steer']) if (count(t) > (L.tools[t] || 0)) return null;
  if (nulls.length > (L.tools.null || 0)) return null;
  const out = { beams: [], nulls: [], edits: {} };
  for (const b of beams) {
    if (!b || (b.type !== 'focus' && b.type !== 'steer')) return null;
    const w = b.weight === undefined ? 1 : b.weight;
    if (!num(w) || w < 0 || w > 1) return null;
    if (b.type === 'focus') { if (!num(b.x) || !num(b.y)) return null; out.beams.push({ type: 'focus', x: b.x, y: b.y, weight: w }); }
    else { if (!num(b.th)) return null; out.beams.push({ type: 'steer', th: b.th, weight: w }); }
  }
  for (const p of nulls) { if (!p || !num(p.x) || !num(p.y)) return null; out.nulls.push({ x: p.x, y: p.y }); }
  const n = BL.emitters(L, {}).length;
  for (const [k, e] of Object.entries(d.edits || {})) {
    const i = +k;
    if (!Number.isInteger(i) || i < 0 || i >= n || !e || (e.phase !== undefined && !num(e.phase))) return null;
    if (e.phase !== undefined) out.edits[i] = { phase: e.phase };
  }
  if (L.place && Array.isArray(d.ys)) {
    if (d.ys.length !== n || !d.ys.every(y => num(y) && Math.abs(y) <= BL.SPAN / 2)) return null;
    out.ys = d.ys.slice();
  }
  if (d.lam !== undefined) { if (![460, 500, 540, 580, 620].includes(d.lam)) return null; out.lam = d.lam; }
  return out;
}
const cleanName = s => typeof s === 'string' ? s.replace(/[\u0000-\u001f\u007f<>]/g, '').trim().slice(0, NAME_MAX) : '';

const hits = new Map();      // address -> recent submission times (ms)
function limited(addr) {
  const now = Date.now(), t = (hits.get(addr) || []).filter(x => now - x < 60e3);
  t.push(now); hits.set(addr, t);
  if (hits.size > 10000) hits.clear();
  return t.length > RATE;
}

async function handle(req) {
  const url = new URL(req.url, 'http://x');
  if (url.pathname === '/api/board' && req.method === 'GET') {
    const b = url.searchParams.get('b');
    if (!b || b.length > 80) return [400, { error: 'no such board' }];
    return [200, { board: b, top: q.top.all(b, TOP) }];
  }
  if (url.pathname === '/api/score' && req.method === 'POST') {
    const addr = req.headers['fly-client-ip'] || req.socket.remoteAddress || '';
    if (limited(addr)) return [429, { error: 'too many submissions; try again in a minute' }];
    let raw = '';
    for await (const c of req) { raw += c; if (raw.length > BODY_MAX) return [413, { error: 'too large' }]; }
    let body; try { body = JSON.parse(raw); } catch (e) { return [400, { error: 'bad request' }]; }
    const name = cleanName(body && body.name), b = body && body.board;
    if (!name) return [400, { error: 'a name is needed' }];
    if (typeof b !== 'string' || b.length > 80) return [400, { error: 'no such board' }];
    const L = await boardLevel(b);
    if (!L || L.sandbox) return [400, { error: 'no such board' }];
    const d = cleanDesign(L, body.design);
    if (!d) return [400, { error: 'that design isn\'t allowed on this level' }];
    const r = BL.evaluate(L, d);                     // (the score: secure bits, see secrecy())
    const score = Math.round(r.score * 1e4) / 1e4;   // (shown to 0.01; kept finer so ties are rare)
    q.upsert.run(b, name, score, JSON.stringify(d), Date.now());
    const best = q.best.get(b, name).score;
    return [200, { score, best, rank: q.above.get(b, best).n + 1 }];
  }
  if (url.pathname === '/health') return [200, { ok: true }];
  return [404, { error: 'not found' }];
}

http.createServer(async (req, res) => {
  const origin = req.headers.origin;
  const allow = origin && (ORIGINS.includes(origin) || /^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(origin)) ? origin : ORIGINS[0];
  const head = { 'access-control-allow-origin': allow, 'vary': 'origin', 'access-control-allow-methods': 'GET, POST', 'access-control-allow-headers': 'content-type' };
  if (req.method === 'OPTIONS') { res.writeHead(204, head); res.end(); return; }
  let status = 500, body = { error: 'something went wrong' };
  try { [status, body] = await handle(req); } catch (e) { console.error(e); }
  res.writeHead(status, { ...head, 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' });
  res.end(JSON.stringify(body));
}).listen(PORT, () => console.log(`leaderboard on :${PORT}, ${DB_PATH}`));
