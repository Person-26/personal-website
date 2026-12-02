# Personal website

Static site (plain HTML/CSS/JS, no build step on deploy). Site files live in `public/`.

Deployed to Cloudflare Workers via `npx wrangler deploy` on every push to `main`.
The beamforming game's leaderboard runs separately on fly.io (`leaderboard/server.mjs`, `fly.toml`,
app `perrycai-leaderboard`): plain Node with its built-in SQLite on a volume. `GET /api/board?b=...`
lists a board, `POST /api/score` takes a design and works its score out itself with the game's own code
(`public/antenna-physics.js`, `public/antenna-levels.js`), so scores can't be faked. The page finds it
through its `leaderboard-api` meta tag (locally, on port 8790: `PORT=8790 node leaderboard/server.mjs`).
Deploy it with `fly deploy` from the repo's root.

Pages are drawn by `waves.js` as simulated light: a scalar wave field of three visible frequencies on a plane in open space,
driven only by open (non-reflecting) boundaries at its left and right and solved mode by mode with FFTs
(WebGL2), with a
button to switch to the plain page. Any page that includes `waves.css` and
`waves.js` and puts its content in `<main id="content">` gets the same mode.
Without WebGL2 the plain HTML is shown.
The wavelength is set in the screen's own pixels (so it is finer under display scaling), within a GPU
memory budget, and the grid is made coarser if the first frames are slow (remembered in
`localStorage` as `waves-quality`).

`antenna.html` is a beamforming game, the site's own idea at small scale: arrays of emitters on the
boundaries, driven by ideal current sources, and the player designs the drive with standard tools
(focus by time reversal, steered beams, nulls by projection, weighted superpositions, per-emitter phase
edits) under hardware limits (sparse or placed emitters, phase-only 2-bit phase shifters, phase
shifters versus true time delays across three colours, which shows beam squint). `antenna-physics.js`
holds the physics; each reading is the light at a station relative to the most the array could put
there (all emitters at full amplitude, arriving in step), and the light is drawn as the same ratio
with WebGL2 (`antenna.js`). Focus, steering and nulls are each done by hand first (setting emitter
phases, with the panel showing how far each one's light arrives out of step), which unlocks the
tool. The last levels add fixed walls the tools don't know about (hard, soft and half mirrors, exact by
image sources for straight walls; the half mirror's reflection is taken as the same at every angle).
Obstacles of any shape (screens with slits, pillars, plates, corners; soft, hard, half-reflecting or
absorbing, the last two as impedance walls) are solved by the method of auxiliary sources: line
sources just inside each obstacle, fitted so the boundary condition holds round its outline; the field
outside is then an exact sum of waves, accurate to about 1e-3 (checked against the exact solution for a
circular pillar and by refining the sources). A daily challenge is generated from the date (seeded, so
the same for everyone), with two shapes of random kinds, 2-3 receivers, 1-2 eavesdroppers and
sometimes coarse phases or two colours; it has no pass mark, only a score. It opens after the Cancel
level. Scores (leaderboard) are secrecy capacity in bits per symbol: the weakest receiver's
log2(1 + SNR) less the strongest eavesdropper's, with the noise 30 dB below the most light possible. A sandbox sets the emitters,
colours, hardware, walls and stations freely. Every level has the same goal: each receiver within 1.5 dB of the best design an optimizer found
for that level with the in-game tools (its 0 dB), each eavesdropper at -15 dB or less; progress and designs are kept in `localStorage`.

`cv.pdf` is the CV page printed (its print styles are at the end of `waves.css`). After editing
`cv.html`, regenerate it with any Chromium, with the site served locally:
`chromium --headless --no-pdf-header-footer --print-to-pdf=public/cv.pdf http://127.0.0.1:8765/cv`.
