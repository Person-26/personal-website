# Personal website

Static site (plain HTML/CSS/JS, no build step on deploy). Site files live in `public/`.

Deployed to Cloudflare Workers via `npx wrangler deploy` on every push to `main`.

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
tool. Every level has the same goal: each receiver within 1.5 dB of the best design an optimizer found
for that level with the in-game tools (its 0 dB), each eavesdropper at -15 dB or less; progress and designs are kept in `localStorage`.

`cv.pdf` is the CV page printed (its print styles are at the end of `waves.css`). After editing
`cv.html`, regenerate it with any Chromium, with the site served locally:
`chromium --headless --no-pdf-header-footer --print-to-pdf=public/cv.pdf http://127.0.0.1:8765/cv`.
