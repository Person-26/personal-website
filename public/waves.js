// The page as light: the plane z = 0 in a slab of uniform medium filled with a scalar wave field,
// seen the way an eye sees light. The slab lies between two boundary planes (the "ends") just
// beyond the screen's left and right edges. They are the only inputs, and they are open: each
// sends light in and lets whatever reaches it leave, so nothing reflects. It is not a waveguide:
// there are no walls, and the slab is unbounded up, down and in depth.
//
// The field is three waves, at the frequencies of visible light at 460 nm (blue), 540 nm (green)
// and 620 nm (red), scaled down so that 550 nm would be 200 Hz: 239, 204 and 177 Hz. Three are
// enough: the eye has three kinds of colour receptor, so three spectral lines can match any colour
// on the page, as a laser projector does. Each pixel's colour is what those frequencies look like
// together: the intensity of each on the middle plane, weighted by the eye's colour matching
// functions (CIE 1931, analytic fit) and turned into sRGB. Nothing else sets a colour.
//
// The slab: x across the screen, between the two ends; y along the page (unbounded, uniform);
// z deep (unbounded, uniform; the field mirror-symmetric about the screen). Inside,
// the wave equation u_tt = c^2 lap u, the same c for every frequency (set by
// WAVELENGTH, the wavelength at 200 Hz in CSS px). Each end sends in a prescribed wave and lets whatever arrives
// leave. Nothing else is driven: the screen is lit only by light that has come in from the ends.
//
// The medium is uniform in y and z, so its light is a sum of modes e^{i(kx x + ky y)} cos(kz z),
// each crossing in x at its own sideways wavenumber kx = sqrt(k^2 - ky^2 - kz^2): the left end
// sends those with kx > 0, the right end those with kx < 0. On the middle plane they add up to any
// pattern with |q| < k, so the ends can hold the page there (to about half a wavelength), as long
// as the light also moves sideways: light with |kx| near 0 runs almost along y or z and takes
// forever to get in from the ends, so the page is fitted without it (|kx| > GRAZE k).
//
// The fit: for each frequency, the field on the middle plane whose amplitude is the page's, with
// its phase free (Gerchberg-Saxton, with FFTs), seeded with light slanted toward the middle (sin =
// TILT): the left half of the page carried mostly from the left end, the right half from the
// right. What each end sends follows from that field mode by mode.
//
// Arrival, exactly: for each mode, the crossing from an end is a 1D Klein-Gordon problem in x
// (u_tt = c^2 u_xx - c^2 (k^2 - kx^2) u), whose response to a wave switched on at the end is known
// in closed form: nothing until the light-speed front, then the wave arriving at its group velocity
// c |kx| / k, dispersed. The ends switch on sharply (RAMP), so the front rings: precursors ahead of
// it, overshoot and beats behind it, travelling in from the ends. Summed over a row's modes, the
// response is a function of rho = sqrt(tau^2 - (x / c)^2) alone (see "The arrival, in closed form"
// below): a table near the front and, beyond it, a slowly varying envelope on a ring of rho steps,
// per row, end and frequency. Each frame every pixel adds the light that reached it since the last
// frame to its running sum; once the slowest light has arrived (amax), the steady field is drawn.
//
// The page changes when it loads and while it scrolls. The field moves with the page; the ends are
// refitted as it scrolls (each refit keeps the light already there and fits only what is new),
// and each row of the page is lit from the moment it first came into view: light from the ends
// has been arriving there since. Light that scrolls off the screen is gone.
(() => {
'use strict';

const WAVELENGTH = 4;      // px: the wavelength at 200 Hz, in the screen's own pixels (a page's
                           // data-wavelength, then ?wavelength=, override, in CSS px). Its clock runs
                           // as if it were 4 CSS px: the light crosses the screen as fast at any
                           // display scaling, only finer where the screen has more pixels
const QUALITY_STEP = 0.8;  // the grid's density is cut by this while frames are slow ...
const QUALITY_MIN = 0.4;   // ... down to this
const SLOW_FRAME = 22;     // ms: a median frame longer than this (under ~45 fps) is slow ...
const FAST_FRAME = 12;     // ms: ... one under this leaves room: the next visit tries a finer grid
// The frequencies: visible light at these wavelengths (nm), scaled so that 550 nm is 200 Hz.
const LAMBDA = [460, 540, 620];
const F_REF = 200, LAMBDA_REF = 550;
const FREQ = LAMBDA.map(l => F_REF * LAMBDA_REF / l);
// Linear sRGB of unit intensity at each frequency (CIE 1931 analytic fit, scaled so all three at
// unit intensity have unit green), and a non-negative mix of frequencies for each sRGB channel
// with SEE * MIX = identity: the page's colours split exactly into the frequencies' intensities.
const SEE = [
  [-0.00643, -0.43319, 1.69758],
  [-0.07621, 1.17375, -0.09754],
  [1.37121, -0.12184, -0.02223],
];
const MIX = [[0.01429, 0.08145, 0.73388], [0.05097, 0.87585, 0.04892], [0.60214, 0.22381, 0.01526], [0, 0, 0]];
const PPW = 2.5;           // grid points per wavelength of the finest (blue) light
const GPU_BUDGET = 400e6;  // bytes of GPU memory the field may take (else the wavelength is made longer)
const BAND = 0.9;          // patterns fitted up to this fraction of each frequency's wavenumber
const TAPER = 0.75;        // ... rolling off smoothly from this fraction of that
const GRAZE = 0.1;         // no light with |kx| below this fraction of k ...
const GRAZE_FULL = 0.22;   // ... full light above this
const TILT = 0.3;          // sin of the slant toward the middle the fit starts from
const GS_ITERS = 8;        // phase-fit rounds for a new page ...
const GS_ITERS_SCROLL = 3; // ... and for a scrolled one (most of it kept)
const STEP_WORK = 1 << 20;  // transform points per frame for a scrolled fit (it is spread over frames: on a
                           // larger grid, fewer steps per frame, so a frame's work stays about the same)
const RING = 12;           // grid points around the screen left free by the fit; the ends sit at its edge
const RAMP = 0.04;         // s: the ends switch a row's light on over this (8 cycles at 200 Hz):
                           // sharp, so the light arrives as a ringing front, not a fade
const WELL_N = 192;        // samples of the dragged well's path kept ...
const WELL_DT = 1 / 80;    // s: ... one per this (so 2.4 s of it: longer than light takes to cross)
const WELL_R0 = 4;         // grid points: the well's core
const WELL_GAIN = 1;       // the well's charge: how bright its light is per unit of current / c
const WELL_DEPTH = 0.35;   // the well's depth: how much of the light at it it scatters (at its core)
const PITCH = 40;          // the well's motion meets the light at this many times its frequency (on a
                           // page whose light is slowed by the same factor, data-slow="40", that is
                           // just the slowed clock: the light's frequency is the hand's own)
const BELL = 0.1;          // s: the window the shaking is measured over (its bell, in frequency,
                           // 1 / (2 pi BELL) = 1.6 Hz wide: the whole visible range, 3.9-7.2 Hz)
const WIN_A = BELL / Math.sqrt(3);   // s: the window is one-sided, tau^2 e^(-tau / WIN_A) at age tau:
                           // as wide in frequency as that bell, but weighted toward now (it lags
                           // ~0.15 s, where a symmetric bell kept causal lags 0.23 s)
const STEP_GAP = 100;      // ms: start a refit at most this often while scrolling

const root = document.documentElement;
const canvas = document.getElementById('field');
const doc = document.getElementById('content');
const hudText = document.getElementById('hud-text');
const modeButton = document.getElementById('mode');
const clickButton = document.getElementById('clicks');   // drag a charge through the field, or not
const reduce = matchMedia('(prefers-reduced-motion: reduce)');
const params = new URLSearchParams(location.search);
// A page may slow its light down (data-slow): time in the field runs that many times slower than
// real time, so light that is 200 Hz in the field is 200 / SLOW Hz to the viewer, and crosses
// that much slower.
const SLOW = Math.max(1, +doc.dataset.slow || 1);
// Real s per field s: SLOW, over how much faster the field's clock runs on a finer grid (phys.rate).
const realPerField = () => SLOW / phys.rate;
const CHARGE = +doc.dataset.charge || 1;   // a page may make the well's charge weaker or stronger

let gl = null;
try {
  gl = canvas.getContext('webgl2', { antialias: false, depth: false, stencil: false, alpha: false });
} catch (e) { gl = null; }
if (!gl || !gl.getExtension('EXT_color_buffer_float')) return;   // the plain HTML page stays

// ---------------------------------------------------------------- shaders
// The grid (F.x x F.y, powers of two, periodic) holds the screen at (OX, OY) and a free ring
// around it; the window is the screen and its ring. Fields and spectra hold two complex numbers
// per texel: frequencies 2p and 2p + 1 of part p (the fourth is spare: on the window, where most of
// the memory is, part 1 is stored with two channels, not four).
// GLSL leaves % undefined for negative operands (SwiftShader treats them as unsigned): imod is a mod in [0, n).
const HEAD = '#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\nprecision highp sampler2DArray;\nout vec4 o;\n' +
  'int imod(int a, int n) { int r = a - n * int(floor(float(a) / float(n))); return r < 0 ? r + n : r >= n ? r - n : r; }\n';
const VS = '#version 300 es\nin vec2 p;\nvoid main(){ gl_Position = vec4(p, 0.0, 1.0); }';
const CPLX = `
vec2 cmul(vec2 a, vec2 b) { return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
vec2 cis(float a) { return vec2(cos(a), sin(a)); }`;
// The wave vector (radians per grid point) of spectral index n, and the light the ends can
// deliver: crossing patterns (|q| < BAND k, tapered) that also move sideways (|kx| > GRAZE k).
const Q = `
uniform ivec2 F;
vec2 wave(ivec2 n) {
  return 6.28318531 * vec2(n.x < F.x / 2 ? n.x : n.x - F.x, n.y < F.y / 2 ? n.y : n.y - F.y) / vec2(F);
}
vec2 band(ivec2 n, vec2 k) {
  vec2 v = wave(n);
  vec2 t = clamp((length(v) / (${BAND} * k) - ${TAPER}) / (1.0 - ${TAPER}), 0.0, 1.0);
  vec2 g = clamp((abs(v.x) / k - ${GRAZE}) / ${(GRAZE_FULL - GRAZE).toFixed(4)}, 0.0, 1.0);
  return (0.5 + 0.5 * cos(3.14159265 * t)) * (0.5 - 0.5 * cos(3.14159265 * g));
}`;

// One radix-2 Stockham pass on two complex numbers per texel.
const FS_FFT = HEAD + CPLX + `
uniform sampler2D src;
uniform int size, sub, horiz;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int idx = horiz == 1 ? p.x : p.y;
  int hs = sub / 2;
  int ev = (idx / sub) * hs + (idx % hs);
  int od = ev + size / 2;
  vec4 e = texelFetch(src, horiz == 1 ? ivec2(ev, p.y) : ivec2(p.x, ev), 0);
  vec4 q = texelFetch(src, horiz == 1 ? ivec2(od, p.y) : ivec2(p.x, od), 0);
  vec2 w = cis(-6.283185307179586 * float(idx % sub) / float(sub));
  o = e + vec4(cmul(w, q.xy), cmul(w, q.zw));
}`;


// Start of the fit: each frequency's target amplitude (square root of its share of the page's
// light), with the phase of light slanted toward the middle; rows kept from the last fit start
// (and stay) as they were.
const FS_GS_INIT = HEAD + CPLX + `
uniform sampler2D T, C;        // the page (linear sRGB); the last fit, made cs rows ago
uniform int cs;
uniform ivec2 lit;             // rows [lit.x, lit.y) keep the last fit
uniform vec3 share[2];         // this part's two rows of MIX
uniform vec2 k;                // this part's two wavenumbers, radians per grid point
uniform float xc;              // the screen's middle column
void main() {
  ivec2 n = ivec2(gl_FragCoord.xy);
  if (n.y >= lit.x && n.y < lit.y) { o = texelFetch(C, ivec2(n.x, n.y + cs), 0); return; }
  vec3 t = texelFetch(T, n, 0).rgb;
  float a0 = sqrt(max(dot(share[0], t), 0.0)), a1 = sqrt(max(dot(share[1], t), 0.0));
  vec2 tilt = -${TILT} * k * abs(float(n.x) + 0.5 - xc);
  o = vec4(a0 * cis(tilt.x), a1 * cis(tilt.y));
}`;
// Keep only the light the ends can deliver, conjugated and scaled for the inverse transform.
const FS_GS_BAND = HEAD + Q + `
uniform sampler2D X;
uniform vec2 k;
void main() {
  ivec2 n = ivec2(gl_FragCoord.xy);
  vec2 w = band(n, k) / float(F.x * F.y);
  vec4 x = texelFetch(X, n, 0) * vec4(w.x, w.x, w.y, w.y);
  o = vec4(x.x, -x.y, x.z, -x.w);
}`;
// Keep that field's phase; put the target amplitude back on the screen (the kept rows as they
// were), leave the ring free and keep the rest dark.
const FS_GS_PHASE = HEAD + `
uniform sampler2D Y, T, C;
uniform int cs;
uniform ivec2 lit;
uniform vec3 share[2];
uniform ivec4 win;             // the screen: x, y, w, h
uniform int ring;
vec2 unit(vec2 z) { float m = length(z); return m > 1e-20 ? z / m : vec2(1.0, 0.0); }
void main() {
  ivec2 n = ivec2(gl_FragCoord.xy);
  vec4 y = texelFetch(Y, n, 0);
  vec2 z0 = vec2(y.x, -y.y), z1 = vec2(y.z, -y.w);
  ivec2 r = max(win.xy - n, n - (win.xy + win.zw - 1));   // > 0 outside the screen
  int out_ = max(r.x, r.y);
  if (out_ > ring) { o = vec4(0.0); return; }
  if (out_ > 0) { o = vec4(z0, z1); return; }
  if (n.y >= lit.x && n.y < lit.y) { o = texelFetch(C, ivec2(n.x, n.y + cs), 0); return; }
  vec3 t = texelFetch(T, n, 0).rgb;
  float a0 = sqrt(max(dot(share[0], t), 0.0)), a1 = sqrt(max(dot(share[1], t), 0.0));
  o = vec4(a0 * unit(z0), a1 * unit(z1));
}`;
// Several outputs (location i: o<i>).
const HEADN = n => HEAD.replace('out vec4 o;\n', Array.from({ length: n }, (_, i) => `layout(location=${i}) out vec4 o${i};\n`).join(''));
// The arrival, in closed form: per row and end, the light U' of each mode (kx, kappa); its response
// H(rho) = sum U' kappa J1(kappa rho) / rho, tabulated near the front (rho < RHO0) and, beyond, as the
// slowly varying Ghat(rho) = e^{i w rho} sum U' kappa H2_1(kappa rho) / (2 rho) on a ring of rho steps
// HS; each pixel adds the integral of e^{i w tau} H over the light's new ages every frame (Gauss, 3
// nodes per PH radians of phase), and the last RAMP of it (the source's turn-on) directly.
const RHO0 = 0.015, NFI = 128, NDB = 128, HS = 1e-3, RAMPH = Math.round(RAMP / HS), PH = 4, JOFF = 2;
const CPLX2 = `
vec2 cdiv(vec2 a, vec2 b) { return vec2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y) / dot(b, b); }
vec2 nI(vec2 a) { return vec2(a.y, -a.x); }
vec2 cisC(float c) { return cis(6.28318531 * fract(c)); }
const float AK1 = 0.375, AK2 = 0.1171875, AK3 = 0.1025390625, AK4 = 0.144195556640625;
const float RHO0 = ${RHO0}, HS = ${HS}, RAMP = ${RAMP};
float ramp(float x) { return x <= 0.0 ? 0.0 : x >= RAMP ? 1.0 : 0.5 - 0.5 * cos(3.14159265 * x / RAMP); }
float dramp(float x) { return x <= 0.0 || x >= RAMP ? 0.0 : 1.57079633 / RAMP * sin(3.14159265 * x / RAMP); }`;

// Each mode's light from end `side` in each row (slot), for part `part`'s frequencies: the fit's
// (unconjugated, x-spectral) amplitude, moved to the end. Column (side * 3 + f) * NUM + i.
const FS_UM = HEAD + CPLX + `
uniform sampler2D X, MD;
uniform int part, off, X0, WW, NUM;
uniform ivec2 F;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int i = p.x % NUM, sf = p.x / NUM, s = sf / 3, f = sf % 3;
  if ((f == 2) != (part == 1)) discard;
  int n = int(texelFetch(MD, ivec2(i, f), 0).w);
  if (n == 0) { o = vec4(0.0); return; }
  vec4 x = texelFetch(X, ivec2(s == 0 ? n : F.x - n, p.y + off), 0);
  int m2 = 2 * F.x, m = s == 0 ? n * (2 * X0 - 1) : -n * (2 * (X0 + WW) - 1);
  m = imod(m, m2);
  o = vec4(cmul(f == 1 ? x.zw : x.xy, cis(3.14159265 * float(m) / float(F.x))), 0.0, 0.0);
}`;
// The response near the front, H(i RHO0 / NFI), per row, end and frequency.
const FS_FRONT = HEAD + `
uniform sampler2D UM, MD;
uniform int NUM;
float bessj1(float x) {
  float ax = abs(x);
  if (ax < 8.0) {
    float y = x * x;
    return x * (72362614232.0 + y * (-7895059235.0 + y * (242396853.1 + y * (-2972611.439 + y * (15704.48260 + y * -30.16036606)))))
      / (144725228442.0 + y * (2300535178.0 + y * (18583304.74 + y * (99447.43394 + y * (376.9991397 + y)))));
  }
  float z = 8.0 / ax, y = z * z, xx = ax - 2.356194491;
  float a1 = 1.0 + y * (0.183105e-2 + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * -0.240337019e-6)));
  float a2 = 0.04687499995 + y * (-0.2002690873e-3 + y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)));
  float r = sqrt(0.636619772 / ax) * (cos(xx) * a1 - z * sin(xx) * a2);
  return x < 0.0 ? -r : r;
}
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int i = p.x % ${NFI + 3}, sf = p.x / ${NFI + 3}, f = sf % 3;
  float r = float(i) * ${(RHO0 / NFI).toExponential(8)};
  vec2 h = vec2(0.0);
  for (int m = 0; m < NUM; m++) {
    float k = texelFetch(MD, ivec2(m, f), 0).x;
    h += texelFetch(UM, ivec2(sf * NUM + m, p.y), 0).xy * (i == 0 ? 0.5 * k * k : k * bessj1(k * r) / r);
  }
  o = vec4(h, 0.0, 0.0);
}`;
// What the fast (H1) part of the response beyond RHO0 adds, by parts, at distance d_i = RHO0 sinh(i DS)
// from the end: (B, Bw), the coefficients of ramp and its slope where the light passes RHO0, without
// the phase e^{i w tau0}. Column NDB: S = sum U'.
const FS_B = HEAD + CPLX + CPLX2 + `
uniform sampler2D UM, MD;
uniform int NUM;
uniform float DS;
uniform vec3 W;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int i = p.x % ${NDB + 1}, sf = p.x / ${NDB + 1}, f = sf % 3;
  vec2 B = vec2(0.0), Bw = vec2(0.0);
  if (i == ${NDB}) {
    for (int m = 0; m < NUM; m++) B += texelFetch(UM, ivec2(sf * NUM + m, p.y), 0).xy;
    o = vec4(B, 0.0, 0.0);
    return;
  }
  float d = RHO0 * sinh(float(i) * DS), t0 = sqrt(d * d + RHO0 * RHO0), w = W[f];
  for (int m = 0; m < NUM; m++) {
    float k = texelFetch(MD, ivec2(m, f), 0).x;
    vec2 u = texelFetch(UM, ivec2(sf * NUM + m, p.y), 0).xy;
    float z = k * RHO0, iz = 1.0 / z, iz2 = iz * iz;
    vec2 P = vec2(1.0 + AK2 * iz2 - AK4 * iz2 * iz2, AK1 * iz - AK3 * iz2 * iz);
    vec2 Pd = vec2(-2.0 * AK2 * iz2 * iz + 4.0 * AK4 * iz2 * iz2 * iz, -AK1 * iz2 + 3.0 * AK3 * iz2 * iz2);
    vec2 A = cmul(u, cmul(cis(-2.35619449), P)) * (k / (2.0 * RHO0) * sqrt(0.636619772 / z));
    vec2 dA = cmul(A, vec2(-1.5 / RHO0, 0.0) + k * cdiv(Pd, P)) * (t0 / RHO0);
    float p1 = w + k * t0 / RHO0, p2 = -k * d * d / (RHO0 * RHO0 * RHO0);
    vec2 q = nI(A) / p1, dq = nI(dA) / p1 - nI(A) * p2 / (p1 * p1), e = cis(k * RHO0);
    B -= cmul(q - nI(dq) / p1, e);
    Bw -= cmul(nI(q) / p1, e);
  }
  o = vec4(B, Bw);
}`;
// New steps of the ring: Ghat and HS dGhat/drho at rho = j HS, j = step - the row's lit step + JOFF
// (ahead, by the farthest distance, of the light's age), in column step mod NR; row side * HH + slot. Outputs (G0, G1), (G0', G1'), (G2, G2').
const FS_RING = HEADN(3) + CPLX + CPLX2 + `
uniform sampler2D UM, MD, AG;
uniform int NUM, NR, HH, top, JOFF;
uniform float AMAXJ;
uniform vec3 W;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int s = p.y / HH, slot = p.y % HH;
  float Ja = texelFetch(AG, ivec2(slot, 0), 0).x;
  int j = int(Ja) + JOFF - imod(top - p.x, NR);
  o0 = vec4(0.0); o1 = vec4(0.0); o2 = vec4(0.0);
  if (Ja < 0.0 || Ja >= AMAXJ || j < 2) return;
  float r = max(float(j) * HS, 0.5 * RHO0);
  vec2 g[3], gd[3];
  for (int f = 0; f < 3; f++) {
    g[f] = vec2(0.0); gd[f] = vec2(0.0);
    for (int m = 0; m < NUM; m++) {
      vec4 md = texelFetch(MD, ivec2(m, f), 0);
      float k = md.x, ph = float(uint(j) * (uint(md.y) | (uint(md.z) << 16))) * 1.46291808e-9;
      vec2 u = texelFetch(UM, ivec2((s * 3 + f) * NUM + m, slot), 0).xy;
      float z = k * r, iz = 1.0 / z, iz2 = iz * iz;
      vec2 P = vec2(1.0 + AK2 * iz2 - AK4 * iz2 * iz2, -AK1 * iz + AK3 * iz2 * iz);
      vec2 Pd = vec2(-2.0 * AK2 * iz2 * iz + 4.0 * AK4 * iz2 * iz2 * iz, AK1 * iz2 - 3.0 * AK3 * iz2 * iz2);
      vec2 gm = cmul(u, cmul(cis(ph + 2.35619449), P)) * (k / (2.0 * r) * sqrt(0.636619772 / z));
      g[f] += gm;
      gd[f] += cmul(gm, vec2(-1.5 / r, W[f] - k) + k * cdiv(Pd, P));
    }
  }
  o0 = vec4(g[0], g[1]); o1 = HS * vec4(gd[0], gd[1]); o2 = vec4(g[2], HS * gd[2]);
}`;

// Shared by the accumulator and the output: the integral, over the light's ages e (past the time d it
// takes from the end) in [e0, e1], of e^{i w tau} H(rho) dtau, rho = sqrt(e (e + 2d)), per frequency;
// with the turn-on ramp(ea - e) if wt. Near the front from the table; beyond, the slow (H2) part from
// the ring (its fast part is done by parts, in the table BT).
const ARR = `
uniform sampler2D FR, RG0, RG1, RG2, AG;
uniform int NR, JOFF, TN, HH, WW;
uniform float cps, AMAXJ, fa;
uniform vec3 W, KMX, KMN;
const float GX[3] = float[3](-0.7745966692, 0.0, 0.7745966692), GW[3] = float[3](0.5555555556, 0.8888888889, 0.5555555556);
vec3 FH() { return W * 0.159154943; }
void gHat(int row, int lm, float r, out vec2 g[3]) {
  float u = r / HS; int i = int(u); float x = u - float(i);
  int c0 = (lm + i) % NR, c1 = (c0 + 1) % NR;
  vec4 a0 = texelFetch(RG0, ivec2(c0, row), 0), b0 = texelFetch(RG1, ivec2(c0, row), 0), e0 = texelFetch(RG2, ivec2(c0, row), 0);
  vec4 a1 = texelFetch(RG0, ivec2(c1, row), 0), b1 = texelFetch(RG1, ivec2(c1, row), 0), e1 = texelFetch(RG2, ivec2(c1, row), 0);
  float x2 = x * x, h01 = x2 * (3.0 - 2.0 * x), h00 = 1.0 - h01, h10 = x * (x2 - 2.0 * x + 1.0), h11 = x2 * (x - 1.0);
  vec4 ga = h00 * a0 + h10 * b0 + h01 * a1 + h11 * b1;
  g[0] = ga.xy; g[1] = ga.zw;
  g[2] = h00 * e0.xy + h10 * e0.zw + h01 * e1.xy + h11 * e1.zw;
}
void front3(int s, int slot, float r, out vec2 h[3]) {
  float u = r * ${(NFI / RHO0).toFixed(6)}; int i = clamp(int(u), 1, ${NFI}); float x = u - float(i);
  for (int f = 0; f < 3; f++) {
    int c = (s * 3 + f) * ${NFI + 3} + i;
    vec2 p0 = texelFetch(FR, ivec2(c - 1, slot), 0).xy, p1 = texelFetch(FR, ivec2(c, slot), 0).xy;
    vec2 p2 = texelFetch(FR, ivec2(c + 1, slot), 0).xy, p3 = texelFetch(FR, ivec2(c + 2, slot), 0).xy;
    h[f] = p1 + 0.5 * x * (p2 - p0 + x * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + x * (3.0 * (p1 - p2) + p3 - p0)));
  }
}
void integ(int s, int slot, int lm, float d, float e0, float e1, bool wt, float ea, inout vec2 acc[3]) {
  if (e1 <= e0) return;
  vec3 fh = FH();
  float rl = sqrt(e0 * (e0 + 2.0 * d)), rh = sqrt(e1 * (e1 + 2.0 * d));
  float a0 = rl, b0 = min(rh, RHO0);
  vec2 v[3];
  if (b0 > a0) {
    vec2 fs[3] = vec2[3](vec2(0.0), vec2(0.0), vec2(0.0));
    int n = clamp(int(ceil(2.0 * max(W.x, max(W.y, W.z)) * (b0 - a0) / ${PH}.0)), 1, 4096);
    float hs = (b0 - a0) / float(n);
    for (int k = 0; k < n; k++) for (int q = 0; q < 3; q++) {
      float r = a0 + hs * (float(k) + 0.5 + 0.5 * GX[q]), t = sqrt(d * d + r * r), e = r * r / (t + d);
      float wg = 0.5 * hs * GW[q] * r / t;
      if (wt) wg *= ramp(ea - e);
      front3(s, slot, r, v);
      for (int f = 0; f < 3; f++) fs[f] += cmul(cisC(fh[f] * e), v[f]) * wg;
    }
    for (int f = 0; f < 3; f++) acc[f] += cmul(fs[f], cisC(fh[f] * d));
  }
  a0 = max(rl, RHO0); b0 = rh;
  if (b0 > a0) {
    float ta = sqrt(d * d + a0 * a0), tb = sqrt(d * d + b0 * b0);
    vec3 r3 = max(KMX - W * (a0 / ta), W * (b0 / tb) - KMN);
    int n = clamp(int(ceil(max(r3.x, max(r3.y, r3.z)) * (b0 - a0) / ${PH}.0)), 1, 4096);
    float hs = (b0 - a0) / float(n);
    int row = s * HH + slot;
    for (int k = 0; k < n; k++) for (int q = 0; q < 3; q++) {
      float r = a0 + hs * (float(k) + 0.5 + 0.5 * GX[q]), t = sqrt(d * d + r * r);
      float wg = 0.5 * hs * GW[q] * r / t;
      if (wt) wg *= ramp(ea - r * r / (t + d));
      gHat(row, lm, r, v);
      float ph = d * d / (t + r);
      for (int f = 0; f < 3; f++) acc[f] += cmul(cisC(fh[f] * ph), v[f]) * wg;
    }
  }
}
float dist(int s, int x) { return (s == 0 ? float(x) + 0.5 : float(WW - x) - 0.5) / cps; }
int ringBase(float Ja) { return imod(TN - int(Ja) - JOFF, NR); }`;
// The settled part of the arrival, per point (row: slot): the integral above over the ages that have
// passed the turn-on since the last frame, added on. Side 0 (f0, f1), side 1 (f0, f1), (s0 f2, s1 f2).
const FS_ACC = HEADN(3) + CPLX + CPLX2 + ARR + `
uniform sampler2D CP0, CP1, CP2;
uniform float faP;
uniform int dT;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 ag = texelFetch(AG, ivec2(p.y, 0), 0).xy;
  float Ja = ag.x;
  bool fresh = ag.y > 0.5;
  o0 = vec4(0.0); o1 = vec4(0.0); o2 = vec4(0.0);
  if (Ja < 0.0 || Ja >= AMAXJ) return;
  if (!fresh) { o0 = texelFetch(CP0, p, 0); o1 = texelFetch(CP1, p, 0); o2 = texelFetch(CP2, p, 0); }
  int lm = ringBase(Ja);
  for (int s = 0; s < 2; s++) {
    float d = dist(s, p.x);
    float en = HS * ((Ja - ${RAMPH}.0) + fa) - d, ep = fresh ? -1.0 : HS * ((Ja - float(dT) - ${RAMPH}.0) + faP) - d;
    vec2 a[3] = vec2[3](vec2(0.0), vec2(0.0), vec2(0.0));
    integ(s, p.y, lm, d, max(ep, 0.0), max(en, 0.0), false, 0.0, a);
    if (s == 0) { o0 += vec4(a[0], a[1]); o2.xy += a[2]; } else { o1 += vec4(a[0], a[1]); o2.zw += a[2]; }
  }
}`;
// The field now, on the window: from each end, the source's light that has come straight along the row,
// less d times the arrival integral (settled part, the turn-on still under way, and the fast part at the
// front); rows lit long enough ago, the steady field. Outputs (f0, f1) and (f2, 0, 0).
const FS_OUT = HEADN(2) + CPLX + CPLX2 + ARR + `
uniform sampler2D C0, C1, C2, BT, ST0, ST1;
uniform int base;
uniform float DS;
void main() {
  ivec2 n = ivec2(gl_FragCoord.xy);
  int ys = (base + n.y) % HH;
  float Ja = texelFetch(AG, ivec2(ys, 0), 0).x;
  o0 = vec4(0.0); o1 = vec4(0.0);
  if (Ja < 0.0) return;
  ivec2 q = ivec2(n.x, ys);
  if (Ja >= AMAXJ) { o0 = texelFetch(ST0, q, 0); o1 = vec4(texelFetch(ST1, q, 0).xy, 0.0, 0.0); return; }
  vec3 fh = FH();
  vec4 c0 = texelFetch(C0, q, 0), c1 = texelFetch(C1, q, 0), c2 = texelFetch(C2, q, 0);
  int lm = ringBase(Ja);
  vec2 sum[3] = vec2[3](vec2(0.0), vec2(0.0), vec2(0.0));
  for (int s = 0; s < 2; s++) {
    float d = dist(s, n.x), ea = HS * (Ja + fa) - d;
    vec2 tl[3] = vec2[3](vec2(0.0), vec2(0.0), vec2(0.0));
    integ(s, ys, lm, d, max(ea - RAMP, 0.0), max(ea, 0.0), true, ea, tl);
    float t0 = sqrt(d * d + RHO0 * RHO0), e0 = RHO0 * RHO0 / (t0 + d);
    float u = asinh(d / RHO0) / DS; int i = clamp(int(u), 1, ${NDB - 3}); float x = u - float(i);
    vec2 C[3] = vec2[3](c0.xy, c0.zw, c2.xy);
    if (s == 1) C = vec2[3](c1.xy, c1.zw, c2.zw);
    for (int f = 0; f < 3; f++) {
      int c = (s * 3 + f) * ${NDB + 1};
      vec4 p0 = texelFetch(BT, ivec2(c + i - 1, ys), 0), p1 = texelFetch(BT, ivec2(c + i, ys), 0);
      vec4 p2 = texelFetch(BT, ivec2(c + i + 1, ys), 0), p3 = texelFetch(BT, ivec2(c + i + 2, ys), 0);
      vec4 b = p1 + 0.5 * x * (p2 - p0 + x * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + x * (3.0 * (p1 - p2) + p3 - p0)));
      vec2 S = texelFetch(BT, ivec2(c + ${NDB}, ys), 0).xy, cw = cisC(fh[f] * d);
      sum[f] += ramp(ea) * cmul(cw, S)
        - d * (C[f] + tl[f] + cmul(ramp(ea - e0) * b.xy + dramp(ea - e0) * b.zw, cmul(cw, cisC(fh[f] * e0))));
    }
  }
  o0 = vec4(sum[0], sum[1]); o1 = vec4(sum[2], 0.0, 0.0);
}`;

// A region of a (conjugated) transform, conjugated back.
const FS_TAKE = HEAD + `
uniform sampler2D X;
uniform ivec2 org;
void main() {
  vec4 x = texelFetch(X, ivec2(gl_FragCoord.xy) + org, 0);
  o = vec4(x.x, -x.y, x.z, -x.w);
}`;

// A region of a texture, as it is.
const FS_COPY = HEAD + `
uniform sampler2D X;
uniform ivec2 org;
void main() { o = texelFetch(X, ivec2(gl_FragCoord.xy) + org, 0); }`;

// What the eye sees: each frequency's intensity, through the colour matching functions, as
// linear sRGB: averaged over its cycle, since the eye cannot follow 200 Hz, except where the light
// is slowed (data-slow) to a few Hz, which the eye can follow: there, its square as it is now, so
// its crests and troughs are seen moving. First, the dragged well's light. The well, where the pointer is held, is a charge,
// and moving it is a current, J = q v. A current radiates only at the frequencies it has: shaken
// at f, the well shines at PITCH f, a wavelength the eye sees as some colour, through the same
// colour matching functions as everything else (so their overlap is the eye's); that colour is
// carried by the three frequencies here in the mix that looks the same. Standing still or
// dragged steadily it has no such frequency, and outside the visible range none the eye sees.
// Each point gets the light from where the well was when it left (|x - s(t')| = c (t - t'),
// every root summed: shaken faster than light, there are several), as from an antenna: the part
// of J across the line to it (strongest sideways to the shaking), falling off as 1/sqrt(r), since
// the well runs through the medium's depth, a line source.
// The well is also a dip in the medium, so, moving or not, it scatters the light passing through
// it (to first order: Born): it sends on the page's light at its position, at the same frequency,
// as an outgoing wave (the 2D one: e^{i(kr + pi/4)} / sqrt(r)). The ends are not refitted for it,
// so the page is disturbed around it: rings, and a shadow downstream. Taken where the well was
// when the light left, as the rest, the scattering of a moving well is Doppler-shifted exactly:
// the light's phase along its path and the changing distance are both in it. (The shifted light is
// still shown in its own frequency's colour.) Let go, the well is gone; its last light moves on.
const FS_SEE = HEAD + CPLX + `
uniform sampler2D C0, C1, WT;   // WT: the well's path, newest first: row 0 window x, y (grid
                                // points), age (s), there (1) or not (0); rows 1-3 per
                                // frequency, J (complex x, y)
uniform mat3 see;
uniform int nw;
uniform float inst;             // 1: show the field as it is now, not its average (slowed light)
uniform vec3 wt;                // per frequency: its phase now, omega t (mod 2 pi)
uniform vec3 kf;                // per frequency: radians per grid point
uniform float cps;
void main() {
  ivec2 n = ivec2(gl_FragCoord.xy);
  vec4 a = texelFetch(C0, n, 0), b = texelFetch(C1, n, 0);
  if (nw > 1) {
    vec2 x = vec2(n);
    vec4 p = texelFetch(WT, ivec2(0, 0), 0);
    float f0 = length(x - p.xy) - cps * p.z;
    for (int i = 0; i + 1 < ${WELL_N}; i++) {
      if (i + 1 >= nw) break;
      vec4 q = texelFetch(WT, ivec2(i + 1, 0), 0);
      float f1 = length(x - q.xy) - cps * q.z;
      if (f0 >= 0.0 && f1 < 0.0) {                // the light here left during this step
        float u = f0 / (f0 - f1);
        vec2 s = mix(p.xy, q.xy, u);
        float r = length(x - s);
        vec2 dir = (x - s) / max(r, 1e-3), side = vec2(-dir.y, dir.x);
        float g = ${(WELL_GAIN * CHARGE).toFixed(4)} / cps * sqrt(${WELL_R0.toFixed(1)} / max(r, ${WELL_R0.toFixed(1)}));
        vec2 j[3];
        for (int c = 0; c < 3; c++) {
          vec4 J = mix(texelFetch(WT, ivec2(i, c + 1), 0), texelFetch(WT, ivec2(i + 1, c + 1), 0), u);
          j[c] = g * (J.xy * side.x + J.zw * side.y);    // the current across the line to here
        }
        a.xy += cmul(j[0], cis(kf.x * r));
        a.zw += cmul(j[1], cis(kf.y * r));
        b.xy += cmul(j[2], cis(kf.z * r));
        float there = mix(p.w, q.w, u);
        if (there > 0.0) {                         // the light it scattered then, from there
          ivec2 m = clamp(ivec2(floor(s + 0.5)), ivec2(0), textureSize(C0, 0) - 1);
          vec4 ua = texelFetch(C0, m, 0); vec2 ub = texelFetch(C1, m, 0).xy;
          float h = ${WELL_DEPTH.toFixed(3)} * there * sqrt(${WELL_R0.toFixed(1)} / max(r, ${WELL_R0.toFixed(1)}));
          a.xy += h * cmul(ua.xy, cis(kf.x * r + 0.785398));
          a.zw += h * cmul(ua.zw, cis(kf.y * r + 0.785398));
          b.xy += h * cmul(ub, cis(kf.z * r + 0.785398));
        }
      }
      p = q; f0 = f1;
    }
  }
  vec3 I = vec3(dot(a.xy, a.xy), dot(a.zw, a.zw), dot(b.xy, b.xy));
  if (inst > 0.5) {                               // its square now, Re(phasor e^{-i omega t})^2, x2
    vec3 r = vec3(dot(a.xy, cis(-wt.x) * vec2(1.0, -1.0)), dot(a.zw, cis(-wt.y) * vec2(1.0, -1.0)), dot(b.xy, cis(-wt.z) * vec2(1.0, -1.0)));
    I = 2.0 * r * r;
  }
  o = vec4(see * I, 0.0);
}`;

// The screen: the colour between grid points reconstructed with a Lanczos-3 kernel, then sRGB.
const FS_DISPLAY = HEAD + `
uniform sampler2D E0;          // linear sRGB on the grid
uniform ivec2 F, off;
uniform vec2 res, cells;       // canvas px; grid points across the screen
uniform float fy;              // fraction of a grid row the page is past the field
vec3 E(int x, int y) { return texelFetch(E0, clamp(ivec2(x, y), ivec2(0), F - 1), 0).rgb; }
float lz(float x) {
  x = abs(x);
  if (x < 1e-4) return 1.0;
  if (x >= 3.0) return 0.0;
  float p = 3.14159265 * x;
  return 3.0 * sin(p) * sin(p / 3.0) / (p * p);
}
void main() {
  vec2 g = vec2(gl_FragCoord.x / res.x * cells.x, (1.0 - gl_FragCoord.y / res.y) * cells.y + fy) + vec2(off) - 0.5;
  ivec2 i = ivec2(floor(g)); vec2 f = fract(g);
  float wx[6], wy[6], sx = 0.0, sy = 0.0;
  for (int k = 0; k < 6; k++) {
    wx[k] = lz(f.x - float(k - 2)); sx += wx[k];
    wy[k] = lz(f.y - float(k - 2)); sy += wy[k];
  }
  vec3 e = vec3(0.0);
  for (int b = 0; b < 6; b++) {
    vec3 r = vec3(0.0);
    for (int a = 0; a < 6; a++) r += wx[a] * E(i.x + a - 2, i.y + b - 2);
    e += wy[b] * r;
  }
  e = clamp(e / (sx * sy), 0.0, 1.0);
  o = vec4(mix(12.92 * e, 1.055 * pow(e, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, e)), 1.0);
}`;

function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
let P;
try {
  const vs = compile(gl.VERTEX_SHADER, VS);
  const program = fs => {
    const p = gl.createProgram();
    gl.attachShader(p, vs);
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    gl.bindAttribLocation(p, 0, 'p');
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {};
    const count = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < count; i++) {
      const name = gl.getActiveUniform(p, i).name;
      u[name] = gl.getUniformLocation(p, name);
      if (name.endsWith('[0]')) u[name.slice(0, -3)] = u[name];
    }
    return { p, u: new Proxy(u, { get: (o, k) => o[k] ?? null }) };
  };
  P = {
    fft: program(FS_FFT), gsInit: program(FS_GS_INIT), gsBand: program(FS_GS_BAND), gsPhase: program(FS_GS_PHASE),
    take: program(FS_TAKE), copy: program(FS_COPY), um: program(FS_UM), front: program(FS_FRONT), b: program(FS_B),
    ring: program(FS_RING), acc: program(FS_ACC), out: program(FS_OUT),
    see: program(FS_SEE), disp: program(FS_DISPLAY),
  };
} catch (e) {
  console.warn('waves: falling back to the plain page', e);
  return;
}

const vao = gl.createVertexArray();
gl.bindVertexArray(vao);
gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
gl.enableVertexAttribArray(0);
gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

function nearest(target) {
  gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(target, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(target, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
}
function complete() { return gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE; }
// A 2D float render target; half precision where allowed and asked for.
// Float formats with 4 or 2 channels (a 2-channel texel reads as (r, g, 0, 1)), half first if allowed.
const FORMATS = {
  4: { half: [gl.RGBA16F, gl.HALF_FLOAT], full: [gl.RGBA32F, gl.FLOAT], fmt: gl.RGBA },
  2: { half: [gl.RG16F, gl.HALF_FLOAT], full: [gl.RG32F, gl.FLOAT], fmt: gl.RG },
};
const formats = (half, ch) => (half ? [FORMATS[ch].half, FORMATS[ch].full] : [FORMATS[ch].full]);
function target(w, h, half, ch = 4) {
  for (const [ifmt, type] of formats(half, ch)) {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    nearest(gl.TEXTURE_2D);
    gl.texImage2D(gl.TEXTURE_2D, 0, ifmt, w, h, 0, FORMATS[ch].fmt, type, null);
    const f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    if (complete()) return { t, f };
    gl.deleteFramebuffer(f); gl.deleteTexture(t);
  }
  throw new Error('no float render target');
}
// n full-float RGBA targets of w x h behind one framebuffer, drawn together.
function mrt(w, h, n) {
  const ts = [], f = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, f);
  for (let i = 0; i < n; i++) {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    nearest(gl.TEXTURE_2D);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, null);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0);
    ts.push(t);
  }
  gl.drawBuffers(ts.map((_, i) => gl.COLOR_ATTACHMENT0 + i));
  if (!complete()) throw new Error('no float MRT target');
  return { ts, f };
}
// Draw with `prog` into fbo (w x h), or only into its rows [y0, y0 + rows) and columns [x0, x0 + cols).
function run(prog, fbo, w, h, tex, set, y0 = 0, rows = h, x0 = 0, cols = w) {
  gl.useProgram(prog.p);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.viewport(x0, y0, cols, rows);
  let unit = 0;
  for (const k in tex) {
    gl.activeTexture(gl.TEXTURE0 + unit);
    const [kind, t] = Array.isArray(tex[k]) ? tex[k] : [gl.TEXTURE_2D, tex[k]];
    gl.bindTexture(kind, t);
    gl.uniform1i(prog.u[k], unit++);
  }
  if (set) set(prog.u);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

// ---------------------------------------------------------------- state
let Lx = 0, Ly = 0;            // CSS px
let W = 0, H = 0, FX = 0, FY = 0, OX = 0, OY = 0;   // grid points: screen; grid; screen offset
let WW = 0, HH = 0;            // the window: the screen and its ring
let d = 1;                     // grid points per CSS px
let wavelength = 0;            // CSS px, if set by the page or ?wavelength= (else from WAVELENGTH)
let quality = 1;               // the grid's density, of the screen's own (cut while frames are slow)
const phys = { wl: 0, k: [0, 0, 0, 0], cps: 1, tmax: 1, amax: 1, rate: 1 };
let R = null;
let t = 0;                     // s of time
let fitRow = 0, hasFit = false;   // the page row the last fit was made at
let lit = null, LIT0 = 0;      // per page row (offset LIT0): the time its light was switched on, or NaN
let raf = 0, moved = false, lastStep = -1e9, colors = null;
const SEE_MAT = new Float32Array([SEE[0][0], SEE[1][0], SEE[2][0], SEE[0][1], SEE[1][1], SEE[2][1], SEE[0][2], SEE[1][2], SEE[2][2]]);
const pow2AtLeast = n => 1 << Math.ceil(Math.log2(Math.max(2, n)));

function freeResources() {
  if (!R) return;
  for (const r of [...R.pair, R.mix, R.page, ...R.fit, ...R.cur, R.see]) { gl.deleteTexture(r.t); gl.deleteFramebuffer(r.f); }
  for (const r of [R.UM, R.FR, R.BT, ...R.ST]) { gl.deleteTexture(r.t); gl.deleteFramebuffer(r.f); }
  for (const m of [R.ring, ...R.C]) { m.ts.forEach(x => gl.deleteTexture(x)); gl.deleteFramebuffer(m.f); }
  gl.deleteTexture(R.K.MD); gl.deleteTexture(R.AG); gl.deleteFramebuffer(R.out);
  R = null;
}
// The modes each part's frequencies carry (kappa, the phase step per HS as a 32-bit fixed-point
// fraction of a turn split in 16-bit halves, and the transform column), and the tables they feed.
function modeTable() {
  const tw = 2 ** 32, rows = [];
  for (let f = 0; f < 3; f++) {
    const k = phys.k[f], w = 2 * Math.PI * FREQ[f], m = [];
    for (let n = 1; n <= FX / 2; n++) {   // kx > 0; end 1 takes column FX - n
      const kx = 2 * Math.PI * n / FX, s = Math.abs(kx) / k;
      if (s < GRAZE || s > BAND) continue;
      const kap = phys.cps * Math.sqrt(k * k - kx * kx);
      const x = (w - kap) * HS / (2 * Math.PI), c = Math.round((x - Math.floor(x)) * tw) % tw;
      m.push([kap, c & 0xffff, Math.floor(c / 65536), n]);
    }
    rows.push(m);
  }
  const NUM = Math.max(1, ...rows.map(m => m.length)), a = new Float32Array(NUM * 3 * 4);
  const KMX = [0, 0, 0], KMN = [0, 0, 0];
  rows.forEach((m, f) => {
    const w = 2 * Math.PI * FREQ[f];
    KMX[f] = m.length ? Math.max(...m.map(e => e[0])) : w;
    KMN[f] = m.length ? Math.min(...m.map(e => e[0])) : w;
    for (let i = 0; i < NUM; i++) a.set(m[i] || [w, 0, 0, 0], (f * NUM + i) * 4);
  });
  const MD = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, MD);
  nearest(gl.TEXTURE_2D);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, NUM, 3, 0, gl.RGBA, gl.FLOAT, a);
  return { MD, NUM, KMX, KMN };
}

function allocate() {
  freeResources();
  const K = modeTable();
  K.NR = Math.ceil((phys.tmax + RAMP + 0.05 * phys.rate / SLOW) / HS) + 4;
  K.AMAXJ = phys.amax / HS;
  K.DS = Math.asinh(WW / phys.cps / RHO0) / (NDB - 3);
  K.W = FREQ.map(f => 2 * Math.PI * f);
  const max = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  if (Math.max(FX, FY, 6 * K.NUM, 6 * (NFI + 3), K.NR, 2 * HH) > max) { gl.deleteTexture(K.MD); throw new Error('grid too large'); }
  const AG = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, AG);
  nearest(gl.TEXTURE_2D);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, HH, 1, 0, gl.RG, gl.FLOAT, null);
  R = {
    pair: [target(FX, FY), target(FX, FY)],      // transforms and fitting
    mix: target(FX, FY),                         // the fitted light, transformed in y only
    page: target(FX, FY, true),                  // the page (linear sRGB)
    fit: [target(FX, FY, true), target(FX, FY, true)],   // the last fit (steady field), per part
    cur: [target(WW, HH, true), target(WW, HH, true, 2)],   // the field now, on the window
    see: target(WW, HH, true),                   // what it looks like (linear sRGB)
    K,                                           // the modes and their sizes
    UM: target(6 * K.NUM, HH, false, 2),         // each window row's modes, per end and frequency (one part)
    FR: target(6 * (NFI + 3), HH, false, 2),     // the response near the front, per end and frequency
    BT: target(6 * (NDB + 1), HH, false, 4),     // the front's boundary terms over depth, per end and frequency
    ring: mrt(K.NR, 2 * HH, 3),                  // the response's slow part over rho, per end (rows), frequency
    AG,                                          // each window row's (age in steps, fresh)
    C: [mrt(WW, HH, 3), mrt(WW, HH, 3)],         // each pixel's sum of the arrived light (ping-pong)
    ST: [target(WW, HH, false, 4), target(WW, HH, false, 2)],   // each window row's steady field
    out: gl.createFramebuffer(),                 // cur[0] and cur[1], drawn together
    owner: new Int32Array(HH).fill(-(2 ** 30)),    // the page row whose light each window row holds
    fresh: new Uint8Array(HH),                   // window rows whose sums start afresh
    agBuf: new Float32Array(2 * HH),
    ci: 0, top: 0, pTN: 0, faP: 0,               // the current C; the ring's newest column's step; the last frame's
  };
  gl.bindFramebuffer(gl.FRAMEBUFFER, R.out);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, R.cur[0].t, 0);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, R.cur[1].t, 0);
  gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
  if (!complete()) throw new Error('no float MRT target');
  for (const c of R.C) { gl.bindFramebuffer(gl.FRAMEBUFFER, c.f); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); }
  hasFit = false; job = null;
  t = 0;
}

// ---------------------------------------------------------------- page -> drive
const rc = document.createElement('canvas');
const ctx = rc.getContext('2d', { willReadFrequently: true });
const range = document.createRange();
let pageBuf = null;
const LIN = Float32Array.from({ length: 256 }, (_, i) => {
  const c = i / 255;
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
});

// Draw the page's text in the colours it would have (its own text is transparent) into c,
// whose transform maps CSS px to the canvas, in the page's current scroll position.
function paintText(c, h) {
  c.textBaseline = 'middle';
  const links = new Set();
  const walker = document.createTreeWalker(doc, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (!/\S/.test(node.data)) continue;
    const el = node.parentElement;
    if (el.closest('svg')) continue;               // a figure's text: drawn with its figure
    if (el.closest('.solid')) continue;            // drawn as it is, not in light
    const box = el.getBoundingClientRect();
    if (box.bottom < -40 || box.top > h + 40) continue;
    const cs = getComputedStyle(el);
    c.font = `${cs.fontStyle} ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
    const link = el.closest('a');
    if (link) links.add(link);
    c.fillStyle = link ? colors.negCss : el.closest('.muted') ? colors.mutedCss : colors.fgCss;
    const words = /\S+/g;
    for (let m = words.exec(node.data); m; m = words.exec(node.data)) {
      range.setStart(node, m.index);
      range.setEnd(node, m.index + m[0].length);
      const rects = range.getClientRects();
      if (rects.length === 1) { stamp(c, m[0], rects[0]); continue; }
      for (let i = 0; i < m[0].length; i++) {    // word broken across lines: letter by letter
        range.setStart(node, m.index + i);
        range.setEnd(node, m.index + i + 1);
        stamp(c, m[0][i], range.getClientRects()[0]);
      }
    }
  }
  c.fillStyle = colors.negCss;                   // a link's underline: one line under each of its
  for (const a of links) {                       // lines, spaces and all, as the plain page has it
    for (const r of a.getClientRects()) if (r.width > 0) c.fillRect(r.left, r.bottom - 1, r.width, 1.4);
  }
}

// Figures (inline svg.figure, coloured with var(--fg), var(--muted), var(--neg) and var(--bg)) are
// light too: each is drawn into the page as an image of itself in the current colours. A figure
// whose image cannot be made (or would taint the capture) is shown as it is, over the field.
const figs = new Map();
let figKey = '';
function prepareFigures() {
  const key = [colors.fgCss, colors.mutedCss, colors.negCss, colors.bgCss].join();
  if (key === figKey) return Promise.resolve(false);
  figKey = key;
  return Promise.all([...doc.querySelectorAll('svg.figure')].map(svg => {
    const src = svg.outerHTML.replace(/var\(--(fg|muted|neg|bg)\)/g, (_, n) => colors[`${n}Css`]);
    const img = new Image();
    img.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(src)}`;
    return img.decode().then(() => {
      const t = document.createElement('canvas').getContext('2d');
      t.drawImage(img, 0, 0);
      t.getImageData(0, 0, 1, 1);
      figs.set(svg, img);
      svg.classList.remove('shown');
    }).catch(() => { figs.delete(svg); svg.classList.add('shown'); });
  })).then(() => true);
}
function paintFigures(c, h) {
  for (const [svg, img] of figs) {
    const b = svg.getBoundingClientRect();
    if (b.bottom < -40 || b.top > h + 40 || !b.width) continue;
    c.drawImage(img, b.left, b.top, b.width, b.height);
  }
}

function stamp(c, text, r) {
  if (!r || r.width === 0) return;
  c.fillText(text, r.left, r.top + r.height / 2, r.width + 1);
}

// The page scrolled to grid row `row`, linear sRGB, on the grid: the screen at (OX, OY), dark around.
function capturePage(row) {
  rc.width = FX; rc.height = FY;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, FX, FY);
  ctx.fillStyle = colors.bgCss;
  ctx.fillRect(OX, OY, W, H);
  ctx.save();
  ctx.beginPath(); ctx.rect(OX, OY, W, H); ctx.clip();
  ctx.setTransform(d, 0, 0, d, OX, OY + (scrollY - row / d) * d);
  paintText(ctx, Ly);
  paintFigures(ctx, Ly);
  ctx.restore();
  const img = ctx.getImageData(0, 0, FX, FY).data;
  if (!pageBuf || pageBuf.length !== FX * FY * 4) pageBuf = new Float32Array(FX * FY * 4);
  for (let i = 0, n = FX * FY * 4; i < n; i++) pageBuf[i] = LIN[img[i]];
  gl.bindTexture(gl.TEXTURE_2D, R.page.t);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, FX, FY, gl.RGBA, gl.FLOAT, pageBuf);
}

// Forward FFT in place over the ping-pong pair, starting from pair[a], along x, y or both (x only
// over grid rows [rows[0], rows[1]) if given); the index of the result.
function fft(a, axes = 'xy', rows = null) {
  const pair = R.pair;
  const passes = axes === 'x' ? [[1, FX]] : axes === 'y' ? [[0, FY]] : [[1, FX], [0, FY]];
  for (const [horiz, size] of passes) {
    for (let sub = 2; sub <= size; sub *= 2) {
      run(P.fft, pair[1 - a].f, FX, FY, { src: pair[a].t }, u => {
        gl.uniform1i(u.size, size); gl.uniform1i(u.sub, sub); gl.uniform1i(u.horiz, horiz);
      }, ...(rows && horiz ? [rows[0], rows[1] - rows[0]] : []));
      a = 1 - a;
    }
  }
  return a;
}
const kOf = part => [phys.k[2 * part], phys.k[2 * part + 1] || phys.k[2]];
const mod = (a, n) => ((a % n) + n) % n;

// The page rows lit, and when.
const litAt = row => { const i = row + LIT0; return i >= 0 && i < lit.length ? lit[i] : NaN; };
function setLit(row, v) { const i = row + LIT0; if (i >= 0 && i < lit.length) lit[i] = v; }

// Fit the page (captured at page row `row`) and work out what the ends must send, a step at a time
// (a generator: the steps can be spread over frames). Rows still on the screen since the last fit
// keep their light and their running sums; the rest of the screen is new, and only it (and a margin,
// where the band limit lets the two meet) is fitted again and summed afresh. Rows are kept by page
// row, modulo HH.
// Grid rows [s0, s1) of a fit made at page row `row`, as runs of window slots: f(g, slot, n).
function spans(row, s0, s1, f) {
  for (let g = s0; g < s1;) {
    const slot = mod(row + g - OY, HH), n = Math.min(s1 - g, HH - slot);
    f(g, slot, n); g += n;
  }
}

// Each window row's (age in steps, fresh) at step TN, for the shaders: the age of the page row it holds,
// or -1 if that is not lit; with `screen`, also -1 unless it is the row the screen shows there now.
function uploadAG(TN, screen) {
  const r0 = rowNow() - RING, base = mod(r0, HH), b = R.agBuf;
  for (let slot = 0; slot < HH; slot++) {
    const pr = R.owner[slot], l = litAt(pr);
    const ok = !Number.isNaN(l) && (!screen || pr === r0 + mod(slot - base, HH));
    b[2 * slot] = ok ? TN - Math.round(l / HS) : -1;
    b[2 * slot + 1] = R.fresh[slot];
  }
  gl.bindTexture(gl.TEXTURE_2D, R.AG);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, HH, 1, gl.RG, gl.FLOAT, b);
}

// The response's slow part over rho, for ring rows [y0, y0 + n) and columns [x0, x0 + cols), the newest
// column holding step `top`.
function ringRun(top, y0, n, x0, cols) {
  const K = R.K;
  run(P.ring, R.ring.f, K.NR, 2 * HH, { UM: R.UM.t, MD: K.MD, AG: R.AG }, u => {
    gl.uniform1i(u.NUM, K.NUM); gl.uniform1i(u.NR, K.NR); gl.uniform1i(u.HH, HH);
    gl.uniform1i(u.top, top); gl.uniform1i(u.JOFF, JOFF); gl.uniform1f(u.AMAXJ, K.AMAXJ); gl.uniform3fv(u.W, K.W);
  }, y0, n, x0, cols);
}

function* fitJob(row, iters) {
  const pair = R.pair, T = R.page.t;
  const cs = row - fitRow;
  let l0 = 0, l1 = 0;                                // grid rows kept
  if (hasFit) {
    const a = Math.max(row, fitRow), b = Math.min(row + H, fitRow + H);
    if (b > a) { l0 = OY + a - row; l1 = OY + b - row; }
  }
  // Grid rows to split again: all of the window, or the new rows and a margin.
  let s0 = OY - RING, s1 = OY + H + RING;
  if (l1 > l0) {
    const M = RING;
    const top = l0 > OY, bottom = l1 < OY + H;
    s0 = top ? OY - RING : l1 - M;
    s1 = bottom ? OY + H + RING : l0 + M;
    if (top && bottom) { s0 = OY - RING; s1 = OY + H + RING; }
    if (!top && !bottom) { s0 = s1 = 0; }
  }
  for (let part = 0; part < 2; part++) {
    const share = new Float32Array([...MIX[2 * part], ...MIX[2 * part + 1]]);
    const k = kOf(part);
    const bandPass = a => run(P.gsBand, pair[1 - a].f, FX, FY, { X: pair[a].t }, u => { gl.uniform2i(u.F, FX, FY); gl.uniform2f(u.k, k[0], k[1]); });
    run(P.gsInit, pair[0].f, FX, FY, { T, C: R.fit[part].t }, u => {
      gl.uniform3fv(u.share, share); gl.uniform2f(u.k, k[0], k[1]); gl.uniform1f(u.xc, OX + W / 2);
      gl.uniform1i(u.cs, cs); gl.uniform2i(u.lit, l0, l1);
    });
    let a = 0;
    for (let it = 0; it < iters; it++) {
      a = fft(a);
      bandPass(a);
      yield;
      a = fft(1 - a);
      run(P.gsPhase, pair[1 - a].f, FX, FY, { Y: pair[a].t, T, C: R.fit[part].t }, u => {
        gl.uniform3fv(u.share, share); gl.uniform4i(u.win, OX, OY, W, H); gl.uniform1i(u.ring, RING);
        gl.uniform1i(u.cs, cs); gl.uniform2i(u.lit, l0, l1);
      });
      a = 1 - a;
      yield;
    }
    // The light the ends deliver: band-limited, transformed back in y (x still spectral).
    a = fft(a);
    bandPass(a);
    a = fft(1 - a, 'y');
    run(P.take, R.mix.f, FX, FY, { X: pair[a].t }, u => gl.uniform2i(u.org, 0, 0));   // (conjugated back)
    yield;
    // The steady field, kept to start the next fit from.
    const win = [OY - RING, OY + H + RING];
    run(P.take, pair[0].f, FX, FY, { X: R.mix.t }, u => gl.uniform2i(u.org, 0, 0), win[0], HH);
    a = fft(0, 'x', win);
    run(P.take, R.fit[part].f, FX, FY, { X: pair[a].t }, u => gl.uniform2i(u.org, 0, 0), win[0], HH);
    yield;
    // Each new row's modes from each end, and its steady field, into the rows it belongs to:
    // grid row g is page row row + g - OY, kept at slot mod(that, HH); in at most two runs.
    spans(row, s0, s1, (g, slot, n) => {
      run(P.um, R.UM.f, 6 * R.K.NUM, HH, { X: R.mix.t, MD: R.K.MD }, u => {
        gl.uniform1i(u.part, part); gl.uniform1i(u.off, g - slot); gl.uniform1i(u.X0, OX - RING);
        gl.uniform1i(u.WW, WW); gl.uniform1i(u.NUM, R.K.NUM); gl.uniform2i(u.F, FX, FY);
      }, slot, n);
      run(P.copy, R.ST[part].f, WW, HH, { X: R.fit[part].t }, u => gl.uniform2i(u.org, OX - RING, g - slot), slot, n);
    });
    yield;
  }
  // From the modes, each new row's response near the front and its boundary terms over depth.
  spans(row, s0, s1, (_g, slot, n) => {
    run(P.front, R.FR.f, 6 * (NFI + 3), HH, { UM: R.UM.t, MD: R.K.MD }, u => gl.uniform1i(u.NUM, R.K.NUM), slot, n);
    run(P.b, R.BT.f, 6 * (NDB + 1), HH, { UM: R.UM.t, MD: R.K.MD }, u => {
      gl.uniform1i(u.NUM, R.K.NUM); gl.uniform1f(u.DS, R.K.DS); gl.uniform3fv(u.W, R.K.W);
    }, slot, n);
  });
  // Done: the new fit stands. Rows on the screen keep their time; new ones are switched on now
  // (on a step of HS); the rest are gone.
  const keep = new Float64Array(H), TN = Math.floor(t / HS);
  for (let i = 0; i < H; i++) keep[i] = litAt(row + i);
  lit.fill(NaN);
  for (let i = 0; i < H; i++) setLit(row + i, Number.isNaN(keep[i]) ? TN * HS : keep[i]);
  // The rows split again have their response over rho built whole. Those new to their slot start their
  // sums afresh (they are lit from now); a row kept on keeps its sum so far and goes on with the new
  // response (summing all its past again would need the response out past the ring's reach).
  spans(row, s0, s1, (g, slot, n) => {
    for (let k = 0; k < n; k++) {
      const pr = row + g + k - OY, i = g + k - OY;
      const kept = R.owner[slot + k] === pr && i >= 0 && i < H && !Number.isNaN(keep[i]);
      R.owner[slot + k] = pr;
      if (!kept) R.fresh[slot + k] = 1;
    }
  });
  uploadAG(TN, false);
  spans(row, s0, s1, (_g, slot, n) => { for (let s = 0; s < 2; s++) ringRun(TN, s * HH + slot, n, 0, R.K.NR); });
  fitRow = row; hasFit = true;
}

const rowNow = () => Math.floor(scrollY * d);
let job = null;                // a fit in progress

// The ends switch to the page as it is now: at once (fresh: everything forms again from
// darkness), or spread over the next frames (scrolling).
function changeDrive(now, fresh) {
  const row = rowNow();
  if (fresh) { lit.fill(NaN); hasFit = false; }
  capturePage(row);
  job = fitJob(row, hasFit ? GS_ITERS_SCROLL : GS_ITERS);
  if (fresh) { while (!job.next().done); job = null; }
  lastStep = now;
}
// Some steps of the fit in progress; true when it has finished.
const steps = () => Math.max(1, Math.round(STEP_WORK / (FX * FY)));
function stepJob(n) {
  for (let i = 0; i < n && job; i++) if (job.next().done) job = null;
  return !job;
}

function render() {
  const row = rowNow(), K = R.K, TN = Math.floor(t / HS), fa = t / HS - TN;
  // The ring's columns for the steps since the last frame, newest at TN.
  uploadAG(TN, false);
  const nc = Math.min(TN - R.top, K.NR);
  if (nc > 0) {
    const c0 = mod(TN - nc + 1, K.NR), n0 = Math.min(nc, K.NR - c0);
    ringRun(TN, 0, 2 * HH, c0, n0);
    if (nc > n0) ringRun(TN, 0, 2 * HH, 0, nc - n0);
  }
  R.top = TN;
  const arr = u => {
    gl.uniform1i(u.NR, K.NR); gl.uniform1i(u.JOFF, JOFF); gl.uniform1i(u.TN, TN); gl.uniform1i(u.HH, HH); gl.uniform1i(u.WW, WW);
    gl.uniform1f(u.cps, phys.cps); gl.uniform1f(u.AMAXJ, K.AMAXJ); gl.uniform1f(u.fa, fa);
    gl.uniform3fv(u.W, K.W); gl.uniform3fv(u.KMX, K.KMX); gl.uniform3fv(u.KMN, K.KMN);
  };
  const ring = { FR: R.FR.t, RG0: R.ring.ts[0], RG1: R.ring.ts[1], RG2: R.ring.ts[2], AG: R.AG };
  // Each point's sum of the light settled since the last frame.
  const cp = R.C[R.ci], cn = R.C[1 - R.ci];
  run(P.acc, cn.f, WW, HH, { ...ring, CP0: cp.ts[0], CP1: cp.ts[1], CP2: cp.ts[2] }, u => {
    arr(u); gl.uniform1f(u.faP, R.faP); gl.uniform1i(u.dT, TN - R.pTN);
  });
  R.ci = 1 - R.ci; R.pTN = TN; R.faP = fa;
  for (let j = 0; j < HH; j++) if (R.agBuf[2 * j] >= 0) R.fresh[j] = 0;
  // The field now, on the rows the screen shows.
  uploadAG(TN, true);
  run(P.out, R.out, WW, HH, { ...ring, C0: cn.ts[0], C1: cn.ts[1], C2: cn.ts[2], BT: R.BT.t, ST0: R.ST[0].t, ST1: R.ST[1].t }, u => {
    arr(u); gl.uniform1i(u.base, mod(row - RING, HH)); gl.uniform1f(u.DS, K.DS);
  });
  const nw = wellPath(row);
  run(P.see, R.see.f, WW, HH, { C0: R.cur[0].t, C1: R.cur[1].t, WT: wellTex }, u => {
    gl.uniformMatrix3fv(u.see, false, SEE_MAT);
    gl.uniform1i(u.nw, nw);
    gl.uniform1f(u.inst, SLOW > 1 ? 1 : 0);
    gl.uniform3f(u.wt, ...FREQ.map(f => (2 * Math.PI * ((f * t) % 1))));
    gl.uniform3f(u.kf, phys.k[0], phys.k[1], phys.k[2]);
    gl.uniform1f(u.cps, phys.cps);
  });
}

// ---------------------------------------------------------------- the well
// Hold the mouse button down (not on a link or control) and the well follows the pointer; let go
// and it stays where it was, still, until its last light has left the window. Its path is kept in
// page CSS px, so it scrolls with the page.
// The colour of light of wavelength l (nm) as the eye sees it, as intensities of the three
// frequencies here (the CIE 1931 analytic fit and sRGB matrix, the same that give SEE: the three
// lines' own colours come out as SEE's columns, scaled by SEE_SCALE). Out of their gamut (between
// two lines, the spectrum is more saturated than any mix of them) the nearest mix: negatives clipped.
const lobe = (l, m, s1, s2) => Math.exp(-0.5 * ((l - m) / (l < m ? s1 : s2)) ** 2);
const XYZ_RGB = [[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]];
const SEE_SCALE = 0.7745;
const SEE_INV = (() => {
  const [[a, b, c], [d, e, f], [g, h, i]] = SEE;
  const A = e * i - f * h, B = f * g - d * i, C = d * h - e * g, det = a * A + b * B + c * C;
  return [[A, c * h - b * i, b * f - c * e], [B, a * i - c * g, c * d - a * f], [C, b * g - a * h, a * e - b * d]].map(r => r.map(v => v / det));
})();
function lineMix(l) {
  if (l < 360 || l > 830) return [0, 0, 0];
  const X = 1.056 * lobe(l, 599.8, 37.9, 31.0) + 0.362 * lobe(l, 442.0, 16.0, 26.7) - 0.065 * lobe(l, 501.1, 20.4, 26.2);
  const Y = 0.821 * lobe(l, 568.8, 46.9, 40.5) + 0.286 * lobe(l, 530.9, 16.3, 31.1);
  const Z = 1.217 * lobe(l, 437.0, 11.8, 36.0) + 0.681 * lobe(l, 459.0, 26.0, 13.8);
  const rgb = XYZ_RGB.map(r => SEE_SCALE * (r[0] * X + r[1] * Y + r[2] * Z));
  return SEE_INV.map(r => Math.max(0, r[0] * rgb[0] + r[1] * rgb[1] + r[2] * rgb[2]));
}
const OMEGA_MID = 2 * Math.PI * F_REF / PITCH;          // rad/s: shaking that meets mid-visible (550 nm)
const wellTex = gl.createTexture();
gl.bindTexture(gl.TEXTURE_2D, wellTex);
nearest(gl.TEXTURE_2D);
const wellBuf = new Float32Array(WELL_N * 4 * 4);
gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, WELL_N, 4, 0, gl.RGBA, gl.FLOAT, wellBuf);
let held = null;                 // where the pointer holds the well, page CSS px (null: let go)
let wellPos = null;              // where the well is (it stays when let go; null: none)
let motion = [];                 // its recent positions, newest first: { x, y, t: real s, from the pointer's events }
let wellPts = [];                // its path, newest first: { x, y, t, J: per frequency [re x, im x, re y, im y] }
// The current now, per frequency here. J = q v, demodulated around mid-visible through the window
// (a complex amplitude: a steady shaking of velocity amplitude V gives V); its frequency from how
// fast its phase turns; its colour from the wavelength that frequency makes. Measured in real
// time from the pointer's own events (not frames, which may be too few or too slow).
function demodAt(now, pts) {
  const seg = [];
  let mx = 0, my = 0;                            // the drag under the shaking, over the same window
  for (let i = 0; i + 1 < pts.length; i++) {
    const p = pts[i], q = pts[i + 1], dt = p.t - q.t;
    if (q.t < now - 12 * WIN_A) break;           // the window is over (newest first)
    if (dt <= 0 || q.t > now) continue;
    const vx = (p.x - q.x) / dt, vy = (p.y - q.y) / dt, s = (p.t + q.t) / 2, tau = now - s;
    if (tau <= 0) continue;
    const w = tau * tau * Math.exp(-tau / WIN_A) / (2 * WIN_A ** 3) * dt;   // (its area is 1)
    seg.push(vx, vy, s, w);
    mx += vx * w; my += vy * w;
  }
  const z = [0, 0, 0, 0];
  for (let i = 0; i < seg.length; i += 4) {      // the shaking alone: a plain drag is not light
    const vx = seg[i] - mx, vy = seg[i + 1] - my, s = seg[i + 2], w = 2 * seg[i + 3];
    const c = Math.cos(OMEGA_MID * s) * w, sn = Math.sin(OMEGA_MID * s) * w;
    z[0] += vx * c; z[1] += vx * sn; z[2] += vy * c; z[3] += vy * sn;
  }
  return z;
}
const TURN = 0.1;                // s: the frequency from the phase's turn over this (a whole period of
                                 // the one-sided window's ripple at twice mid: it cancels)
const MOTION_KEEP = 4;           // s of the well's motion kept (for what it drives far away, later)
const STILL = 0.06, STILL_FADE = 0.06;   // s: a pointer unmoved this long has stopped (it never pauses so
                                 // long mid-shake, even at a turn); its current then fades out over this
// How much of the measured current is still being made: 1 while the pointer moves, falling to 0 once
// it has stopped. (The window remembers the shaking for a while; a charge that stops radiates no more.)
function moving(now) {
  for (let i = 0; i + 1 < motion.length; i++) {
    if (motion[i].x !== motion[i + 1].x || motion[i].y !== motion[i + 1].y) {
      return Math.min(1, Math.max(0, 1 - (now - motion[i].t - STILL) / STILL_FADE));
    }
  }
  return 0;
}
function current(now, at) {
  const pts = [{ x: at.x, y: at.y, t: now }, ...motion];
  const z = demodAt(now, pts), [a, b, c, e] = demodAt(now - TURN, pts);
  const raw = Math.hypot(...z), mag = raw * moving(now);
  if (!(mag > 0)) return { J: [0, 1, 2].map(() => [0, 0, 0, 0]), Z: [0, 0, 0, 0], f: OMEGA_MID / (2 * Math.PI) };
  const re = a * z[0] + b * z[1] + c * z[2] + e * z[3], im = a * z[1] - b * z[0] + c * z[3] - e * z[2];
  const omega = OMEGA_MID - Math.atan2(im, re) / TURN;      // z turns at -(omega - OMEGA_MID)
  const nm = LAMBDA_REF * F_REF / (PITCH * omega / (2 * Math.PI));
  const bell = (1 + ((omega - OMEGA_MID) * WIN_A) ** 2) ** -1.5;   // the window's response there
  const amp = mag / Math.max(bell, 0.2);
  return {
    J: lineMix(nm).map(I => z.map(v => v / raw * amp * Math.sqrt(I))),   // per frequency here
    Z: z.map(v => v / raw * amp),                // the current itself (CSS px/s), complex x, y
    f: omega / (2 * Math.PI),                    // Hz, real time: how fast it is shaken
  };
}
const strength = J => Math.max(...J.map(j => Math.hypot(...j)));
// Bring the well's path up to now and into the texture; the number of path points to use.
function wellPath(row) {
  if (!wellPos) return 0;
  const at = held || wellPos, now = performance.now() / 1000;
  motion = motion.filter(p => now - p.t <= MOTION_KEEP);
  const { J, Z, f } = current(now, at);
  const reach = Math.hypot(WW, HH) / phys.cps + 0.2;
  const there = held ? 1 : 0;
  const step = Math.max(WELL_DT / realPerField(), reach / (WELL_N - 2));   // field s: enough to span reach
  if (!wellPts.length || t - wellPts[0].t >= step || t < wellPts[0].t) wellPts.unshift({ x: at.x, y: at.y, t, J, Z, f, there });
  wellPts = wellPts.filter(p => p.t <= t && t - p.t < reach).slice(0, WELL_N - 1);
  shaking = { f, Z };
  const quiet = 1e-3 * phys.wl * F_REF / realPerField();   // a current too weak to see (CSS px per real s)
  const lit = held || wellPts.some(p => p.there || strength(p.J) > quiet) || strength(J) > quiet;
  if (!lit) {
    if (!motion.length) { wellPos = null; wellPts = []; }
    return 0;
  }
  const pts = [{ x: at.x, y: at.y, t, J, Z, f, there }, ...wellPts];
  pts.forEach((p, i) => {
    wellBuf.set([p.x * d + RING - 0.5, p.y * d - row + RING - 0.5, t - p.t, p.there], i * 4);
    for (let f = 0; f < 3; f++) wellBuf.set(p.J[f].map(v => v * d * realPerField()), ((f + 1) * WELL_N + i) * 4);   // grid points per field s
  });
  gl.bindTexture(gl.TEXTURE_2D, wellTex);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, WELL_N, 4, gl.RGBA, gl.FLOAT, wellBuf);
  return pts.length;
}
let clicks = true;
try { clicks = localStorage.getItem('clicks') !== 'off'; } catch (e) { /* default on */ }
function setClicks(on) {
  clicks = on;
  if (!on) letGo();
  if (!clickButton) return;
  clickButton.setAttribute('aria-pressed', String(on));
  clickButton.textContent = on ? 'Click: on' : 'Click: off';
  try { localStorage.setItem('clicks', on ? 'on' : 'off'); } catch (e) { /* not stored */ }
}
addEventListener('pointerdown', e => {
  if (!R || !clicks || e.button !== 0 || e.pointerType === 'touch' || e.target.closest('a, button, input, label, select, textarea')) return;
  e.preventDefault();                            // a drag here moves the well, not a text selection
  held = wellPos = { x: e.clientX, y: e.clientY + scrollY };
  motion.unshift({ ...held, t: e.timeStamp / 1000 });
  loop();
});
addEventListener('pointermove', e => {
  if (!held) return;
  const all = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
  for (const c of all.length ? all : [e]) {
    const p = { x: c.clientX, y: c.clientY + scrollY, t: c.timeStamp / 1000 };
    if (!motion.length || p.t > motion[0].t) motion.unshift(p);
  }
  held = wellPos = { x: e.clientX, y: e.clientY + scrollY };
  loop();
});
function letGo() {                            // the well is gone; it stops where it was let go
  if (!held) return;
  wellPts.unshift({ x: held.x, y: held.y, t, ...current(performance.now() / 1000, held), there: 0 });
  held = null;
}
addEventListener('pointerup', letGo);
// For pages that use the field (the antenna game): the well's light arriving at a point of the
// page now, as the contributions from each part of its path that reaches it (several, if it was
// shaken faster than light): the phasor of the field there, re and im (white's amplitude = 1),
// and the frequency it was shaken at (real Hz). The light's speed, CSS px per real second.
let shaking = { f: 0, Z: [0, 0, 0, 0] };
window.wavesField = {
  live: () => !!R,
  // The well's motion, newest first, real s and page CSS px (with where it is now, if held), and
  // what turns it into light: its field at distance r, across the line to there, is
  // gain / speed * sqrt(core / max(r, core)) times its velocity there when the light left.
  motion: () => (held ? [{ x: held.x, y: held.y, t: performance.now() / 1000 }, ...motion] : motion),
  gain: () => WELL_GAIN * CHARGE,
  core: () => WELL_R0 / d,
  speed: () => phys.wl * F_REF / realPerField(),
  shaking: () => ({ f: shaking.f, strength: Math.hypot(...shaking.Z) }),
  at(x, y) {
    if (!R || !wellPos || wellPts.length < 2) return [];
    const c = phys.wl * F_REF, r0 = WELL_R0 / d;   // CSS px per field s; the core, CSS px
    const pts = [{ ...(held || wellPos), t, ...current(performance.now() / 1000, held || wellPos) }, ...wellPts];
    const out = [];
    let f0 = Math.hypot(x - pts[0].x, y - pts[0].y);
    for (let i = 0; i + 1 < pts.length; i++) {
      const p = pts[i], q = pts[i + 1];
      const f1 = Math.hypot(x - q.x, y - q.y) - c * (t - q.t);
      if (f0 >= 0 && f1 < 0) {
        const u = f0 / (f0 - f1), sx = p.x + (q.x - p.x) * u, sy = p.y + (q.y - p.y) * u;
        const r = Math.hypot(x - sx, y - sy), dx = (x - sx) / Math.max(r, 1e-3), dy = (y - sy) / Math.max(r, 1e-3);
        const Z = p.Z.map((v, k) => v + (q.Z[k] - v) * u), f = p.f + (q.f - p.f) * u;
        const g = WELL_GAIN * CHARGE / c * realPerField() * Math.sqrt(r0 / Math.max(r, r0));   // (Z is per real s)
        const jr = Z[0] * -dy + Z[2] * dx, ji = Z[1] * -dy + Z[3] * dx;    // across the line to here
        const k = 2 * Math.PI * f * PITCH / c;      // rad per CSS px: the light's own wavenumber
        const ph = k * r;
        out.push({ re: g * (jr * Math.cos(ph) - ji * Math.sin(ph)), im: g * (jr * Math.sin(ph) + ji * Math.cos(ph)), f });
      }
      f0 = f1;
    }
    return out;
  },
};
addEventListener('pointercancel', letGo);
addEventListener('blur', letGo);

function hex(v) {
  const m = /#([0-9a-f]{6})/i.exec(v) || ['', '000000'];
  const n = parseInt(m[1], 16);
  return [(n >> 16 & 255) / 255, (n >> 8 & 255) / 255, (n & 255) / 255];
}
function readColors() {
  const cs = getComputedStyle(root);
  const v = name => cs.getPropertyValue(name).trim();
  colors = { bg: hex(v('--bg')), bgCss: v('--bg'), fgCss: v('--fg'), mutedCss: v('--muted'), negCss: v('--neg') };
}

function draw() {
  run(P.disp, null, canvas.width, canvas.height, { E0: R.see.t }, u => {
    gl.uniform2i(u.F, WW, HH); gl.uniform2i(u.off, RING, RING);
    gl.uniform2f(u.res, canvas.width, canvas.height);
    gl.uniform2f(u.cells, W, H);
    gl.uniform1f(u.fy, scrollY * d - rowNow());
  });
}

// How far the light on the screen has arrived: its youngest row's age, of amax.
function arrived() {
  const row = rowNow();
  let x = 1;
  for (let i = 0; i < H; i++) {
    const s = litAt(row + i);
    x = Math.min(x, Number.isNaN(s) ? 0 : (t - s) / phys.amax);
  }
  return Math.max(0, x);
}
// The light is still arriving for a long while (its most grazing part is slow), but the picture
// stops changing visibly well before: past SETTLED of the way no pixel is more than ~3 of 255 from
// the standing page, so the drawing stops there. Past CALM it changes slowly and is drawn at
// about half rate (full rate again whenever the page scrolls, the light is refit or the charge is held).
const SETTLED = 0.6, CALM = 0.25;
const CALM_FRAME = 30;           // ms between frames while calm
function hud(x) {
  hudText.textContent =
    `colour = what the eye sees of light at ${LAMBDA.join(', ')} nm, run at ${FREQ.map(f => Math.round(f)).join(', ')} Hz · ` +
    `sent in only from open boundaries at the left and right · wavelength at ${F_REF} Hz ${+phys.wl.toFixed(1)} px · ` +
    `${x >= SETTLED ? 'standing' : `arriving ${Math.round(100 * x / SETTLED)}%`}`;
}

// ---------------------------------------------------------------- animation
function loop() { if (!raf) raf = requestAnimationFrame(tick); }

// Adaptive quality: while the light arrives (every frame drawn), the time between frames. If the
// median is slow, the grid is made coarser (QUALITY_STEP in density) and the page forms again on
// it; the quality is remembered, and a visit with frames to spare lets the next one try finer.
// (Only with the wavelength from the screen: a page's or ?wavelength= is kept as set.)
const FRAMES_SKIP = 10, FRAMES_N = 30;   // frames: the first few (setting up) not counted; then this many
const frames = [];
frames.skip = FRAMES_SKIP;
let qualityDone = false;
document.addEventListener('visibilitychange', () => { frames.length = 0; frames.skip = 2; });   // (a gap while hidden)
function timeFrame(ms) {
  if (qualityDone || wavelength || SLOW > 1 || ms > 2000) return;   // (a long stall: not the GPU)
  if (frames.skip > 0) { frames.skip--; return; }
  frames.push(ms);
  if (frames.length < FRAMES_N) return;
  const median = frames.slice().sort((a, b) => a - b)[FRAMES_N >> 1];
  frames.length = 0;
  const store = q => { try { localStorage.setItem('waves-quality', q.toFixed(3)); } catch (e) { /* not stored */ } };
  if (median > SLOW_FRAME && quality > QUALITY_MIN) {
    quality = Math.max(QUALITY_MIN, quality * QUALITY_STEP);
    store(quality);
    relayout();
  } else {
    if (median < FAST_FRAME && quality < 1) store(Math.min(1, quality / QUALITY_STEP));
    qualityDone = true;
  }
}

let lastFrame = 0, lastX = 0;
function tick(now) {
  raf = 0;
  if (!R) return;                             // waves switched off
  const calm = !moved && !job && wellPos === null && lastX >= CALM;
  if (calm && lastFrame && now - lastFrame < CALM_FRAME) { loop(); return; }   // (this one skipped)
  if (lastFrame && !calm && !moved && !job) timeFrame(now - lastFrame);
  t += (lastFrame ? Math.min(1 / 20, (now - lastFrame) / 1000) : 1 / 60) / realPerField();   // (a stall: skipped)
  if (job) stepJob(steps());
  else if (moved && now - lastStep >= STEP_GAP) { changeDrive(now, false); moved = false; stepJob(steps()); }
  render();
  draw();
  const x = lastX = arrived();
  hud(x);
  const more = moved || job || x < SETTLED || wellPos !== null;   // (slowed light: the well's waves)
  lastFrame = more ? now : 0;
  if (more) loop();
}

// Start already standing (reduced motion): everything has arrived.
function warmUp() {
  for (let i = 0; i < lit.length; i++) if (!Number.isNaN(lit[i])) lit[i] = t - phys.amax - 1;
}

addEventListener('scroll', () => { if (R) { moved = true; loop(); } }, { passive: true });

// ---------------------------------------------------------------- smooth scrolling
// Wheel steps ease toward their target instead of jumping, so the drives change gradually.
// Zoom (ctrl + wheel), sideways scrolling, touch, keys and the scrollbar stay native.
const glide = { target: 0, pos: 0, raf: 0, last: 0 };
function stopGlide() { if (glide.raf) { cancelAnimationFrame(glide.raf); glide.raf = 0; } }
function glideStep(now) {
  const dt = Math.min(0.05, (now - glide.last) / 1000);
  glide.last = now;
  glide.pos += (glide.target - glide.pos) * (1 - Math.exp(-dt / 0.14));
  if (Math.abs(glide.target - glide.pos) < 0.5) glide.pos = glide.target;
  scrollTo({ top: glide.pos, behavior: 'instant' });
  glide.raf = glide.pos === glide.target ? 0 : requestAnimationFrame(glideStep);
}
function enableGlide() {
  addEventListener('wheel', e => {
    if (!R || reduce.matches || e.ctrlKey || e.defaultPrevented || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;
    e.preventDefault();
    const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? innerHeight : 1;
    if (!glide.raf) { glide.pos = glide.target = scrollY; glide.last = performance.now(); }
    const max = document.documentElement.scrollHeight - innerHeight;
    glide.target = Math.max(0, Math.min(max, glide.target + e.deltaY * unit));
    if (!glide.raf) glide.raf = requestAnimationFrame(glideStep);
  }, { passive: false });
  for (const type of ['pointerdown', 'keydown', 'touchstart']) addEventListener(type, stopGlide, { passive: true });
}

// The GPU memory a grid takes (see allocate): per window point, the field now (4 + 2) and its colour
// (4), half floats, the running sums (2 x 3 x 4) and the steady field (4 + 2), full floats; per
// window row, its modes, the front tables and the ring; per transform point, 3 full-float and 3
// half-float targets.
// (The ring's length from the light's speed, about PPW FREQ[0] grid points per field s; see allocate.)
function gpuBytes(W, H, FX, FY) {
  const ww = W + 2 * RING, hh = H + 2 * RING, nr = (ww / (PPW * FREQ[0]) + RAMP + 0.05) / HS + 4;
  const modes = 3 * Math.ceil(FX * (BAND - GRAZE));
  return ww * hh * (10 * 2 + 2 * 48 + 24) + hh * (nr * 96 + modes * 8 + 6 * (NFI + 3) * 8 + 6 * (NDB + 1) * 16)
    + FX * FY * (3 * 16 + 3 * 8);
}

// The canvas is 100lvh tall, so a phone's URL bar showing or hiding does not resize the box.
// The grid resolves the finest (blue) light with PPW points per wavelength; if it would have too
// many points, the wavelength is made longer instead. measure() works out the grid for the box as
// it is now (changing nothing); layout() switches to it, once its response tables have come.
function measure() {
  root.classList.add('sizing');                  // (the canvas is laid out only when live)
  const Lx = canvas.clientWidth, Ly = canvas.clientHeight;
  root.classList.remove('sizing');
  const size = target => {                       // the grid for a wavelength (CSS px), within the budget
    const blue = wl => wl * F_REF / FREQ[0];                       // blue wavelength, CSS px
    let d = PPW / blue(target), W, H, FX, FY;
    for (;;) {
      W = Math.max(8, Math.round(Lx * d)); H = Math.max(8, Math.round(Ly * d));
      FX = pow2AtLeast(W + 2 * RING); FY = pow2AtLeast(H + 2 * RING);
      if (gpuBytes(W, H, FX, FY) <= GPU_BUDGET || d < 0.05) break;
      d *= 0.95;
    }
    d = W / Lx;
    return { d, W, H, FX, FY, wl: Math.max(target, PPW / d * FREQ[0] / F_REF) };
  };
  // The wavelength in the screen's pixels (at this quality), and the field's clock sped up so the
  // light moves as it would at WAVELENGTH CSS px: rate field s per real s.
  // (Not on a page whose light is slowed: there the light's frequency is the hand's own, kept.)
  const own = !wavelength && SLOW === 1;
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const full = size(wavelength || (own ? WAVELENGTH / dpr : WAVELENGTH));   // the finest the budget allows
  const g = own && quality < 1 ? size(full.wl / quality) : full;         // ... made coarser if frames were slow
  const rate = own ? size(WAVELENGTH).wl / g.wl : 1;
  const cps = g.wl * g.d * F_REF;                                  // light speed, grid points per field s
  const tmax = (g.W + 2 * RING) / cps;                             // field s: light across the window
  return { Lx, Ly, ...g, cps, tmax, rate };
}
function layout(m) {
  ({ Lx, Ly, d, W, H, FX, FY } = m);
  const dpr = Math.min(devicePixelRatio || 1, 2);
  canvas.width = Math.round(Lx * dpr);
  canvas.height = Math.round(Ly * dpr);
  OX = (FX - W) >> 1; OY = (FY - H) >> 1;
  WW = W + 2 * RING; HH = H + 2 * RING;
  phys.wl = m.wl;
  phys.k = FREQ.map(f => 2 * Math.PI / (m.wl * F_REF / f * d));   // radians per grid point
  phys.cps = m.cps;
  phys.tmax = m.tmax;
  phys.rate = m.rate;
  phys.amax = 1.5 * (1 + phys.tmax / GRAZE);     // s: all arrived (the slowest light, GRAZE of c, across)
  LIT0 = RING + 8;
  lit = new Float64Array(Math.ceil(document.documentElement.scrollHeight * d) + 2 * (H + RING) + 32).fill(NaN);
  allocate();
}
// The tables for a box, then the switch to it; null if the waves were switched (off, or on again)
// or the box changed meanwhile.
let generation = 0;
async function prepare() {
  return [measure()];
}

// Waves on: the canvas draws the page, sent in from the ends from scratch. Off: the plain page,
// with the simulation stopped and its GPU memory freed. The choice is remembered. The plain page
// stays until the response tables have come (a few hundred ms, in the worker).
async function setWaves(on, settledStart) {
  const g = ++generation;
  modeButton.setAttribute('aria-pressed', String(on));
  modeButton.textContent = on ? 'Waves: on' : 'Waves: off';
  if (clickButton) clickButton.hidden = !on;
  try { localStorage.setItem('waves', on ? 'on' : 'off'); } catch (e) { /* not stored */ }
  if (!on) {
    if (raf) { cancelAnimationFrame(raf); raf = 0; }
    stopGlide();
    root.classList.remove('live');
    freeResources();
    return;
  }
  let ready = null;
  try { ready = await prepare(); } catch (e) { ready = e; }
  if (g !== generation) return;                  // switched again meanwhile
  if (ready === null) { setWaves(true, settledStart); return; }   // (the box changed: again)
  root.classList.add('live');
  readColors();
  try {
    if (ready instanceof Error) throw ready;
    layout(...ready);
  } catch (e) {
    console.warn('waves: falling back to the plain page', e);
    root.classList.remove('live');
    freeResources();
    modeButton.hidden = true;
    if (clickButton) clickButton.hidden = true;
    return;
  }
  moved = false; lastFrame = 0;
  changeDrive(performance.now(), true);
  if (settledStart || reduce.matches) warmUp();
  loop();
  prepareFigures().then(changed => {             // the palette changed while the waves were off
    if (!changed || !R) return;
    changeDrive(performance.now(), true);
    loop();
  });
}

function start() {
  let on = true;
  try { on = localStorage.getItem('waves') !== 'off'; } catch (e) { /* default on */ }
  modeButton.hidden = false;
  modeButton.addEventListener('click', () => setWaves(modeButton.getAttribute('aria-pressed') !== 'true'));
  if (clickButton) clickButton.addEventListener('click', () => setClicks(!clicks));
  setClicks(clicks);
  const set = +params.get('wavelength') || +doc.dataset.wavelength;
  wavelength = set ? Math.min(400, Math.max(1, set)) : 0;
  try { quality = Math.min(1, Math.max(QUALITY_MIN, +localStorage.getItem('waves-quality') || 1)); } catch (e) { /* 1 */ }
  setWaves(on, params.has('still'));   // the drive switches on at load
  enableGlide();

  let timer = 0;
  addEventListener('resize', () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (R && (canvas.clientWidth !== Lx || canvas.clientHeight !== Ly)) relayout();
    }, 180);
  });
}
// A new grid (a new box, or a new quality): the page forms again on it.
async function relayout() {
  let ready;
  try { ready = await prepare(); } catch (e) { console.warn('waves: not laid out again', e); return; }
  if (!R) return;
  if (!ready) { relayout(); return; }            // (resized again meanwhile)
  layout(...ready);
  changeDrive(performance.now(), true);
  frames.length = 0; frames.skip = FRAMES_SKIP;
  loop();
}

canvas.addEventListener('webglcontextlost', e => {
  e.preventDefault();
  root.classList.remove('live');
  R = null;
  generation++;                                  // (and none still to come)
  modeButton.hidden = true;
  if (clickButton) clickButton.hidden = true;
});

(document.fonts ? document.fonts.ready : Promise.resolve())
  .then(() => { readColors(); return prepareFigures(); })
  .then(start);
})();
