// Independent f64 reference for corpus/device/a2-flood-stencil.
//
// A plain JavaScript port of the donor solver (flood-regional-sim b00944a,
// src/solver/shader.ts: finite volume, hydrostatic reconstruction, HLL fluxes,
// minmod MUSCL, SSP-RK2, open characteristic ghosts, crust-flip forces) on the
// case's 8 x 8 grid, in binary64 throughout (JavaScript numbers). It shares no
// code with the case, runs no Faber and no interpreter, and rounds nothing to
// f32: it is the value the f32 kernels approximate.
//
// It computes the two runs the case makes:
//   default: 20 steps with the host-seeded clock (dt 2 s, fixed frame
//            acceleration and rotation), the potential every 10th step, then
//            one `advance` from the seeded mid-run clock;
//   loop:    12 steps of the full launch graph with the device-chosen
//            timestep (advance, potential every 10th, stage1, stage2,
//            wave_speed), from a clock seeded at 21600 s.
//
// usage:
//   node ref.js                 write src/reference.fab (the stored tables)
//   node ref.js --check         exit 1 unless src/reference.fab is what this writes
//   node ref.js --json          write both runs as JSON (depth plane, 20 clock values)
const fs = require('fs');
const path = require('path');

// ---- problem data (the case's own data, restated) ---------------------------

const N = 8, W = N, H = N, dx = 2000;
const g = 9.81, cfl = 0.4, dtMax = 60, hDry = 0.01, manning = 0.025, oceanFloor = 1e7;
const R = 6371000, om0 = 0.000072921, PI = 3.14159265358979;
const POTENTIAL_EVERY = 10;
const GSTEP = 16, GW = 2, GH = 2;

// terrain_z in main.fab: west ocean sloping to -200 m, east land, a bump island.
function terrain(x, y) {
  let z = 5 + 40 * (x - N * 0.6);
  if (x < N * 0.6) z = -200 + 6 * x * (200 / N);
  if ((x - N * 0.3) ** 2 + (y - N * 0.5) ** 2 < 4) z = 8;
  return z;
}
const elev = new Float64Array(W * H), kind = new Uint8Array(W * H);
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
  const z = Math.fround(terrain(x, y)); // the case stores terrain as f32
  elev[y * W + x] = z;
  kind[y * W + x] = z < 0 ? 1 : 0;
}

// The 2 x 2 geo lattice (latitude, longitude, gamma, unused) in f32, as stored in the case.
const geoRaw = [0.6596887707710266, -1.7507414817810059, 0.11520528048276901, 0.0, 0.6602523326873779, -1.7445014715194702, 0.11224568635225296, 0.0, 0.654640257358551, -1.750038504600525, 0.1146523505449295, 0.0, 0.6552016139030457, -1.7438163757324219, 0.11170578002929688, 0.0];

// ---- flip profile (donor flipProfile) -----------------------------------------
const rad = Math.PI / 180, poleLat = -13.5, poleLon = 32;
const pole = [Math.cos(poleLat * rad) * Math.cos(poleLon * rad), Math.cos(poleLat * rad) * Math.sin(poleLon * rad), Math.sin(poleLat * rad)];
const axisRaw = [pole[1], -pole[0], 0];
const axisLen = Math.hypot(...axisRaw);
const axis = axisRaw.map(v => v / axisLen);
const angle = Math.acos(pole[2]);
const duration = 36 * 3600;
const delta = Math.min(Math.PI * 6 * 3600 / (2 * duration), Math.PI / 2 - 1e-6);
const power = Math.max(0.5, -Math.LN2 / (2 * Math.log(Math.cos(delta))));
let integral = 0;
const nn = 4000;
for (let i = 0; i < nn; i++) integral += Math.sin(Math.PI * ((i + 0.5) / nn * duration) / duration) ** (2 * power);
const flipK = angle / (integral * duration / nn);
const flipStart = 0;

// ---- vector helpers -----------------------------------------------------------
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const sc = (v, s) => v.map(x => x * s);
const add = (a, b) => a.map((x, i) => x + b[i]);
const norm = v => sc(v, 1 / Math.sqrt(dot(v, v)));

// ---- geo lattice ---------------------------------------------------------------
const lattice = [];
for (let n = 0; n < GW * GH; n++) {
  const [la, lo, ga] = [geoRaw[4 * n], geoRaw[4 * n + 1], geoRaw[4 * n + 2]];
  const cl = Math.cos(la), sl = Math.sin(la), co = Math.cos(lo), so = Math.sin(lo);
  const east = [-so, co, 0], north = [-sl * co, -sl * so, cl], cg = Math.cos(ga), sg = Math.sin(ga);
  const ex = east.map((e, i) => cg * e + sg * north[i]), ey = east.map((e, i) => sg * e - cg * north[i]);
  lattice.push([cl * co, cl * so, sl, sl / cl], [...ex, cg], [...ey, sg]);
}
const mix = (a, b, t) => a.map((x, i) => x * (1 - t) + b[i] * t);
function geoAt(x, y) {
  const gx = Math.min(Math.max(x, 0), W - 1) / GSTEP, gy = Math.min(Math.max(y, 0), H - 1) / GSTEP;
  const x0 = Math.min(Math.floor(gx), GW - 2), y0 = Math.min(Math.floor(gy), GH - 2), fx = gx - x0, fy = gy - y0;
  const at = (yy, xx, c) => lattice[(yy * GW + xx) * 3 + c];
  const v = c => mix(mix(at(y0, x0, c), at(y0, x0 + 1, c), fx), mix(at(y0 + 1, x0, c), at(y0 + 1, x0 + 1, c), fx), fy);
  const v0 = v(0), v1 = v(1), v2 = v(2);
  return { n: norm(v0.slice(0, 3)), ex: norm(v1.slice(0, 3)), ey: norm(v2.slice(0, 3)), tanLat: v0[3], eastX: v1[3], eastY: v2[3] };
}
const geoCache = [];
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) geoCache.push(geoAt(x, y));

const isOcean = i => (kind[i] & 3) === 1 || (kind[i] & 3) === 2;
const zStatic = i => isOcean(i) ? Math.max(elev[i], -oceanFloor) : elev[i];
const restDepth = i => isOcean(i) ? Math.max(-zStatic(i), 0) : 0;

// ---- the clock -----------------------------------------------------------------
function newClock() {
  return { tWhole: 0, tFrac: 0, dt: 0, speed: 0, theta: 0, thetaRate: 0, omStart: [0, 0, 0], omEnd: [0, 0, 0], alStart: [0, 0, 0], alEnd: [0, 0, 0] };
}
const flipRate = t => { const s = t - flipStart; if (s <= 0 || s >= duration) return 0; return flipK * Math.pow(Math.sin(PI * s / duration), 2 * power); };
const flipAccel = t => { const s = t - flipStart; if (s <= 0 || s >= duration) return 0; const x = PI * s / duration; return flipK * 2 * power * Math.pow(Math.sin(x), 2 * power - 1) * Math.cos(x) * PI / duration; };
const rotateAbout = (v, a, ang) => { const c = Math.cos(ang); return add(add(sc(v, c), sc(cross(a, v), Math.sin(ang))), sc(sc(a, dot(a, v)), 1 - c)); };
const spinAxis = th => rotateAbout([0, 0, 1], axis, -th);
const frameOmega = (th, rate) => add(sc(spinAxis(th), om0), sc(axis, rate));
const frameAccel = (th, rate, acc) => add(sc(axis, acc), sc(sc(cross(spinAxis(th), axis), rate), om0));

// advance: the donor's per-step clock bookkeeping (kernels.fab `advance`).
function advance(clock) {
  const dtPrev = clock.dt, f = clock.tFrac + dtPrev, whole = Math.floor(f);
  clock.tWhole += whole; clock.tFrac = f - whole;
  const t = clock.tWhole + clock.tFrac;
  const rate = flipRate(t);
  clock.theta += 0.5 * dtPrev * (clock.thetaRate + rate); clock.thetaRate = rate;
  const dt = Math.min(dtMax, cfl * dx / Math.max(clock.speed, 0.001)); clock.dt = dt;
  const rateEnd = flipRate(t + dt), thetaEnd = clock.theta + 0.5 * dt * (rate + rateEnd);
  clock.omStart = frameOmega(clock.theta, rate); clock.omEnd = frameOmega(thetaEnd, rateEnd);
  clock.alStart = frameAccel(clock.theta, rate, flipAccel(t)); clock.alEnd = frameAccel(thetaEnd, rateEnd, flipAccel(t + dt));
}

// The device clock's 20 values (params.fab CLK_*): t whole, t frac, dt, speed, theta,
// theta rate, two unused, then four vec3 (omega start / end, alpha start / end).
function clockSlots(c) {
  return [c.tWhole, c.tFrac, c.dt, c.speed, c.theta, c.thetaRate, 0, 0, ...c.omStart, ...c.omEnd, ...c.alStart, ...c.alEnd];
}

// ---- the solver ----------------------------------------------------------------
let clock = newClock();
const cellAt = (S, x, y) => Array.from(S.subarray((y * W + x) * 4, (y * W + x) * 4 + 4));
const vel = s => s[0] < hDry ? [0, 0] : [s[1] / s[0], s[2] / s[0]];
const flipForceOf = (G, al) => [R * dot(al, G.ey), -R * dot(al, G.ex)];

function openGhost(S, ex, ey, ix, iy, d) {
  const ie = ey * W + ex, ii = iy * W + ix;
  const e = cellAt(S, ex, ey);
  const tiltE = e[3] - zStatic(ie), tiltI = S[ii * 4 + 3] - zStatic(ii);
  const zg = zStatic(ie) + tiltE + d * (tiltE - tiltI);
  const nrm = [ex - ix, ey - iy];
  const hi = e[0], vi = vel(e), hf = restDepth(ie);
  let vf = [0, 0];
  if (hf > hDry) vf = flipForceOf(geoCache[ey * W + ex], sc(axis, clock.thetaRate));
  const ci = Math.sqrt(g * hi), cf = Math.sqrt(g * hf);
  const d2 = (a, b) => a[0] * b[0] + a[1] * b[1];
  const uni = d2(vi, nrm), unf = d2(vf, nrm);
  let h = 0, v = [0, 0];
  if (hi <= hDry && hf <= hDry) { h = 0; }
  else if (hi > hDry && uni >= ci) { h = hi; v = vi; }
  else if (hf > hDry && unf <= -cf) { h = hf; v = vf; }
  else {
    const rOut = uni + 2 * ci, rIn = unf - 2 * cf, un = 0.5 * (rOut + rIn), c = Math.max(0.25 * (rOut - rIn), 0);
    h = c * c / g;
    const up = un >= 0 ? vi : vf, t = d2(up, nrm);
    v = [up[0] - t * nrm[0] + un * nrm[0], up[1] - t * nrm[1] + un * nrm[1]];
  }
  if (h < hDry) v = [0, 0];
  return [h, h * v[0], h * v[1], zg];
}
function fetch(S, x, y) {
  const cx = Math.min(Math.max(x, 0), W - 1), cy = Math.min(Math.max(y, 0), H - 1);
  if (x === cx && y === cy) return cellAt(S, x, y);
  let ix = cx, iy = cy, d = 0;
  if (x !== cx) { ix = x < 0 ? 1 : W - 2; d = Math.abs(x - cx); } else { iy = y < 0 ? 1 : H - 2; d = Math.abs(y - cy); }
  return openGhost(S, cx, cy, ix, iy, d);
}
const rot = s => [s[0], s[2], s[1], s[3]];
const minmod = (a, b) => a * b <= 0 ? 0 : (Math.abs(a) < Math.abs(b) ? a : b);
function recon(l, c, r) {
  const vc = vel(c); let sh = 0, se = 0, su = 0, sv = 0;
  if (l[0] > hDry && c[0] > hDry && r[0] > hDry) {
    const vl = vel(l), vr = vel(r);
    sh = minmod(c[0] - l[0], r[0] - c[0]); se = minmod((c[0] + c[3]) - (l[0] + l[3]), (r[0] + r[3]) - (c[0] + c[3]));
    su = minmod(vc[0] - vl[0], vr[0] - vc[0]); sv = minmod(vc[1] - vl[1], vr[1] - vc[1]);
  }
  const eta = c[0] + c[3]; const hE = c[0] + 0.5 * sh, hW = c[0] - 0.5 * sh;
  return { hE, hW, zE: eta + 0.5 * se - hE, zW: eta - 0.5 * se - hW, uE: vc[0] + 0.5 * su, uW: vc[0] - 0.5 * su, vE: vc[1] + 0.5 * sv, vW: vc[1] - 0.5 * sv };
}
function hll(hL, uL, vL, hR, uR, vR) {
  if (hL <= 0 && hR <= 0) return [0, 0, 0];
  const cL = Math.sqrt(g * hL), cR = Math.sqrt(g * hR);
  let sL = Math.min(uL - cL, uR - cR), sR = Math.max(uL + cL, uR + cR);
  if (hL <= 0) { sL = uR - 2 * cR; sR = uR + cR; }
  if (hR <= 0) { sL = uL - cL; sR = uL + 2 * cL; }
  const FL = [hL * uL, hL * uL * uL + 0.5 * g * hL * hL, hL * uL * vL], FR = [hR * uR, hR * uR * uR + 0.5 * g * hR * hR, hR * uR * vR];
  if (sL >= 0) return FL;
  if (sR <= 0) return FR;
  const UL = [hL, hL * uL, hL * vL], UR = [hR, hR * uR, hR * vR];
  return FL.map((_, i) => (sR * FL[i] - sL * FR[i] + sL * sR * (UR[i] - UL[i])) / (sR - sL));
}
function axisRhs(m2, m1, c, p1, p2) {
  const rc = recon(m1, c, p1), rp = recon(c, p1, p2), rm = recon(m2, m1, c);
  const zsE = Math.max(rc.zE, rp.zW), hLE = Math.max(0, rc.hE + rc.zE - zsE), hRE = Math.max(0, rp.hW + rp.zW - zsE);
  const FE = hll(hLE, rc.uE, rc.vE, hRE, rp.uW, rp.vW); FE[1] += 0.5 * g * (rc.hE * rc.hE - hLE * hLE);
  const zsW = Math.max(rm.zE, rc.zW), hLW = Math.max(0, rm.hE + rm.zE - zsW), hRW = Math.max(0, rc.hW + rc.zW - zsW);
  const FW = hll(hLW, rm.uE, rm.vE, hRW, rc.uW, rc.vW); FW[1] += 0.5 * g * (rc.hW * rc.hW - hRW * hRW);
  const Sc = [0, 0.5 * g * (rc.hW + rc.hE) * (rc.zW - rc.zE), 0];
  return Sc.map((s, i) => (s - (FE[i] - FW[i])) / dx);
}
function rhs(S, x, y, alpha, G) {
  const c = fetch(S, x, y);
  const ax = axisRhs(fetch(S, x - 2, y), fetch(S, x - 1, y), c, fetch(S, x + 1, y), fetch(S, x + 2, y));
  const ay = axisRhs(rot(fetch(S, x, y - 2)), rot(fetch(S, x, y - 1)), rot(c), rot(fetch(S, x, y + 1)), rot(fetch(S, x, y + 2)));
  let r = [ax[0] + ay[0], ax[1] + ay[2], ax[2] + ay[1]];
  if (c[0] >= hDry) { const f = flipForceOf(G, alpha); r = [r[0], r[1] + c[0] * f[0], r[2] + c[0] * f[1]]; }
  return r;
}
const clipDry = s => { s = s.slice(); if (s[0] < 0) s[0] = 0; if (s[0] < hDry) { s[1] = 0; s[2] = 0; } return s; };
function finish(G, sIn, dt) {
  let s = clipDry(sIn);
  if (s[0] >= hDry) {
    const v = [s[1] / s[0], s[2] / s[0]];
    const sf = g * manning * manning * Math.hypot(v[0], v[1]) / Math.pow(s[0], 4 / 3);
    let q = [s[1] / (1 + dt * sf), s[2] / (1 + dt * sf)];
    const uEast = v[0] * G.eastX + v[1] * G.eastY;
    const f = 2 * dot(clock.omEnd, G.n) + uEast * G.tanLat / R;
    const th = f * dt, c = Math.cos(th), n = Math.sin(th);
    q = [q[0] * c - q[1] * n, q[1] * c + q[0] * n];
    s = [s[0], q[0], q[1], s[3]];
  }
  return s;
}
const speedOf = s => { const v = vel(s); return Math.max(Math.abs(v[0]), Math.abs(v[1])) + Math.sqrt(g * s[0]); };
function waveSpeed(S) { let m = 0; for (let i = 0; i < W * H; i++) m = Math.max(m, speedOf(Array.from(S.subarray(i * 4, i * 4 + 4)))); clock.speed = m; }
function initState() {
  const A = new Float64Array(W * H * 4);
  for (let i = 0; i < W * H; i++) A.set([restDepth(i), 0, 0, zStatic(i)], i * 4);
  return A;
}
// The centrifugal potential: move the effective bed of the current state by the flip part.
function potential(A) {
  const spin = sc(spinAxis(clock.theta), om0), om = clock.omStart, r2 = R * R;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x, n = geoCache[i].n;
    const flip = -0.5 * r2 * ((dot(om, om) - dot(om, n) * dot(om, n)) - (dot(spin, spin) - dot(spin, n) * dot(spin, n)));
    A[i * 4 + 3] = zStatic(i) + flip / g;
  }
}
// One SSP-RK2 step of state A with the clock's dt, alpha and omega; returns the new state.
function step(A) {
  const dt = clock.dt;
  const B = new Float64Array(W * H * 4);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x, c = cellAt(A, x, y), G = geoCache[i];
    const r = rhs(A, x, y, clock.alStart, G);
    B.set(clipDry([c[0] + dt * r[0], c[1] + dt * r[1], c[2] + dt * r[2], c[3]]), i * 4);
  }
  const next = new Float64Array(W * H * 4);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x, u0 = cellAt(A, x, y), u1 = cellAt(B, x, y), G = geoCache[i];
    const r = rhs(B, x, y, clock.alEnd, G);
    next.set(finish(G, [0.5 * (u0[0] + u1[0] + dt * r[0]), 0.5 * (u0[1] + u1[1] + dt * r[1]), 0.5 * (u0[2] + u1[2] + dt * r[2]), u0[3]], dt), i * 4);
  }
  return next;
}
const depthOf = A => Array.from({ length: W * H }, (_, i) => A[i * 4]);

// ---- the default run ------------------------------------------------------------
function runDefault() {
  clock = newClock();
  // main.fab seeds the clock on the host: a fixed dt, a small frame acceleration and rotation.
  clock.dt = 2;
  clock.alStart = [3e-7, -2e-7, 1e-7]; clock.alEnd = [3e-7, -2e-7, 1e-7];
  clock.omEnd = [0, 0, 7e-5]; clock.omStart = [0, 0, 7e-5];
  let A = initState();
  for (let k = 0; k < 20; k++) {
    if (k % POTENTIAL_EVERY === 0) potential(A);
    A = step(A);
  }
  const depth = depthOf(A);
  // Rung 3: one `advance` from a seeded mid-run clock; the other slots keep their values.
  clock.tWhole = 40; clock.tFrac = 0.75; clock.dt = 1.5; clock.speed = 14; clock.theta = 0.2; clock.thetaRate = 1e-5;
  advance(clock);
  return { depth, clock: clockSlots(clock) };
}

// ---- the loop run ---------------------------------------------------------------
function runLoop() {
  clock = newClock();
  clock.tWhole = 21600; clock.dt = 2;
  let A = initState();
  waveSpeed(A);
  for (let k = 0; k < 12; k++) {
    advance(clock);
    if (k % POTENTIAL_EVERY === 0) potential(A);
    A = step(A);
    waveSpeed(A);
  }
  return { depth: depthOf(A), clock: clockSlots(clock) };
}

// ---- output ---------------------------------------------------------------------
// A Faber float literal: always a decimal point; exponents as `1.5e-7`.
function lit(v) {
  if (v === 0) return '0.0';
  const [mantissa, exponent] = String(v).split('e');
  const base = mantissa.includes('.') ? mantissa : mantissa + '.0';
  return exponent === undefined ? base : base + 'e' + exponent.replace('+', '');
}
function table(name, comment, values) {
  const rows = [];
  for (let i = 0; i < values.length; i += 8) rows.push('        ' + values.slice(i, i + 8).map(lit).join(', '));
  return `# ${comment}\n@ public\nfn ${name}() → list<float> {\n    return [\n${rows.join(',\n')}\n    ]\n}\n`;
}
function referenceSource() {
  const d = runDefault(), l = runLoop();
  return `# Reference tables for the A2 stencil case: the binary64 solution of the problem
# main.fab runs, written by crosscheck/ref.js (an independent port of the donor
# solver; see the budget in main.fab). Do not edit by hand: regenerate with
#
#     node corpus/device/a2-flood-stencil/crosscheck/ref.js
#
# and \`node crosscheck/ref.js --check\` verifies this file is that output.

` + [
    table('depth_after_20_steps', 'Depth plane (row by row, north to south) after 20 steps of the default run.', d.depth),
    table('clock_after_advance', 'The 20 clock values after the rung-3 advance of the default run.', d.clock),
    table('loop_depth_after_12_steps', 'Depth plane after the 12 steps of the loop run.', l.depth),
    table('loop_clock_after_12_steps', 'The 20 clock values after the loop run.', l.clock),
  ].join('\n');
}

const here = __dirname;
const target = path.join(here, '..', 'src', 'reference.fab');
if (process.argv.includes('--json')) {
  console.log(JSON.stringify({ default: runDefault(), loop: runLoop() }));
} else if (process.argv.includes('--check')) {
  const want = referenceSource();
  const have = fs.existsSync(target) ? fs.readFileSync(target, 'utf8') : '';
  if (want !== have) { console.error('src/reference.fab is not what ref.js writes; run `node crosscheck/ref.js`'); process.exit(1); }
  console.log('src/reference.fab matches ref.js');
} else {
  fs.writeFileSync(target, referenceSource());
  console.log('wrote ' + target);
}
