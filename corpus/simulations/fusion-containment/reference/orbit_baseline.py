#!/usr/bin/env python3
"""Optimized Python-family baselines for the fusion-containment magna orbit.

Implements the identical simulation process to
corpus/simulations/fusion-containment/src/{magna,orbita}.fab (la locale):
the 33x33x3 prescribed toroidal field table built in binary64 and stored once
to binary32, the deterministic per-particle seed formulas (the semina kernel,
with the batch distance rule), Boris rotation with the same operation order in
binary32, the same absorbing-wall rule and five wall classes, max energy drift
and total steps. Provenance: sim lane peer/sim-fusion-containment; the same
model as the retained 2026-11-04 acceptance baseline
(corpus/acceptance/fusion-containment/perf/baseline_orbit.py), restated here
so the sim tree carries its own reference implementation next to the sources
it mirrors. Run outcomes are never committed; timing numbers live in the lane
report, not in this tree.

Two honest fast paths, whichever is genuinely faster decides the headline:

  vector — pure NumPy, one masked step over the alive population per tick
           (per-particle early exit becomes an active mask; the vector path
           cannot express the early exit itself)
  numba  — @njit kernel, one lane per particle, prange over particles
           (--single for a true serial kernel; numba 0.61+ parallelizes
           prange even under parallel=False, so serialism is verified by CPU
           time in the bench harness, not by the flag)

Arithmetic contract: every operation stays binary32 with the Faber kernel's
operand order (no reassociation, no fused contraction in the Python family,
whereas Faber's default kernel tier contracts FMA — the one known rounding
path difference; see the lane report's tolerance statement).

Usage:
  orbit_baseline.py vector|numba PARTICLES FIRST_ID
      [--single] [--threads N] [--samples]
Prints one JSON line: kernel_s, the summary record, and (with --samples) the
eight fixture-index sample rows for compare_baseline.py.
"""

import argparse
import json
import time

import numpy as np

STEPS = 1000
F32 = np.float32


def field_table():
    """The campus() host table: binary64 math, one binary32 store per node."""
    i = np.arange(33, dtype=np.float64)
    r = 2.0 + i / 16.0
    z = -1.0 + i / 16.0
    rr, zz = np.meshgrid(r, z, indexing="ij")
    table = np.empty((33, 33, 3), dtype=np.float32)
    table[:, :, 0] = (-0.3 * zz / rr).astype(np.float32)
    table[:, :, 1] = (3.0 / rr).astype(np.float32)
    table[:, :, 2] = (0.3 * (rr - 3.0) / rr).astype(np.float32)
    return table


def seeds(count, first_id):
    """The semina() formulas: integer seed congruences, binary32 stores."""
    p = np.arange(count, dtype=np.int64)
    initium = int(first_id)
    base = F32(0.001) * F32(initium // 17809936)
    bump = (p >= 17809936 - initium % 17809936).astype(np.float32) * F32(0.001)
    distance = base + bump
    a = (p % 16 + initium % 16) % 16
    b = (p % 101 + initium % 101) % 101
    c = (p % 103 + initium % 103) % 103
    d = (p % 107 + initium % 107) % 107
    init = np.zeros((count, 6), dtype=np.float32)
    init[:, 0] = F32(2.15) + F32(1.7) * a.astype(np.float32) / F32(15.0) + distance
    init[:, 3] = F32(0.4) * (b * 17 % 101).astype(np.float32) / F32(50.0) - F32(0.4)
    init[:, 4] = F32(0.4) * ((c * 29 + 7) % 103).astype(np.float32) / F32(51.0) - F32(0.4)
    init[:, 5] = F32(0.4) * ((d * 43 + 11) % 107).astype(np.float32) / F32(53.0) - F32(0.4)
    return init


def summary(wall, energy, steps):
    counts = [int(np.count_nonzero((wall >= lo) & (wall < hi))) for lo, hi in
              ((-0.5, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4.5))]
    finite = energy[np.isfinite(energy)]
    return {"m0": counts[0], "m1": counts[1], "m2": counts[2], "m3": counts[3],
            "m4": counts[4], "max_energy_drift": float(finite.max()) if finite.size else None,
            "energy_nan_count": int(np.count_nonzero(~np.isfinite(energy))),
            "total_steps": int(np.sum(steps, dtype=np.int64))}


def sample_rows(count, first_id, wall, steps, x, y, z, vx, vy, vz, energy):
    """The eight fixture-index sample rows in the transcript's field order."""
    rows = []
    for q in range(8):
        i = q * (count - 1) // 7
        rows.append({
            "id": int(first_id + i), "wall": float(wall[i]), "steps": float(steps[i]),
            "x": float(x[i]), "y": float(y[i]), "z": float(z[i]),
            "vx": float(vx[i]), "vy": float(vy[i]), "vz": float(vz[i]),
            "energy_error": float(energy[i]),
        })
    return rows


def run_vector(count, first_id, table):
    """The NumPy practitioner path: masked stepping over the alive population."""
    init = seeds(count, first_id)
    x, y, z = init[:, 0].copy(), init[:, 1].copy(), init[:, 2].copy()
    vx, vy, vz = init[:, 3].copy(), init[:, 4].copy(), init[:, 5].copy()
    vis = vx * vx + vy * vy + vz * vz
    steps = np.zeros(count, dtype=np.int64)
    wall = np.zeros(count, dtype=np.float32)
    alive = np.ones(count, dtype=bool)
    one = F32(1.0)
    for _ in range(STEPS):
        idx = np.nonzero(alive)[0]
        if idx.size == 0:
            break
        xi, yi, zi = x[idx], y[idx], z[idx]
        vxi, vyi, vzi = vx[idx], vy[idx], vz[idx]
        r = np.sqrt(xi * xi + yi * yi)
        qr = np.clip((r - F32(2.0)) * F32(16.0), F32(0.0), F32(32.0))
        qz = np.clip((zi + one) * F32(16.0), F32(0.0), F32(32.0))
        i = np.minimum(qr.astype(np.int64), 31)
        j = np.minimum(qz.astype(np.int64), 31)
        u = qr - i.astype(np.float32)
        w = qz - j.astype(np.float32)
        om_u = one - u
        om_w = one - w
        br = table[i, j, 0] * om_u + table[i + 1, j, 0] * u
        bp = table[i, j, 1] * om_u + table[i + 1, j, 1] * u
        bz = table[i, j, 2] * om_u + table[i + 1, j, 2] * u
        br2 = table[i, j + 1, 0] * om_u + table[i + 1, j + 1, 0] * u
        bp2 = table[i, j + 1, 1] * om_u + table[i + 1, j + 1, 1] * u
        bz2 = table[i, j + 1, 2] * om_u + table[i + 1, j + 1, 2] * u
        br = br * om_w + br2 * w
        bp = bp * om_w + bp2 * w
        bz = bz * om_w + bz2 * w
        tx = (br * xi / r - bp * yi / r) * F32(0.05) * F32(0.5)
        ty = (br * yi / r + bp * xi / r) * F32(0.05) * F32(0.5)
        tz = bz * F32(0.05) * F32(0.5)
        s = F32(2.0) / (one + tx * tx + ty * ty + tz * tz)
        ax_ = vxi + vyi * tz - vzi * ty
        ay_ = vyi + vzi * tx - vxi * tz
        az_ = vzi + vxi * ty - vyi * tx
        nx = vxi + (ay_ * tz - az_ * ty) * s
        ny = vyi + (az_ * tx - ax_ * tz) * s
        nz = vzi + (ax_ * ty - ay_ * tx) * s
        xi = xi + nx * F32(0.05)
        yi = yi + ny * F32(0.05)
        zi = zi + nz * F32(0.05)
        radius = np.sqrt(xi * xi + yi * yi)
        steps[idx] += 1
        wall_class = np.where(radius >= F32(3.0),
                              np.where(zi >= F32(0.0), F32(1.0), F32(4.0)),
                              np.where(zi >= F32(0.0), F32(2.0), F32(3.0)))
        newly_dead = (radius - F32(3.0)) * (radius - F32(3.0)) + zi * zi >= one
        wall[idx[newly_dead]] = wall_class[newly_dead]
        x[idx], y[idx], z[idx] = xi, yi, zi
        vx[idx], vy[idx], vz[idx] = nx, ny, nz
        alive[idx[newly_dead]] = False
    energy = np.abs((vx * vx + vy * vy + vz * vz) / vis - one)
    return x, y, z, vx, vy, vz, wall, steps, energy


def make_numba_runner(single=False, threads=None):
    # error_model='numpy' keeps 0/0 = NaN parity with the vector path and the
    # Faber NaN footnote; no cache=True in probe scripts (stale-probe trap).
    from numba import njit, prange

    @njit(parallel=not single, nogil=True, error_model='numpy')
    def kernel(init, table):
        n = init.shape[0]
        x = np.empty(n, dtype=np.float32)
        y = np.empty(n, dtype=np.float32)
        z = np.empty(n, dtype=np.float32)
        vx = np.empty(n, dtype=np.float32)
        vy = np.empty(n, dtype=np.float32)
        vz = np.empty(n, dtype=np.float32)
        steps = np.zeros(n, dtype=np.int64)
        wall = np.zeros(n, dtype=np.float32)
        energy = np.empty(n, dtype=np.float32)
        dt = np.float32(0.05)
        half = np.float32(0.5)
        one = np.float32(1.0)
        three = np.float32(3.0)
        for p in (range(n) if single else prange(n)):
            px = init[p, 0]
            py = init[p, 1]
            pz = init[p, 2]
            pvx = init[p, 3]
            pvy = init[p, 4]
            pvz = init[p, 5]
            vis = pvx * pvx + pvy * pvy + pvz * pvz
            step = 0
            wall_class = np.float32(0.0)
            while step < 1000 and wall_class <= np.float32(0.0):
                r = np.float32(np.sqrt(px * px + py * py))
                qr = min(max((r - np.float32(2.0)) * np.float32(16.0), np.float32(0.0)), np.float32(32.0))
                qz = min(max((pz + one) * np.float32(16.0), np.float32(0.0)), np.float32(32.0))
                i = min(int(qr), 31)
                j = min(int(qz), 31)
                u = qr - np.float32(i)
                w = qz - np.float32(j)
                om_u = one - u
                om_w = one - w
                br = table[i, j, 0] * om_u + table[i + 1, j, 0] * u
                bp = table[i, j, 1] * om_u + table[i + 1, j, 1] * u
                bz = table[i, j, 2] * om_u + table[i + 1, j, 2] * u
                br2 = table[i, j + 1, 0] * om_u + table[i + 1, j + 1, 0] * u
                bp2 = table[i, j + 1, 1] * om_u + table[i + 1, j + 1, 1] * u
                bz2 = table[i, j + 1, 2] * om_u + table[i + 1, j + 1, 2] * u
                br = br * om_w + br2 * w
                bp = bp * om_w + bp2 * w
                bz = bz * om_w + bz2 * w
                tx = (br * px / r - bp * py / r) * dt * half
                ty = (br * py / r + bp * px / r) * dt * half
                tz = bz * dt * half
                s = np.float32(2.0) / (one + tx * tx + ty * ty + tz * tz)
                ax_ = pvx + pvy * tz - pvz * ty
                ay_ = pvy + pvz * tx - pvx * tz
                az_ = pvz + pvx * ty - pvy * tx
                pvx = pvx + (ay_ * tz - az_ * ty) * s
                pvy = pvy + (az_ * tx - ax_ * tz) * s
                pvz = pvz + (ax_ * ty - ay_ * tx) * s
                px = px + pvx * dt
                py = py + pvy * dt
                pz = pz + pvz * dt
                step += 1
                radius = np.float32(np.sqrt(px * px + py * py))
                if (radius - three) * (radius - three) + pz * pz >= one:
                    if pz >= np.float32(0.0):
                        wall_class = np.float32(1.0) if radius >= three else np.float32(2.0)
                    else:
                        wall_class = np.float32(3.0) if radius < three else np.float32(4.0)
            x[p] = px
            y[p] = py
            z[p] = pz
            vx[p] = pvx
            vy[p] = pvy
            vz[p] = pvz
            steps[p] = step
            wall[p] = wall_class
            energy[p] = abs((pvx * pvx + pvy * pvy + pvz * pvz) / vis - one)
        return x, y, z, vx, vy, vz, wall, steps, energy

    def runner(count, first_id, table):
        if threads:
            import numba
            numba.set_num_threads(threads)
        init = seeds(count, first_id)
        out = kernel(init, table)
        return out

    return kernel, runner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["vector", "numba"])
    ap.add_argument("particles", type=int)
    ap.add_argument("first_id", type=int, default=0)
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--samples", action="store_true",
                    help="include the eight fixture-index sample rows")
    args = ap.parse_args()
    table = field_table()
    if args.mode == "vector":
        runner = lambda c, f: run_vector(c, f, table)
    else:
        _, numba_runner = make_numba_runner(args.single, args.threads)
        runner = lambda c, f: numba_runner(c, f, table)
    for _ in range(args.warmup):
        runner(args.particles, args.first_id)
    t0 = time.perf_counter()
    x, y, z, vx, vy, vz, wall, steps, energy = runner(args.particles, args.first_id)
    elapsed = time.perf_counter() - t0
    record = {"mode": args.mode, "single": args.single,
              "particles": args.particles, "first_id": args.first_id,
              "kernel_s": elapsed,
              **summary(wall, energy, steps)}
    if args.samples:
        record["samples"] = sample_rows(args.particles, args.first_id,
                                        wall, steps, x, y, z, vx, vy, vz, energy)
    print(json.dumps(record))


if __name__ == "__main__":
    main()
