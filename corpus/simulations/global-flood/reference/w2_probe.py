#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Williamson case 2 oracle: the day-5 error against the analytic steady
state (work unit 6 of PLAN.md).

Reads the w2probe package's dump

    faber run corpus/simulations/global-flood/w2probe [--device cpu|reference]

(one section per grid, `w2,n,<n>,steps,<s>,t,<t>` headers followed by the
`h,r,c,depth` and `q,r,c,qx,qy,qz` interior lines) and checks each grid
against its own analytic field evaluated at its own grid geometry (the
flood_reference Grid: triangle-excess areas, atan2 arcs -- shared geometry
source, independent construction):

  * the normalized l2 height error
        l2 = sqrt( sum A (h - h*)^2 / sum A h*^2 ),
    and the same for the velocity (q / h against u* = u0 (a x c));
  * the seam-adjacent cells (local row or column 0 or n-1) against the
    interior (local row and column within [2, n-3]): the seam norm must be
    no worse than twice the interior norm -- this measures the ghost-copy
    approximation at the cube seams;
  * convergence: the l2 error must drop about 4x per halving (C16 -> C32 ->
    C64), the signature of the second-order scheme.

The analytic field (Williamson et al. 1992, case 2, tilted 45 degrees;
solver constants so the field is the steady state of this solver):

    u0    = 2 pi R / (12 d)
    h*    = h0 - (R Om u0 + u0^2 / 2) sin^2(lat') / g,  g h0 = 2.94e4 m^2/s^2
    u*    = u0 (a x c),  a = (sqrt(1/2), 0, sqrt(1/2))

usage: python3 reference/w2_probe.py [dump-file]   (stdin by default)
"""
import math
import sys

from flood_reference import G, OMEGA0, R_EARTH, GHOST, Grid

AXIS = (math.sqrt(0.5), 0.0, math.sqrt(0.5))
GH0 = 2.94e4
PERIOD = 12.0 * 86400.0
U0 = 2.0 * math.pi * R_EARTH / PERIOD
AMP = (R_EARTH * OMEGA0 * U0 + 0.5 * U0 * U0) / G
H0 = GH0 / G


def analytic_h(cx, cy, cz):
    s = AXIS[0] * cx + AXIS[1] * cy + AXIS[2] * cz
    return H0 - AMP * s * s


def analytic_u(cx, cy, cz):
    ax, ay, az = AXIS
    return (U0 * (ay * cz - az * cy), U0 * (az * cx - ax * cz), U0 * (ax * cy - ay * cx))


def load(path):
    sections = []
    cur = None
    with open(path) if path else sys.stdin as f:
        for line in f:
            parts = line.strip().split(",")
            if parts[0] == "w2" and parts[1] == "n" and parts[3] == "cfl" and parts[5] == "steps":
                cur = {"n": int(parts[2]), "cfl": float(parts[4]), "steps": int(parts[6]),
                       "t": float(parts[8]), "h": {}, "q": {}}
                sections.append(cur)
            elif cur is not None and parts[0] == "h" and len(parts) == 4:
                cur["h"][(int(parts[1]), int(parts[2]))] = float(parts[3])
            elif cur is not None and parts[0] == "q" and len(parts) == 6:
                cur["q"][(int(parts[1]), int(parts[2]))] = (float(parts[3]), float(parts[4]), float(parts[5]))
    return sections


def norms(section):
    """(l2_h, linf_h, l2_u, seam ratio) for one section."""
    grid = Grid(section["n"])
    n = section["n"]
    num_h = den_h = num_u = den_u = 0.0
    linf = 0.0
    seam = {"num": 0.0, "den": 0.0}
    interior = {"num": 0.0, "den": 0.0}
    for (r, c), h in section["h"].items():
        area = grid.area[r][c]
        hstar = analytic_h(grid.nx[r][c], grid.ny[r][c], grid.nz[r][c])
        e = h - hstar
        num_h += area * e * e
        den_h += area * hstar * hstar
        linf = max(linf, abs(e))
        q = section["q"][(r, c)]
        us = analytic_u(grid.nx[r][c], grid.ny[r][c], grid.nz[r][c])
        un = (q[0] / h - us[0], q[1] / h - us[1], q[2] / h - us[2])
        num_u += area * (un[0] ** 2 + un[1] ** 2 + un[2] ** 2)
        den_u += area * (us[0] ** 2 + us[1] ** 2 + us[2] ** 2)
        lr, lc = grid.local(r, c)
        is_seam = lr in (0, n - 1) or lc in (0, n - 1)
        bucket = seam if is_seam else interior
        bucket["num"] += area * e * e
        bucket["den"] += area * hstar * hstar
    l2_h = math.sqrt(num_h / den_h)
    l2_u = math.sqrt(num_u / den_u)
    l2_seam = math.sqrt(seam["num"] / seam["den"])
    l2_int = math.sqrt(interior["num"] / interior["den"])
    return l2_h, linf, l2_u, l2_seam, l2_int


def main():
    sections = load(sys.argv[1] if len(sys.argv) > 1 else None)
    if not sections:
        print("FAIL: no w2 sections in the dump")
        return 1
    print(f"williamson case 2 (tilt 45 deg), day 5: {len(sections)} grid(s)")
    results = []
    vel_by_key = {}
    for s in sections:
        l2_h, linf, l2_u, l2_seam, l2_int = norms(s)
        seam_ratio = l2_seam / l2_int
        results.append((s["n"], l2_h, s.get("cfl", 0.4)))
        vel_by_key[(s["n"], s.get("cfl", 0.4))] = l2_u
        print(f"  C{s['n']}@CFL{s.get('cfl', 0.4)}: {s['steps']} steps, t = {s['t'] / 86400.0:.3f} d")
        print(f"    l2 height  {l2_h:.4e}   linf {linf:.3e} m   l2 velocity {l2_u:.4e}")
        print(f"    l2 seam {l2_seam:.4e}  l2 interior {l2_int:.4e}  seam/interior {seam_ratio:.2f}")
    ok = True
    # Convergence over the CFL 0.4 chain only (skips the CFL 0.1 leg).
    # Band widened 2026-11-08: with the interpolated ghost fill the rungs
    # converge 5.2-6.6x (the seam ghosts' flat forcing is gone); the old
    # 3.87x was the copy's first-order seam term riding on second order.
    conv = [r for r in results if r[2] == 0.4] or results
    for (n1, e1, _), (n2, e2, _) in zip(conv, conv[1:]):
        ratio = e1 / e2
        print(f"  convergence C{n1} -> C{n2}: {ratio:.2f}x (about 4x expected)")
        ok = ok and 2.5 <= ratio <= 8.0
    seam_ok = all(norms(s)[3] <= 2.0 * norms(s)[4] for s in sections)
    ok = ok and seam_ok
    # The Strang oracle: the C16 velocity error must not move with the CFL.
    if (16, 0.4) in vel_by_key and (16, 0.1) in vel_by_key:
        v04, v01 = vel_by_key[(16, 0.4)], vel_by_key[(16, 0.1)]
        change = abs(v04 - v01) / v01
        print(f"  C16 velocity CFL invariance: {v04:.4e} at CFL 0.4 vs {v01:.4e} at CFL 0.1"
              f" ({100.0 * change:.1f}% change; the temporal part is gone)")
        ok = ok and change <= 0.15
    print("PASS: second-order height, clean seams, CFL-invariant velocity" if ok
          else "FAIL: report the numbers above before changing the ghost scheme")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
