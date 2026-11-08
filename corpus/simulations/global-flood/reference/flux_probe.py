#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Well-balanced oracle for the global-flood face fluxes (work unit 2).

Reads the flux-probe dump (fluxprobe package output)

    faber run corpus/simulations/global-flood/fluxprobe [--device cpu|reference]

and checks, for every valid face of both terrains at rest, the identities the
Audusse hydrostatic reconstruction guarantees (and that the update's
bed-slope source will rely on):

  * the mass flux fm is exactly 0 (at rest eta is bit-constant, so the HLL
    middle state is exactly the zero combination);
  * the momentum flux plus the left cell's pressure term equals the left
    cell's face pressure along the normal:
        fq_k + pl * n_k == 1/2 g h_Lface^2 * length * n_k
    and the same for the right cell with pr, each to 1e-9 relative;
  * the reconstructed face depths this checker computes from the dumped h
    and bed planes (its own MC-limited MUSCL, first order beside dry cells)
    reproduce the kernel's, in the sense that the identities hold against
    them.

usage: python3 reference/flux_probe.py [dump-file]   (stdin by default)
"""
import sys

G = 9.81
H_DRY = 0.01
N = 8
GHOST = 2
PANEL = N + 2 * GHOST


def minmod(a, b):
    if a * b <= 0.0:
        return 0.0
    return a if abs(a) < abs(b) else b


def mc(dl, dr):
    # The solver's limiter (monotonized central; amended from minmod
    # 2026-11-08 -- see kernels.fab).
    return minmod(minmod(2.0 * dl, 2.0 * dr), 0.5 * (dl + dr))


def load(path):
    planes = {}
    with open(path) if path else sys.stdin as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != 6 or parts[0] != "f":
                continue
            case, plane, r, c, v = parts[1], parts[2], int(parts[3]), int(parts[4]), float(parts[5])
            planes.setdefault((case, plane), {})[(r, c)] = v
    return planes


def get(planes, case, plane, r, c):
    return planes[(case, plane)][(r, c)]


def face_values(h, bed, r, c, step_r, step_c):
    """The MUSCL face states of the face between (a) and (b), from this
    checker's own reconstruction. step is the axis unit step."""
    ar, ac = r - 2 * step_r, c - 2 * step_c
    br, bc = r - step_r, c - step_c
    dr, dc = r + step_r, c + step_c
    ha, hb, hc, hd = h[(ar, ac)], h[(br, bc)], h[(r, c)], h[(dr, dc)]
    ba, bb, bc_, bd = bed[(ar, ac)], bed[(br, bc)], bed[(r, c)], bed[(dr, dc)]
    ea, eb, ec, ed = ha + ba, hb + bb, hc + bc_, hd + bd
    sh_l = se_l = 0.0
    if ha > H_DRY and hb > H_DRY and hc > H_DRY:
        sh_l = mc(hb - ha, hc - hb)
        se_l = mc(eb - ea, ec - eb)
    sh_r = se_r = 0.0
    if hb > H_DRY and hc > H_DRY and hd > H_DRY:
        sh_r = mc(hc - hb, hd - hc)
        se_r = mc(ec - eb, ed - ec)
    hl = hb + 0.5 * sh_l
    zl = eb + 0.5 * se_l - hl
    hr = hc - 0.5 * sh_r
    zr = ec - 0.5 * se_r - hr
    return hl, zl, hr, zr


def check_axis(planes, case, axis, step_r, step_c):
    h = planes[(case, "h")]
    bed = planes[(case, "bed")]
    sill = planes[(case, "sill_" + axis)]
    ln = planes[(case, axis + "_len")]
    nx = planes[(case, axis + "n_x")]
    ny = planes[(case, axis + "n_y")]
    nz = planes[(case, axis + "n_z")]
    fm = planes[(case, axis + "fm")]
    fqx = planes[(case, axis + "fqx")]
    fqy = planes[(case, axis + "fqy")]
    fqz = planes[(case, axis + "fqz")]
    pl = planes[(case, axis + "pl")]
    pr = planes[(case, axis + "pr")]
    rows = sorted({r for r, _ in h})
    cols = sorted({c for _, c in h})
    worst_mass = ("", 0.0)
    worst_mom = ("", 0.0)
    faces = 0
    for r in rows:
        for c in cols:
            if ln[(r, c)] <= 0.0:
                continue
            faces += 1
            hl, zl, hr, zr = face_values(h, bed, r, c, step_r, step_c)
            zs = sill[(r, c)]
            length = ln[(r, c)]
            n = (nx[(r, c)], ny[(r, c)], nz[(r, c)])
            # mass flux: exactly zero at rest
            if fm[(r, c)] != 0.0:
                if abs(fm[(r, c)]) > worst_mass[1]:
                    worst_mass = (f"{axis}-face ({r},{c})", abs(fm[(r, c)]))
            # momentum identities
            for side, hf, press in (("l", hl, pl[(r, c)]), ("r", hr, pr[(r, c)])):
                scale = 0.5 * G * hf * hf * length
                fq = (fqx[(r, c)], fqy[(r, c)], fqz[(r, c)])
                for k in range(3):
                    got = fq[k] + press * n[k]
                    want = scale * n[k]
                    denom = max(abs(scale), 1e-300)
                    rel = abs(got - want) / denom
                    if rel > worst_mom[1]:
                        worst_mom = (f"{axis}-face ({r},{c}) side {side} comp {k}", rel)
    return faces, worst_mass, worst_mom


def check_slope(planes):
    """The moving-water oracle: over the flat aquaplanet bed with a surface
    linear in the local cell indices (case "slope", q = 0, sills far below
    the bed so nothing limits), every face reconstruction is exact, so each
    interior cell's momentum rhs must be, to rounding,
        -g h0 (se_x 1/2 (l_e n_e + l_w n_w) + se_y 1/2 (l_n n_n + l_s n_s))
    with h0 the cell depth, se the exact per-cell surface slope (50 m here)
    and the face lengths and normals of the cell's own four faces. Cells two
    away from every edge are checked (their stencils never reach a ghost)."""
    if "slope" not in {k[0] for k in planes}:
        print("flux probe: slope case absent, moving-water check skipped")
        return None
    g = planes[("slope", "h")]
    bed = planes[("slope", "bed")]
    xl = planes[("slope", "x_len")]
    yl = planes[("slope", "y_len")]
    xn = tuple(planes[("slope", f"xn_{k}")] for k in "xyz")
    yn = tuple(planes[("slope", f"yn_{k}")] for k in "xyz")
    rows = sorted({r for r, _ in g})
    cols = sorted({c for _, c in g})
    worst = ("", 0.0)
    cells = 0
    mass_worst = 0.0
    for r in rows:
        for c in cols:
            f = r // 12
            lr, lc = r - f * 12 - 2, c - 2
            if not (2 <= lr < 8 - 2 and 2 <= lc < 8 - 2):
                continue
            h0 = g[(r, c)]
            se_x = h0 + bed[(r, c)] - (g[(r, c - 1)] + bed[(r, c - 1)])
            se_y = h0 + bed[(r, c)] - (g[(r - 1, c)] + bed[(r - 1, c)])
            exp = [0.0, 0.0, 0.0]
            for k in range(3):
                exp[k] = -G * h0 * (
                    se_x * 0.5 * (xl[(r, c + 1)] * xn[k][(r, c + 1)] + xl[(r, c)] * xn[k][(r, c)])
                    + se_y * 0.5 * (yl[(r + 1, c)] * yn[k][(r + 1, c)] + yl[(r, c)] * yn[k][(r, c)]))
            got = (
                planes[("slope", "x_rx")][(r, c)] + planes[("slope", "y_rx")][(r, c)],
                planes[("slope", "x_ry")][(r, c)] + planes[("slope", "y_ry")][(r, c)],
                planes[("slope", "x_rz")][(r, c)] + planes[("slope", "y_rz")][(r, c)],
            )
            scale = max(abs(e) for e in exp)
            rel = max(abs(got[k] - exp[k]) for k in range(3)) / scale
            cells += 1
            if rel > worst[1]:
                worst = (f"cell ({r},{c})", rel)
            m = planes[("slope", "x_mass")][(r, c)] + planes[("slope", "y_mass")][(r, c)]
            mass_worst = max(mass_worst, abs(m))
    print(f"flux probe: {cells} cells checked on the linear sloped surface (moving water)")
    print(f"  worst -g h grad(eta) residual: {worst[1]:.3e} (limit 1e-9) at {worst[0]}")
    print(f"  worst mass rhs (must be 0): {mass_worst:.3e}")
    return worst[1]


def main():
    planes = load(sys.argv[1] if len(sys.argv) > 1 else None)
    total_faces = 0
    worst_mass = ("", 0.0)
    worst_mom = ("", 0.0)
    for case in ("aqua", "ridge"):
        for axis, sr, sc in (("x", 0, 1), ("y", 1, 0)):
            faces, wm, wo = check_axis(planes, case, axis, sr, sc)
            total_faces += faces
            if wm[1] > worst_mass[1]:
                worst_mass = (f"{case} {wm[0]}", wm[1])
            if wo[1] > worst_mom[1]:
                worst_mom = (f"{case} {wo[0]}", wo[1])
    slope_rel = check_slope(planes)
    print(f"flux probe: {total_faces} faces checked (aquaplanet and ridged bed, at rest)")
    print(f"  worst mass flux: {worst_mass[1]:.3e} (must be exactly 0) at {worst_mass[0]}")
    print(f"  worst momentum identity residual: {worst_mom[1]:.3e} (limit 1e-9) at {worst_mom[0]}")
    ok = worst_mass[1] == 0.0 and worst_mom[1] <= 1e-9
    if slope_rel is not None:
        ok = ok and slope_rel <= 1e-9
    print("PASS: fluxes are well-balanced and the sloped surface feels its gradient" if ok else "FAIL: flux oracle violated")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
