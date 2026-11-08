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
    and bed planes (its own minmod MUSCL, first order beside dry cells)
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
        sh_l = minmod(hb - ha, hc - hb)
        se_l = minmod(eb - ea, ec - eb)
    sh_r = se_r = 0.0
    if hb > H_DRY and hc > H_DRY and hd > H_DRY:
        sh_r = minmod(hc - hb, hd - hc)
        se_r = minmod(ec - eb, ed - ec)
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
    print(f"flux probe: {total_faces} faces checked (aquaplanet and ridged bed, at rest)")
    print(f"  worst mass flux: {worst_mass[1]:.3e} (must be exactly 0) at {worst_mass[0]}")
    print(f"  worst momentum identity residual: {worst_mom[1]:.3e} (limit 1e-9) at {worst_mom[0]}")
    ok = worst_mass[1] == 0.0 and worst_mom[1] <= 1e-9
    print("PASS: fluxes are well-balanced" if ok else "FAIL: flux oracle violated")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
