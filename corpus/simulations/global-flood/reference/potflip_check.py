#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit-7 done-when: the post-flip potential against the analytic bulge.

Reads the potflip package's dump

    faber run corpus/simulations/global-flood/potflip [--device cpu|reference]

(the clock integrated past the end of the 24 h flip, the potential run
once, d printed at sample cells) and checks each sample against the
independent analytic change between the old and new spin bulges:

    d = gamma * -1/2 R^2 [(|om|^2 - (om.n)^2) - (|om_init|^2 -
        (om_init.n)^2)] / g
    om = s_new * omega0   (rate 0 after the flip),
    s_new = Rodrigues(z-hat, flip axis, -theta_full)   (own math.sin/cos),
    om_init = (0, 0, omega0),  gamma = 1 + k2 - h2.

The amplitude is near gamma * 11 km. usage:
python3 reference/potflip_check.py [dump-file]   (stdin by default)
"""
import math
import sys

from flood_reference import G, OMEGA0, R_EARTH, GHOST, Grid, flip_profile

AXIS, POWER, KAPPA = flip_profile()
K2, H2 = 0.3019, 0.6078
GAMMA = 1.0 + K2 - H2


def rodrigues(v, a, ang):
    c, s = math.cos(ang), math.sin(ang)
    cross = (a[1] * v[2] - a[2] * v[1], a[2] * v[0] - a[0] * v[2], a[0] * v[1] - a[1] * v[0])
    dot = a[0] * v[0] + a[1] * v[1] + a[2] * v[2]
    return tuple(v[k] * c + cross[k] * s + a[k] * dot * (1.0 - c) for k in range(3))


def main():
    theta = None
    samples = []
    with open(sys.argv[1]) if len(sys.argv) > 1 else sys.stdin as f:
        for line in f:
            parts = line.strip().split(",")
            if parts[0] == "potflip" and parts[1] == "theta":
                theta = float(parts[2])
                assert float(parts[4]) == 0.0, "rate must be 0 after the flip"
            elif parts[0] == "potflip" and parts[1] == "d":
                samples.append((int(parts[2]), int(parts[3]), float(parts[4])))
    assert theta is not None and samples, "no potflip dump"
    s_new = rodrigues((0.0, 0.0, 1.0), AXIS, -theta)
    c2 = GAMMA * (-0.5 * R_EARTH * R_EARTH) / G
    om2 = OMEGA0 * OMEGA0
    g16 = Grid(16)
    worst = 0.0
    for r, c, d_probe in samples:
        n = (g16.nx[r][c], g16.ny[r][c], g16.nz[r][c])
        od = OMEGA0 * (s_new[0] * n[0] + s_new[1] * n[1] + s_new[2] * n[2])
        idd = OMEGA0 * n[2]
        d_exact = c2 * (om2 - od * od - (om2 - idd * idd))
        rel = abs(d_probe - d_exact) / abs(d_exact)
        worst = max(worst, rel)
        print(f"  ({r},{c}): probe {d_probe:+.3f}  analytic {d_exact:+.3f}  rel {rel:.2e}")
    amp = GAMMA * 0.5 * R_EARTH * R_EARTH * OMEGA0 * OMEGA0 / G
    print(f"theta_full {theta:.6f} rad; bulge amplitude scale gamma*11km = {amp:.0f} m")
    ok = worst <= 1e-9
    print("PASS: the post-flip potential matches gamma times the analytic bulge change" if ok
          else "FAIL: post-flip potential mismatch")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
