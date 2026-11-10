#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent binary64 reference for the global-flood corpus-size run.

It shares no code and no method with the Faber package beyond the grid's
definition (equiangular gnomonic cubed sphere, the face table in
src/sphere.fab) and the run constants. Where the package uses the closed-form
spherical-excess primitive for cell areas, a chord-based arc length and
geometric ghost re-projection, this uses triangle excess
(2 atan2(|a.(b x c)|, 1 + a.b + b.c + c.a)), atan2 arc lengths and the
combinatorial counts of a closed cube.

It prints the same quantized lines as src/main.fab; the stdout section of
smoke/src/main.fab is this program's output.

usage: python3 reference/global_reference.py
"""
import math

N = 8
G = 2
R = 6371000.0
GRAV = 9.81
CFL = 0.4
DT_MAX = 60.0
DEPTH = 4000.0

FACES = [
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
    ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
    ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
]


def unit(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / n, v[1] / n, v[2] / n)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def corner(f, ia, ib):
    c, a, b = FACES[f]
    d = math.pi / (2 * N)
    x = math.tan(-math.pi / 4 + ia * d)
    y = math.tan(-math.pi / 4 + ib * d)
    return unit(tuple(c[k] + x * a[k] + y * b[k] for k in range(3)))


def arc(p, q):
    return math.atan2(math.sqrt(dot(cross(p, q), cross(p, q))), dot(p, q))


def tri_excess(a, b, c):
    return 2.0 * math.atan2(abs(dot(a, cross(b, c))), 1.0 + dot(a, b) + dot(b, c) + dot(c, a))


def main():
    total_area = 0.0
    max_inv_ds = 0.0
    for f in range(6):
        for lr in range(N):
            for lc in range(N):
                p00 = corner(f, lc, lr)
                p10 = corner(f, lc + 1, lr)
                p01 = corner(f, lc, lr + 1)
                p11 = corner(f, lc + 1, lr + 1)
                a = R * R * (tri_excess(p00, p10, p11) + tri_excess(p00, p11, p01))
                longest = R * max(arc(p00, p01), arc(p10, p11), arc(p00, p10), arc(p01, p11))
                total_area += a
                max_inv_ds = max(max_inv_ds, longest / a)
    sphere = 4.0 * math.pi * R * R
    mass = total_area * DEPTH
    rate = math.sqrt(GRAV * DEPTH) * max_inv_ds
    cfl_dt = CFL / rate
    p = N + 2 * G
    # A closed cube: each of the 6 faces has 4 sides of N cells, G ghosts
    # deep; every seam face is seen from both of its faces (12 cube edges x N
    # faces x 2 sides).
    edge_ghosts = 6 * 4 * G * N
    seam_faces = 12 * N * 2
    print(f"global-flood,grid,C{N},ghost,{G},rows,{6 * p},cols,{p}")
    print(f"global-flood,area-error-ppb,{math.floor((total_area / sphere - 1.0) * 1e9 + 0.5)}")
    print(f"global-flood,mass-error-ppb,{math.floor((mass / (sphere * DEPTH) - 1.0) * 1e9 + 0.5)}")
    print(f"global-flood,edge-ghosts-ok,{edge_ghosts}")
    print(f"global-flood,seam-faces-ok,{seam_faces}")
    print(f"global-flood,cfl-dt-seconds,{math.floor(cfl_dt)}")
    print(f"global-flood,first-dt-seconds,{math.floor(min(DT_MAX, cfl_dt))}")


if __name__ == "__main__":
    main()
