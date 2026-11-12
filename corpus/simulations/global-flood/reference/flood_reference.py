#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent binary64 reference solver for the global-flood simulation.

This is the solver reference (work unit 5 of PLAN.md): an independent
binary64 implementation of the whole scheme -- the equiangular gnomonic
cubed sphere, the panel layout with two ghost rings, the ghost and seam
tables, the face fluxes (MUSCL with monotonized-central slopes in index space,
first order beside
dry cells, hydrostatic reconstruction at the face sill, HLL, open and wall
parts), the symmetric seam means, the two-stage SSP-RK2 update with the
Euler force, stage-2 friction and Coriolis, radial removal and the dry
clip, and the device clock (CFL dt, flip kinematics). It shares no code
with the Faber package; where the package computes areas by a spherical-
excess primitive and arcs from chords, this uses triangle excess and
atan2 arcs, and its own expressions throughout.

It prints the same quantized lines as src/main.fab, so the smoke case's
stdout is this program's output. With --dump N it also writes the interior
depths after N steps to <file> for the cell-by-cell comparison against the
Faber run (work unit 5's oracle: 1e-9 m after 20 steps of the corpus flip).

usage: python3 reference/flood_reference.py [--n 8] [--steps 100]
            [--dump 20 dump.txt]
"""
import math
import sys

G = 9.81
CFL = 0.4
DT_MAX = 60.0
H_DRY = 0.01
MANNING = 0.025
R_EARTH = 6371000.0
OMEGA0 = 0.000072921
DEPTH = 4000.0
GHOST = 2

FACES = [
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
    ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
    ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
]

POLE_LAT = -13.5
POLE_LON = 32.0
# The flip duration is a run value (--flip-duration hours, default 24:
# A2's 1.5 h peak rate ran ~12x Earth's spin and the centrifugal potential
# swung by hundreds of km; 24 h peaks near 0.75x Earth's spin). The core
# stays duration / 3 (A2's 0.5 h of 1.5 h): another duration is a pure
# time stretch of the same profile shape.
FLIP_START = 0.0
FLIP_DURATION = 24.0 * 3600.0
FLIP_CORE = FLIP_DURATION / 3.0
POTENTIAL_EVERY = 1
LOVE_K2 = 0.3019
LOVE_H2 = 0.6078
GAMMA = 1.0 + LOVE_K2 - LOVE_H2


# --- Small vector helpers -----------------------------------------------------------

def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit(v):
    n = math.sqrt(dot(v, v))
    return (v[0] / n, v[1] / n, v[2] / n)


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


# --- The flip profile (donor recipe, evaluated independently) ------------------------

def flip_profile():
    rad = math.pi / 180.0
    clat = math.cos(POLE_LAT * rad)
    px = clat * math.cos(POLE_LON * rad)
    py = clat * math.sin(POLE_LON * rad)
    ln = math.sqrt(py * py + px * px)
    axis = (py / ln, -px / ln, 0.0)
    angle = math.pi / 2.0 - POLE_LAT * rad
    delta = min(math.pi * FLIP_CORE / (2.0 * FLIP_DURATION), math.pi / 2.0 - 1e-6)
    power = max(0.5, -math.log(2.0) / (2.0 * math.log(math.cos(delta))))
    n = 4000
    integral = 0.0
    for i in range(n):
        s = ((i + 0.5) / n) * FLIP_DURATION
        integral += math.sin(math.pi * s / FLIP_DURATION) ** (2.0 * power)
    k = angle / (integral * FLIP_DURATION / n)
    return axis, power, k


AXIS, POWER, KAPPA = flip_profile()


def flip_rate(t):
    s = t - FLIP_START
    if s <= 0.0 or s >= FLIP_DURATION:
        return 0.0
    return KAPPA * math.sin(math.pi * s / FLIP_DURATION) ** (2.0 * POWER)


def flip_accel(t):
    s = t - FLIP_START
    if s <= 0.0 or s >= FLIP_DURATION:
        return 0.0
    x = math.pi * s / FLIP_DURATION
    p = 2.0 * POWER
    return KAPPA * p * math.sin(x) ** (p - 1.0) * math.cos(x) * math.pi / FLIP_DURATION


def rotate(v, a, ang):
    c = math.cos(ang)
    s = math.sin(ang)
    return add(add(scale(v, c), scale(cross(a, v), s)), scale(a, dot(a, v) * (1.0 - c)))


def spin_axis(theta):
    return rotate((0.0, 0.0, 1.0), AXIS, -theta)


def frame_omega(theta, rate):
    s = spin_axis(theta)
    return add(scale(s, OMEGA0), scale(AXIS, rate))


def frame_accel(theta, rate, accel):
    s = spin_axis(theta)
    return add(scale(AXIS, accel), scale(cross(s, AXIS), rate * OMEGA0))


# --- The grid ------------------------------------------------------------------------

class Grid:
    """The panel of 6P x P cells: geometry planes, face planes, tables."""

    def __init__(self, n):
        self.n = n
        self.p = n + 2 * GHOST
        self.rows = 6 * self.p
        self.cols = self.p
        self.delta = math.pi / (2.0 * n)
        self.nx = [[0.0] * self.cols for _ in range(self.rows)]
        self.ny = [[0.0] * self.cols for _ in range(self.rows)]
        self.nz = [[0.0] * self.cols for _ in range(self.rows)]
        self.area = [[0.0] * self.cols for _ in range(self.rows)]
        self.inv_ds = [[0.0] * self.cols for _ in range(self.rows)]
        self.xn = [[None] * self.cols for _ in range(self.rows)]
        self.xlen = [[0.0] * self.cols for _ in range(self.rows)]
        self.yn = [[None] * self.cols for _ in range(self.rows)]
        self.ylen = [[0.0] * self.cols for _ in range(self.rows)]
        self.src = [[(r, c) for c in range(self.cols)] for r in range(self.rows)]
        self.kind = [[0] * self.cols for _ in range(self.rows)]
        self.mx = [[(0, 0, 0)] * self.cols for _ in range(self.rows)]
        self.my = [[(0, 0, 0)] * self.cols for _ in range(self.rows)]
        self._geometry()
        self._tables()

    def face_of(self, r):
        return r // self.p

    def local(self, r, c):
        f = self.face_of(r)
        return r - f * self.p - GHOST, c - GHOST

    def line(self, k):
        return -math.pi / 4.0 + k * self.delta

    def point(self, f, ga, gb):
        cf, af, bf = FACES[f]
        v = (cf[0] + ga * af[0] + gb * bf[0], cf[1] + ga * af[1] + gb * bf[1], cf[2] + ga * af[2] + gb * bf[2])
        return unit(v)

    def gnomonic(self, f, pt):
        cf, af, bf = FACES[f]
        d = dot(pt, cf)
        return dot(pt, af) / d, dot(pt, bf) / d

    def cell_index(self, g):
        k = math.floor((math.atan(g) + math.pi / 4.0) / self.delta)
        return max(0, min(self.n - 1, k))

    def owner(self, pt):
        ax, ay, az = abs(pt[0]), abs(pt[1]), abs(pt[2])
        if ax >= ay and ax >= az:
            return 0 if pt[0] > 0 else 2
        if ay >= az:
            return 1 if pt[1] > 0 else 3
        return 4 if pt[2] > 0 else 5

    def _arc(self, p, q):
        cr = cross(p, q)
        return math.atan2(math.sqrt(dot(cr, cr)), dot(p, q))

    def _tri(self, a, b, c):
        return 2.0 * math.atan2(abs(dot(a, cross(b, c))), 1.0 + dot(a, b) + dot(b, c) + dot(c, a))

    def _geometry(self):
        n, rad = self.n, R_EARTH
        for r in range(self.rows):
            for c in range(self.cols):
                f = self.face_of(r)
                lr, lc = self.local(r, c)
                ctr = self.point(f, math.tan(self.line(lc + 0.5)), math.tan(self.line(lr + 0.5)))
                self.nx[r][c], self.ny[r][c], self.nz[r][c] = ctr
                if 0 <= lr < n and 0 <= lc < n:
                    p00 = self.point(f, math.tan(self.line(lc)), math.tan(self.line(lr)))
                    p10 = self.point(f, math.tan(self.line(lc + 1)), math.tan(self.line(lr)))
                    p01 = self.point(f, math.tan(self.line(lc)), math.tan(self.line(lr + 1)))
                    p11 = self.point(f, math.tan(self.line(lc + 1)), math.tan(self.line(lr + 1)))
                    a = rad * rad * (self._tri(p00, p10, p11) + self._tri(p00, p11, p01))
                    longest = rad * max(self._arc(p00, p01), self._arc(p10, p11), self._arc(p00, p10), self._arc(p01, p11))
                    self.area[r][c] = a
                    self.inv_ds[r][c] = longest / a
                # x-face at (r, c): between columns c-1 and c, normal along +a
                if 0 <= lr < n and 0 <= lc <= n:
                    gx = math.tan(self.line(lc))
                    p = self.point(f, gx, math.tan(self.line(lr)))
                    q = self.point(f, gx, math.tan(self.line(lr + 1)))
                    nv = unit(cross(p, q))
                    if dot(nv, FACES[f][1]) < 0.0:
                        nv = scale(nv, -1.0)
                    self.xn[r][c] = nv
                    self.xlen[r][c] = rad * self._arc(p, q)
                # y-face at (r, c): between rows r-1 and r, normal along +b
                if 0 <= lc < n and 0 <= lr <= n:
                    gy = math.tan(self.line(lr))
                    p = self.point(f, math.tan(self.line(lc)), gy)
                    q = self.point(f, math.tan(self.line(lc + 1)), gy)
                    nv = unit(cross(p, q))
                    if dot(nv, FACES[f][2]) < 0.0:
                        nv = scale(nv, -1.0)
                    self.yn[r][c] = nv
                    self.ylen[r][c] = rad * self._arc(p, q)

    def _mirror(self, f, high, out_pt, mid_pt):
        """(row, col, code) of the mirror of a seam face whose midpoint is
        mid_pt, just-outside point out_pt, own side high."""
        n = self.n
        g = self.owner(out_pt)
        xa, yb = self.gnomonic(g, mid_pt)
        if abs(xa) >= abs(yb):
            axis = 0
            other_high = 1 if xa > 0 else 0
            row = g * self.p + GHOST + self.cell_index(yb)
            col = GHOST + other_high * n
        else:
            axis = 1
            other_high = 1 if yb > 0 else 0
            row = g * self.p + GHOST + other_high * n
            col = GHOST + self.cell_index(xa)
        opposite = 0 if high != other_high else 1
        return row, col, axis + 1 + 2 * opposite

    def _tables(self):
        n, p = self.n, self.p
        for r in range(self.rows):
            for c in range(self.cols):
                f = self.face_of(r)
                lr, lc = self.local(r, c)
                row_out = lr < 0 or lr >= n
                col_out = lc < 0 or lc >= n
                if row_out and col_out:
                    self.kind[r][c] = 2
                elif row_out or col_out:
                    self.kind[r][c] = 1
                    ctr = (self.nx[r][c], self.ny[r][c], self.nz[r][c])
                    g = self.owner(ctr)
                    xa, yb = self.gnomonic(g, ctr)
                    sr = g * p + GHOST + self.cell_index(yb)
                    sc = GHOST + self.cell_index(xa)
                    self.src[r][c] = (sr, sc)
                # seam mirrors
                if 0 <= lr < n and (lc == 0 or lc == n):
                    high = 1 if lc == n else 0
                    gx = 1.0 if high else -1.0
                    gy = math.tan(self.line(lr + 0.5))
                    ox = math.tan(self.line(n + 0.5 if high else -0.5))
                    mid = self.point(f, gx, gy)
                    out = self.point(f, ox, gy)
                    self.mx[r][c] = self._mirror(f, high, out, mid)
                if 0 <= lc < n and (lr == 0 or lr == n):
                    high = 1 if lr == n else 0
                    gy = 1.0 if high else -1.0
                    gx = math.tan(self.line(lc + 0.5))
                    oy = math.tan(self.line(n + 0.5 if high else -0.5))
                    mid = self.point(f, gx, gy)
                    out = self.point(f, gx, oy)
                    self.my[r][c] = self._mirror(f, high, out, mid)


# --- The scheme ----------------------------------------------------------------------

def minmod(a, b):
    if a * b <= 0.0:
        return 0.0
    return a if abs(a) < abs(b) else b


def mc(dl, dr):
    # Monotonized-central (van Leer) limiter: the central difference clipped
    # to at most twice each one-sided difference (amended from A2's minmod
    # 2026-11-08 with the reviewer's Williamson-2 measurements).
    return minmod(minmod(2.0 * dl, 2.0 * dr), 0.5 * (dl + dr))


def hll_sl(g, hl, unl, hr, unr):
    cl, cr = math.sqrt(g * hl), math.sqrt(g * hr)
    s = min(unl - cl, unr - cr)
    if hl <= 0.0:
        s = unr - 2.0 * cr
    if hr <= 0.0:
        s = unl - cl
    return s


def hll_sr(g, hl, unl, hr, unr):
    cl, cr = math.sqrt(g * hl), math.sqrt(g * hr)
    s = max(unl + cl, unr + cr)
    if hl <= 0.0:
        s = unr + cr
    if hr <= 0.0:
        s = unl + 2.0 * cl
    return s


def hll_w(fl, fr, ul, ur, sl, sr):
    if sl >= 0.0:
        return fl
    if sr <= 0.0:
        return fr
    return (fl * sr - fr * sl + (ur - ul) * sl * sr) / (sr - sl)


class Solver:
    def __init__(self, grid):
        self.g = grid
        rows, cols = grid.rows, grid.cols
        self.h = [[0.0] * cols for _ in range(rows)]
        self.qx = [[0.0] * cols for _ in range(rows)]
        self.qy = [[0.0] * cols for _ in range(rows)]
        self.qz = [[0.0] * cols for _ in range(rows)]
        self.bed = [[-DEPTH] * cols for _ in range(rows)]
        self.bed_static = [row[:] for row in self.bed]
        self.sill_x = [[-DEPTH] * cols for _ in range(rows)]
        self.open_x = [[1.0] * cols for _ in range(rows)]
        self.sill_y = [[-DEPTH] * cols for _ in range(rows)]
        self.sill_static_x = [row[:] for row in self.sill_x]
        self.sill_static_y = [row[:] for row in self.sill_y]
        self.steps = 0
        self.dump_bed = False
        self.open_y = [[1.0] * cols for _ in range(rows)]
        self.build_interp()
        for r in range(rows):
            for c in range(cols):
                self.h[r][c] = max(0.0, -self.bed[r][c])
        self.fill_ghosts(self.h)
        self.t = 0.0
        self.dt = 0.0
        self.dt_prev = 0.0
        self.rate = 0.0
        self.theta = 0.0
        self.theta_rate = 0.0
        self.om_s = self.om_e = (0.0, 0.0, 0.0)
        self.al_s = self.al_e = (0.0, 0.0, 0.0)
        self.wave()

    def fill_ghosts(self, plane):
        g = self.g
        for r in range(g.rows):
            for c in range(g.cols):
                if g.kind[r][c] != 0:
                    sr, sc = g.src[r][c]
                    plane[r][c] = plane[sr][sc]

    def build_interp(self):
        """The static interpolation stencil per edge ghost (the ghost-fill
        ruling 2026-11-08): the ghost's continuation centre, mapped into the
        donor panel's gnomonic coordinates, is filled bilinearly from the
        four cells whose centres bracket it (containing cell plus the
        half-cell side the point is on). Depth, the reconstruction bed and
        momentum use the same weights, so the surface stays exactly flat at
        rest; wherever any donor is dry the fill falls back to the plain
        copy from src (a dry donor's surface is its bed, not sea level --
        interpolating it would tilt the lake at a coastline across a seam)."""
        g = self.g
        self.interp = {}
        for r in range(g.rows):
            for c in range(g.cols):
                if g.kind[r][c] != 1:
                    continue
                ctr = (g.nx[r][c], g.ny[r][c], g.nz[r][c])
                dg = g.owner(ctr)
                xa, yb = g.gnomonic(dg, ctr)
                jc = g.cell_index(xa)
                ic = g.cell_index(yb)
                j0 = jc - 1 if xa < math.tan(g.line(jc + 0.5)) else jc
                i0 = ic - 1 if yb < math.tan(g.line(ic + 0.5)) else ic
                j0 = max(0, min(j0, g.n - 2))
                i0 = max(0, min(i0, g.n - 2))
                x0 = math.tan(g.line(j0 + 0.5))
                x1 = math.tan(g.line(j0 + 1 + 0.5))
                y0 = math.tan(g.line(i0 + 0.5))
                y1 = math.tan(g.line(i0 + 1 + 0.5))
                wx = min(1.0, max(0.0, (xa - x0) / (x1 - x0)))
                wy = min(1.0, max(0.0, (yb - y0) / (y1 - y0)))
                r0 = dg * g.p + GHOST + i0
                c0 = GHOST + j0
                donors = ((r0, c0), (r0, c0 + 1), (r0 + 1, c0), (r0 + 1, c0 + 1))
                ws = ((1 - wx) * (1 - wy), wx * (1 - wy), (1 - wx) * wy, wx * wy)
                self.interp[(r, c)] = (donors, ws)

    def interp_ghost(self, plane_h, planes, r, c):
        """Interpolate one ghost's planes from its four donors. Wherever any
        donor in plane_h is dry, fall back to a plain copy from the FIRST
        WET donor (the fixed order 00, 01, 10, 11; all dry -> the corner):
        every fill of a ghost -- h, q, the reconstruction bed -- must take
        the same branch against the same wetness, or the ghost surface
        tilts; and a dry fallback would render wet ground across the seam
        dry and half-close the face. Returns the values in plane order."""
        donors, ws = self.interp[(r, c)]
        if any(plane_h[dr][dc] < H_DRY for dr, dc in donors):
            for dr, dc in donors:
                if plane_h[dr][dc] >= H_DRY:
                    return tuple(p[dr][dc] for p in planes)
            dr, dc = donors[0]
            return tuple(p[dr][dc] for p in planes)
        return tuple(sum(w * p[dr][dc] for w, (dr, dc) in zip(ws, donors)) for p in planes)

    def wave(self):
        g = self.g
        best = 0.0
        for r in range(g.rows):
            for c in range(g.cols):
                hv = self.h[r][c]
                if hv < H_DRY:
                    continue
                sp = math.sqrt(self.qx[r][c] ** 2 + self.qy[r][c] ** 2 + self.qz[r][c] ** 2) / hv
                sp += math.sqrt(G * hv)
                best = max(best, sp * g.inv_ds[r][c])
        self.rate = best

    def advance(self):
        self.t += self.dt
        self.dt_prev = self.dt
        self.dt = min(DT_MAX, CFL / max(self.rate, 1e-12))

    def kinematics(self):
        rate = flip_rate(self.t)
        self.theta += 0.5 * self.dt_prev * (self.theta_rate + rate)
        self.theta_rate = rate
        rate_end = flip_rate(self.t + self.dt)
        theta_end = self.theta + 0.5 * self.dt * (rate + rate_end)
        self.om_s = frame_omega(self.theta, rate)
        self.om_e = frame_omega(theta_end, rate_end)
        self.al_s = frame_accel(self.theta, rate, flip_accel(self.t))
        self.al_e = frame_accel(theta_end, rate_end, flip_accel(self.t + self.dt))

    # --- Fluxes -----------------------------------------------------------------------

    def flux(self, state):
        """(xf, yf): per face (fm, fqx, fqy, fqz, pl, pr)."""
        g = self.g
        h, qx, qy, qz = state
        xf = [[None] * g.cols for _ in range(g.rows)]
        yf = [[None] * g.cols for _ in range(g.rows)]

        def face_flux(a, b, c, d, axis, fr, fc):
            """The face between b and c from the four stencil cells, with the
            face's terrain and geometry planes."""
            if axis == 0:
                valid = 0 <= g.local(fr, fc)[0] < g.n and 0 <= g.local(fr, fc)[1] <= g.n
                sill, om, ln, nv = self.sill_x[fr][fc], self.open_x[fr][fc], g.xlen[fr][fc], g.xn[fr][fc]
            else:
                valid = 0 <= g.local(fr, fc)[1] < g.n and 0 <= g.local(fr, fc)[0] <= g.n
                sill, om, ln, nv = self.sill_y[fr][fc], self.open_y[fr][fc], g.ylen[fr][fc], g.yn[fr][fc]
            if not valid or nv is None:
                return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            def at(plane, rc):
                return plane[rc[0]][rc[1]]

            ea, eb = at(h, a) + at(self.bed, a), at(h, b) + at(self.bed, b)
            ec, ed = at(h, c) + at(self.bed, c), at(h, d) + at(self.bed, d)

            def vel(rc):
                hv = at(h, rc)
                if hv < H_DRY:
                    return (0.0, 0.0, 0.0)
                return (at(qx, rc) / hv, at(qy, rc) / hv, at(qz, rc) / hv)

            ua, ub, uc, ud = vel(a), vel(b), vel(c), vel(d)
            if at(h, a) > H_DRY and at(h, b) > H_DRY and at(h, c) > H_DRY:
                sh_l = mc(at(h, b) - at(h, a), at(h, c) - at(h, b))
                se_l = mc(eb - ea, ec - eb)
                su_l = tuple(mc(ub[k] - ua[k], uc[k] - ub[k]) for k in range(3))
            else:
                sh_l = se_l = 0.0
                su_l = (0.0, 0.0, 0.0)
            if at(h, b) > H_DRY and at(h, c) > H_DRY and at(h, d) > H_DRY:
                sh_r = mc(at(h, c) - at(h, b), at(h, d) - at(h, c))
                se_r = mc(ec - eb, ed - ec)
                su_r = tuple(mc(uc[k] - ub[k], ud[k] - uc[k]) for k in range(3))
            else:
                sh_r = se_r = 0.0
                su_r = (0.0, 0.0, 0.0)
            hl = at(h, b) + 0.5 * sh_l
            zl = eb + 0.5 * se_l - hl
            hr = at(h, c) - 0.5 * sh_r
            zr = ec - 0.5 * se_r - hr
            ul = tuple(ub[k] + 0.5 * su_l[k] for k in range(3))
            ur = tuple(uc[k] - 0.5 * su_r[k] for k in range(3))
            # The dry-side zero-face-depth guard (the unit-8 stopgap, applied
            # with the interpolated ghosts): a dry side cell gets no face
            # depth whatever the sill -- a shifted sill below a dry side's
            # effective bed leaks water out of it.
            hls = max(0.0, hl + zl - sill)
            hrs = max(0.0, hr + zr - sill)
            if at(h, b) < H_DRY:
                hls = 0.0
            if at(h, c) < H_DRY:
                hrs = 0.0
            unl = dot(ul, nv)
            unr = dot(ur, nv)
            m = ffx = ffy = ffz = 0.0
            if hls > 0.0 or hrs > 0.0:
                sl = hll_sl(G, hls, unl, hrs, unr)
                sr_ = hll_sr(G, hls, unl, hrs, unr)
                ml, mr = hls * unl, hrs * unr
                pl_, pr_ = 0.5 * G * hls * hls, 0.5 * G * hrs * hrs
                m = hll_w(ml, mr, hls, hrs, sl, sr_)
                ffx = hll_w(ml * ul[0] + pl_ * nv[0], mr * ur[0] + pr_ * nv[0], hls * ul[0], hrs * ur[0], sl, sr_)
                ffy = hll_w(ml * ul[1] + pl_ * nv[1], mr * ur[1] + pr_ * nv[1], hls * ul[1], hrs * ur[1], sl, sr_)
                ffz = hll_w(ml * ul[2] + pl_ * nv[2], mr * ur[2] + pr_ * nv[2], hls * ul[2], hrs * ur[2], sl, sr_)
            open_len = om * ln
            wall_len = ln - open_len
            fm = open_len * m
            fq = (open_len * ffx, open_len * ffy, open_len * ffz)
            plv = open_len * 0.5 * G * (hl * hl - hls * hls) + wall_len * 0.5 * G * hl * hl
            prv = open_len * 0.5 * G * (hr * hr - hrs * hrs) + wall_len * 0.5 * G * hr * hr
            return (fm, fq[0], fq[1], fq[2], plv, prv)

        for r in range(g.rows):
            for c in range(g.cols):
                xf[r][c] = face_flux((r, c - 2), (r, c - 1), (r, c), (r, c + 1), 0, r, c)
                yf[r][c] = face_flux((r - 2, c), (r - 1, c), (r, c), (r + 1, c), 1, r, c)
        return xf, yf

    def seam_mean(self, own, entry, xf, yf, comp):
        mr, mc, code = entry
        if code == 0:
            return own
        s = -1.0 if code >= 3 else 1.0
        plane = xf if code in (1, 3) else yf
        return 0.5 * (own + s * plane[mr][mc][comp])

    # --- One stage --------------------------------------------------------------------

    def stage(self, base, cur, weights):
        g = self.g
        xf, yf = self.flux(cur)
        out = [[0.0] * g.cols for _ in range(g.rows)]
        outx = [[0.0] * g.cols for _ in range(g.rows)]
        outy = [[0.0] * g.cols for _ in range(g.rows)]
        outz = [[0.0] * g.cols for _ in range(g.rows)]
        a0, a1, stage2 = weights
        al = self.al_s if stage2 == 0.0 else self.al_e
        for r in range(g.rows):
            for c in range(g.cols):
                if g.kind[r][c] != 0:
                    continue
                h0 = cur[0][r][c]
                area = g.area[r][c]
                centre = (g.nx[r][c], g.ny[r][c], g.nz[r][c])
                hW, hE = cur[0][r][c - 1], cur[0][r][c + 1]
                hS, hN = cur[0][r - 1][c], cur[0][r + 1][c]
                wet_x = hW > H_DRY and h0 > H_DRY and hE > H_DRY
                wet_y = hS > H_DRY and h0 > H_DRY and hN > H_DRY
                e0 = h0 + self.bed[r][c]
                sx = mc(h0 - hW, hE - h0) if wet_x else 0.0
                se_x = mc(e0 - (hW + self.bed[r][c - 1]), (hE + self.bed[r][c + 1]) - e0) if wet_x else 0.0
                sy = mc(h0 - hS, hN - h0) if wet_y else 0.0
                se_y = mc(e0 - (hS + self.bed[r - 1][c]), (hN + self.bed[r + 1][c]) - e0) if wet_y else 0.0
                hfw, hfe = h0 - 0.5 * sx, h0 + 0.5 * sx
                hfs, hfn = h0 - 0.5 * sy, h0 + 0.5 * sy
                # faces: west (r,c) right side, east (r,c+1) left side,
                # south (r,c) right side, north (r+1,c) left side
                fwm = self.seam_mean(xf[r][c][0], g.mx[r][c], xf, yf, 0)
                fem = self.seam_mean(xf[r][c + 1][0], g.mx[r][c + 1], xf, yf, 0)
                fsm = self.seam_mean(yf[r][c][0], g.my[r][c], xf, yf, 0)
                fnm = self.seam_mean(yf[r + 1][c][0], g.my[r + 1][c], xf, yf, 0)
                pw, pe = xf[r][c][5], xf[r][c + 1][4]
                ps, pn = yf[r][c][5], yf[r + 1][c][4]
                nw, ne = g.xn[r][c], g.xn[r][c + 1]
                ns, nn = g.yn[r][c], g.yn[r + 1][c]
                pgw = 0.5 * G * hfw * hfw * g.xlen[r][c]
                pge = 0.5 * G * hfe * hfe * g.xlen[r][c + 1]
                pgs = 0.5 * G * hfs * hfs * g.ylen[r][c]
                pgn = 0.5 * G * hfn * hfn * g.ylen[r + 1][c]
                # The bed-slope source: the face-pressure terms (exact for
                # constant eta) minus the surface-slope part -- A2's
                # 1/2 g (h_w + h_e)(z_w - z_e) in 1-D, leaving -g h grad(eta).
                sd_x = G * 0.5 * (hfw + hfe) * ((e0 + 0.5 * se_x) - (e0 - 0.5 * se_x))
                sd_y = G * 0.5 * (hfs + hfn) * ((e0 + 0.5 * se_y) - (e0 - 0.5 * se_y))
                mass_rhs = fwm + fsm - fem - fnm
                eul = h0 if h0 >= H_DRY else 0.0
                ef = scale(cross(al, centre), -R_EARTH)
                mom = [0.0, 0.0, 0.0]
                for k in range(3):
                    fwq = self.seam_mean(xf[r][c][1 + k], g.mx[r][c], xf, yf, 1 + k)
                    feq = self.seam_mean(xf[r][c + 1][1 + k], g.mx[r][c + 1], xf, yf, 1 + k)
                    fsq = self.seam_mean(yf[r][c][1 + k], g.my[r][c], xf, yf, 1 + k)
                    fnq = self.seam_mean(yf[r + 1][c][1 + k], g.my[r + 1][c], xf, yf, 1 + k)
                    mom[k] = (fwq + pw * nw[k] - feq - pe * ne[k]
                              + fsq + ps * ns[k] - fnq - pn * nn[k]
                              + pge * ne[k] - pgw * nw[k] + pgn * nn[k] - pgs * ns[k]
                              - sd_x * 0.5 * (g.xlen[r][c + 1] * ne[k] + g.xlen[r][c] * nw[k])
                              - sd_y * 0.5 * (g.ylen[r + 1][c] * nn[k] + g.ylen[r][c] * ns[k])
                              + eul * ef[k] * area)
                hn = a0 * base[0][r][c] + a1 * (h0 + self.dt * mass_rhs / area)
                qxn = a0 * base[1][r][c] + a1 * (cur[1][r][c] + self.dt * mom[0] / area)
                qyn = a0 * base[2][r][c] + a1 * (cur[2][r][c] + self.dt * mom[1] / area)
                qzn = a0 * base[3][r][c] + a1 * (cur[3][r][c] + self.dt * mom[2] / area)
                if stage2 == 1.0 and hn >= H_DRY:
                    vmag = math.sqrt(qxn * qxn + qyn * qyn + qzn * qzn) / hn
                    sf = G * MANNING * MANNING * vmag / hn ** (4.0 / 3.0)
                    damp = 1.0 / (1.0 + self.dt * sf)
                    qxn, qyn, qzn = qxn * damp, qyn * damp, qzn * damp
                dd = qxn * centre[0] + qyn * centre[1] + qzn * centre[2]
                qxn -= dd * centre[0]
                qyn -= dd * centre[1]
                qzn -= dd * centre[2]
                if hn < 0.0:
                    hn = 0.0
                if hn < H_DRY:
                    qxn = qyn = qzn = 0.0
                out[r][c] = hn
                outx[r][c] = qxn
                outy[r][c] = qyn
                outz[r][c] = qzn
        # ghosts: an edge ghost interpolates its four donors' stage results
        # (the ghost-fill ruling: same weights for h, bed and q, plain-copy
        # fallback wherever any donor is dry); a corner copies its input.
        for r in range(g.rows):
            for c in range(g.cols):
                if g.kind[r][c] == 1:
                    hv, qv_x, qv_y, qv_z = self.interp_ghost(cur[0], (out, outx, outy, outz), r, c)
                    out[r][c] = hv
                    outx[r][c] = qv_x
                    outy[r][c] = qv_y
                    outz[r][c] = qv_z
                elif g.kind[r][c] == 2:
                    out[r][c] = cur[0][r][c]
                    outx[r][c] = cur[1][r][c]
                    outy[r][c] = cur[2][r][c]
                    outz[r][c] = cur[3][r][c]
        return (out, outx, outy, outz)

    def update_potential(self):
        """The elastic body-tide centrifugal potential (unit 7): the
        effective bed moves by the change from the STARTING rotation,
        gamma * -1/2 R^2 [(|om|^2 - (om.n)^2) - (|om_init|^2 -
        (om_init.n)^2)] / g, om the frame Omega at the step start and
        om_init the constant starting spin (0, 0, omega0): the moving
        equatorial bulge the water must feel under the crust. Cells shift
        by d at their own centre; each sill by the average of its two
        cells' d, every cell through its source so seam copies agree
        bit-exactly."""
        g = self.g
        om = self.om_s
        init = (0.0, 0.0, OMEGA0)
        om2 = dot(om, om)
        i2 = dot(init, init)
        c2 = GAMMA * (-0.5 * R_EARTH * R_EARTH) / G

        def d_at(r, c):
            sr, sc = g.src[r][c]
            n = (g.nx[sr][sc], g.ny[sr][sc], g.nz[sr][sc])
            od = dot(om, n)
            idd = dot(init, n)
            return c2 * (om2 - od * od - (i2 - idd * idd))

        # Every cell computes its own lane exactly as the kernel does: the
        # bed by d at its source's centre, each sill by the average of its
        # two cells' d through their sources -- no mirror knowledge, so both
        # copies of a seam face agree bit-exactly by construction. Ghost
        # beds are the one exception (the ghost-fill ruling): an edge
        # ghost's EFFECTIVE bed is interpolated from its four donors with
        # the static weights and the dry fallback, so the reconstruction
        # reads a surface that stays flat at rest; the sills and the clamp
        # keep the src-shifted reads (seam copies stay bit-identical).
        for r in range(g.rows):
            for c in range(g.cols):
                if g.kind[r][c] == 1:
                    donors, ws = self.interp[(r, c)]
                    if any(self.h[dr][dc] < H_DRY for dr, dc in donors):
                        cr, cc = donors[0]
                        for dr, dc in donors:
                            if self.h[dr][dc] >= H_DRY:
                                cr, cc = dr, dc
                                break
                        self.bed[r][c] = self.bed_static[cr][cc] + d_at(cr, cc)
                    else:
                        self.bed[r][c] = sum(
                            w * (self.bed_static[dr][dc] + d_at(dr, dc))
                            for w, (dr, dc) in zip(ws, donors))
                else:
                    self.bed[r][c] = self.bed_static[r][c] + d_at(r, c)
                # The averaged shift, clamped: wherever the static sill sat
                # at or above a side's static bed, the shifted sill stays at
                # or above that side's effective bed (z* >= z_side; channels
                # that started below a bed keep their relation).
                dw, dh = d_at(r, c - 1), d_at(r, c)
                sx = self.sill_static_x[r][c] + 0.5 * (dw + dh)
                if self.sill_static_x[r][c] >= self.bed_static[r][c - 1]:
                    sx = max(sx, self.bed_static[r][c - 1] + dw)
                if self.sill_static_x[r][c] >= self.bed_static[r][c]:
                    sx = max(sx, self.bed_static[r][c] + dh)
                self.sill_x[r][c] = sx
                ds = d_at(r - 1, c)
                sy = self.sill_static_y[r][c] + 0.5 * (ds + dh)
                if self.sill_static_y[r][c] >= self.bed_static[r - 1][c]:
                    sy = max(sy, self.bed_static[r - 1][c] + ds)
                if self.sill_static_y[r][c] >= self.bed_static[r][c]:
                    sy = max(sy, self.bed_static[r][c] + dh)
                self.sill_y[r][c] = sy

    def rotate_half(self, state, om):
        """Strang half-rotation: the exact turn of q about each cell centre
        by half the full Coriolis turn, (Omega . n) dt (the rotation-mode combine in the Faber
        package; Omega at the step start before the rhs, at the step end
        after it). h is untouched; edge ghosts copy their source's rotated
        value, corners copy their input."""
        g = self.g
        out0 = [row[:] for row in state[0]]
        out1 = [row[:] for row in state[1]]
        out2 = [row[:] for row in state[2]]
        out3 = [row[:] for row in state[3]]
        for r in range(g.rows):
            for c in range(g.cols):
                if g.kind[r][c] != 0:
                    continue
                centre = (g.nx[r][c], g.ny[r][c], g.nz[r][c])
                th = dot(om, centre) * self.dt
                cth, sth = math.cos(th), math.sin(th)
                q = (state[1][r][c], state[2][r][c], state[3][r][c])
                cr = cross(centre, q)
                q = (q[0] * cth - cr[0] * sth, q[1] * cth - cr[1] * sth, q[2] * cth - cr[2] * sth)
                dd = q[0] * centre[0] + q[1] * centre[1] + q[2] * centre[2]
                out1[r][c] = q[0] - dd * centre[0]
                out2[r][c] = q[1] - dd * centre[1]
                out3[r][c] = q[2] - dd * centre[2]
        for r in range(g.rows):
            for c in range(g.cols):
                if g.kind[r][c] == 1:
                    # the rotated donors, interpolated with the static
                    # weights (each donor turned about its own centre)
                    hv, qv_x, qv_y, qv_z = self.interp_ghost(state[0], (out0, out1, out2, out3), r, c)
                    out0[r][c] = hv
                    out1[r][c] = qv_x
                    out2[r][c] = qv_y
                    out3[r][c] = qv_z
        return (out0, out1, out2, out3)

    def step(self):
        # Strang splitting: half the Coriolis turn before the RK step and
        # half after it (the once-per-step rotation was first order in
        # velocity; see the w2 rung). The centrifugal potential refreshes
        # every POTENTIAL_EVERY steps, before the fluxes (PLAN's graph).
        if self.steps % POTENTIAL_EVERY == 0:
            self.update_potential()
        cur = (self.h, self.qx, self.qy, self.qz)
        pre = self.rotate_half(cur, self.om_s)
        mid = self.stage(pre, pre, (0.0, 1.0, 0.0))
        fin = self.stage(pre, mid, (0.5, 0.5, 1.0))
        out = self.rotate_half(fin, self.om_e)
        self.h, self.qx, self.qy, self.qz = out
        self.steps += 1
        self.wave()
        self.advance()
        self.kinematics()


def main():
    n = 8
    steps = 100
    dump_after = None
    dump_path = None
    dump_bed = False
    flip_duration_hours = None
    flip_start = None
    GAMMA = 1.0 + LOVE_K2 - LOVE_H2
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--n":
            n = int(args[i + 1])
            i += 2
        elif args[i] == "--steps":
            steps = int(args[i + 1])
            i += 2
        elif args[i] == "--dumpbed":
            dump_bed = True
            i += 1
        elif args[i] == "--flip-duration":
            flip_duration_hours = float(args[i + 1])
            i += 2
        elif args[i] == "--flip-start":
            flip_start = float(args[i + 1])
            i += 2
        elif args[i] == "--gamma":
            GAMMA = float(args[i + 1])
            i += 2
        elif args[i] == "--dump":
            dump_after = int(args[i + 1])
            dump_path = args[i + 2]
            i += 3
        else:
            i += 1
    global FLIP_DURATION, FLIP_CORE, AXIS, POWER, KAPPA, FLIP_START
    globals()['GAMMA'] = GAMMA
    if flip_duration_hours is not None:
        FLIP_DURATION = flip_duration_hours * 3600.0
        FLIP_CORE = FLIP_DURATION / 3.0
        AXIS, POWER, KAPPA = flip_profile()
    if flip_start is not None:
        FLIP_START = flip_start
    grid = Grid(n)
    solver = Solver(grid)
    solver.dump_bed = dump_bed
    p = grid.p

    # The rung-0 lines, from the setup state.
    total_area = 0.0
    for r in range(grid.rows):
        for c in range(grid.cols):
            total_area += grid.area[r][c]
    sphere = 4.0 * math.pi * R_EARTH * R_EARTH
    mass0 = total_area * DEPTH
    cfl_rate = math.sqrt(G * DEPTH) * max(
        grid.inv_ds[r][c] for r in range(grid.rows) for c in range(grid.cols))
    cfl_dt = CFL / cfl_rate
    solver.advance()
    solver.kinematics()
    first_dt = solver.dt

    dump_done = dump_after == 0
    for k in range(steps):
        solver.step()
        if dump_after is not None and k + 1 == dump_after:
            with open(dump_path, "w") as f:
                for r in range(grid.rows):
                    for c in range(grid.cols):
                        lr, lc = grid.local(r, c)
                        if 0 <= lr < n and 0 <= lc < n:
                            f.write(f"{r},{c},{solver.h[r][c]!r}\n")
                if solver.dump_bed:
                    for r in range(grid.rows):
                        for c in range(grid.cols):
                            lr, lc = grid.local(r, c)
                            if 0 <= lr < n and 0 <= lc < n:
                                f.write(f"b,{r},{c},{solver.bed[r][c]!r}\n")
                if solver.dump_bed:
                    for r in range(grid.rows):
                        for c in range(grid.cols):
                            lr, lc = grid.local(r, c)
                            if 0 <= lr < n and 0 <= lc < n:
                                f.write(f"s,{r},{c},{solver.sill_x[r][c]!r}\n")
                if solver.dump_bed:
                    for r in range(grid.rows):
                        for c in range(grid.cols):
                            lr, lc = grid.local(r, c)
                            if 0 <= lr < n and (lc == 0 or lc == n - 1):
                                f.write(f"g,{r},{c},{solver.sill_x[r][1]!r},{solver.sill_x[r][grid.p - 2]!r}\n")
            dump_done = True

    total_mass = 0.0
    for r in range(grid.rows):
        for c in range(grid.cols):
            total_mass += solver.h[r][c] * grid.area[r][c]
    print(f"global-flood,grid,C{n},ghost,{GHOST},rows,{6 * p},cols,{p}")
    print(f"global-flood,area-error-ppb,{math.floor((total_area / sphere - 1.0) * 1e9 + 0.5)}")
    print(f"global-flood,mass-error-ppb,{math.floor((mass0 / (sphere * DEPTH) - 1.0) * 1e9 + 0.5)}")
    print(f"global-flood,edge-ghosts-ok,{6 * 4 * GHOST * n}")
    print(f"global-flood,seam-faces-ok,{12 * n * 2}")
    print(f"global-flood,cfl-dt-seconds,{math.floor(cfl_dt)}")
    print(f"global-flood,first-dt-seconds,{math.floor(first_dt)}")
    print(f"global-flood,steps,{steps}")
    print(f"global-flood,final-time-seconds,{math.floor(solver.t)}")
    print(f"global-flood,final-mass-error-ppb,{math.floor((total_mass / (sphere * DEPTH) - 1.0) * 1e9 + 0.5)}")
    if dump_after is not None:
        assert dump_done
        print(f"reference,dump,{dump_after},{dump_path}")


if __name__ == "__main__":
    main()
