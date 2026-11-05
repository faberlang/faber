#!/usr/bin/env python3
"""Independent binary64 reference for the a2-flood corpus-size run.

Lineage: the donor TypeScript/WebGPU solver's kernel math (shader.ts) was
ported to binary64 JavaScript for the reduced-grid crosscheck
(`corpus/acceptance/a2-flood/crosscheck/ref.js`, kept with the acceptance program);
this is the Python port of that same binary64 reference, self-contained so
the public simulation member carries its own oracle. It shares no code with
the Faber package and no Faber output feeds it.

It runs the corpus-size configuration of `corpus/simulations/a2-flood`: the
synthetic 8 x 8 grid of the crosscheck recipe (ocean sloping to -200 m in the
west, land rising in the east, one bump island), 2000 m cells, the 2 x 2 geo
lattice copied from the real inputs, 20 adaptive steps, and the tiny-run flip
profile (1.5 h duration, 0.5 h core). State is binary64 throughout; only the
inputs are rounded to binary32, exactly what the Faber program packs into its
f32 tensors.

Output: the same summary the package's route smoke prints — the grid shape,
the depth plane quantized to whole metres (floor), and the final device-chosen
time step quantized to centiseconds (floor). The quantization is the contract:
the recorded f32 depth differences against this reference for this
configuration are at most 2.9e-4 m (Metal device) and 9.3e-4 m (the
reduced-grid oracle's recorded bound), while every corpus-size depth sits at
least 0.075 m from a metre boundary, so both print the same integers.

usage: flood_reference.py [--depth]   # --depth also prints raw binary64 depths
"""

from __future__ import annotations

import math
import struct
import sys

# --- corpus-size configuration (the tiny-run constants of the crosscheck) ----

GRID = 8  # the synthetic grid is GRID x GRID cells
CELL_M = 2000.0  # terrain.json "cell"
STEPS = 20  # params.STEPS at corpus size
FLIP_DURATION_HOURS = 1.5  # params.FLIP_DURATION_HOURS at corpus size
FLIP_CORE_HOURS = 0.5  # params.FLIP_CORE_HOURS at corpus size
GEO_STEP = 16  # terrain.json geo.step
GEO_WIDTH = 2  # terrain.json geo.width
GEO_HEIGHT = 2  # terrain.json geo.height

# The 2 x 2 geo lattice (lat, lon, gamma, unused per node) of the synthetic
# inputs: the first corner nodes of the real geo.f32, as mkgrid.py copies them
# (the same values the package's grid builder embeds).
GEO_RAW_F64 = [
    0.6596887707710266, -1.7507414817810059, 0.11520528048276901, 0.0,
    0.6602523326873779, -1.7445014715194702, 0.11224568635225296, 0.0,
    0.654640257358551, -1.750038504600525, 0.1146523505449295, 0.0,
    0.6552016139030457, -1.7438163757324219, 0.11170578002929688, 0.0,
]

# --- model constants (params.make_params) ------------------------------------

G = 9.81
CFL = 0.4
DT_MAX = 60.0
H_DRY = 0.01
MANNING = 0.025
OCEAN_FLOOR = 1.0e7
EARTH_RADIUS = 6371000.0
EARTH_OMEGA = 7.2921e-5
POLE_LAT = -13.5
POLE_LON = 32.0
FLIP_START = 0.0
POTENTIAL_EVERY = 10
CLOCK_SIZE = 24
CLK_T_WHOLE, CLK_T_FRAC, CLK_DT, CLK_SPEED = 0, 1, 2, 3
CLK_THETA, CLK_THETA_RATE = 4, 5
CLK_OM_START, CLK_OM_END, CLK_AL_START, CLK_AL_END = 8, 11, 14, 17


def f32(x: float) -> float:
    """Round to binary32 once, where the donor's Float32Array packing rounds."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


# --- flip profile (params.flip_profile, host binary64) ------------------------


def flip_profile(duration_hours: float, core_hours: float) -> tuple[float, float, float, float, float]:
    rad = math.pi / 180.0
    cos_lat = math.cos(POLE_LAT * rad)
    pole_x = cos_lat * math.cos(POLE_LON * rad)
    pole_y = cos_lat * math.sin(POLE_LON * rad)
    length = math.hypot(pole_y, pole_x)
    axis = (pole_y / length, -pole_x / length, 0.0)
    # acos(sin(lat)) == pi/2 - lat for lat in [-90, 90]; the identity form is
    # what the Faber params use (norma:math has no acos).
    angle = math.pi / 2.0 - POLE_LAT * rad
    duration = duration_hours * 3600.0
    delta = min(math.pi * core_hours * 3600.0 / (2.0 * duration), math.pi / 2.0 - 1.0e-6)
    power = max(0.5, -math.log(2.0) / (2.0 * math.log(math.cos(delta))))
    integral = 0.0
    n = 4000
    for i in range(n):
        s = ((i + 0.5) / n) * duration
        integral += math.sin(math.pi * s / duration) ** (2.0 * power)
    k = angle / (integral * duration / n)
    return axis[0], axis[1], axis[2], power, k


AXIS_X, AXIS_Y, AXIS_Z, FLIP_POWER, FLIP_K = flip_profile(
    FLIP_DURATION_HOURS, FLIP_CORE_HOURS
)
FLIP_DURATION = f32(FLIP_DURATION_HOURS * 3600.0)

# --- synthetic grid (the mkgrid.py recipe, rounded to f32 like the files) -----


def terrain_z(x: int, y: int) -> float:
    n = float(GRID)
    fx, fy = float(x), float(y)
    z = 5.0 + 40.0 * (fx - n * 0.6)
    if fx < n * 0.6:
        z = -200.0 + 6.0 * fx * (200.0 / n)
    if (fx - n * 0.3) ** 2 + (fy - n * 0.5) ** 2 < 4.0:
        z = 8.0
    return z


ELEV = [f32(terrain_z(x, y)) for y in range(GRID) for x in range(GRID)]
KIND = [1 if z < 0.0 else 0 for z in ELEV]

# --- geo lattice (load.load_geo / the donor's vectorLattice source values) ----
# The independent JavaScript reference builds its lattice in binary64 straight
# from the f32 node values; this reference does the same (the Faber package
# rounds the per-component results to f32 for the device tensor, a difference
# far inside the quantized summary's contract).

GEO_RAW = [f32(v) for v in GEO_RAW_F64]
LATTICE: list[tuple[float, float, float, float]] = []
for node in range(GEO_WIDTH * GEO_HEIGHT):
    lat, lon, gamma = GEO_RAW[4 * node], GEO_RAW[4 * node + 1], GEO_RAW[4 * node + 2]
    cl, sl, co, so = math.cos(lat), math.sin(lat), math.cos(lon), math.sin(lon)
    cg, sg = math.cos(gamma), math.sin(gamma)
    east, north = (-so, co, 0.0), (-sl * co, -sl * so, cl)
    ex = tuple(cg * east[i] + sg * north[i] for i in range(3))
    ey = tuple(sg * east[i] - cg * north[i] for i in range(3))
    LATTICE.append((cl * co, cl * so, sl, sl / cl))
    LATTICE.append((*ex, cg))
    LATTICE.append((*ey, sg))


def mix4(a, b, t):
    return tuple(x * (1.0 - t) + y * t for x, y in zip(a, b))


def geo_at(x: int, y: int):
    gx = min(max(x, 0), GRID - 1) / GEO_STEP
    gy = min(max(y, 0), GRID - 1) / GEO_STEP
    x0 = min(math.floor(gx), GEO_WIDTH - 2)
    y0 = min(math.floor(gy), GEO_HEIGHT - 2)
    fx, fy = gx - x0, gy - y0

    def at(yy, xx, c):
        return LATTICE[(yy * GEO_WIDTH + xx) * 3 + c]

    def v(c):
        return mix4(
            mix4(at(y0, x0, c), at(y0, x0 + 1, c), fx),
            mix4(at(y0 + 1, x0, c), at(y0 + 1, x0 + 1, c), fx),
            fy,
        )

    v0, v1, v2 = v(0), v(1), v(2)

    def norm3(w):
        length = math.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
        return (w[0] / length, w[1] / length, w[2] / length)

    return {
        "n": norm3(v0[:3]),
        "ex": norm3(v1[:3]),
        "ey": norm3(v2[:3]),
        "tan_lat": v0[3],
        "east_x": v1[3],
        "east_y": v2[3],
    }


# --- solver state and kernels (the shader.ts math in binary64) ----------------

W, H = GRID, GRID
AXIS = (AXIS_X, AXIS_Y, AXIS_Z)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def scale(v, s):
    return (v[0] * s, v[1] * s, v[2] * s)


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def is_ocean(i):
    return (KIND[i] & 3) in (1, 2)


def z_static(i):
    if is_ocean(i):
        return max(ELEV[i], -OCEAN_FLOOR)
    return ELEV[i]


def rest_depth(i):
    if is_ocean(i):
        return max(-z_static(i), 0.0)
    return 0.0


def flip_rate(t):
    s = t - FLIP_START
    if s <= 0.0 or s >= FLIP_DURATION:
        return 0.0
    return FLIP_K * math.sin(math.pi * s / FLIP_DURATION) ** (2.0 * FLIP_POWER)


def flip_accel(t):
    s = t - FLIP_START
    if s <= 0.0 or s >= FLIP_DURATION:
        return 0.0
    x = math.pi * s / FLIP_DURATION
    return (
        FLIP_K
        * 2.0
        * FLIP_POWER
        * math.sin(x) ** (2.0 * FLIP_POWER - 1.0)
        * math.cos(x)
        * math.pi
        / FLIP_DURATION
    )


def rotate_about(v, a, angle):
    c = math.cos(angle)
    return add(add(scale(v, c), scale(cross(a, v), math.sin(angle))), scale(a, dot(a, v) * (1.0 - c)))


def spin_axis(theta):
    return rotate_about((0.0, 0.0, 1.0), AXIS, -theta)


def frame_omega(theta, rate):
    return add(scale(spin_axis(theta), EARTH_OMEGA), scale(AXIS, rate))


def frame_accel(theta, rate, accel):
    return add(scale(AXIS, accel), scale(cross(spin_axis(theta), AXIS), rate * EARTH_OMEGA))


def vel(s):
    if s[0] < H_DRY:
        return (0.0, 0.0)
    return (s[1] / s[0], s[2] / s[0])


def flip_force(g, alpha):
    return (EARTH_RADIUS * dot(alpha, g["ey"]), -EARTH_RADIUS * dot(alpha, g["ex"]))


def far_velocity(g):
    return flip_force(g, scale(AXIS, CLOCK[CLK_THETA_RATE]))


def open_ghost(e, inner, ie, ii, ex, ey, nrm, d):
    z_e = z_static(ie)
    tilt_e = e[3] - z_e
    tilt_i = inner[3] - z_static(ii)
    zg = z_e + tilt_e + d * (tilt_e - tilt_i)
    hi = e[0]
    vi = vel(e)
    hf = rest_depth(ie)
    vf = (0.0, 0.0)
    if hf > H_DRY:
        vf = far_velocity(geo_at(ex, ey))
    ci = math.sqrt(G * hi)
    cf = math.sqrt(G * hf)
    uni = vi[0] * nrm[0] + vi[1] * nrm[1]
    unf = vf[0] * nrm[0] + vf[1] * nrm[1]
    h, v = 0.0, (0.0, 0.0)
    if hi <= H_DRY and hf <= H_DRY:
        h = 0.0
    elif hi > H_DRY and uni >= ci:
        h, v = hi, vi
    elif hf > H_DRY and unf <= -cf:
        h, v = hf, vf
    else:
        r_out = uni + 2.0 * ci
        r_in = unf - 2.0 * cf
        un = 0.5 * (r_out + r_in)
        c = max(0.25 * (r_out - r_in), 0.0)
        h = c * c / G
        upstream = vi if un >= 0.0 else vf
        t = upstream[0] * nrm[0] + upstream[1] * nrm[1]
        v = (
            upstream[0] - t * nrm[0] + un * nrm[0],
            upstream[1] - t * nrm[1] + un * nrm[1],
        )
    if h < H_DRY:
        v = (0.0, 0.0)
    return (h, h * v[0], h * v[1], zg)


def rot(s):
    return (s[0], s[2], s[1], s[3])


def cell_at(state, x, y):
    i = (y * W + x) * 4
    return (state[i], state[i + 1], state[i + 2], state[i + 3])


def fetch(state, x, y):
    cx = min(max(x, 0), W - 1)
    cy = min(max(y, 0), H - 1)
    if x == cx and y == cy:
        return cell_at(state, x, y)
    inner: tuple[float, float, float, float]
    if x != cx:
        ix = 1 if x < 0 else W - 2
        iy = cy
        d = abs(x - cx)
        nrm = (-1.0, 0.0) if x < 0 else (1.0, 0.0)
    else:
        ix = cx
        iy = 1 if y < 0 else H - 2
        d = abs(y - cy)
        nrm = (0.0, -1.0) if y < 0 else (0.0, 1.0)
    return open_ghost(
        cell_at(state, cx, cy), cell_at(state, ix, iy), cy * W + cx, iy * W + ix, cx, cy, nrm, d
    )


def minmod(a, b):
    if a * b <= 0.0:
        return 0.0
    return a if abs(a) < abs(b) else b


def recon(l, c, r):
    vc = vel(c)
    sh = se = su = sv = 0.0
    if l[0] > H_DRY and c[0] > H_DRY and r[0] > H_DRY:
        vl, vr = vel(l), vel(r)
        sh = minmod(c[0] - l[0], r[0] - c[0])
        se = minmod((c[0] + c[3]) - (l[0] + l[3]), (r[0] + r[3]) - (c[0] + c[3]))
        su = minmod(vc[0] - vl[0], vr[0] - vc[0])
        sv = minmod(vc[1] - vl[1], vr[1] - vc[1])
    eta = c[0] + c[3]
    h_e = c[0] + 0.5 * sh
    h_w = c[0] - 0.5 * sh
    return {
        "h_e": h_e, "h_w": h_w,
        "z_e": eta + 0.5 * se - h_e, "z_w": eta - 0.5 * se - h_w,
        "u_e": vc[0] + 0.5 * su, "u_w": vc[0] - 0.5 * su,
        "v_e": vc[1] + 0.5 * sv, "v_w": vc[1] - 0.5 * sv,
    }


def hll(h_l, u_l, v_l, h_r, u_r, v_r):
    if h_l <= 0.0 and h_r <= 0.0:
        return (0.0, 0.0, 0.0)
    c_l, c_r = math.sqrt(G * h_l), math.sqrt(G * h_r)
    s_l = min(u_l - c_l, u_r - c_r)
    s_r = max(u_l + c_l, u_r + c_r)
    if h_l <= 0.0:
        s_l, s_r = u_r - 2.0 * c_r, u_r + c_r
    if h_r <= 0.0:
        s_l, s_r = u_l - c_l, u_l + 2.0 * c_l
    f_l = (h_l * u_l, h_l * u_l * u_l + 0.5 * G * h_l * h_l, h_l * u_l * v_l)
    f_r = (h_r * u_r, h_r * u_r * u_r + 0.5 * G * h_r * h_r, h_r * u_r * v_r)
    if s_l >= 0.0:
        return f_l
    if s_r <= 0.0:
        return f_r
    u_l3 = (h_l, h_l * u_l, h_l * v_l)
    u_r3 = (h_r, h_r * u_r, h_r * v_r)
    return tuple(
        (s_r * f_l[i] - s_l * f_r[i] + s_l * s_r * (u_r3[i] - u_l3[i])) / (s_r - s_l)
        for i in range(3)
    )


def axis_rhs(m2, m1, c, p1, p2):
    rc, rp, rm = recon(m1, c, p1), recon(c, p1, p2), recon(m2, m1, c)
    zs_e = max(rc["z_e"], rp["z_w"])
    h_le = max(rc["h_e"] + rc["z_e"] - zs_e, 0.0)
    h_re = max(rp["h_w"] + rp["z_w"] - zs_e, 0.0)
    f_e = hll(h_le, rc["u_e"], rc["v_e"], h_re, rp["u_w"], rp["v_w"])
    f_e = (f_e[0], f_e[1] + 0.5 * G * (rc["h_e"] ** 2 - h_le ** 2), f_e[2])
    zs_w = max(rm["z_e"], rc["z_w"])
    h_lw = max(rm["h_e"] + rm["z_e"] - zs_w, 0.0)
    h_rw = max(rc["h_w"] + rc["z_w"] - zs_w, 0.0)
    f_w = hll(h_lw, rm["u_e"], rm["v_e"], h_rw, rc["u_w"], rc["v_w"])
    f_w = (f_w[0], f_w[1] + 0.5 * G * (rc["h_w"] ** 2 - h_rw ** 2), f_w[2])
    s_c = (0.0, 0.5 * G * (rc["h_w"] + rc["h_e"]) * (rc["z_w"] - rc["z_e"]), 0.0)
    return tuple((s_c[i] - (f_e[i] - f_w[i])) / CELL_M for i in range(3))


def rhs(state, x, y, c, alpha, g):
    ax = axis_rhs(
        fetch(state, x - 2, y), fetch(state, x - 1, y), c, fetch(state, x + 1, y), fetch(state, x + 2, y)
    )
    ay = axis_rhs(
        rot(fetch(state, x, y - 2)),
        rot(fetch(state, x, y - 1)),
        rot(fetch(state, x, y)),
        rot(fetch(state, x, y + 1)),
        rot(fetch(state, x, y + 2)),
    )
    r = [ax[0] + ay[0], ax[1] + ay[2], ax[2] + ay[1]]
    if c[0] >= H_DRY:
        f = flip_force(g, alpha)
        r[1] += c[0] * f[0]
        r[2] += c[0] * f[1]
    return r


def clip_dry(s):
    s = list(s)
    if s[0] < 0.0:
        s[0] = 0.0
    if s[0] < H_DRY:
        s[1] = 0.0
        s[2] = 0.0
    return s


def finish(g, s_in, dt):
    s = clip_dry(s_in)
    if s[0] >= H_DRY:
        v = (s[1] / s[0], s[2] / s[0])
        sf = G * MANNING * MANNING * math.hypot(v[0], v[1]) / s[0] ** (4.0 / 3.0)
        q = (s[1] / (1.0 + dt * sf), s[2] / (1.0 + dt * sf))
        u_east = v[0] * g["east_x"] + v[1] * g["east_y"]
        f = 2.0 * dot(om_end(), g["n"]) + u_east * g["tan_lat"] / EARTH_RADIUS
        th = f * dt
        c, n = math.cos(th), math.sin(th)
        s = [s[0], q[0] * c - q[1] * n, q[1] * c + q[0] * n, s[3]]
    return tuple(s)


def om_end():
    return (CLOCK[CLK_OM_END], CLOCK[CLK_OM_END + 1], CLOCK[CLK_OM_END + 2])


def speed_of(s):
    v = vel(s)
    return max(abs(v[0]), abs(v[1])) + math.sqrt(G * s[0])


def wave_speed(state):
    CLOCK[CLK_SPEED] = max(
        speed_of(state[i * 4 : i * 4 + 4]) for i in range(W * H)
    )


def advance():
    dt_prev = CLOCK[CLK_DT]
    f = CLOCK[CLK_T_FRAC] + dt_prev
    whole = math.floor(f)
    CLOCK[CLK_T_WHOLE] += whole
    CLOCK[CLK_T_FRAC] = f - whole
    t = CLOCK[CLK_T_WHOLE] + CLOCK[CLK_T_FRAC]
    rate = flip_rate(t)
    CLOCK[CLK_THETA] += 0.5 * dt_prev * (CLOCK[CLK_THETA_RATE] + rate)
    CLOCK[CLK_THETA_RATE] = rate
    dt = min(DT_MAX, CFL * CELL_M / max(CLOCK[CLK_SPEED], 1.0e-3))
    CLOCK[CLK_DT] = dt
    rate_end = flip_rate(t + dt)
    theta_end = CLOCK[CLK_THETA] + 0.5 * dt * (rate + rate_end)
    om_s = frame_omega(CLOCK[CLK_THETA], rate)
    om_e = frame_omega(theta_end, rate_end)
    al_s = frame_accel(CLOCK[CLK_THETA], rate, flip_accel(t))
    al_e = frame_accel(theta_end, rate_end, flip_accel(t + dt))
    for k in range(3):
        CLOCK[CLK_OM_START + k] = om_s[k]
        CLOCK[CLK_OM_END + k] = om_e[k]
        CLOCK[CLK_AL_START + k] = al_s[k]
        CLOCK[CLK_AL_END + k] = al_e[k]


def potential(state):
    spin = scale(spin_axis(CLOCK[CLK_THETA]), EARTH_OMEGA)
    om = (CLOCK[CLK_OM_START], CLOCK[CLK_OM_START + 1], CLOCK[CLK_OM_START + 2])
    r2 = EARTH_RADIUS * EARTH_RADIUS
    for y in range(H):
        for x in range(W):
            i = y * W + x
            n = geo_at(x, y)["n"]
            flip = -0.5 * r2 * (
                (dot(om, om) - dot(om, n) ** 2) - (dot(spin, spin) - dot(spin, n) ** 2)
            )
            state[i * 4 + 3] = z_static(i) + flip / G


def stage1(a, b):
    dt = CLOCK[CLK_DT]
    alpha = (CLOCK[CLK_AL_START], CLOCK[CLK_AL_START + 1], CLOCK[CLK_AL_START + 2])
    for y in range(H):
        for x in range(W):
            i = y * W + x
            c = cell_at(a, x, y)
            r = rhs(a, x, y, c, alpha, geo_at(x, y))
            b[i * 4 : i * 4 + 4] = clip_dry(
                (c[0] + dt * r[0], c[1] + dt * r[1], c[2] + dt * r[2], c[3])
            )


def stage2(a, b):
    dt = CLOCK[CLK_DT]
    alpha = (CLOCK[CLK_AL_END], CLOCK[CLK_AL_END + 1], CLOCK[CLK_AL_END + 2])
    out = [0.0] * (W * H * 4)
    for y in range(H):
        for x in range(W):
            i = y * W + x
            u0 = cell_at(a, x, y)
            u1 = cell_at(b, x, y)
            r = rhs(b, x, y, u1, alpha, geo_at(x, y))
            out[i * 4 : i * 4 + 4] = finish(
                geo_at(x, y),
                (
                    0.5 * (u0[0] + u1[0] + dt * r[0]),
                    0.5 * (u0[1] + u1[1] + dt * r[1]),
                    0.5 * (u0[2] + u1[2] + dt * r[2]),
                    u0[3],
                ),
                dt,
            )
    a[:] = out


def run() -> list[float]:
    global CLOCK
    CLOCK = [0.0] * CLOCK_SIZE
    a = [0.0] * (W * H * 4)
    b = [0.0] * (W * H * 4)
    for i in range(W * H):
        a[i * 4 : i * 4 + 4] = (rest_depth(i), 0.0, 0.0, z_static(i))
    b[:] = a
    wave_speed(a)
    for step in range(STEPS):
        advance()
        if step % POTENTIAL_EVERY == 0:
            potential(a)
        stage1(a, b)
        stage2(a, b)
        wave_speed(a)
    return [a[i * 4] for i in range(W * H)]


def main() -> int:
    depths = run()
    if "--depth" in sys.argv[1:]:
        for value in depths:
            print(repr(value))
    print(f"a2-flood,grid,{W},{H},steps,{STEPS}")
    for value in depths:
        print(math.floor(value))
    print(f"a2-flood,final-dt-centiseconds,{math.floor(CLOCK[CLK_DT] * 100.0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
