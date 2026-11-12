#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent binary64 evaluation of the donor frame kinematics.

The Faber kernel `kinematics` (with `advance`) is A2's `advance`, frame half,
ported to f64. This program re-derives the flip profile and integrates the
same clock schedule independently (its own code and its own expressions, not
a transcription of the Faber sources) and compares the probe output

    faber run corpus/simulations/global-flood/probe [--device cpu|reference]

line by line: the profile slots and, at selected times in the 24-hour flip
(steps 9, 27, 45, 63, 81 of the 60 s schedule; the first step consumes
dt 0, so t = 480, 1560, 2640, 3720, 4800), theta, theta_rate and the
CLK_OM_* / CLK_AL_* slots, each to 1e-12 relative.

usage: python3 reference/kinematics_probe.py [probe-output.txt]
       (stdin when no path is given)
"""
import math
import sys

OMEGA0 = 0.000072921
CFL = 0.4
DT_MAX = 60.0

POLE_LAT = -13.5
POLE_LON = 32.0
FLIP_START = 0.0
FLIP_DURATION = 24.0 * 3600.0
FLIP_CORE = FLIP_DURATION / 3.0


def flip_profile():
    """The flip axis and the sin^(2p) rate profile, from the donor recipe."""
    rad = math.pi / 180.0
    cos_lat = math.cos(POLE_LAT * rad)
    pole_x = cos_lat * math.cos(POLE_LON * rad)
    pole_y = cos_lat * math.sin(POLE_LON * rad)
    norm = math.sqrt(pole_y * pole_y + pole_x * pole_x)
    axis = (pole_y / norm, -pole_x / norm, 0.0)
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


def rotate(v, a, angle):
    c = math.cos(angle)
    s = math.sin(angle)
    cross = (a[1] * v[2] - a[2] * v[1], a[2] * v[0] - a[0] * v[2], a[0] * v[1] - a[1] * v[0])
    d = a[0] * v[0] + a[1] * v[1] + a[2] * v[2]
    return tuple(v[i] * c + cross[i] * s + a[i] * d * (1.0 - c) for i in range(3))


def spin_axis(theta):
    return rotate((0.0, 0.0, 1.0), AXIS, -theta)


def frame_omega(theta, rate):
    s = spin_axis(theta)
    return tuple(s[i] * OMEGA0 + AXIS[i] * rate for i in range(3))


def frame_accel(theta, rate, accel):
    s = spin_axis(theta)
    cross = (s[1] * AXIS[2] - s[2] * AXIS[1], s[2] * AXIS[0] - s[0] * AXIS[2], s[0] * AXIS[1] - s[1] * AXIS[0])
    return tuple(AXIS[i] * accel + cross[i] * (rate * OMEGA0) for i in range(3))


def advance_and_kinematics(clock):
    """One step of advance (time, dt) then kinematics (frame half)."""
    t, dt, dt_prev, theta, theta_rate, rate_max = clock[:6]
    t = t + dt
    dt_prev = dt
    dt = min(DT_MAX, CFL / max(rate_max, 1e-12))
    rate = flip_rate(t)
    theta = theta + 0.5 * dt_prev * (theta_rate + rate)
    theta_rate = rate
    rate_end = flip_rate(t + dt)
    theta_end = theta + 0.5 * dt * (rate + rate_end)
    om_start = frame_omega(theta, rate)
    om_end = frame_omega(theta_end, rate_end)
    al_start = frame_accel(theta, rate, flip_accel(t))
    al_end = frame_accel(theta_end, rate_end, flip_accel(t + dt))
    return (t, dt, dt_prev, theta, theta_rate, clock[5], om_start, om_end, al_start, al_end)


PROBE_STEPS = (1, 9, 27, 45, 63, 81)
NAMES = (
    "t", "dt", "theta", "theta-rate",
    "om-start-x", "om-start-y", "om-start-z",
    "om-end-x", "om-end-y", "om-end-z",
    "al-start-x", "al-start-y", "al-start-z",
    "al-end-x", "al-end-y", "al-end-z",
)


def expected():
    """(profile values, {step: {name: value}}) for the probe schedule."""
    clock = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    out = {}
    for k in range(1, 82):
        clock = advance_and_kinematics(clock)
        if k in PROBE_STEPS:
            t, dt, _dp, theta, theta_rate, _r, om_s, om_e, al_s, al_e = clock
            out[k] = {
                "t": t, "dt": dt, "theta": theta, "theta-rate": theta_rate,
                "om-start-x": om_s[0], "om-start-y": om_s[1], "om-start-z": om_s[2],
                "om-end-x": om_e[0], "om-end-y": om_e[1], "om-end-z": om_e[2],
                "al-start-x": al_s[0], "al-start-y": al_s[1], "al-start-z": al_s[2],
                "al-end-x": al_e[0], "al-end-y": al_e[1], "al-end-z": al_e[2],
            }
    profile = {
        "profile-power": POWER, "profile-k": KAPPA,
        "profile-ax": AXIS[0], "profile-ay": AXIS[1], "profile-az": AXIS[2],
    }
    return profile, out


def main():
    with open(sys.argv[1]) if len(sys.argv) > 1 else sys.stdin as f:
        lines = [line.strip() for line in f if line.strip()]
    profile, per_step = expected()
    got_profile = {}
    got = {}
    step = None
    for line in lines:
        parts = line.split(",")
        if len(parts) != 3 or parts[0] != "kin" or parts[2] == "fail":
            print(f"probe output not understood: {line!r}")
            return 1
        name = parts[1]
        if name.startswith("profile-"):
            got_profile[name] = float(parts[2])
        elif name == "t":
            step = None
            for k, vals in per_step.items():
                if abs(vals["t"] - float(parts[2])) <= 1e-9:
                    step = k
            if step is None:
                print(f"probe time {parts[2]} is not one of the probe steps")
                return 1
            got[step] = {"t": float(parts[2])}
        else:
            got[step][name] = float(parts[2])

    worst = ("", 0.0)
    for name, want in profile.items():
        have = got_profile.get(name)
        if have is None:
            print(f"missing profile line {name}")
            return 1
        rel = abs(have - want) / max(abs(want), 1e-30)
        if rel > worst[1]:
            worst = (name, rel)
    for step in PROBE_STEPS:
        if step not in got:
            print(f"missing probe step {step}")
            return 1
        for name in NAMES:
            want = per_step[step][name]
            have = got[step].get(name)
            if have is None:
                print(f"missing value {name} at step {step}")
                return 1
            rel = abs(have - want) / max(abs(want), 1e-30)
            if rel > worst[1]:
                worst = (f"step {step} {name}", rel)
    print(f"kinematics probe: {len(profile)} profile values + "
          f"{len(PROBE_STEPS) * len(NAMES)} clock values, worst relative error "
          f"{worst[1]:.3e} ({worst[0]})")
    if worst[1] > 1e-12:
        print("FAIL: relative error above 1e-12")
        return 1
    print("PASS: donor formulas match to 1e-12 relative")
    return 0


if __name__ == "__main__":
    sys.exit(main())
