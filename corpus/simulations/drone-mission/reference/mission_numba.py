"""Numba baseline for the golden mission process (trace, summary, rules).

The fastest honest Python-family implementation of the same process the Faber
package `src/` runs: typed scalar loops under ``@njit``, float64 throughout,
with the operation order of ``reference/drone.py`` preserved expression for
expression. The reference uses only ``+ - * /`` and ``sqrt``, so its results
are correctly rounded; the same order here is bit-identical to it, and ``repr``
formatting reproduces the golden bytes exactly (see ``test_baselines.py``).

Serial by design: the golden process is a sequential bisection over two
flights per probe, so the baseline spends one core, like the Faber routes it is
benchmarked against (runner and rust). ``fly_core`` is one compiled call per
flight; the search loops stay at Python level because their overhead (a few
hundred calls) is nanoseconds against the compiled flights.

Run:  python3 mission_numba.py trace|summary|rules|all   (from this directory)
"""
from __future__ import annotations

import math
import sys

import numpy as np
from numba import njit

import scenarios as S

# The open-circuit-voltage curve as two float64 arrays (the reference's list of
# tuples, split), read by the compiled core.
OCV_SOC = np.array([s for s, _ in S.OCV_TABLE], dtype=np.float64)
OCV_VOLTS = np.array([v for _, v in S.OCV_TABLE], dtype=np.float64)

PHASE_NAMES = ("takeoff_climb", "hover", "cruise", "descend", "land", "drop_payload",
               "return_climb", "return", "return_descend", "return_land")

# Mission error codes, shared with the sweep kernel's codes: 0 ok,
# 1 pack_collapse, 2 pack_empty, 3 vortex_ring, 4 step_limit.
ERR_OK, ERR_COLLAPSE, ERR_EMPTY, ERR_VORTEX, ERR_STEP = 0, 1, 2, 3, 4

CSV_HEAD = "t_s,phase,alt_m,speed_mps,mass_kg,thrust_n,power_w,current_a,vterm_v,soc,tw_margin"


class MissionFailure(Exception):
    """Mission cannot continue; the message is the reason, as in drone.MissionError."""

    REASONS = {ERR_COLLAPSE: "pack_collapse", ERR_EMPTY: "pack_empty",
               ERR_VORTEX: "vortex_ring", ERR_STEP: "step_limit"}


def aircraft_vector(name):
    """The 17 raw aircraft fields, in the core's fixed order."""
    ac = S.AIRCRAFT[name]
    return np.array([ac["n_rotors"], ac["lost_on_motor_out"], ac["rotor_radius_m"], ac["fm"],
                     ac["k_prof"], ac["v_tip_mps"], ac["tmax_ref_n"], ac["cda_m2"], ac["eta"],
                     ac["p_avionics_w"], ac["airframe_kg"], ac["pack_kg"], ac["ns"], ac["np"],
                     ac["cell_ah"], ac["r_cell_ohm"], ac["c_cont"]], dtype=np.float64)


def mission_vector():
    """The 14 mission fields, in the core's fixed order."""
    m = S.MISSION
    return np.array([m["site_alt_m"], m["temp_c"], m["cruise_alt_m"], m["land_alt_m"],
                     m["climb_rate_mps"], m["descent_rate_mps"], m["land_rate_mps"],
                     m["hover_s"], m["drop_s"], m["speed_out_mps"], m["speed_ret_mps"],
                     m["headwind_mps"], m["start_soc"], m["dt_s"]], dtype=np.float64)


@njit(cache=False)
def _fly_core(ocv_soc, ocv_volts, prm, msn, payload, dist, fail_t, record,
              tr_t, tr_alt, tr_vg, tr_mass, tr_thrust, tr_pelec, tr_cur,
              tr_vterm, tr_soc, tr_margin, tr_phase):
    """One mission, drone.fly expression for expression.

    prm: 17 aircraft fields; msn: 14 mission fields; fail_t = inf flies
    nominal. The per-step trace fills when ``record`` is 1 (the arrays are
    preallocated to MAX_STEPS by the caller; ``tr_phase`` carries the phase
    index of each step for the host's name column).

    Returns (err, takeoff_margin, max_current, final_soc, min_margin_fail,
    min_margin, steps). The reference's ``min_margin`` is not printed anywhere
    but is kept for parity with its Stats.
    """
    PI = 3.141592653589793
    G = 9.80665
    P0 = 101325.0
    T0 = 288.15
    LAPSE = 0.0065
    R_AIR = 287.05
    RHO0 = 1.225

    # derived(ac), computed once, in the reference's order.
    area = PI * prm[2] * prm[2]
    base_kg = prm[10] + prm[11]
    r_pack = (prm[12] * prm[15]) / prm[13]
    cap_ah = prm[13] * prm[14]
    v_ref = prm[12] * 3.7
    i_limit = prm[16] * cap_ah

    n_rotors = prm[0]
    lost = prm[1]
    fm = prm[3]
    k_prof = prm[4]
    v_tip = prm[5]
    tmax_ref = prm[6]
    cda = prm[7]
    eta = prm[8]
    p_av = prm[9]
    ns = prm[12]

    site_alt = msn[0]
    temp_c = msn[1]
    dt_s = msn[13]

    # phase_table(m, dist): carry, ground, qty, rate, vg, vc, wind per phase.
    ph = np.empty((10, 8), dtype=np.float64)
    for k in range(10):
        for j in range(8):
            ph[k, j] = 0.0
    ph[0, 0], ph[0, 2], ph[0, 3], ph[0, 5] = 1.0, msn[2], msn[4], msn[4]
    ph[1, 0], ph[1, 2], ph[1, 3] = 1.0, msn[7], 1.0
    ph[2, 0], ph[2, 2], ph[2, 3], ph[2, 4], ph[2, 6] = 1.0, dist, msn[9], msn[9], msn[11]
    ph[3, 0], ph[3, 2], ph[3, 3], ph[3, 5] = 1.0, msn[2] - msn[3], msn[5], -msn[5]
    ph[4, 0], ph[4, 2], ph[4, 3], ph[4, 5] = 1.0, msn[3], msn[6], -msn[6]
    ph[5, 0], ph[5, 1], ph[5, 2], ph[5, 3] = 1.0, 1.0, msn[8], 1.0
    ph[6, 0], ph[6, 2], ph[6, 3], ph[6, 5] = 0.0, msn[2], msn[4], msn[4]
    ph[7, 0], ph[7, 2], ph[7, 3], ph[7, 4], ph[7, 6] = 0.0, dist, msn[10], msn[10], -msn[11]
    ph[8, 0], ph[8, 2], ph[8, 3], ph[8, 5] = 0.0, msn[2] - msn[3], msn[5], -msn[5]
    ph[9, 0], ph[9, 2], ph[9, 3], ph[9, 5] = 0.0, msn[3], msn[6], -msn[6]

    soc = msn[12]
    t = 0.0
    alt = 0.0
    p = 0
    q = ph[0, 2]
    takeoff_margin = 0.0
    min_margin = np.inf
    min_margin_fail = np.inf
    max_current = 0.0
    steps = 0
    nsteps = 0

    while p < 10:
        carry = ph[p, 0]
        ground = ph[p, 1]
        rate = ph[p, 3]
        vg = ph[p, 4]
        vc = ph[p, 5]
        wind = ph[p, 6]
        steps = steps + 1
        if steps > 20000:
            return ERR_STEP, takeoff_margin, max_current, soc, min_margin_fail, min_margin, nsteps
        final = q <= rate * dt_s
        if final:
            dt = q / rate
        else:
            dt = dt_s
        mass = base_kg + payload * carry
        voc = ns * _ocv(ocv_soc, ocv_volts, soc)
        failed = t >= fail_t
        h_abs = site_alt + alt
        x = 1.0 - (LAPSE * h_abs) / T0
        x2 = x * x
        x4 = x2 * x2
        pr = P0 * (x4 * x * math.sqrt(math.sqrt(x)))
        tk = (temp_c + 273.15) - LAPSE * (h_abs - site_alt)
        rho = pr / (R_AIR * tk)
        thrust = 0.0
        margin = 0.0
        p_elec = p_av
        if ground < 0.5:
            if failed:
                n_act = n_rotors - lost
            else:
                n_act = n_rotors
            weight = mass * G
            v_air = vg + wind
            drag = (0.5 * rho * cda) * (v_air * v_air)
            thrust = math.sqrt(weight * weight + drag * drag)
            t_r = thrust / n_act
            vh = math.sqrt(t_r / ((2.0 * rho) * area))
            vi = vh
            for _ in range(48):
                f = (vh * vh) / math.sqrt(v_air * v_air + (vc + vi) * (vc + vi))
                vi = 0.5 * (vi + f)
            if vc + vi <= 0.0:
                return ERR_VORTEX, takeoff_margin, max_current, soc, min_margin_fail, min_margin, nsteps
            mu = v_air / v_tip
            p_ind = n_act * ((t_r * (vc + vi)) / fm)
            p_prof = n_act * (k_prof * rho * area * (v_tip * v_tip * v_tip) * (1.0 + 4.65 * (mu * mu)))
            p_par = drag * v_air
            p_elec = (p_ind + p_prof + p_par) / eta + p_av
        disc = voc * voc - 4.0 * r_pack * p_elec
        if disc < 0.0:
            return ERR_COLLAPSE, takeoff_margin, max_current, soc, min_margin_fail, min_margin, nsteps
        cur = (voc - math.sqrt(disc)) / (2.0 * r_pack)
        vterm = voc - cur * r_pack
        if ground < 0.5:
            kv = vterm / v_ref
            tmax = tmax_ref * (kv * kv) * (rho / RHO0)
            margin = (n_act * tmax) / weight
            if steps == 1:
                takeoff_margin = margin
            if margin < min_margin:
                min_margin = margin
            if failed and margin < min_margin_fail:
                min_margin_fail = margin
        if cur > max_current:
            max_current = cur
        soc = soc - (cur * dt) / (3600.0 * cap_ah)
        if soc <= 0.0:
            return ERR_EMPTY, takeoff_margin, max_current, soc, min_margin_fail, min_margin, nsteps
        t = t + dt
        alt = alt + vc * dt
        if final:
            p = p + 1
            if p < 10:
                q = ph[p, 2]
        else:
            q = q - rate * dt
        nsteps = steps
        if record == 1:
            k = steps - 1
            tr_t[k] = t
            tr_alt[k] = alt
            tr_vg[k] = vg
            tr_mass[k] = mass
            tr_thrust[k] = thrust
            tr_pelec[k] = p_elec
            tr_cur[k] = cur
            tr_vterm[k] = vterm
            tr_soc[k] = soc
            tr_margin[k] = margin
            tr_phase[k] = p - 1 if final else p
    return ERR_OK, takeoff_margin, max_current, soc, min_margin_fail, min_margin, nsteps


@njit(cache=False)
def _ocv(ocv_soc, ocv_volts, soc_in):
    """Per-cell open-circuit voltage: first segment with soc <= s1, clamped."""
    soc = soc_in
    if soc < 0.0:
        soc = 0.0
    if soc > 1.0:
        soc = 1.0
    for i in range(7):
        s0 = ocv_soc[i]
        s1 = ocv_soc[i + 1]
        if soc <= s1:
            v0 = ocv_volts[i]
            v1 = ocv_volts[i + 1]
            return v0 + (v1 - v0) * ((soc - s0) / (s1 - s0))
    return ocv_volts[7]


def fly(name, payload, dist, fail_t=None, record=False):
    """One mission; returns the Stats dict of drone.fly (and the trace arrays
    when ``record``). Raises MissionFailure on any mission error."""
    prm = aircraft_vector(name)
    msn = mission_vector()
    ft = np.inf if fail_t is None else fail_t
    if record:
        tr = [np.empty(20000, dtype=np.float64) for _ in range(10)]
        tr.append(np.empty(20000, dtype=np.int64))
    else:
        tr = [np.empty(0, dtype=np.float64) for _ in range(10)]
        tr.append(np.empty(0, dtype=np.int64))
    rec = 1 if record else 0
    err, takeoff, curmax, soc, minf, _minm, steps = _fly_core(
        OCV_SOC, OCV_VOLTS, prm, msn, payload, dist, ft, rec, *tr)
    if err != ERR_OK:
        raise MissionFailure(MissionFailure.REASONS[err])
    st = {"takeoff_margin": takeoff, "min_margin": _minm, "min_margin_fail": minf,
          "max_current": curmax, "final_soc": soc, "steps": steps}
    if record:
        st["arrays"] = (tr[0][:steps], tr[1][:steps], tr[2][:steps], tr[3][:steps],
                        tr[4][:steps], tr[5][:steps], tr[6][:steps], tr[7][:steps],
                        tr[8][:steps], tr[9][:steps], tr[10][:steps])
    return st


def evaluate(name, payload, dist):
    """The rules of drone.evaluate: [(rule, ok, reason)] with repr reasons."""
    r, ac = S.RULES, S.AIRCRAFT[name]
    ns, np_, cell_ah, r_cell, c_cont = (ac["ns"], ac["np"], ac["cell_ah"],
                                        ac["r_cell_ohm"], ac["c_cont"])
    i_limit = c_cont * (np_ * cell_ah)
    out = []
    try:
        a = fly(name, payload, dist, None)
    except MissionFailure as e:
        return [("mission", False, "nominal flight: " + str(e))]
    out.append(("tw_takeoff", a["takeoff_margin"] >= r["tw_takeoff"],
                "takeoff T/W " + repr(a["takeoff_margin"]) + " < " + repr(r["tw_takeoff"])))
    out.append(("current_cont", a["max_current"] <= i_limit,
                "peak current " + repr(a["max_current"]) + " A > " + repr(i_limit)))
    out.append(("reserve_soc", a["final_soc"] >= r["reserve_soc"],
                "landing SoC " + repr(a["final_soc"]) + " < " + repr(r["reserve_soc"])))
    try:
        f = fly(name, payload, dist, S.FAIL_T_S)
    except MissionFailure as e:
        out.append(("margin_fail", False, "motor-out flight: " + str(e)))
        return out
    out.append(("margin_fail", f["min_margin_fail"] >= r["margin_fail"],
                "margin after failure " + repr(f["min_margin_fail"]) + " < " + repr(r["margin_fail"])))
    return out


def passes(name, payload, dist):
    return all(ok for _, ok, _ in evaluate(name, payload, dist))


def max_payload(name, dist):
    """Largest payload (to PAYLOAD_RES_KG) passing every rule; None if 0 kg fails."""
    lo, hi = 0.0, S.PAYLOAD_CAP_KG
    if not passes(name, lo, dist):
        return None
    if passes(name, hi, dist):
        return hi
    while hi - lo > S.PAYLOAD_RES_KG:
        mid = 0.5 * (lo + hi)
        if passes(name, mid, dist):
            lo = mid
        else:
            hi = mid
    return lo


def max_range(name, payload):
    """Largest one-way distance (to RANGE_RES_M) passing every rule; None if 0 m fails."""
    lo, hi = 0.0, S.RANGE_CAP_M
    if not passes(name, payload, lo):
        return None
    if passes(name, payload, hi):
        return hi
    while hi - lo > S.RANGE_RES_M:
        mid = 0.5 * (lo + hi)
        if passes(name, payload, mid):
            lo = mid
        else:
            hi = mid
    return lo


def fmt(x):
    return "none" if x is None else repr(x)


def trace_csv():
    tr = S.TRACE
    st = fly(tr["aircraft"], tr["payload_kg"], tr["distance_m"], tr["fail_t_s"], record=True)
    t, alt, vg, mass, thrust, pelec, cur, vterm, soc, margin, phase = st["arrays"]
    rows = []
    for k in range(len(t)):
        rows.append(",".join([repr(float(t[k])), PHASE_NAMES[int(phase[k])], repr(float(alt[k])),
                              repr(float(vg[k])), repr(float(mass[k])), repr(float(thrust[k])),
                              repr(float(pelec[k])), repr(float(cur[k])), repr(float(vterm[k])),
                              repr(float(soc[k])), repr(float(margin[k]))]))
    return CSV_HEAD + "\n" + "\n".join(rows) + "\n"


def summary_csv():
    lines = ["search,aircraft,payload_kg,distance_m,result"]
    for name in S.AIRCRAFT_ORDER:
        for dist in S.SUMMARY_DISTANCES_M:
            lines.append(",".join(["max_payload", name, "", repr(dist), fmt(max_payload(name, dist))]))
        for pl in S.SUMMARY_PAYLOADS_KG:
            lines.append(",".join(["max_range", name, repr(pl), "", fmt(max_range(name, pl))]))
    return "\n".join(lines) + "\n"


def rules_text():
    tr = S.TRACE
    res = evaluate(tr["aircraft"], tr["payload_kg"], tr["distance_m"])
    return "".join(n + " " + ("pass" if ok else "FAIL " + why) + "\n" for n, ok, why in res)


def run_process():
    """The whole golden process, as the Faber package's main.fab prints it:
    the three marker sections in one string."""
    return ("== trace\n" + trace_csv() + "== summary\n" + summary_csv()
            + "== rules\n" + rules_text())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"trace": trace_csv, "summary": summary_csv, "rules": rules_text, "all": run_process}
    sys.stdout.write(fns[cmd]())
