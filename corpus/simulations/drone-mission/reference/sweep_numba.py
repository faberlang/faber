"""Numba baseline for the device sweep process (grid launch and batched bisection).

The same process ``src/sweep.fab`` runs: one launch where every lane flies one
scenario (nominal plus motor-out mission, then the rules) over the fixed
972-scenario grid, and the 12-search batched bisection with the search state in
float64 on the host. The kernel here is a ``@njit(parallel=True)`` typed loop
(``prange`` over scenarios), float32 throughout, ported expression for
expression from ``src/sweep_kernel.fab`` — whose own port contract is the
operation order of ``reference/drone.py``. Only ``+ - * /`` and ``sqrt`` are
used, so every f32 result is correctly rounded and the per-lane arithmetic is
bit-identical to the CPU device kernel; agreement is checked by
``test_baselines.py`` and, against the f64 scalar reference, by the existing
``sweep_compare.py`` contract (flags and codes exact; statistics within its
stated tolerances).

Scenarios parallelize cleanly (one vehicle per lane, no cross-lane state), so
``prange`` is the honest shape here; the bisection itself stays a host loop of
small launches, like ``sweep.fab``. Verify actual parallelism by CPU time
against wall time when quoting thread counts (Numba trap: prange can run
serially).

Run:  python3 sweep_numba.py grid|bisect   (from this directory; prints the
same sections as sweep.fab minus the `== time` section).
"""
from __future__ import annotations

import sys

import numpy as np
from numba import njit, prange

import scenarios as S

F = np.float32

AIRCRAFT_NAMES = ("quad", "octo")

CSV_HEAD = "scenario,aircraft,payload_kg,distance_m,ok,err_nom,err_fail,takeoff_margin,max_current,final_soc,min_margin_fail"

# Error codes, the sweep kernel's: 0 ok, 1 pack_collapse, 2 pack_empty,
# 3 vortex_ring, 4 step_limit.


def param_table():
    """[2, 16] aircraft constants: raw fields then derived, computed in float64
    in the reference's derived() order and rounded to f32 once (sweep.fab
    aircraft_row)."""
    prm = np.empty((2, 16), dtype=np.float32)
    for r, name in enumerate(S.AIRCRAFT_ORDER):
        ac = S.AIRCRAFT[name]
        area = np.pi * ac["rotor_radius_m"] * ac["rotor_radius_m"]
        cap = ac["np"] * ac["cell_ah"]
        row = [ac["n_rotors"], ac["lost_on_motor_out"], ac["fm"], ac["k_prof"],
               ac["v_tip_mps"], ac["tmax_ref_n"], ac["cda_m2"], ac["eta"],
               ac["p_avionics_w"], ac["ns"], area, ac["airframe_kg"] + ac["pack_kg"],
               (ac["ns"] * ac["r_cell_ohm"]) / ac["np"], cap,
               ac["ns"] * S.V_NOMINAL_CELL, ac["c_cont"] * cap]
        prm[r, :] = row
    return prm


def phase_table():
    """[10, 8] phase table; the cruise and return quantities are the lane's
    distance, so those rows hold 0 (sweep.fab phase_table)."""
    m = S.MISSION
    rows = [
        [1.0, 0.0, m["cruise_alt_m"], m["climb_rate_mps"], 0.0, m["climb_rate_mps"], 0.0],
        [1.0, 0.0, m["hover_s"], 1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, m["speed_out_mps"], m["speed_out_mps"], 0.0, m["headwind_mps"]],
        [1.0, 0.0, m["cruise_alt_m"] - m["land_alt_m"], m["descent_rate_mps"], 0.0, -m["descent_rate_mps"], 0.0],
        [1.0, 0.0, m["land_alt_m"], m["land_rate_mps"], 0.0, -m["land_rate_mps"], 0.0],
        [1.0, 1.0, m["drop_s"], 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, m["cruise_alt_m"], m["climb_rate_mps"], 0.0, m["climb_rate_mps"], 0.0],
        [0.0, 0.0, 0.0, m["speed_ret_mps"], m["speed_ret_mps"], 0.0, -m["headwind_mps"]],
        [0.0, 0.0, m["cruise_alt_m"] - m["land_alt_m"], m["descent_rate_mps"], 0.0, -m["descent_rate_mps"], 0.0],
        [0.0, 0.0, m["land_alt_m"], m["land_rate_mps"], 0.0, -m["land_rate_mps"], 0.0],
    ]
    ph = np.zeros((10, 8), dtype=np.float32)
    for r, row in enumerate(rows):
        ph[r, :7] = row
    return ph


def ocv_tables():
    return (np.array([s for s, _ in S.OCV_TABLE], dtype=np.float32),
            np.array([v for _, v in S.OCV_TABLE], dtype=np.float32))


def env_table():
    m = S.MISSION
    return np.array([m["site_alt_m"], m["temp_c"], m["start_soc"], m["dt_s"],
                     S.FAIL_T_S, S.RULES["tw_takeoff"], S.RULES["reserve_soc"],
                     S.RULES["margin_fail"]], dtype=np.float32)


def grid_scenarios():
    """The fixed 972-scenario grid in sweep.fab mode-0 order, as float32
    input tensors (payload and distance computed in float64, then rounded)."""
    pays, dists, acs, task = [], [], [], []
    for a in range(2):
        for di in range(3):
            for k in range(33):
                pays.append(F(k * 0.5))
                dists.append(F(S.SUMMARY_DISTANCES_M[di]))
                acs.append(np.int32(a))
                task.append(a * 6 + di)
        for pi in range(3):
            for k in range(129):
                pays.append(F(S.SUMMARY_PAYLOADS_KG[pi]))
                dists.append(F(k * 50.0))
                acs.append(np.int32(a))
                task.append(a * 6 + 3 + pi)
    n = len(pays)
    assert n == 972, n
    return (np.array(pays), np.array(dists), np.array(acs, dtype=np.int32), task)


@njit(cache=False)
def _lane(pay, dist, a, prm, ph, ocv_soc, ocv_volts, env):
    """One scenario, sweep_kernel.fab's lane body expression for expression in
    float32. Returns (ok, err_nom, err_fail, takeoff, curmax, final_soc, minf)."""
    one = F(1.0)
    if a < 0:
        a = 0
    if a > 1000:
        a = 1000
    f32_dist = dist
    n_rotors = prm[a, 0]
    lost = prm[a, 1]
    fm = prm[a, 2]
    k_prof = prm[a, 3]
    v_tip = prm[a, 4]
    tmax_ref = prm[a, 5]
    cda = prm[a, 6]
    eta = prm[a, 7]
    p_av = prm[a, 8]
    ns = prm[a, 9]
    area = prm[a, 10]
    base_kg = prm[a, 11]
    r_pack = prm[a, 12]
    cap_ah = prm[a, 13]
    v_ref = prm[a, 14]
    i_limit = prm[a, 15]
    site_alt = env[0]
    temp_c = env[1]
    dts = env[3]
    fail_t = env[4]

    n_ok = False
    f_ok = False
    s_take = F(0.0)
    s_cur = F(0.0)
    s_soc = F(0.0)
    s_minf = F(np.inf)

    for flight in range(2):
        soc = env[2]
        t = F(0.0)
        alt = F(0.0)
        p = 0
        q = ph[0, 2]
        err = 0
        steps = 0
        take = F(0.0)
        minf = F(np.inf)
        curmax = F(0.0)

        while p < 10 and err == 0:
            steps = steps + 1
            if steps > 20000:
                err = 4
            else:
                carry = ph[p, 0]
                ground = ph[p, 1]
                rate = ph[p, 3]
                vg = ph[p, 4]
                vc = ph[p, 5]
                wind = ph[p, 6]
                if q <= rate * dts:
                    final = True
                else:
                    final = False
                if final:
                    dt = q / rate
                else:
                    dt = dts
                mass = base_kg + pay * carry

                # Open-circuit voltage: first segment with soc <= s1 (clamped).
                sc = soc
                if sc < F(0.0):
                    sc = F(0.0)
                if sc > one:
                    sc = one
                cell = ocv_volts[7]
                k = 0
                seek = 1
                while k < 7 and seek == 1:
                    s0 = ocv_soc[k]
                    s1 = ocv_soc[k + 1]
                    v0 = ocv_volts[k]
                    v1 = ocv_volts[k + 1]
                    if sc <= s1:
                        cell = v0 + (v1 - v0) * ((sc - s0) / (s1 - s0))
                        seek = 0
                    k = k + 1
                voc = ns * cell
                if flight == 1 and t >= fail_t:
                    failed = True
                else:
                    failed = False

                # Air density at the step-start altitude.
                h_abs = site_alt + alt
                x = F(1.0) - F(0.0065) * h_abs / F(288.15)
                x2 = x * x
                x4 = x2 * x2
                pr = F(101325.0) * (x4 * x * np.sqrt(np.sqrt(x)))
                tk = temp_c + F(273.15) - F(0.0065) * (h_abs - site_alt)
                rho = pr / (F(287.05) * tk)

                n_act = n_rotors
                if failed:
                    n_act = n_rotors - lost
                weight = F(0.0)
                p_elec = p_av
                if ground < F(0.5):
                    weight = mass * F(9.80665)
                    v_air = vg + wind
                    drag = F(0.5) * rho * cda * (v_air * v_air)
                    thrust = np.sqrt(weight * weight + drag * drag)
                    t_r = thrust / n_act
                    vh = np.sqrt(t_r / (F(2.0) * rho * area))
                    vi = vh
                    for g in range(48):
                        f = (vh * vh) / np.sqrt(v_air * v_air + (vc + vi) * (vc + vi))
                        vi = F(0.5) * (vi + f)
                    if vc + vi <= F(0.0):
                        err = 3
                    else:
                        mu = v_air / v_tip
                        p_ind = n_act * (t_r * (vc + vi) / fm)
                        p_prof = n_act * (k_prof * rho * area * (v_tip * v_tip * v_tip) * (one + F(4.65) * (mu * mu)))
                        p_par = drag * v_air
                        p_elec = (p_ind + p_prof + p_par) / eta + p_av
                if err == 0:
                    disc = voc * voc - F(4.0) * r_pack * p_elec
                    if disc < F(0.0):
                        err = 1
                    else:
                        cur = (voc - np.sqrt(disc)) / (F(2.0) * r_pack)
                        vterm = voc - cur * r_pack
                        if ground < F(0.5):
                            kv = vterm / v_ref
                            tmax = tmax_ref * (kv * kv) * (rho / F(1.225))
                            margin = n_act * tmax / weight
                            if steps == 1:
                                take = margin
                            if failed and margin < minf:
                                minf = margin
                        if cur > curmax:
                            curmax = cur
                        soc_n = soc - cur * dt / (F(3600.0) * cap_ah)
                        if soc_n <= F(0.0):
                            err = 2
                        else:
                            soc = soc_n
                            t = t + dt
                            alt = alt + vc * dt
                            if final:
                                p = p + 1
                                if p < 10:
                                    q = ph[p, 2]
                                    if p == 2 or p == 7:
                                        q = f32_dist
                            else:
                                q = q - rate * dt
        code = 0
        if err == 1:
            code = 1
        if err == 2:
            code = 2
        if err == 3:
            code = 3
        if err == 4:
            code = 4
        if flight == 0:
            n_ok = err == 0
            err_nom = code
            s_take = take
            s_cur = curmax
            s_soc = soc
        else:
            f_ok = err == 0
            err_fail = code
            s_minf = minf

    ok = 0
    if n_ok and f_ok and s_take >= env[5] and s_cur <= i_limit and s_soc >= env[6] and s_minf >= env[7]:
        ok = 1
    return ok, err_nom, err_fail, s_take, s_cur, s_soc, s_minf


@njit(parallel=True, cache=False)
def fly_scenarios(pay, dist, acx, prm, ph, ocv_soc, ocv_volts, env,
                  out_ok, out_en, out_ef, out_tk, out_cu, out_so, out_mf):
    """One launch: every lane flies its scenario (nominal + motor-out) and
    judges the rules. prange over scenarios; no cross-lane state."""
    n = pay.shape[0]
    for i in prange(n):
        ok, en, ef, tk, cu, so, mf = _lane(pay[i], dist[i], acx[i], prm, ph,
                                           ocv_soc, ocv_volts, env)
        out_ok[i] = ok
        out_en[i] = en
        out_ef[i] = ef
        out_tk[i] = tk
        out_cu[i] = cu
        out_so[i] = so
        out_mf[i] = mf


def probe(ac_list, pay_list, dist_list, prm, ph, ocv_soc, ocv_volts, env):
    """One probe batch: pass flags of the given scenarios (host readback)."""
    n = len(ac_list)
    t_pay = np.array(pay_list, dtype=np.float32)
    t_dist = np.array(dist_list, dtype=np.float32)
    t_ac = np.array(ac_list, dtype=np.int32)
    out = [np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int32),
           np.empty(n, dtype=np.int32), np.empty(n, dtype=np.float32),
           np.empty(n, dtype=np.float32), np.empty(n, dtype=np.float32),
           np.empty(n, dtype=np.float32)]
    fly_scenarios(t_pay, t_dist, t_ac, prm, ph, ocv_soc, ocv_volts, env, *out)
    return out[0].tolist()


def bisect(prm, ph, ocv_soc, ocv_volts, env):
    """The 12 searches as one batched bisection: task = 6*aircraft +
    (0..2 max_payload at the 3 distances | 3..5 max_range at the 3 payloads).
    The search state (lo, hi) is float64 on the host, probes are f32 — the
    sweep.fab bisect exactly."""
    t_ac, t_pay, fixed, lo, hi, res = [], [], [], [], [], []
    for a in range(2):
        for d in S.SUMMARY_DISTANCES_M:
            t_ac.append(a)
            t_pay.append(True)
            fixed.append(d)
            lo.append(0.0)
            hi.append(S.PAYLOAD_CAP_KG)
            res.append(S.PAYLOAD_RES_KG)
        for p in S.SUMMARY_PAYLOADS_KG:
            t_ac.append(a)
            t_pay.append(False)
            fixed.append(p)
            lo.append(0.0)
            hi.append(S.RANGE_CAP_M)
            res.append(S.RANGE_RES_M)
    n = len(t_ac)
    a0, p0, d0 = [], [], []
    for side in range(2):
        for t in range(n):
            x = lo[t] if side == 0 else hi[t]
            a0.append(t_ac[t])
            p0.append(x if t_pay[t] else fixed[t])
            d0.append(fixed[t] if t_pay[t] else x)
    f0 = probe(a0, p0, d0, prm, ph, ocv_soc, ocv_volts, env)
    searching = True
    while searching:
        mids, pa, pp, pd = [], [], [], []
        any_searching = False
        for t in range(n):
            mid = 0.5 * (lo[t] + hi[t])
            mids.append(mid)
            pa.append(t_ac[t])
            pp.append(mid if t_pay[t] else fixed[t])
            pd.append(fixed[t] if t_pay[t] else mid)
            if hi[t] - lo[t] > res[t]:
                any_searching = True
        if any_searching:
            fl = probe(pa, pp, pd, prm, ph, ocv_soc, ocv_volts, env)
            for t in range(n):
                if hi[t] - lo[t] > res[t]:
                    if fl[t] == 1:
                        lo[t] = mids[t]
                    else:
                        hi[t] = mids[t]
        else:
            searching = False
    out = []
    for t in range(n):
        if f0[t] == 0:
            out.append(None)
        else:
            out.append(hi[t] if f0[n + t] == 1 else lo[t])
    return out


def grid(prm, ph, ocv_soc, ocv_volts, env):
    """Mode 0: the whole grid in one launch, then the 12 answers read off it."""
    pay, dist, acx, task = grid_scenarios()
    n = pay.shape[0]
    out = [np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int32),
           np.empty(n, dtype=np.int32), np.empty(n, dtype=np.float32),
           np.empty(n, dtype=np.float32), np.empty(n, dtype=np.float32),
           np.empty(n, dtype=np.float32)]
    fly_scenarios(pay, dist, acx, prm, ph, ocv_soc, ocv_volts, env, *out)
    best = [None] * 12
    for i in range(n):
        if out[0][i] == 1:
            t = task[i]
            x = float(pay[i]) if t % 6 < 3 else float(dist[i])
            cur = best[t] if best[t] is not None else -1.0
            if x > cur:
                best[t] = x
    return pay, dist, acx, out, best


def num32(v):
    """One f32 in its shortest round-trip text, as the sweep prints it.
    Positional always (the language's formatter never uses scientific
    notation); numpy's str() would print small magnitudes as 4.648592e-05."""
    return np.format_float_positional(F(v), unique=True, trim="0")


def fmt(x):
    return "none" if x is None else repr(x)


def summary_lines(answers):
    lines = ["search,aircraft,payload_kg,distance_m,result"]
    for a in range(2):
        for k in range(3):
            lines.append("max_payload," + AIRCRAFT_NAMES[a] + ",," + repr(S.SUMMARY_DISTANCES_M[k])
                         + "," + fmt(answers[a * 6 + k]))
        for k in range(3):
            lines.append("max_range," + AIRCRAFT_NAMES[a] + "," + repr(S.SUMMARY_PAYLOADS_KG[k])
                         + ",," + fmt(answers[a * 6 + 3 + k]))
    return lines


def grid_output(prm=None, ph=None, ocv_soc=None, ocv_volts=None, env=None):
    """The mode-0 sections (scenarios CSV and summary), as one string."""
    prm = param_table() if prm is None else prm
    ph = phase_table() if ph is None else ph
    ocv_soc, ocv_volts = ocv_tables() if ocv_soc is None else (ocv_soc, ocv_volts)
    env = env_table() if env is None else env
    pay, dist, acx, out, best = grid(prm, ph, ocv_soc, ocv_volts, env)
    names = ("quad", "octo")
    lines = ["== scenarios", CSV_HEAD]
    for i in range(pay.shape[0]):
        lines.append(",".join([
            str(i), names[int(acx[i])], num32(pay[i]), num32(dist[i]),
            str(int(out[0][i])), str(int(out[1][i])), str(int(out[2][i])),
            num32(out[3][i]), num32(out[4][i]), num32(out[5][i]), num32(out[6][i]),
        ]))
    lines.append("== summary")
    lines.extend(summary_lines(best))
    return "\n".join(lines) + "\n"


def bisect_output(prm=None, ph=None, ocv_soc=None, ocv_volts=None, env=None):
    """The mode-1 summary section, as one string."""
    prm = param_table() if prm is None else prm
    ph = phase_table() if ph is None else ph
    ocv_soc, ocv_volts = ocv_tables() if ocv_soc is None else (ocv_soc, ocv_volts)
    env = env_table() if env is None else env
    answers = bisect(prm, ph, ocv_soc, ocv_volts, env)
    return "== summary\n" + "\n".join(summary_lines(answers)) + "\n"


def launch_grid_once(prm, ph, ocv_soc, ocv_volts, env):
    """One grid launch, outputs discarded; the unit the timing harness repeats
    (the scope of sweep.fab's `sweep,N,<seconds>` line)."""
    pay, dist, acx, _task = grid_scenarios()
    n = pay.shape[0]
    out = [np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int32),
           np.empty(n, dtype=np.int32), np.empty(n, dtype=np.float32),
           np.empty(n, dtype=np.float32), np.empty(n, dtype=np.float32),
           np.empty(n, dtype=np.float32)]
    fly_scenarios(pay, dist, acx, prm, ph, ocv_soc, ocv_volts, env, *out)
    return out[0]


def launch_bisect_once(prm, ph, ocv_soc, ocv_volts, env):
    """One whole bisection; the scope of sweep.fab's `bisect,N,<seconds>` line."""
    return bisect(prm, ph, ocv_soc, ocv_volts, env)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "grid"
    if cmd == "grid":
        sys.stdout.write(grid_output())
    else:
        sys.stdout.write(bisect_output())
