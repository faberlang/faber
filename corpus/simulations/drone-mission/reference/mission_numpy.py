"""NumPy-batched baseline for the golden mission process (trace, summary, rules).

The alternative batching strategy to ``mission_numba.py`` for the golden
process: the bisection's per-round probes (12-24 missions) advance in lockstep
as one float64 vector per step, and the single-scenario trace and rules run as
one- and two-wide batches. This is what "vectorize it with NumPy" means for a
mission-shaped workload: a global loop to the slowest mission, masked lanes,
and per-op interpreter overhead paid on every step of every batch. It produces
the same float64 bits as the reference (the operation order is
``reference/drone.py``'s, only ``+ - * /`` and ``sqrt``), so the golden bytes
are reproduced exactly (``test_baselines.py``); the measurement exists to show
why the typed-loop baseline is the honest choice — ``mission_numba`` wins by a
wide margin on this process (see bench.py and the lane report).

Run:  python3 mission_numpy.py all   (from this directory; prints the same
three marker sections as the Faber package).
"""
from __future__ import annotations

import math
import sys

import numpy as np

import scenarios as S

PHASE_NAMES = ("takeoff_climb", "hover", "cruise", "descend", "land", "drop_payload",
               "return_climb", "return", "return_descend", "return_land")
CSV_HEAD = "t_s,phase,alt_m,speed_mps,mass_kg,thrust_n,power_w,current_a,vterm_v,soc,tw_margin"

OCV_SOC = np.array([s for s, _ in S.OCV_TABLE], dtype=np.float64)
OCV_VOLTS = np.array([v for _, v in S.OCV_TABLE], dtype=np.float64)

PI = 3.141592653589793
G = 9.80665
P0 = 101325.0
T0 = 288.15
LAPSE = 0.0065
R_AIR = 287.05
RHO0 = 1.225


def _phase_matrix(dist):
    """[10, 8] phase rows: carry, ground, qty, rate, vg, vc, wind (drone.phase_table)."""
    m = S.MISSION
    rows = [
        [1.0, 0.0, m["cruise_alt_m"], m["climb_rate_mps"], 0.0, m["climb_rate_mps"], 0.0],
        [1.0, 0.0, m["hover_s"], 1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, dist, m["speed_out_mps"], m["speed_out_mps"], 0.0, m["headwind_mps"]],
        [1.0, 0.0, m["cruise_alt_m"] - m["land_alt_m"], m["descent_rate_mps"], 0.0, -m["descent_rate_mps"], 0.0],
        [1.0, 0.0, m["land_alt_m"], m["land_rate_mps"], 0.0, -m["land_rate_mps"], 0.0],
        [1.0, 1.0, m["drop_s"], 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, m["cruise_alt_m"], m["climb_rate_mps"], 0.0, m["climb_rate_mps"], 0.0],
        [0.0, 0.0, dist, m["speed_ret_mps"], m["speed_ret_mps"], 0.0, -m["headwind_mps"]],
        [0.0, 0.0, m["cruise_alt_m"] - m["land_alt_m"], m["descent_rate_mps"], 0.0, -m["descent_rate_mps"], 0.0],
        [0.0, 0.0, m["land_alt_m"], m["land_rate_mps"], 0.0, -m["land_rate_mps"], 0.0],
    ]
    ph = np.zeros((10, 8), dtype=np.float64)
    for r, row in enumerate(rows):
        ph[r, :7] = row
    return ph


def _fly(name, payloads, dists, fail_ts, record=False):
    """Lockstep drone.fly over same-length probe lists.

    Returns per-probe dicts with the drone.fly Stats fields plus, when
    ``record``, per-probe trace column arrays (t, alt, vg, mass, thrust,
    p_elec, cur, vterm, soc, margin, phase id) trimmed to the probe's step
    count. Missions that hit an error carry ``err`` as the drone.py reason
    string; their stats are dead, as in the reference.
    """
    ac = S.AIRCRAFT[name]
    n = len(payloads)
    area = PI * ac["rotor_radius_m"] * ac["rotor_radius_m"]
    base_kg = ac["airframe_kg"] + ac["pack_kg"]
    r_pack = (ac["ns"] * ac["r_cell_ohm"]) / ac["np"]
    cap_ah = ac["np"] * ac["cell_ah"]
    v_ref = ac["ns"] * S.V_NOMINAL_CELL

    pay = np.array(payloads, dtype=np.float64)
    dst = np.array(dists, dtype=np.float64)
    ft = np.array([math.inf if f is None else f for f in fail_ts], dtype=np.float64)
    m = S.MISSION

    ph = np.zeros((10, 8), dtype=np.float64)
    ph[:, :7] = _phase_matrix(0.0)[:, :7]
    ph[2, 2] = 0.0
    ph[7, 2] = 0.0
    d_per_lane = dst

    with np.errstate(divide="ignore", invalid="ignore"):
        return _fly_inner(ac, n, area, base_kg, r_pack, cap_ah, v_ref,
                          pay, dst, ft, m, ph, d_per_lane, record)


def _fly_inner(ac, n, area, base_kg, r_pack, cap_ah, v_ref,
               pay, dst, ft, m, ph, d_per_lane, record):
    """Body of _fly; runs under errstate so masked ground lanes may divide by
    their zeroed weight (the result is always selected away by np.where)."""
    soc = np.full(n, m["start_soc"], dtype=np.float64)
    t = np.zeros(n)
    alt = np.zeros(n)
    p = np.zeros(n, dtype=np.int32)
    q = np.full(n, m["cruise_alt_m"], dtype=np.float64)
    err = [""] * n
    takeoff_margin = np.zeros(n)
    min_margin = np.full(n, np.inf)
    min_margin_fail = np.full(n, np.inf)
    max_current = np.zeros(n)
    steps = 0
    rec = [[] for _ in range(11)] if record else None

    for _global in range(20000):
        active = p < 10
        if not active.any():
            break
        steps += 1
        if steps > 20000:
            for i in np.nonzero(active & (np.array(err) == ""))[0]:
                err[i] = "step_limit"
            break
        pi = np.minimum(p, 9)
        carry, ground = ph[pi, 0], ph[pi, 1]
        rate, vg, vc, wind = ph[pi, 3], ph[pi, 4], ph[pi, 5], ph[pi, 6]
        final = q <= rate * m["dt_s"]
        dt = np.where(final, q / rate, m["dt_s"])
        mass = base_kg + pay * carry
        # drone.ocv: first segment with soc <= s1, clamped to 0..1.
        sc = np.clip(soc, 0.0, 1.0)
        k = np.minimum(np.searchsorted(OCV_SOC[1:], sc, side="left"), 6)
        voc = ac["ns"] * (OCV_VOLTS[k] + (OCV_VOLTS[k + 1] - OCV_VOLTS[k])
                          * ((sc - OCV_SOC[k]) / (OCV_SOC[k + 1] - OCV_SOC[k])))
        failed = t >= ft
        h_abs = m["site_alt_m"] + alt
        x = 1.0 - (LAPSE * h_abs) / T0
        x2 = x * x
        x4 = x2 * x2
        pr = P0 * (x4 * x * np.sqrt(np.sqrt(x)))
        tk = (m["temp_c"] + 273.15) - LAPSE * (h_abs - m["site_alt_m"])
        rho = pr / (R_AIR * tk)

        n_act = np.where(failed, ac["n_rotors"] - ac["lost_on_motor_out"], ac["n_rotors"])
        weight = mass * G
        v_air = vg + wind
        drag = (0.5 * rho * ac["cda_m2"]) * (v_air * v_air)
        thrust = np.sqrt(weight * weight + drag * drag)
        t_r = thrust / n_act
        vh = np.sqrt(t_r / ((2.0 * rho) * area))
        vi = vh.copy()
        for _g in range(48):
            f = (vh * vh) / np.sqrt(v_air * v_air + (vc + vi) * (vc + vi))
            vi = 0.5 * (vi + f)
        airborne = ground < 0.5
        vortex = airborne & (vc + vi <= 0.0)
        mu = v_air / ac["v_tip_mps"]
        p_ind = n_act * ((t_r * (vc + vi)) / ac["fm"])
        p_prof = n_act * (ac["k_prof"] * rho * area * (ac["v_tip_mps"] * ac["v_tip_mps"] * ac["v_tip_mps"])
                          * (1.0 + 4.65 * (mu * mu)))
        p_par = drag * v_air
        p_elec = np.where(airborne, (p_ind + p_prof + p_par) / ac["eta"] + ac["p_avionics_w"],
                          ac["p_avionics_w"])
        thrust = np.where(airborne, thrust, 0.0)
        weight = np.where(airborne, weight, 0.0)

        disc = voc * voc - 4.0 * r_pack * p_elec
        collapse = disc < 0.0
        cur = (voc - np.sqrt(np.where(collapse, 0.0, disc))) / (2.0 * r_pack)
        vterm = voc - cur * r_pack
        kv = vterm / v_ref
        tmax = ac["tmax_ref_n"] * (kv * kv) * (rho / RHO0)
        margin = np.where(airborne, (n_act * tmax) / weight, 0.0)
        guarding = active & ~vortex & ~collapse
        takeoff_margin = np.where(guarding & airborne & (steps == 1), margin, takeoff_margin)
        min_margin = np.where(guarding & airborne & (margin < min_margin), margin, min_margin)
        min_margin_fail = np.where(guarding & airborne & failed & (margin < min_margin_fail),
                                   margin, min_margin_fail)
        max_current = np.where(guarding & (cur > max_current), cur, max_current)
        soc_n = soc - (cur * dt) / (3600.0 * cap_ah)
        empty = soc_n <= 0.0

        new_err = np.array(err, dtype=object)
        for i in np.nonzero(active & vortex)[0]:
            new_err[i] = "vortex_ring"
        for i in np.nonzero(active & ~vortex & collapse)[0]:
            new_err[i] = "pack_collapse"
        for i in np.nonzero(active & ~vortex & ~collapse & empty)[0]:
            new_err[i] = "pack_empty"
        err = list(new_err)

        commit = guarding & ~empty
        soc = np.where(commit, soc_n, soc)
        t = np.where(commit, t + dt, t)
        alt = np.where(commit, alt + vc * dt, alt)
        p_next = np.where(final, p + 1, p)
        q_next = np.where((p_next == 2) | (p_next == 7), d_per_lane, ph[np.minimum(p_next, 9), 2])
        q = np.where(commit & final, q_next, q)
        q = np.where(commit & ~final, q - rate * dt, q)
        p = np.where(commit, p_next, p)
        if record:
            phase_id = np.where(final, p - 1, p)
            for col, arr in enumerate((t, alt, vg, mass, thrust, p_elec, cur, vterm, soc,
                                       margin)):
                rec[col].append(arr.copy())
            rec[10].append(phase_id.copy())

    out = []
    for i in range(n):
        st = {"takeoff_margin": float(takeoff_margin[i]), "min_margin": float(min_margin[i]),
              "min_margin_fail": float(min_margin_fail[i]), "max_current": float(max_current[i]),
              "final_soc": float(soc[i]), "steps": int(steps)}
        if err[i]:
            st["err"] = err[i]
        if record:
            # Column j for this probe: its value in each recorded step.
            st["arrays"] = tuple(np.array([step[i] for step in rec[j]]) for j in range(11))
        out.append(st)
    return out



def fly(name, payload, dist, fail_t=None, record=False):
    """Single-flight drone.fly shape; raises MissionError semantics via err."""
    return _fly(name, [payload], [dist], [fail_t], record=record)[0]


def evaluate(name, payload, dist):
    """drone.evaluate: [(rule, ok, reason)] with repr reasons."""
    r, ac = S.RULES, S.AIRCRAFT[name]
    i_limit = ac["c_cont"] * (ac["np"] * ac["cell_ah"])
    out = []
    a = fly(name, payload, dist, None)
    if "err" in a:
        return [("mission", False, "nominal flight: " + a["err"])]
    out.append(("tw_takeoff", a["takeoff_margin"] >= r["tw_takeoff"],
                "takeoff T/W " + repr(a["takeoff_margin"]) + " < " + repr(r["tw_takeoff"])))
    out.append(("current_cont", a["max_current"] <= i_limit,
                "peak current " + repr(a["max_current"]) + " A > " + repr(i_limit)))
    out.append(("reserve_soc", a["final_soc"] >= r["reserve_soc"],
                "landing SoC " + repr(a["final_soc"]) + " < " + repr(r["reserve_soc"])))
    f = fly(name, payload, dist, S.FAIL_T_S)
    if "err" in f:
        out.append(("margin_fail", False, "motor-out flight: " + f["err"]))
        return out
    out.append(("margin_fail", f["min_margin_fail"] >= r["margin_fail"],
                "margin after failure " + repr(f["min_margin_fail"]) + " < " + repr(r["margin_fail"])))
    return out


def passes(name, payload, dist):
    return all(ok for _, ok, _ in evaluate(name, payload, dist))


def passes_batch(name, payloads, dists):
    """Pass flags for same-length probe batches: one lockstep nominal pass and
    one lockstep motor-out pass, then the rules on the stats."""
    r, ac = S.RULES, S.AIRCRAFT[name]
    i_limit = ac["c_cont"] * (ac["np"] * ac["cell_ah"])
    n = len(payloads)
    a = _fly(name, payloads, dists, [None] * n)
    f = _fly(name, payloads, dists, [S.FAIL_T_S] * n)
    ok = []
    for i in range(n):
        ok.append("err" not in a[i] and "err" not in f[i]
                  and a[i]["takeoff_margin"] >= r["tw_takeoff"]
                  and a[i]["max_current"] <= i_limit
                  and a[i]["final_soc"] >= r["reserve_soc"]
                  and f[i]["min_margin_fail"] >= r["margin_fail"])
    return ok


def max_payload(name, dist):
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


def max_payload_batch(name, dist):
    """The search with its probes lockstep-batched per round: endpoints first,
    then every live search's mid in one batch per round."""
    lo, hi = 0.0, S.PAYLOAD_CAP_KG
    flags = passes_batch(name, [lo, hi], [dist, dist])
    if not flags[0]:
        return None
    if flags[1]:
        return hi
    while hi - lo > S.PAYLOAD_RES_KG:
        mid = 0.5 * (lo + hi)
        if passes_batch(name, [mid], [dist])[0]:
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
            lines.append(",".join(["max_payload", name, "", repr(dist), fmt(max_payload_batch(name, dist))]))
        for pl in S.SUMMARY_PAYLOADS_KG:
            lines.append(",".join(["max_range", name, repr(pl), "", fmt(max_range(name, pl))]))
    return "\n".join(lines) + "\n"


def rules_text():
    tr = S.TRACE
    res = evaluate(tr["aircraft"], tr["payload_kg"], tr["distance_m"])
    return "".join(n + " " + ("pass" if ok else "FAIL " + why) + "\n" for n, ok, why in res)


def run_process():
    return ("== trace\n" + trace_csv() + "== summary\n" + summary_csv()
            + "== rules\n" + rules_text())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"trace": trace_csv, "summary": summary_csv, "rules": rules_text, "all": run_process}
    sys.stdout.write(fns[cmd]())
