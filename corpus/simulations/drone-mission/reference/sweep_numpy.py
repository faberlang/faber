"""NumPy-batched baseline for the device sweep's grid process.

The alternative batching strategy to ``sweep_numba.py``: all 972 scenarios
advance in lockstep as one (972,)-wide float32 vector per step, with per-lane
mission state (phase, SoC, altitude, error code) held in arrays and finished
lanes masked. This is the shape mission workloads are usually forced into when
the only tool is NumPy: the data-dependent ``while`` per lane becomes a global
loop to the slowest lane, and completed lanes keep costing masked arithmetic.
The point of this module is to measure that cost against typed loops —
``sweep_numba.py`` wins on this workload; see bench.py and the lane report.

The per-lane arithmetic is the same expression order as the kernel
(``sweep_kernel.fab``), so active-lane results are the same f32 bits as the
typed-loop baseline; the grid outputs match byte for byte (see
``test_baselines.py``).

Only the grid (mode 0) is lockstep-batched here: the bisection is a host loop
of 12-wide launches, which NumPy cannot usefully batch further — share it from
``sweep_numba`` by passing this module's launcher.

Run:  python3 sweep_numpy.py grid   (from this directory).
"""
from __future__ import annotations

import sys

import numpy as np

import scenarios as S

F = np.float32
AIRCRAFT_NAMES = ("quad", "octo")
CSV_HEAD = "scenario,aircraft,payload_kg,distance_m,ok,err_nom,err_fail,takeoff_margin,max_current,final_soc,min_margin_fail"


def _tables():
    """The f32 constant tables, shared with sweep_numba."""
    import sweep_numba as nb

    return nb.param_table(), nb.phase_table(), *nb.ocv_tables(), nb.env_table()


def _fly_lockstep(pay, dist, acx, prm, ph, ocv_soc, ocv_volts, env, motor_out):
    """All lanes fly one mission in lockstep, float32, kernel operation order.

    Returns per-lane (err, takeoff, curmax, final_soc, minf) arrays. ``err`` is
    the kernel's error code (0 ok); lanes keep their state frozen after they
    error or finish, exactly like the kernel's ``while p < 10 and err == 0``.
    ``motor_out`` applies the failure at t >= fail_t (flight 2 of the kernel).
    """
    n = pay.shape[0]
    # Per-aircraft constant vectors, gathered per lane (acx in {0, 1}).
    n_rotors = prm[acx, 0]
    lost = prm[acx, 1]
    fm = prm[acx, 2]
    k_prof = prm[acx, 3]
    v_tip = prm[acx, 4]
    tmax_ref = prm[acx, 5]
    cda = prm[acx, 6]
    eta = prm[acx, 7]
    p_av = prm[acx, 8]
    ns = prm[acx, 9]
    area = prm[acx, 10]
    base_kg = prm[acx, 11]
    r_pack = prm[acx, 12]
    cap_ah = prm[acx, 13]
    v_ref = prm[acx, 14]
    i_limit = prm[acx, 15]

    soc = np.full(n, env[2], dtype=np.float32)
    t = np.zeros(n, dtype=np.float32)
    alt = np.zeros(n, dtype=np.float32)
    p = np.zeros(n, dtype=np.int32)
    q = np.full(n, ph[0, 2], dtype=np.float32)
    err = np.zeros(n, dtype=np.int32)
    steps = 0
    take = np.zeros(n, dtype=np.float32)
    minf = np.full(n, np.float32(np.inf), dtype=np.float32)
    curmax = np.zeros(n, dtype=np.float32)

    one = F(1.0)
    for _global in range(20000):
        active = (p < 10) & (err == 0)
        if not active.any():
            break
        steps += 1
        pi = np.minimum(p, 9)  # finished lanes gather row 9 and stay masked
        carry = ph[pi, 0]
        ground = ph[pi, 1]
        rate = ph[pi, 3]
        vg = ph[pi, 4]
        vc = ph[pi, 5]
        wind = ph[pi, 6]
        final = q <= rate * env[3]
        dt = np.where(final, q / rate, env[3])
        mass = base_kg + pay * carry

        # Open-circuit voltage: first segment with soc <= s1 (clamped).
        sc = np.clip(soc, F(0.0), one)
        # searchsorted on the ascending segment ends; the kernel's linear scan
        # visits the same segment for every in-range sc (k stays in 0..6).
        k = np.minimum(np.searchsorted(ocv_soc[1:], sc, side="left"), 6)
        s0 = ocv_soc[k]
        s1 = ocv_soc[k + 1]
        v0 = ocv_volts[k]
        v1 = ocv_volts[k + 1]
        cell = v0 + (v1 - v0) * ((sc - s0) / (s1 - s0))
        voc = ns * cell
        failed = motor_out & (t >= env[4])

        h_abs = env[0] + alt
        x = F(1.0) - F(0.0065) * h_abs / F(288.15)
        x2 = x * x
        x4 = x2 * x2
        pr = F(101325.0) * (x4 * x * np.sqrt(np.sqrt(x)))
        tk = env[1] + F(273.15) - F(0.0065) * (h_abs - env[0])
        rho = pr / (F(287.05) * tk)

        n_act = np.where(failed, n_rotors - lost, n_rotors)
        weight = (base_kg + pay * carry) * F(9.80665)
        v_air = vg + wind
        drag = F(0.5) * rho * cda * (v_air * v_air)
        thrust = np.sqrt(weight * weight + drag * drag)
        t_r = thrust / n_act
        vh = np.sqrt(t_r / (F(2.0) * rho * area))
        vi = vh.copy()
        for _g in range(48):
            f = (vh * vh) / np.sqrt(v_air * v_air + (vc + vi) * (vc + vi))
            vi = F(0.5) * (vi + f)
        vortex = vc + vi <= F(0.0)
        mu = v_air / v_tip
        p_ind = n_act * (t_r * (vc + vi) / fm)
        p_prof = n_act * (k_prof * rho * area * (v_tip * v_tip * v_tip) * (one + F(4.65) * (mu * mu)))
        p_par = drag * v_air
        p_elec = (p_ind + p_prof + p_par) / eta + p_av
        # Ground phases keep p_elec at avionics power and weight at zero
        # (the kernel only computes the rotor load when ground < 0.5).
        airborne = ground < F(0.5)
        weight = np.where(airborne, weight, F(0.0))
        p_elec = np.where(airborne, p_elec, p_av)
        thrust = np.where(airborne, thrust, F(0.0))
        vortex = np.where(airborne, vortex, False)

        disc = voc * voc - F(4.0) * r_pack * p_elec
        collapse = disc < F(0.0)
        cur = (voc - np.sqrt(np.where(collapse, F(0.0), disc))) / (F(2.0) * r_pack)
        vterm = voc - cur * r_pack
        kv = vterm / v_ref
        tmax = tmax_ref * (kv * kv) * (rho / F(1.225))
        margin = n_act * tmax / np.where(airborne, weight, one)
        margin = np.where(airborne, margin, F(0.0))
        # The kernel's guard ladder: after the disc check (err would be 1) and
        # before the SoC check (err would be 2), it updates take, minf and
        # curmax; those three masks are the same guard.
        guarding = active & ~vortex & ~collapse
        curmax = np.where(guarding & (cur > curmax), cur, curmax)
        take = np.where(guarding & airborne & (steps == 1), margin, take)
        minf = np.where(guarding & airborne & failed & (margin < minf), margin, minf)
        soc_n = soc - cur * dt / (F(3600.0) * cap_ah)
        empty = soc_n <= F(0.0)

        # The error ladder in the kernel's order: vortex_ring, then
        # pack_collapse, then pack_empty (step_limit is the loop bound).
        new_err = np.zeros(n, dtype=np.int32)
        new_err[active & vortex] = 3
        new_err[active & ~vortex & collapse] = 1
        new_err[active & ~vortex & ~collapse & empty] = 2
        err = np.where(active & (new_err != 0), new_err, err)

        # Commit the step only on active, non-erroring lanes.
        commit = active & (new_err == 0)
        soc = np.where(commit, soc_n, soc)
        t = np.where(commit, t + dt, t)
        alt = np.where(commit, alt + vc * dt, alt)
        p_next = np.where(final, p + 1, p)
        q_base = ph[np.minimum(p_next, 9), 2]
        q_next = np.where((p_next == 2) | (p_next == 7), dist, q_base)
        q = np.where(commit & final, q_next, q)
        q = np.where(commit & ~final, q - rate * dt, q)
        p = np.where(commit, p_next, p)

    err = np.where((p < 10) & (err == 0), 4, err)
    return err, take, curmax, soc, minf


def grid_output():
    """The mode-0 sections, same bytes as sweep_numba.grid_output."""
    prm, ph, ocv_soc, ocv_volts, env = _tables()
    import sweep_numba as nb

    pay, dist, acx, task = nb.grid_scenarios()
    err_nom, take, curmax, soc, _minf = _fly_lockstep(pay, dist, acx, prm, ph,
                                                      ocv_soc, ocv_volts, env, motor_out=False)
    err_fail, _take2, _cu2, soc2, minf = _fly_lockstep(pay, dist, acx, prm, ph,
                                                       ocv_soc, ocv_volts, env, motor_out=True)
    # The kernel stores s_soc from flight 0 (the nominal mission); flight 1
    # only contributes minf.
    final_soc = soc
    ok = ((err_nom == 0) & (err_fail == 0) & (take >= env[5]) & (curmax <= prm[acx, 15])
          & (final_soc >= env[6]) & (minf >= env[7]))
    out_ok = ok.astype(np.int32)
    best = [None] * 12
    for i in range(pay.shape[0]):
        if out_ok[i] == 1:
            ti = task[i]
            x = float(pay[i]) if ti % 6 < 3 else float(dist[i])
            cur = best[ti] if best[ti] is not None else -1.0
            if x > cur:
                best[ti] = x
    lines = ["== scenarios", CSV_HEAD]
    for i in range(pay.shape[0]):
        lines.append(",".join([
            str(i), AIRCRAFT_NAMES[int(acx[i])], nb.num32(pay[i]), nb.num32(dist[i]),
            str(int(out_ok[i])), str(int(err_nom[i])), str(int(err_fail[i])),
            nb.num32(take[i]), nb.num32(curmax[i]), nb.num32(final_soc[i]), nb.num32(minf[i]),
        ]))
    lines.append("== summary")
    lines.extend(nb.summary_lines(best))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.stdout.write(grid_output())
