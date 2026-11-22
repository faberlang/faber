"""Harness for the rocket-nozzle-flow performance leg.

Modes (see reference/README.md for the full recipe):

  agreement-smoke   run the baseline at the smoke's slice (coarse level, 4
                    steps), recompute the smoke's quantized oracle rows, and
                    diff them against the oracle parsed from
                    ../smoke/src/main.fab (the one committed expectation).
  agreement-trace   run the baseline at a full case level for N segment steps
                    and compare against a saved Faber trace (profile start/end
                    rows, per-step dt history, terminal observables, stock
                    totals) produced by the worktree compiler, e.g.

                      ./target/debug/faber run --device interpreter \\
                        corpus/simulations/rocket-nozzle-flow -- \\
                        corpus/simulations/rocket-nozzle-flow/fixtures/p89.json \\
                        --segment-steps 1000 > /tmp/trace.out

  bench             time the baseline implementations (numpy, numba) over a
                    segment at the full case level: warmup discarded, medians
                    with p10/p90 over the kept repetitions.

Prints human-readable tables; writes nothing. Timing tables belong to the
lane report, never to commits.
"""
from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
import time as wallclock
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nozzle_q1d as nq  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[4]
FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "p89.json"
SMOKE_MAIN = Path(__file__).resolve().parent.parent / "smoke" / "src" / "main.fab"


# ---------------------------------------------------------------------------
# agreement-smoke
# ---------------------------------------------------------------------------


def row_key(row: str) -> str:
    """Profile rows repeat field 1 (`profile`); key by endpoint and cell."""
    fields = row.split(",")
    if fields[1] == "profile":
        return ",".join(fields[1:5])
    return fields[1]


def parse_smoke_oracle() -> list[str]:
    """Every row of the smoke's `+++ text stdout` section, in order."""
    text = SMOKE_MAIN.read_text()
    section = text.split("+++ text stdout", 1)[1].split("+++ faber", 1)[0]
    return section.strip().splitlines()


def baseline_smoke_rows() -> list[str]:
    norm = nq.prepare_case(str(FIXTURE), cells=64)
    result = nq.advance_case_np(norm, segment_steps=4)
    scales = norm.scales
    if result.termination != "segment_limit" or result.accepted_steps != 4:
        raise SystemExit(f"baseline did not reproduce the smoke segment: {result.termination}")
    final_dt = float(result.accepted_dt[-1])
    ratio = (
        0.0
        if result.residual_initial == 0.0
        else result.residual_final / result.residual_initial
    )
    mass0, _mom0, energy0 = nq._stock_totals(norm.initial_state, norm)
    mass1, mom1, energy1 = nq._stock_totals(result.final_state, norm)

    def floor(value: float) -> int:
        return math.floor(value)

    rows = [
        "nozzle-smoke,case,p89,level,coarse,cells,64,steps,4",
        "nozzle-smoke,run,termination,segment_limit,classification,not_converged,complete,false,accepted_steps,4,retries,0",
        "nozzle-smoke,time,reached-over-t0-x1e5,%d,final-dt-over-t0-x1e3,%d" % (
            floor(result.reached_time * 100000.0),
            floor(final_dt * 1000.0),
        ),
        "nozzle-smoke,residual,initial-x1e3,%d,final-x1e3,%d,ratio-x1e3,%d,status,finite" % (
            floor(result.residual_initial * 1000.0),
            floor(result.residual_final * 1000.0),
            floor(ratio * 1000.0),
        ),
        "nozzle-smoke,terminal,residual-x1e3,%d,exit-mass-flow-x1e8,%d,thrust-x1e3,%d" % (
            floor(result.terminal_residual * 1000.0),
            floor(result.terminal_mass_flow * scales.mass_flow_kg_s * 100000000.0),
            floor(result.terminal_thrust * scales.thrust_N * 1000.0),
        ),
        "nozzle-smoke,stock,start-mass-x1e7,%d,end-mass-x1e7,%d,end-momentum-x1e10,%d,start-energy-x1e2,%d,end-energy-x1e2,%d" % (
            floor(mass0 * 10000000.0),
            floor(mass1 * 10000000.0),
            floor(mom1 * 10000000000.0),
            floor(energy0 * 100.0),
            floor(energy1 * 100.0),
        ),
    ]
    # profile rows: the baseline recomputes endpoint primitives at the sampled
    # cells from the saved endpoint states
    gamma = norm.gamma
    gas_constant = None  # profile rows carry no fixture constants beyond scales
    del gas_constant
    for endpoint, state in (("start", norm.initial_state), ("end", result.final_state)):
        for cell in (0, 16, 32, 63):
            rho = float(state[0, cell]) * scales.density_kg_m3
            mx = (
                float(state[1, cell])
                * scales.density_kg_m3
                * scales.velocity_m_s
            )
            energy = float(state[2, cell]) * scales.pressure_Pa
            pressure = (gamma - 1.0) * (energy - 0.5 * mx * mx / rho)
            velocity = mx / rho
            case = nq.load_case(str(FIXTURE))
            temperature = pressure / (rho * float(case["model"]["Rgas_J_kg_K"]))
            rows.append(
                "nozzle-smoke,profile,%s,cell,%d,ux-x1,%d,pressure-x1,%d,temperature-x1,%d"
                % (endpoint, cell, math.floor(velocity), math.floor(pressure), math.floor(temperature))
            )
    return rows


def _numeric_fields_within(line_a: str, line_b: str, tolerance: int) -> bool:
    """True when every comma field parses as a number and all differ by at
    most `tolerance`; text fields must be equal. This is the f64-baseline vs
    f32-Faber quantization allowance for rows whose underlying value sits on
    a rounding boundary."""
    fields_a = line_a.split(",")
    fields_b = line_b.split(",")
    if len(fields_a) != len(fields_b):
        return False
    for a, b in zip(fields_a, fields_b):
        if a == b:
            continue
        try:
            value_a = float(a)
            value_b = float(b)
        except ValueError:
            return False
        if abs(value_a - value_b) > tolerance:
            return False
    return True


def mode_agreement_smoke() -> None:
    oracle = parse_smoke_oracle()
    rows = baseline_smoke_rows()
    oracleByKey = {}
    for line in oracle:
        oracleByKey.setdefault(row_key(line), []).append(line)

    near_boundary = 0
    mismatches = 0
    for row in rows:
        candidates = oracleByKey.get(row_key(row))
        if not candidates:
            print(f"MISSING-IN-ORACLE {row}")
            mismatches += 1
            continue
        if row in candidates:
            print(f"match {row}")
        elif any(_numeric_fields_within(row, other, 1) for other in candidates):
            near_boundary += 1
            print(f"match(+/-1 quantization) {row}")
        else:
            mismatches += 1
            print("MISMATCH")
            print(f"  baseline: {row}")
            print(f"  oracle:   {candidates}")
    print()
    print(
        f"rows: {len(rows)}, byte-equal: {len(rows) - near_boundary - mismatches}, "
        f"within +/-1 quantized unit: {near_boundary}, mismatches: {mismatches}"
    )
    if mismatches:
        raise SystemExit(1)
    print(
        "smoke-oracle agreement: f64 baseline reproduces the f32 reference oracle; "
        "differences bounded by quantization"
    )


# ---------------------------------------------------------------------------
# agreement-trace
# ---------------------------------------------------------------------------


def parse_trace(path: Path):
    """Parse a main-entry q1d_trace into named row dicts."""
    rows: dict[str, list[dict[str, str]]] = {}
    for line in path.read_text().splitlines():
        if "," not in line:
            continue
        key = line.split(",", 1)[0]
        rows.setdefault(key, []).append(line)
    return rows


def _trace_row_map(lines: list[str], key_field: int = 1) -> dict[str, str]:
    out = {}
    for line in lines:
        fields = line.split(",")
        out[fields[key_field]] = line
    return out


def mode_agreement_trace(trace_path: Path, steps: int, cells: int) -> None:
    trace = parse_trace(trace_path)
    if "scales" not in trace or "profile" not in trace:
        raise SystemExit("not a q1d_trace: missing scales/profile rows")

    scales_line = trace["scales"][0].split(",")
    # name,value pairs: scales,time_s,<v>,pressure_Pa,<v>,temperature_K,<v>,
    # density_kg_m3,<v>,velocity_m_s,<v>,throat_radius_m,<v>
    time_scale = float(scales_line[2])
    pressure_scale = float(scales_line[4])
    density_scale = float(scales_line[8])
    velocity_scale = float(scales_line[10])
    throat_radius = float(scales_line[12])

    norm = nq.prepare_case(str(FIXTURE), cells=cells)
    result = nq.advance_case_np(norm, segment_steps=steps)
    if result.accepted_steps != steps:
        raise SystemExit(
            f"baseline accepted {result.accepted_steps} steps, trace segment was {steps}"
        )

    # geometry rows (host f64 columns) must agree at float-print precision
    geometry_lines = _trace_row_map(trace["geometry"])
    worst_geometry = 0.0
    for cell in range(cells):
        line = geometry_lines[str(cell)].split(",")
        host_x = float(line[2])
        host_volume = float(line[3])
        worst_geometry = max(
            worst_geometry,
            abs(host_x - float(norm.source_geometry.cell_center[cell])) / host_x,
            abs(host_volume - float(norm.source_geometry.cell_volume[cell])) / host_volume,
        )

    # per-step dt history (f32 there, f64 here). Device states still consume a
    # narrowed f32 event clip, but the accepted host clock is snapped to the
    # exact event target. That can leave a sub-ulp state/clock difference; it
    # must not create a femtosecond follow-up step or a missed event clock.
    history = trace["time_history"][1:]
    if len(history) != steps:
        raise SystemExit(f"time_history rows {len(history)} != steps {steps}")
    dt_faber = np.array([float(l.split(",")[4]) for l in history])
    dt_base = np.array([float(d) for d in result.accepted_dt]) * time_scale
    tiny_steps = dt_faber < 1e-12
    if tiny_steps.any():
        raise SystemExit(
            f"femtosecond event catch-up steps remain: {int(tiny_steps.sum())}"
        )
    rel_dt = np.abs(dt_faber - dt_base) / dt_faber
    clock_faber = float(history[-1].split(",")[2])
    clock_base = result.reached_time * time_scale

    history_clocks = {float(line.split(",")[3]) for line in history}
    event_clocks = {
        float(line.split(",")[2])
        for line in trace["diagnostic"]
        if not line.startswith("diagnostic,time_s")
    }
    event_clocks.update(
        float(line.split(",")[3])
        for line in trace.get("snapshot", [])
        if not line.startswith("snapshot,index,time_s")
    )
    missed_event_clocks = sorted(t for t in event_clocks if t > 0.0 and t not in history_clocks)
    if missed_event_clocks:
        raise SystemExit(
            f"event clocks absent from accepted history: {missed_event_clocks[:5]}"
        )

    # Compare diagnostics at their event times; the baseline also clips in f64.
    # Step-count comparisons remain sensitive to f32-versus-f64 state evolution.
    diag_lines = [l for l in trace["diagnostic"] if not l.startswith("diagnostic,time_s")]
    if len(diag_lines) != len(result.diagnostic_times):
        raise SystemExit(
            f"equal-event diagnostic counts {len(diag_lines)} != {len(result.diagnostic_times)}"
        )
    for line, baseline_time in zip(diag_lines, result.diagnostic_times):
        faber_time = float(line.split(",")[2])
        if faber_time != baseline_time:
            raise SystemExit(
                f"diagnostic event clock differs from f64 baseline: "
                f"Faber {faber_time:.17g}, baseline {baseline_time:.17g}"
            )
    worst_diag = 0.0
    compared_diagnostics = 0
    for line in diag_lines:
        fields = line.split(",")
        time_t = float(fields[2])  # time_over_t0: the baseline's clock units
        residual_t = float(fields[3])
        mdot_t = float(fields[4])
        thrust_t = float(fields[5])
        index = _find_diagnostic_index(result, time_t)
        if index is None:
            continue
        compared_diagnostics += 1
        residual_b = float(result.diagnostic_residuals[index])
        mdot_b = float(result.diagnostic_mass_flow[index]) * norm.scales.mass_flow_kg_s
        thrust_b = float(result.diagnostic_thrust[index]) * norm.scales.thrust_N
        worst_diag = max(
            worst_diag,
            abs(residual_t - residual_b) / residual_t,
            abs(mdot_t - mdot_b) / mdot_t if mdot_t != 0.0 else 0.0,
            abs(thrust_t - thrust_b) / thrust_t if thrust_t != 0.0 else 0.0,
        )

    if compared_diagnostics != len(diag_lines):
        raise SystemExit(
            f"equal-event diagnostic matches {compared_diagnostics} != {len(diag_lines)}"
        )

    # endpoint profiles (SI): per-field error norms relative to the field's
    # max magnitude (near-zero momentum cells would otherwise dominate L_inf)
    profiles = {"start": {}, "end": {}}
    for line in trace["profile"]:
        fields = line.split(",")
        if fields[1] in ("endpoint", "time_s"):
            continue  # column header
        profiles[fields[1]][int(fields[4])] = fields
    gamma = norm.gamma
    case = nq.load_case(str(FIXTURE))
    gas_constant = float(case["model"]["Rgas_J_kg_K"])
    scales = norm.scales
    profile_summary = {}
    for endpoint, state in (("start", norm.initial_state), ("end", result.final_state)):
        errors = {name: [] for name in ("rho", "mx", "ux", "p", "T")}
        refs = {name: 0.0 for name in errors}
        for cell in range(cells):
            fields = profiles[endpoint][cell]
            rho_t = float(fields[8])
            mx_t = float(fields[9])
            ux_t = float(fields[11])
            p_t = float(fields[12])
            temp_t = float(fields[13])
            rho_b = float(state[0, cell]) * density_scale
            mx_b = float(state[1, cell]) * density_scale * velocity_scale
            e_b = float(state[2, cell]) * pressure_scale
            pressure_b = (gamma - 1.0) * (e_b - 0.5 * mx_b * mx_b / rho_b)
            ux_b = mx_b / rho_b
            temp_b = pressure_b / (rho_b * gas_constant)
            for name, a, b in (
                ("rho", rho_t, rho_b),
                ("mx", mx_t, mx_b),
                ("ux", ux_t, ux_b),
                ("p", p_t, pressure_b),
                ("T", temp_t, temp_b),
            ):
                errors[name].append(abs(a - b))
                refs[name] = max(refs[name], abs(a))
        def field_norm(name):
            reference = refs[name]
            if reference == 0.0:
                return 0.0  # identically-zero field in both computes
            return math.sqrt(sum(e * e for e in errors[name])) / (reference * math.sqrt(cells))

        profile_summary[endpoint] = {name: field_norm(name) for name in errors}

    terminal_line = trace["terminal"][0].split(",")
    terminal_residual_t = float(terminal_line[6])
    terminal_mdot_t = float(terminal_line[8])
    terminal_thrust_t = float(terminal_line[10])
    mdot_b = result.terminal_mass_flow * scales.mass_flow_kg_s
    thrust_b = result.terminal_thrust * scales.thrust_N

    stock_end = _trace_row_map(trace["stock"])["end"].split(",")
    mass_b, mom_b, energy_b = nq._stock_totals(result.final_state, norm)

    print(f"trace: {trace_path}  steps={steps} cells={cells}")
    print(f"geometry host f64: worst relative {worst_geometry:.3e}")
    print(
        f"per-step dt (all accepted steps, n={len(rel_dt)}): median {np.median(rel_dt):.3e} "
        f"p90 {np.percentile(rel_dt, 90):.3e} worst {rel_dt.max():.3e}"
    )
    print(f"femtosecond event catch-up steps in trace: {int(tiny_steps.sum())}")
    print(
        f"event clocks in accepted history: {len(event_clocks)}; "
        f"missed {len(missed_event_clocks)}; diagnostic clocks exact vs f64 baseline"
    )
    print(
        f"clock at segment end: faber {clock_faber:.9e} baseline {clock_base:.9e} "
        f"rel {abs(clock_faber-clock_base)/clock_faber:.3e} (f32 state-step rounding)"
    )
    print(
        f"diagnostics at equal event times (n={compared_diagnostics}): worst relative {worst_diag:.3e}"
    )
    for endpoint in ("start", "end"):
        summary = profile_summary[endpoint]
        fields_txt = "  ".join(f"{k} {v:.3e}" for k, v in summary.items())
        print(f"profile {endpoint}: relative RMS by field  {fields_txt}")
    print(
        f"terminal residual: faber {terminal_residual_t:.10e} baseline {result.residual_final:.10e} "
        f"rel {abs(terminal_residual_t-result.residual_final)/terminal_residual_t:.3e}"
    )
    print(
        f"terminal mdot kg/s: faber {terminal_mdot_t:.10e} baseline {mdot_b:.10e} "
        f"rel {abs(terminal_mdot_t-mdot_b)/terminal_mdot_t:.3e}"
    )
    print(
        f"terminal thrust N:  faber {terminal_thrust_t:.10e} baseline {thrust_b:.10e} "
        f"rel {abs(terminal_thrust_t-thrust_b)/terminal_thrust_t:.3e}"
    )
    print(
        f"stock end mass kg: faber {float(stock_end[4]):.10e} baseline {mass_b:.10e} "
        f"rel {abs(float(stock_end[4])-mass_b)/float(stock_end[4]):.3e}"
    )
    print(
        f"stock end momentum: faber {float(stock_end[5]):.10e} baseline {mom_b:.10e} "
        f"rel {abs(float(stock_end[5])-mom_b)/float(stock_end[5]):.3e}"
    )
    print(
        f"stock end energy J: faber {float(stock_end[6]):.10e} baseline {energy_b:.10e} "
        f"rel {abs(float(stock_end[6])-energy_b)/float(stock_end[6]):.3e}"
    )


def _find_diagnostic_index(result, time_t: float) -> int | None:
    for index, time in enumerate(result.diagnostic_times):
        if abs(time - time_t) <= 1e-12 + 1e-9 * abs(time_t):
            return index
    return None


# ---------------------------------------------------------------------------
# bench
# ---------------------------------------------------------------------------


def _percentiles(values: list[float]) -> tuple[float, float, float, float]:
    ordered = sorted(values)
    median = statistics.median(ordered)
    p10 = ordered[max(0, int(math.floor(0.10 * (len(ordered) - 1))))]
    p90 = ordered[min(len(ordered) - 1, int(math.floor(0.90 * (len(ordered) - 1))))]
    return median, p10, p90, ordered[0]


def mode_bench(steps: int, reps: int, warmup: int, impls: list[str], cells: int) -> None:
    norm = nq.prepare_case(str(FIXTURE), cells=cells)
    print(f"bench: cells={cells} segment_steps={steps} reps={reps} warmup={warmup}")

    if "numpy" in impls:
        for _ in range(warmup):
            nq.advance_case_np(norm, segment_steps=steps)
        samples = []
        for _ in range(reps):
            begin = wallclock.perf_counter()
            nq.advance_case_np(norm, segment_steps=steps)
            samples.append(wallclock.perf_counter() - begin)
        median, p10, p90, best = _percentiles(samples)
        print(
            f"numpy  median {median*1e3:9.2f} ms  p10 {p10*1e3:9.2f} ms  "
            f"p90 {p90*1e3:9.2f} ms  min {best*1e3:9.2f} ms"
        )

    if "numba" in impls:
        # compile outside the timed window (first call), then warmup runs
        nq.advance_case_numba(norm, segment_steps=steps)
        for _ in range(warmup):
            nq.advance_case_numba(norm, segment_steps=steps)
        samples = []
        for _ in range(reps):
            begin = wallclock.perf_counter()
            nq.advance_case_numba(norm, segment_steps=steps)
            samples.append(wallclock.perf_counter() - begin)
        median, p10, p90, best = _percentiles(samples)
        print(
            f"numba  median {median*1e3:9.2f} ms  p10 {p10*1e3:9.2f} ms  "
            f"p90 {p90*1e3:9.2f} ms  min {best*1e3:9.2f} ms"
        )


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    sub.add_parser("agreement-smoke", help="diff the smoke's quantized oracle against the baseline")

    p_trace = sub.add_parser("agreement-trace", help="compare a saved Faber trace against the baseline")
    p_trace.add_argument("trace", type=Path)
    p_trace.add_argument("--steps", type=int, required=True)
    p_trace.add_argument("--cells", type=int, default=128)

    p_bench = sub.add_parser("bench", help="time the baseline implementations")
    p_bench.add_argument("--steps", type=int, default=1000)
    p_bench.add_argument("--reps", type=int, default=9)
    p_bench.add_argument("--warmup", type=int, default=2)
    p_bench.add_argument("--impls", default="numpy,numba")
    p_bench.add_argument("--cells", type=int, default=128)

    args = parser.parse_args()
    if args.mode == "agreement-smoke":
        mode_agreement_smoke()
    elif args.mode == "agreement-trace":
        mode_agreement_trace(args.trace, args.steps, args.cells)
    elif args.mode == "bench":
        mode_bench(args.steps, args.reps, args.warmup, args.impls.split(","), args.cells)


if __name__ == "__main__":
    main()
