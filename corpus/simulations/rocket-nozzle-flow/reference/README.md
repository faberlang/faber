# Independent baseline and harness

`nozzle_q1d.py` is the Python-family baseline for the performance campaign:
an independent f64 implementation of the same quasi-1D process the Faber
package performs, on the same fixture and mesh levels. `bench_nozzle.py` is
its harness (agreement and timing). Run them with the Homebrew interpreter
that carries numpy and numba (`python3.13` on this container: numpy 2.4.4,
numba 0.68.1); timing numbers belong to the lane report, never to commits.

## Design

The port mirrors the Faber sources module by module (`nozzle_q1d.py`'s
docstring carries the map): the strict case schema's normalization and
reference scales (`q1d_case.fab`), the Hermite-contour Gauss-quadrature
geometry builder (`q1d_geometry.fab`), the characteristic inlet/outlet
states (`q1d_boundary.fab`), the shared-face HLLE-Einfeldt flux
(`q1d_flux.fab`), the MUSCL minmod reconstruction with its one shared
positivity factor (`q1d_reconstruct.fab`), the well-balanced face-area
momentum source (`q1d_residual.fab`), and the adaptive SSP-RK2 controller
with the event-clock clipping and accept/retry policy
(`q1d_device_step.fab`). The geometry and scales port keeps the Faber f64
accumulation order and agree bit-for-bit with the trace's host columns.

Two variants implement the same controller:

- **numpy**: the spatial operator vectorized along the station axis, driven
  by the Python-level controller loop.
- **numba**: the whole controller (operator, stage updates, validity
  checks, event clock) as one serial `@njit(cache=False,
  error_model='numpy')` function.

The numba variant wins for this workload shape by a wide margin: at 128
axial cells the per-step arithmetic is small, so numpy's per-operation
dispatch overhead dominates every step, while the compiled loop amortizes
to native speed. The station axis is far too short to profit from
`prange`, and the variant is serial by design. Both variants produce
bit-identical trajectories (same state, same accepted dts), so agreement
evidence collected with one applies to both.

Deviations from the Faber compute, by design: the baseline keeps the whole
solve in f64 where Faber narrows the state, geometry arrays, gamma and CFL
to f32; the steady/convergence assessment (`assess_convergence`) is not
ported — it never fires in the benchmarked windows (the residual ratio
starts near 1 and the criterion needs 1e-4); the numba variant skips
storing scheduled snapshot copies (reporting-only state copies; the
diagnostic and event cadence itself is mirrored).

## Tolerance statement

Agreement is stated per horizon, never as bit identity:

- Geometry and scales: f64 columns, bit-exact against the trace.
- Initial state: relative RMS ~1e-7 (f32 storage noise in the trace's SI
  profile columns).
- Per-step dt against the independently evolved f64 baseline: on the regenerated
  128-cell, 1000-step trace, the relative-error median/p90/worst are
  `1.960e-7 / 5.965e-7 / 5.208e-4` on CPU and
  `1.686e-7 / 7.144e-7 / 8.355e-4` on Metal. The larger tail reflects CFL
  choices after the f32 and f64 states diverge; it is not the event-clip
  conversion error. Every clip uses an f32 device dt, so the state update can
  undershoot an arbitrary f64 event remainder by at most one f32 ulp. After
  an unretried clipped step, only the accepted f64 clock is snapped to the
  exact event target; the time-history trace records that clock independently
  from its f32 dt. This clock-only correction is preferable to rounding the
  device dt upward (which could advance the state past the event) or requiring
  f64 device arithmetic (unsupported on Metal). It preserves exact diagnostic
  and snapshot clocks without a femtosecond catch-up step; the bounded
  one-ulp state/clock discrepancy is included in the f32 tolerance. The f64
  baseline clips both its state update and clock exactly to the event.
- Diagnostics at equal event times: 19 rows (including the initial row)
  compare at exactly matching event clocks. The worst relative deviation is
  3.057e-2 on CPU and 4.529e-2 on Metal; the largest individual excursions
  occur when thrust passes near zero during shock passage.
- End state at equal step count: on this 1000-step segment, profile relative
  RMS stays below `3.1e-6` for every reported field on both devices; terminal
  residual, mass-flow and thrust deviations stay below `4e-6`. The f32-vs-f64
  precision and device arithmetic differences still preclude bit identity.

The historical traced segment had 17 femtosecond catch-up rows in 1000 steps
and a 1.56% end-clock phase difference; the unbatched Metal path was reported
at about 16 ms per step. After clock snapping, the regenerated smoke oracle
still matches 13 of 14 rows byte-for-byte, with the remaining row within one
quantized unit. The medium traces contain 0 catch-up rows and all 18
noninitial diagnostic event clocks occur exactly in the accepted-time
history; the segment-end clock is `1.8e-3 s`, exactly equal to the f64
baseline's event time. The historical Metal timing and fresh-process wall
receipts below are not a paired kernel-timing comparison: current wall time
includes package startup and compilation.

| Device | Run | Wall time / accepted step | Relative dt error (median / p90 / worst) | Equal-event diagnostic rows / worst relative deviation |
|---|---:|---:|---:|---:|
| CPU (`--threads 2`) | 1000 steps, 128 cells | 6.28 s / 6.28 ms | 1.960e-7 / 5.965e-7 / 5.208e-4 | 19 / 3.057e-2 |
| Metal | 1000 steps, 128 cells | 5.31 s / 5.31 ms | 1.686e-7 / 7.144e-7 / 8.355e-4 | 19 / 4.529e-2 |

These are one fresh-process wall-time receipts (`faber 1.19.1` on an Apple
M5 Max); the per-step number is wall time divided by 1000, not isolated kernel
time. The timing includes CLI/package startup and compilation, so it is a
receipt for this run, not a cross-branch speedup claim. The agreement check
also reports geometry bit-exact, endpoint profile RMS below `3.1e-6`, and
terminal observable deviations below `4e-6` for both devices.

`bench_nozzle.py agreement-trace` checks all accepted-step dt rows, requires
zero femtosecond catch-ups, verifies each recorded diagnostic/snapshot event
clock occurs in the accepted-time history, and compares diagnostics at equal
event times. The state update still has the explicitly bounded one-ulp f32
clip undershoot described above; the clock itself is not phase-shifted.

## Harness

```sh
# diff the smoke's committed oracle against the baseline (coarse, 4 steps)
python3.13 bench_nozzle.py agreement-smoke

# compare a saved worktree-compiler trace against the baseline (medium, N steps)
#   target/release/faber run --device interpreter corpus/simulations/rocket-nozzle-flow \
#     -- corpus/simulations/rocket-nozzle-flow/fixtures/p89.json --segment-steps 1000 > /tmp/trace.out
python3.13 bench_nozzle.py agreement-trace /tmp/trace.out --steps 1000 --cells 128

# time the baseline variants (medians, p10/p90; warmup discarded)
python3.13 bench_nozzle.py bench --steps 1000 --reps 9 --warmup 2 --impls numpy,numba
```

The suite smoke's slice itself (coarse level, four steps) runs through the
package's own Faber modules; this baseline is the independent comparison
point, not a replacement for that smoke.
