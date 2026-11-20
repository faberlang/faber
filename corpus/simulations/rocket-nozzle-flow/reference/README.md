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
- Per-step dt: at f32 rounding level (1e-8..3e-7 relative) while the two
  computes share the event phase; `clip_remaining_f32` narrows the
  remaining time to f32 and can land one f32 ulp short of a diagnostic or
  snapshot event, then catch up with a femtosecond step — the f64 baseline
  clips exactly onto the event. Those catch-up rows are clip semantics, not
  solver disagreement; after each event the two computes carry a phase
  difference of order one dt.
- Diagnostics at equal event times: relative deviations start at ~1e-6 and
  grow through the starting-shock transient; individual excursions occur
  where an observable passes near zero (thrust during shock passage).
- End state at equal step count: chaotic amplification of the f32-vs-f64
  seed dominates — relative RMS on the profiles grows from ~1e-4..5e-3 at
  100 steps to ~1e-3..2e-2 at 1000 steps, with terminal observables at
  ~1e-3..3e-2. The growth is smooth across the diagnostic sequence (no
  discontinuous jumps), which is the evidence that the port is faithful
  and the divergence is precision seeding, not a formula defect.

`bench_nozzle.py agreement-smoke` additionally reproduces the suite smoke's
quantized oracle rows from the baseline: every row matches byte-for-byte
except quantities sitting on a rounding boundary, which match within one
quantized unit.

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
