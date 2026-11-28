# A2 flood

`src/` is the crust-flip regional flood solver of the GPU-reset campaign's
second acceptance program, at **corpus size**: the same device kernels as
`corpus/acceptance/a2-flood` (moved here unchanged), driven on a synthetic 8 x 8
grid for 20 adaptive steps with a 1.5 h / 0.5 h flip profile instead of the
109,185-step data-gulf-2000 run, which stays in `corpus/acceptance/` with its real
1227 x 1132 inputs, wall-clock ledger and receipts.

## What it simulates

A regional shallow-water flood over a rotating crust that flips its pole:
finite volumes on a uniform grid with hydrostatic reconstruction (Audusse et
al. 2004), HLL fluxes, minmod MUSCL reconstruction, two-stage SSP Runge-Kutta,
open characteristic edges, Manning friction, Coriolis and the Euler force of
the turning frame, and a centrifugal-potential bed update every 10th step.
The synthetic grid is the crosscheck recipe's: ocean sloping to -200 m in the
west, land rising in the east, one bump island, 2000 m cells, and a 2 x 2
geographic lattice taken from the real inputs.

## What it demonstrates

The solver is written in the campaign's target device form, and the corpus
run exercises all of it on every route:

- runtime-extent per-cell kernels as `for from t at [i, j] thread lane let v`
  loops writing only their own coordinate;
- the CFL signal as a `reduce via max` into a device-resident clock, and the
  clock advanced by an `advance` kernel, so the time step is produced and
  consumed on the device with no host read between steps;
- neighbour reads through `shift(...).edge<clamp>()` views with characteristic
  open-edge ghosts as guards on the lane coordinate;
- a checked `do device` region holding the whole 20-step launch graph, with
  one fault report at the block exit;
- vector state (`vector<f32, size 4>` per cell), `u8` kind planes and a
  passed-by-value parameter genus, on runtime extents.

## The corpus-size run and its golden

`smoke/` is the suite case: the same run through the package's own modules,
reached over the manifest template base, so the suite case, the route check
and `faber run corpus/simulations/a2-flood` execute the same solver sources.
It prints the grid shape, every cell's depth quantized to whole metres, and
the final device-chosen time step in centiseconds.

the stdout section of `smoke/src/main.fab` is derived from the independent binary64 reference in
[`reference/flood_reference.py`](reference/flood_reference.py), not from
compiler output: that reference is the Python port of the acceptance
crosscheck's independent JavaScript port of the donor solver (see
[PROVENANCE.md](PROVENANCE.md)), and it prints the same quantized summary.
The quantization is the contract — the recorded f32 differences against that
reference for this configuration are at most 2.9e-4 m (Metal device) and
9.3e-4 m (the reduced-grid oracle's recorded bound), while every depth here
sits at least 0.075 m from a metre boundary, so one golden serves every
route.

## Routes

The corpus-size run is a few seconds on the interpreted reference device and
fast everywhere else. From the repository root:

```sh
cargo build -p faber
target/debug/faber check corpus/simulations/a2-flood
target/debug/faber run --device cpu --threads 2 corpus/simulations/a2-flood
target/debug/faber run --device metal corpus/simulations/a2-flood
target/debug/faber run --device cuda corpus/simulations/a2-flood
# Build with `--features interpreter` for `--device interpreter`.
```

The `metal` and `cuda` device routes run the same source on a physical device;
this member claims no device measurement (the performance campaign and its
receipts stay in `corpus/acceptance/a2-flood`). The kernels are the acceptance
program's current forms: a `faber` older than the 2026-10-30 tree rejects
them (the value-sharing rules changed), so check this member with a current
build.

## Status and boundary

The solver is complete for this profile and checks clean; the corpus member
is the seconds-scale validation and showcase configuration, not the
performance workload. The full 109,185-step run, its reference depth field,
its wall-clock ledger, the gap history (`GAPS.md`), the compiler rungs
(`corpus/acceptance/a2-flood-rungs`, `corpus/acceptance/a2-flood-stencil`) and the hardware
tests remain under `corpus/acceptance/` and are not part of the public export.
