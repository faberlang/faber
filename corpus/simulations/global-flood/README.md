# Global flood

The A2 crust-flip flood solver on the whole sphere. A2
([`../a2-flood`](../a2-flood/)) is a regional solver whose open edges caused
most of its kernel gaps, and its f32 arithmetic produced metre-scale errors
(A2's f64 twin agrees with the independent f64 reference bit-for-bit). This
simulation is closed (no edges), binary64 only, and keeps the terrain that
decides where water crosses on the cell faces, so straits and ridges narrower
than a cell open and close where the real ground does.

It is also the performance-discovery workload: run it as exact and as fine as
the hardware allows, and fix what is slow.

## Status

Skeleton. The grid, the geometry, the seam tables, the terrain format, the
parameter and clock blocks, the CFL signal and the clock advance are written
and checked; the solver kernels (`flux_x`, `flux_y`, `update`, `kinematics`,
`potential`) are declared with their signatures in
[`src/solver.fab`](src/solver.fab) and are the build's work.
[`PLAN.md`](PLAN.md) is the build plan: settled decisions, compiler findings,
work units in order, and the validation ladder.

## Run

From the repository root:

```sh
cargo build -p faber
target/debug/faber run corpus/simulations/global-flood
target/debug/faber run --device cpu --threads 4 corpus/simulations/global-flood
target/debug/faber run --device reference corpus/simulations/global-flood
target/debug/faber corpus corpus/simulations --target runner --case global-flood/smoke
python3 corpus/simulations/global-flood/reference/global_reference.py
```

The default device is the multi-threaded CPU (`[device]` in `faber.toml`;
half the cores unless `--threads N`). Metal and WGSL have no f64.

Today's run is validation rung 0 on a C8 aquaplanet: total area against
4 pi R^2, water volume, every edge ghost and seam face checked, and the first
CFL decision; the printed lines equal the reference's.

## Files

| Path | What |
| --- | --- |
| `src/params.fab` | constants, the f64 parameter block and clock layouts, the flip profile |
| `src/sphere.fab` | the cubed sphere: panel layout, geometry planes, ghost and seam tables |
| `src/terrain.fab` | terrain planes, the prepared-file format, the synthetic aquaplanet, ghost fill |
| `src/kernels.fab` | the solver contract and the written kernels |
| `src/solver.fab` | the declared solver kernels (bodiless, `@ unstable`) |
| `src/main.fab` | the corpus-size run |
| `smoke/` | the suite case: the same run over the template base, stdout from the reference |
| `probe/` | kernel probes: the kinematics clock dump (compared by `reference/kinematics_probe.py`) and the GAPS probes |
| `reference/global_reference.py` | independent binary64 reference for the golden |
| `prep/convert.sh` | GDAL mosaic of the 288 ETOPO 2022 15" tiles into one raw f32 grid |
