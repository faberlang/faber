# Chemical diffusion

This package runs the phase-1 Gray–Scott regular workload on a periodic grid.
The checked lane kernels compute a complete local reaction stage, then a
complete five-point diffusion stage using `shift(...).edge<wrap>()` stencil
views inside `do device`, with one output writer per cell.

Run from the repository root:

```sh
target/debug/faber run --device cpu --threads 2 corpus/simulations/chemical-diffusion -- coupled 40 0.1 medium
target/debug/faber run --device metal corpus/simulations/chemical-diffusion -- coupled 40 0.1 medium
target/debug/faber run --device cuda corpus/simulations/chemical-diffusion -- coupled 40 0.1 medium
target/debug/faber run --device cpu --threads 2 corpus/simulations/chemical-diffusion/smoke
```

Arguments are `CASE STEPS DT SHAPE`. Defaults are `coupled 40 0.1 medium`.
Cases are `coupled`, `diffusion`, `equilibrium`, and `reaction`; shapes are
`small` (17×19), `medium` (33×35), and the phase-2 refinement rungs
`refine1` (66×70, h = 0.5) and `refine2` (132×140, h = 0.25) — the same
physical domain as `medium` with the mesh refined, seed thresholds scaled,
and the time step reduced per `SCIENTIFIC_MODEL.md`. Output is one CSV
header and one row per cell. The equations, fixtures, and frozen tolerances
are described in `SCIENTIFIC_MODEL.md`.

The package requires native kernel execution (`--device cpu`, `--device metal`,
or `--device cuda` on `sm_80+`). `--device cpu` selects Faber's CPU lane
runtime; it does not replace the lane kernels with a host loop.
