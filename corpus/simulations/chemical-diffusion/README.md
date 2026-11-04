# Chemical diffusion

This package runs the phase-1 Gray–Scott regular workload on a periodic grid.
The checked lane kernels compute a complete local reaction stage, then a
complete five-point diffusion stage, with one output writer per cell.

Run from the repository root:

```sh
target/debug/faber run --device cpu --threads 2 corpus-simulations/chemical-diffusion -- coupled 40 0.1 medium
```

Arguments are `CASE STEPS DT SHAPE`. Defaults are `coupled 40 0.1 medium`.
Cases are `coupled`, `diffusion`, `equilibrium`, and `reaction`; shapes are
`small` (17×19) and `medium` (33×35). Output is one CSV header and one row per
cell. The equations, fixtures, and frozen tolerances are described in
`SCIENTIFIC_MODEL.md`.

The package requires native kernel execution. `--device cpu` selects Faber's
CPU lane runtime; it does not replace the lane kernels with a host loop.
