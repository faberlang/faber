# Corpus simulations

Complete Faber workloads with small, self-contained smokes and the compact
reference oracles used to check their outputs. Benchmark harnesses, receipts and
larger reference data stay under `corpus/acceptance/` and are not part of the
public export.

| Simulation | Distinctive work | Routes shown |
| --- | --- | --- |
| [a2-flood](a2-flood/) | The crust-flip regional flood solver at corpus size: runtime-extent stencil kernels, a device-resident clock fed by a `reduce via max`, open-edge characteristic ghosts, 20 adaptive steps on a synthetic 8 x 8 grid, pinned against an independent binary64 reference | cpu, metal, cuda (see README) |
| [chemical-diffusion](chemical-diffusion/) | Coupled spatial chemistry using shifted `edge<wrap>()` stencil views and `do device`, checked against an independent reference | cpu, metal, cuda |
| [drone-mission](drone-mission/) | Branchy aircraft mission evaluation: each GPU lane flies a whole mission (`relaxed` tier with `--safe` verification) | cpu, metal, cuda |
| [fusion-containment](fusion-containment/) | One Latin Faber source for particle orbits (`fac machina`, `laxus` tier, on-device reductions), compared across CPU, Metal and CUDA | cpu, metal, cuda |
| [global-flood](global-flood/) | The A2 flood solver on the whole sphere, binary64 only: a cubed-sphere grid built by device kernels, geometric ghost and seam tables, terrain on cell faces; C8 aquaplanet validation run, pinned against an independent binary64 reference | cpu (threaded), cuda (see README) |
| [h264-encoder](h264-encoder/) | A constrained-baseline H.264 encoder on native multicore CPU work; no GPU acceleration is claimed | host (`clif-jit`, `--target rust`) |
| [rocket-nozzle-flow](rocket-nozzle-flow/) | Quasi-one-dimensional compressible nozzle flow: case schema, geometry, HLLE/SSP-RK2 host solver and f32 device primitives | cpu, metal, cuda |
| [schelling-nd](schelling-nd/) | Deterministic d-dimensional Schelling segregation on a torus with `do device` lane kernels and `reduce via argmin` | cpu, metal, cuda |
| [structural-fea](structural-fea/) | Three-dimensional linear elasticity (Hex8 finite elements, matrix-free Jacobi CG, Gauss stress recovery) | host (`clif-jit`, `--target rust`), cpu/metal (`device_solver.fab`) |
| [swarm-decimal](swarm-decimal/) | Deterministic many-actor simulation with `d64` fixed-point decimal arithmetic | cpu, metal, cuda |

Each directory has an English README and a `PROVENANCE.md`. In this repository,
`cargo build -p faber` includes the default CLIF-JIT and device runtimes (add
`--features hir-rust` for `--target rust` and `--features interpreter` for
`--device interpreter`); `--device cuda` targets NVIDIA `sm_80+` GPUs. Each
README gives its exact route requirements.
