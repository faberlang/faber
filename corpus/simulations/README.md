# Corpus simulations

Complete Faber workloads with small, self-contained smokes and the compact
reference oracles used to check their outputs. Benchmark harnesses, receipts and
larger reference data stay under `corpus/acceptance/` and are not part of the
public export.

| Simulation | Distinctive work | Routes shown |
| --- | --- | --- |
| [a2-flood](a2-flood/) | The crust-flip regional flood solver at corpus size: runtime-extent stencil kernels, a device-resident clock fed by a `reduce via max`, open-edge characteristic ghosts, 20 adaptive steps on a synthetic 8 x 8 grid, pinned against an independent binary64 reference | see its README |
| [chemical-diffusion](chemical-diffusion/) | Coupled spatial chemistry, checked against an independent reference with CPU worker and partition controls | see its README |
| [fusion-containment](fusion-containment/) | One Latin Faber source for particle orbits, compared on the reference route, multicore CPU and Metal, with a partition audit | reference, cpu, metal |
| [drone-mission](drone-mission/) | Branchy aircraft mission evaluation: each GPU lane flies a whole mission | reference, cpu, metal |
| [swarm-decimal](swarm-decimal/) | Deterministic many-actor simulation with fixed-point decimal arithmetic | see its README |
| [global-flood](global-flood/) | The A2 flood solver on the whole sphere, binary64 only: a cubed-sphere grid built by device kernels, geometric ghost and seam tables, terrain on cell faces; today a C8 aquaplanet validation run (skeleton; the solver kernels are being built), pinned against an independent binary64 reference | cpu (threaded), reference |
| [h264-encoder](h264-encoder/) | A constrained-baseline H.264 encoder on native multicore CPU work; no GPU acceleration is claimed | cpu |
| [rocket-nozzle-flow](rocket-nozzle-flow/) | Quasi-one-dimensional compressible nozzle flow (paused spike): case schema, geometry, HLLE/SSP-RK2 host solver and f32 device primitives | reference, cpu |

Each directory has an English README and a `PROVENANCE.md`. Device execution and
the native Rust emitter are in the released Faber binary, not the open-source
build; each README gives its exact route requirements.
