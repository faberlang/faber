# Structural finite element analysis

A verified Faber solver for static, three-dimensional, isotropic linear
elasticity. Faber builds a fully integrated eight-node hexahedral element,
applies the global stiffness operator without assembling a global matrix,
solves for displacement with Jacobi-preconditioned conjugate gradients, and
recovers stress and von Mises stress at element centers and eight Gauss points
per element.

This is scenario code. Consolidation into a simulation library is future work.

Parallel work resumed from the paused checkpoint. The original F64 solver
below remains verified. The F32 factored operator passes its controls on the
reference route, on CPU workers, and on Metal, and `src/device_solver.fab`
assembles it into an end-to-end accelerated solve: Jacobi-preconditioned
conjugate gradients over the factored operator with stress and von Mises
recovery, launched per route with run flags (`--device`, `--threads`,
`--partitions`; the source never names a placement). Qualification receipts
live in `corpus/acceptance/structural-fea/receipts/` (dated directories;
`2026-11-08-device-solver` qualifies the device solver against the F64 host
oracle). The paused-operator checkpoint in the private working records is
resolved: its exit-70 divergence no longer reproduces — the device routes
refused at the engine level first, and that host-half refusal is fixed.

## Run

From the repository root, build the local compiler (with `--features hir-rust`
for `--target rust`) and the native host package:

```sh
cargo build -p faber --features hir-rust
target/debug/faber check corpus/simulations/structural-fea --deny-warnings
target/debug/faber build corpus/simulations/structural-fea --target rust
corpus/simulations/structural-fea/target/debug/structural-fea
```

The default is a 1 m × 0.1 m × 0.1 m cantilever, 4×1×1 elements, E=70 GPa,
Poisson ratio 0.3, with a total downward force of 1,000 N distributed over the
free end face. The x=0 face is fully fixed. A coarse Hex8 mesh is too stiff in
bending; use the refinement comparison before drawing quantitative conclusions.

For explicit inputs, supply exactly fourteen arguments:

```text
mode nx ny nz lx ly lz E nu fx fy fz relative_tolerance max_iterations
```

Lengths are metres, E/stress are Pa, forces are N, displacement is metres and
energy/compliance are J. Counts are element counts. Example:

```sh
corpus/simulations/structural-fea/target/debug/structural-fea \
  beam 16 4 4 1 .1 .1 7e10 .3 0 0 -1000 1e-10 3000 > beam.csv
```

`patch` selects a manufactured affine-displacement control. It prescribes
u=(.01x+.02y, -.003y+.01z, .005z+.004x) on all exterior nodes and solves the
interior without an applied force; the force arguments are unused in patch mode. This exercises nonzero prescribed
displacement, shear and normal stress. Its positive strain energy comes from
boundary work; its applied-force compliance is zero.

For a small interpreted check, explicitly select the MIR reference route:

```sh
target/debug/faber run corpus/simulations/structural-fea --device interpreter
```

The commands above run the native Rust or interpreted host F64 solver; the
package also builds and runs through the Cranelift JIT (`faber build
corpus/simulations/structural-fea --target clif`). The F32 device solver is a
separate entry file with the same fourteen arguments:

```sh
target/debug/faber run corpus/simulations/structural-fea/src/device_solver.fab \
  --device cpu --threads 8 -- \
  beam 16 4 4 1 .1 .1 7e10 .3 0 0 -1000 1e-2 3000
```

Its printed summary is comparable to the host solver's; the F32 iteration
target is coarser than the F64 one (see the receipts for the stated
per-case agreement bounds). The standalone device experiments
(`device_controls`, `partial_controls`, `partial_probe`) check the operator
primitives on every route.

## Results

Output is a complete CSV stream: metadata, solver iteration count and true
relative residual, every node's position/displacement, every element's six
center stress components and von Mises stress, every element's eight Gauss
samples, then a summary. All node rows precede all cell rows, followed by all
Gauss rows in cell-major and point-major order. Stress order is
xx, yy, zz, xy, yz, xz. Each Gauss row has 13 columns:
`gauss,cell_id,point_id,x,y,z,sxx,syy,szz,sxy,syz,sxz,vm`.
Natural coordinates are +/-1/sqrt(3), with point id `4*i + 2*j + k`:
xi outermost, zeta innermost, and negative before positive in each axis.
Summary order is compliance, strain energy, total
constrained-node reaction xyz, arithmetic mean free-face z displacement, and
maximum **element-center** von Mises stress, then **maximum sampled Gauss**
von Mises stress (9 columns including the summary tag). This strict internal
format replaces the earlier center-only stream; old streams are rejected.

The center maximum and sampled Gauss maximum are distinct. Neither is a
converged surface peak or a strength limit. Refine the mesh and choose an appropriate stress-recovery procedure before
using local stress concentrations. Fully integrated first-order hexes can
lock in bending and near incompressibility. Small-strain elasticity does not
model yielding, buckling, fatigue, contact or fracture.

Invalid input, non-finite arithmetic, a nonpositive solver direction, and
iteration exhaustion exit nonzero. A success stream is emitted only after the
solve and stress recovery finish. The solver recomputes the true free-DOF
residual before accepting convergence.

## Verification and inspection

The independent reference assembles B ⊺DB with NumPy and uses a dense direct
solve. It is deliberately limited to verification-sized cases; it never
performs a Faber solver update. The acceptance harness checks the affine patch,
all nodal displacements, center stresses, all Gauss positions/stresses/von Mises
values, reactions, energy, load/material
scaling, invalid inputs, and cantilever mesh refinement.
The independent Gauss recovery constructs B at every sample and applies D*B*u.
A non-affine manufactured displacement u=(x*y,0,0) checks variation within an
element; the affine patch checks constant stress at every sample.

```sh
uv venv target/fea-venv
uv pip install --python target/fea-venv/bin/python -r corpus/acceptance/structural-fea/requirements.txt
OPENBLAS_NUM_THREADS=1 target/fea-venv/bin/python -m unittest discover \
  -s corpus/acceptance/structural-fea -p 'test_*.py'
OPENBLAS_NUM_THREADS=1 target/fea-venv/bin/python corpus/acceptance/structural-fea/compare.py \
  --binary corpus/simulations/structural-fea/target/debug/structural-fea \
  --output-dir corpus/acceptance/structural-fea/receipts/gauss-first
```

Receipts include commands, times, input/output/source hashes, and failures.
The harness exports the fine mesh's Faber displacements and center stresses as VTK,
plus `max_sampled_gauss_vm` cell scalars computed from the emitted eight samples
for ParaView; it does not replace missing results with reference values.
The earlier `receipts/host-first` evidence is retained unchanged.

To generate the optional static figure:

```sh
target/fea-venv/bin/python corpus/acceptance/structural-fea/plot.py \
  corpus/acceptance/structural-fea/receipts/gauss-first/beam-fine.stdout.txt \
  corpus/acceptance/structural-fea/receipts/gauss-first/beam-fine.png
```

The figure colors each cell by its maximum sampled Gauss von Mises stress and
magnifies displacement 100 times. Its colors are distinct from center stress
and do not show a converged surface peak.

Arbitrary CAD import, mesh generation, cutouts and topology optimization remain
future work. [PROVENANCE.md](PROVENANCE.md) names the mathematical sources.
