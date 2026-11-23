# Compiler findings from the initial spike

## Sequential buffer reuse - resolved

The retained `failures/alias-reuse-cycle.fab` initially failed device-program
construction when a second kernel overwrote a tensor consumed by the first.
The compiler incorrectly treated that later write as the earlier read's producer.

The repair distinguishes caller-initialized generation 0 from kernel-produced
generations 1 and above, carries proven host-call order, and preserves the
initialization of a value read before a later write. Invalid cycles, missing
producers, and uninitialized reads remain rejected. The device wire format is
version 15; older device images must be rebuilt.

The original source now prints `[4.0, 6.0, 8.0, 10.0]` on reference, CPU and
Metal. Additional runtime regressions cover repeated reuse and a reader followed
by an independent overwrite whose declaration appears first in the file.

The simulation keeps its original alternating-state layout and now binds the
four periodic neighbor views of each species inside `diffuse`, so no neighbor
field is materialized (see `PROVENANCE.md`). The earlier materialized-neighbor
form is retained as a second package, `materialize/`, as the provenance
baseline. That layout is no longer required to avoid the original constructor
cycle. The baseline's extra storage and transfers remain part of measurements;
no performance improvement is claimed from this repair.

## Kernel-module formatting - resolved

The formatter originally rejected the package's exported generic kernels with
`ADM001:nucleum_orphaned_annotation` even though package checking accepted them.
It now carries package export admissions into initial analysis and emitted-source
revalidation. Package and per-file formatting preserve kernel annotations;
English and Latin regression tests also retain invalid-source rejection.

The real chemical package now formats successfully and its second format check
is stable. The initial failures and the new passing command receipts are retained
with the acceptance evidence; historical failed results are not overwritten.

## Phase-2 closures (2026-11-08)

Mesh convergence - was refused in phase 1 ("freezes the grid rather than
claiming mesh convergence"). The refinement ladder in `SCIENTIFIC_MODEL.md`
now measures it: the `medium` domain refined to h = 0.5 and h = 0.25 with
dt scaled as h^2, T = 4 throughout. Away from the cell-quantized seed edges
the discrete solutions converge (masked differences 1.0e-3 -> 1.1e-6 per
refinement, both cases); the pointwise max-norm of the frozen cell-defined
initial conditions carries an O(1) quantization floor (about 0.12 between
successive rungs, 0.23 end-to-end), which is a property of the fixture's
seed definition, not scheme drift. Implementation agreement holds at every
rung: faber rust-release vs the binary64 reference within 2.7e-6 with zero
contract-tolerance violations, all faber routes byte-identical. Receipts:
`../acceptance/chemical-diffusion/receipts/phase2-convergence-2026-11-08/`.

Stability check - was looser than the declared cap. The executable now
applies the linear five-point bound per shape's spacing,
`dt * Du * (2/h^2) <= 1/2`: identical to the historical check at h = 1
(the `dt <= 0.25` spike guard still governs there), genuinely protective at
the refined shapes (`refine2` now rejects dt = 0.1). The reconciliation is
documented in `SCIENTIFIC_MODEL.md`; the bounds still do not prove
nonlinear stability or guarantee positivity.

Device residency and transfers - was "no device-residency claim; Metal
timing had the host on the interpreter". The Metal route now runs the whole
process compiled (`--device metal` exits 0: no interpreter
landing), and the run artifact shows the transfers priced, not assumed:
2000 launches, 2 command submits, 1 blocking wait (the final readback) for
the 1000-step coupled run. The host loop still passes the state tensors per
step, so one host->device upload per participating tensor per step remains
part of the measurement (A3); no transfer-elimination claim is made.

