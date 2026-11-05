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

The simulation retains its original alternating-state layout and materialized
neighbor tensors as the numerical baseline. That layout is no longer required
to avoid the original constructor cycle. Its extra storage and transfers remain
part of measurements; no performance improvement is claimed from this repair.

## Kernel-module formatting - resolved

The formatter originally rejected the package's exported generic kernels with
`ADM001:nucleum_orphaned_annotation` even though package checking accepted them.
It now carries package export admissions into initial analysis and emitted-source
revalidation. Package and per-file formatting preserve kernel annotations;
English and Latin regression tests also retain invalid-source rejection.

The real chemical package now formats successfully and its second format check
is stable. The initial failures and the new passing command receipts are retained
with the acceptance evidence; historical failed results are not overwritten.
