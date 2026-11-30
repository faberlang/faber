# GAPS.md — compiler and engineering gaps found by this simulation

Every entry names the constraint the device routes impose at this compiler
state (base `65fa3810c7`), the minimal repro under `reference/gaps/`, and
the workaround this package uses. All repros were run with the worktree
release CLI (`target/release/faber`); each prints the divergence or
refusal itself. Gaps are ordered by load-bearing weight for this
simulation.

## 1. `wrapping<u64>` host math miscompiles on the JIT host half of device routes

`u64-host-jit-miscompile.fab`: a splitmix64 written in `wrapping<u64>`
locals in `main`, with one trivial kernel so the host half runs on the
clif JIT. Reference prints the correct stream; `--device cpu` and
`--device metal` print zeros and garbage (`d,0`, then non-reproducible
values). This forced the RNG redesign: the host now uses a 31-bit LCG
with xorshift-mixed output in plain `i64` (every product < 2^62), which
is byte-exact on every route. A `mut wrapping<u64>` parameter also loses
its wrapping policy across calls on the interpreter (advance traps with
`integer overflow` on the second call) — the state rides in a `mut i64`
class field instead.

## 2. `wrapping<u32>` lane arithmetic miscompiles on the CPU device route

`wrapping-u32-lane-cpu-miscompile.fab`: a per-lane integer hash in
`wrapping<u32>` locals writes different values on `--device cpu` than on
`--device interpreter`/`--device metal` (unreduced 64-bit-ish values reach
the f32 output). This is why the simulation has **no device-side
randomness at all**: per-round seeded cell orders are uploaded as tables
and moves pick by `reduce via argmin` over table ranks.

## 3. `u64` state tensors do not persist across kernel launches (CPU route)

`u64-tensor-state-not-persistent.fab`: a kernel advances a
`mut tensor<u64, [1]>` RNG state; on `--device cpu` the readback stays 0
and every draw repeats the first value. Reference is correct. No
workaround needed beyond avoiding u64 tensors entirely.

## 4. `u64` scalar kernel params have no device encoding; `u64` has no Metal lane

`u64-scalar-param-encoding.fab` shows the CPU refusal ("scalar parameter
of 8-byte element type has no device encoding (only 32-bit scalars)");
the same shape on Metal refuses with "the `u64` value it needs has no
native Metal lane". All kernel scalars here are `i32`/`f32`/`u32`.

## 5. Negative `i32` value stores fault on the CPU device route

`negative-i32-store-cpu-fault.fab`: storing a negative `i32` **value**
(a param or a tensor read; the `-1` literal path is fine) into a tensor
cell inside a kernel aborts with `checked arithmetic failed` on
`--device cpu`; reference and metal accept it. All integer sentinels are
therefore `2147483647` (`i32` max), never negative; float sentinels
(`-1.0`) are unaffected.

## 6. Rank-2 tensors admit no computed first index in kernels

`rank2-computed-index.fab`: indexing `tensor<_, [C, 2]>` at
`[[cell, 0]]` where `cell` is a value (a read or a param) is
`SEM008 nucleum_extent_unproven` (an error), while the same value index
on a rank-1 tensor is only checked (`WARN033`). Every state field is a
separate rank-1 tensor; the only rank-2 tensor (the neighbour table) is
indexed exclusively at a lane's own coordinate.

## 6b. Tensor extents follow size parameters; tensor RANK does not

The dimension-sweep brief asked for the dimension as a compile-time size
generic. Extents do: the whole package is `<size C, size A, size OFF>`
kernels over runtime extents. Rank does not: a d-dimensional board
cannot be `tensor<_, [L, L, ...]>` with d following a size parameter
(rank is a literal in the type), so the board is flat `[C]` with a
host-built neighbour table - the sanctioned fallback. Combined with
gap 6 (no computed rank-2 indexes in kernels), the flat layout is also
the only device-admissible one.

## 7. Sequential kernels: one mut buffer, and no scatter at runtime rows

`sequential-kernel-one-buffer.fab`: a sequential kernel writing two mut
tensors is refused on both device routes ("stores to more than one
output parameter"). `seq-scatter-write-declines.fab`: a sequential
kernel writing at a param-supplied row (`log[row] ← t`) cannot decompose
("projected storage in a decomposed loop"); branchy sequential bodies
fail with "only value computations and collection recipes are supported
in decomposed loops". Consequences: every kernel here is a lane kernel
over the tensor it mutates (point-writes included — `apply_board`
scans the whole board for its two writes), and the per-visit log is a
per-round tensor whose lane `y == k` writes its own row.

## 8. `scan via` is not admitted on the CPU device route

`scan-not-admitted-and-i32-reduce.fab`: a kernel whose only work is a
`scan via sum` into a mut tensor gets no kernel admitted
(`E_DEVICE_NONE_ADMITTED`) on `--device cpu`; the same file also shows
an `i32` reduce accumulator refusing (`nucleum_trapping_store`) where
`f32` admits. The pick therefore uses `reduce via argmin` over f32
ranks (exact: integer ranks ≼ 2^24), not a prefix-scan selection.

## 9. Lane-coordinate conversions in reduce bodies decline the JIT

`reduce-coordinate-conversion-decline.fab`: converting the lane
coordinate inside a reduce body (`✓ (y ↦ f32) ✗ …`) makes the clif JIT
decline with "invalid MIR: conversion source type mismatch" on cpu and
metal (reference runs it). Reduce bodies here return plain values only.

## 10. Kernel genus parameters force the interpreted lane engine (CPU)

A kernel taking a `class` parameter (even with only an `f32` field)
logs `ENGINE002 ... kernel genus parameter` and runs interpreted on the
CPU device route, which `faber run` refuses (`ENGINE002`). All kernel
parameters are scalars and tensors; no repro file (found in-tree during
development, fixed by inlining the one field as an `f32` scalar).

## 11. Metal lane conversions are widening-only

In lane bodies, Metal admits no `u8 → f32` and no `f32 → i32 via
Floor` (the a2-flood kernels header already documents the latter).
Colours are `i32` throughout and colour-to-float joins happen through
same-type compares and literal branches, never conversions.

## 12. Host `⇇` into a device-resident tensor outside a device region leaves stale state

During development, per-round `visit ⇇ …` / `order ⇇ …` statements
between device regions produced a frozen round-0 state with no
diagnostic (the run "succeeded" with stale data); fresh tensor bindings
per round (`let tensor<…> visit ← list ↦ …`) upload correctly. Not
isolated to a minimal file; recorded from the session transcript.

## 13. No conditional launch or scatter: happy visits still pay the board sweeps

(Update, engineering pass: the neighbour table this entry also blamed
is gone - adjacency is now coordinate-based - so this entry is purely
about the per-visit sweep skip that needs a device feature.)

A visit whose agent is satisfied still launches the full per-move kernel
sequence, and each of those kernels sweeps all C cells (three of them
scan each cell's whole neighbour row): one round costs about
agents x cells whether or not anyone moves, and the launch stream alone
was 9.23M launches for a 19k-move run. Skipping the no-op visits needs
a device feature the routes lack - a conditional launch, a host-visible
per-visit flag cheap enough to branch on, or scatter writes so the
point-write kernels need not scan. This, more than the O(C*OFF) per
move, is what caps the board sizes (see PATTERNS.md A12 and the
schelling-nd receipts). Filed as a Vivi need with the reviewer's
analysis.

## Non-gaps (language rules this package leans on, verified live)

- Runtime-extent tensors via `let size` witnesses and size-generic
  kernels with `<size C, …>` signatures work on all three routes.
- `reduce via argmin` implements the first-index tie law as a
  route-independent parallel combine — the load-bearing determinism
  trick for the move pick.
- Integer arithmetic in `f32` is exact to 2^24; every counter and rank
  stays below it on the corpus and sweep sizes, so no tolerance enters
  the model at all.
