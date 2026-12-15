# Runtime-id gather on the AIR/AD source lane

**Status:** ruled (admitted), 2026-11-24; implemented against
`3af052def2790158d53663a34fa1e977e921c0aa`, with the out-of-range rule
extended to the compiled device gather.

**Tracking:** prior work. **Closure audit:** every part of this issue is on
the tree and nothing remains to build: the ruling recorded below, the AIR/AD
admission (`air/lower.rs` accepts a literal integer array or a rank-one
`tensor<u32, [n]>` ids operand), the from-source gradient receipt
(`gt19_gather_backward_from_source` and
`corpus/behavior/ad-gather/gather-gradient-from-run-time-ids-accumulates-repeated-rows`),
and the out-of-range rule on the interpreter, the clif host, the CPU device
and the KIR/GPU faults, with the zero-row substitute case retired. The split
parts (prior work, prior work) are closed.

## Ruling record

The operator ruled: **no new syntax**, and the AIR/AD lane admits
`table.gather(ids)` with run-time ids under the same rules as the host.

- **Spelling.** The existing method, `table.gather(ids)`, with ids typed
  rank-one `tensor<u32, [n]>`. The Latin spelling is the existing one; nothing
  is translated and no locale row is added.
- **Meaning.** The rows of `table` selected by `ids`, in order, exactly as the
  host gather.
- **Out of range.** In MIR and the host execution paths described here, an id at or past the table's first-axis extent stops the
  program with the same named error the host gives ("tensor gather id 9 is out
  of range for table rows 4"), checked at run time when it cannot be proven at
  compile time. Never clamped and never wrapped on those paths. Native
  StableHLO/XLA clamps out-of-bounds gathers and drops out-of-bounds scatter
  updates; portable programs must supply in-range indices. The AD-lane VJP's ScatterAdd
  has no source spelling and is produced only as the Gather companion, so its
  destination rows are the table rows and it reports the same shared wording
  (interpreter unit tests
  `tensor_gather_out_of_range_reports_host_gather_text` and
  `tensor_scatter_add_accumulates_repeated_ids_and_fails_closed_on_bad_id`,
  which pin id 9 into 4 rows against exactly that text). The primal source
  expectation is
  `corpus/behavior/ad-gather/gather-out-of-range-run-time-id-stops-the-program/main.fab`.
  The compiled device gather stops the chunk with a named gather-bounds fault,
  as the interpreter and host do; the CPU device names the id and table row
  extent in that message, formatted host-side from the gather bindings the
  lowering records.
- **Gradient.** Scatter-add into a zero gradient shaped like the table: each
  output row's gradient is added into the table row its id selected, repeated
  ids add up, and rows no id selected get zero. The AD pass already had this
  rule; only the admission gate changed.
- **What changed.** The literal-ids requirement on the AIR lane is removed.
  Literal ids keep working and keep their compile-time range check. The
  from-source Gather/ScatterAdd gradient receipt now exists
  (`gt19_gather_backward_from_source` and
  `corpus/behavior/ad-gather/gather-gradient-from-run-time-ids-accumulates-repeated-rows`),
  and the embedding case may use gather in place of the one-hot product in a
  later change.
- **Left out.** Skipping the run-time range check for ids whose range is
  proven by ranged index types waits for prior work's containment rule. The host
  gather is unchanged.

### Open questions

1. **Out-of-range ids on the device kernels (closed).** The compiled gather
   stops with a named gather-bounds fault instead of reading an all-zero row.
   The native MIR lane the CPU device compiles names the run-time id and table
   row extent in that message, read from the ids buffer and row extent bindings
   recorded for each gather site; the frozen chunk status is unchanged. The
   CPU's KIR route lowers the same gather onto that fault, so
   `corpus/behavior/device-gather/gather-out-of-range-stops-the-program` runs
   there too; the Metal and PTX printers take the recipe through the shared
   module sink, and a target without the capability refuses the kernel by
   name. No device lane reads a zero row for an out-of-range id: the corpus
   case asserting that substitute was retired with the ruling and stays
   retired.
2. **Run-time `n`.** The AIR lane proves `n` statically; a lifted run-time
   extent ids operand is not admitted yet and belongs to the general AIR
   dynamic-shape work.
3. **The ids gradient slot.** The companion ABI keeps one zero tensor slot per
   tensor parameter, including integer tensors. Dropping integer tensors is a
   separate ruled ABI change.

## Why

GT19 proves the reverse-mode gradients of the transformer ops. Its Gather and
ScatterAdd gradient is proven only structurally, from hand-built AIR through
MIR to the runtime call, because Faber has no admitted source form for
gathering table rows by ids computed at run time
(`crates/radix-module/src/driver/gt19_ad_acceptance_test.rs`). The transformer
training cases therefore use a one-hot product for the embedding gradient:
`corpus/training/embedding-backward-ad/main.fab` explains the workaround and
its extra 289.4 MB and 48.3 GFLOP per unit.

The front end is not missing a source spelling. K7c gave `tensor.gather` a
`tensor<u32, [n]>` ids parameter on the host and MIR lanes:

- the intrinsic registry declares one `TensorIndexIds` operand and a
  `GatherShape` result (`crates/radix-intrinsics/src/registry.rs:1130`);
- the typechecker types that operand as a rank-one `tensor<u32, [n]>` and lets
  the argument supply `n` (`crates/radix-semantic/src/passes/typecheck/intrinsics.rs:1175`);
- machine kernels already gather by a runtime ids parameter
  (`corpus/behavior/device-gather/gather-rows-by-run-time-extent-ids/main.fab`);
- the MIR runner already gathers and rejects bad ids
  (`crates/radix-mir-interpreter/src/runtime/tensor_layers.rs:649`).

The gap is the `@ radix lane "air"`/AD path. Its gather construction resolves
the ids to a literal integer array and fails closed otherwise
(`crates/radix-module/src/air/lower.rs:809`). Its bridge materializes only
literal ids (`crates/radix-air-bridge/src/to_mir.rs:709`), and reverse-mode AD
refuses a non-literal id operand before applying the VJP
(`crates/radix-air/src/reverse_ad/validate.rs:558`). So the AD lane cannot
accept the source call that every other lane already accepts, and the
from-source Gather/ScatterAdd gradient receipt cannot be written.

## Decision requested

The operator is asked to rule on five linked points. The recommendation is
given first; any of the alternatives is implementable, but the follow-up need
changes with the answer.

1. **Admit it?** Recommend **yes**: one source spelling, `table.gather(ids)`,
   is admitted on the AIR/AD lane when `ids` is a runtime `tensor<u32, [n]>`,
   including inside an AIR-lane kernel that has a backward companion. The
   alternative is to keep the AIR/AD lane literal-only; then GT19 keeps the
   one-hot workaround and this gap stays open by ruling rather than by
   accident.

2. **Spelling and locale.** Recommend **reuse `gather`**. It is already the
   intrinsic row's en spelling and la falls through to the same identity row
   (`locale/en/pack.toml:419`); no new keyword, glyph or locale row is needed.
   A different la word would be a new locale proposal and is not recommended.
   The receiver stays a tensor and the one argument stays an ids tensor; the
   literal list form is not accepted as ids, because that is what K7c retired.
   The proposal adds no second spelling such as an indexing operator.

3. **Ids typing.** Recommend exactly **rank-one `tensor<u32, [n]>`**, with `n`
   a compile-time or lifted run-time size. `u32` already excludes negative
   ids, so no negative check belongs in the source contract. A
   `lista<numerus>`, `lista<u32>`, `tensor<numerus, [n]>` or rank-two ids
   operand stays a type error (`SEM010:argument_type_mismatch`, as
   `corpus/behavior/kernel-legality/a-u32-index-vector-parameter-feeding-gather-is-rejected`).
   The receiver stays a rank-two table `tensor<T, [V, D]>` and the result is
   `tensor<T, [n, D]>`, matching the existing gather row and node contracts.

4. **Out-of-range ids.** In MIR and the host execution paths described here:
   a named run-time error, the host's
   "tensor gather id N is out of range for table rows V", never clamped or
   wrapped. The MIR runner already stops with that error
   (`crates/radix-mir-interpreter/src/runtime/tensor_layers.rs:686`); the
   corpus case
   (`corpus/behavior/device-gather/gather-out-of-range-stops-the-program/main.fab`)
   is that host/interpreter receipt, not a device run. The compiled device
   path's matching stop is proven only by code reading: the CPU device fault
   carries the named reason and names the run-time id and table row extent
   in its text.

5. **Gradient.** Recommend the existing AD rule, now reachable from source:
   for `y = table.gather(ids)`, the VJP with respect to `table` is
   `ScatterAdd(ids, dy)` into a zeroed table, with repeated ids accumulated in
   source order and untouched rows left zero. The ids operand is structural
   and has no cotangent. `ScatterAdd` itself needs no source spelling: it is
   the compiler-generated reverse node, and exposing it directly is a separate
   language question and not part of this proposal.

## What the follow-up need would change

If the ruling admits the proposal, the engineering need is narrow and has a
clear proof boundary:

- **AIR construction** (`crates/radix-module/src/air/lower.rs`): keep the
  literal-id proof, and add the runtime branch. It checks the ids expression's
  type and rank rather than its values, and leaves the literal path
  byte-identical.
- **AIR validation** (`crates/radix-air-nodes/src/nodes.rs`,
  `crates/radix-air/src/reverse_ad/validate.rs`): add a contract that proves
  the table/ids/result shape relation without a literal id vector. The AD gate
  must accept the same operand the construction site accepts.
- **AIR to MIR** (`crates/radix-air-bridge/src/to_mir.rs`): pass a runtime ids
  local straight to `TensorGather`; keep the existing `TensorFromFlat`
  materialization for literal ids and for the ScatterAdd VJP.
- **Runtime behaviour**: the AIR-lane runtime ids operand flows straight to
  the MIR `TensorGather`/`TensorScatterAdd` calls, so the MIR runner's named
  out-of-range error is the ruled behaviour. The compiled device gather stops
  with the same named fault rather than reading a zero row.
- **Receipts**: a from-source AIR/AD case with a `[4, 2]` table, repeated and
  out-of-order ids, and a backward companion that checks `ScatterAdd`
  accumulation against an independent oracle. `gt19_gather_scatter_backward_chain`
  remains the structural receipt; the new case closes the source receipt GT19
  left out. The existing embedding-backward one-hot case can then be replaced
  by the direct gather form in a later change, but is not touched here.
- **Grammar and locale**: record the ruling in the tensor-method prose and
  regenerate the grammar. en and la need no intrinsic-row change because
  `gather` is already their spelling.

If the ruling refuses runtime ids on the AIR/AD lane, the follow-up need is
only to record that refusal in the language rulings and the GT19 comment, and
the one-hot embedding case remains the supported training form.

## Alternatives considered

- **Admit a literal list on the AIR lane too.** Rejected here: it needs the
  runtime `↦` conversion that the v1 AIR subset deliberately refuses, and it
  would not help an ids vector computed at run time, which is the actual
  embedding/attention case.
- **Add a new indexing syntax or glyph.** Rejected: K7c already settled the
  method spelling and the method name is identical in en and la. A second
  spelling would divide the corpus and the AD rules for no new capability.
- **Admit `scatter_add` as a source method at the same time.** Not proposed:
  the gradient receipt needs only the compiler-generated VJP. A public
  scatter-add has its own aliasing, accumulation-order and out-of-range
  questions, and should be ruled separately if it is wanted.
- **Keep per-target out-of-range behaviour.** Rejected as a language rule:
  the same source and ids should not silently differ between a Metal run and
  a host gradient run. The ruling should name one behaviour and the follow-up
  should make every lane match it.

## What does not change

The host and MIR typing of `gather` (`tensor<u32, [n]>` ids, `[n, D]`
result), the intrinsic registry row, the en/la spelling, and the existing
literal-id AIR path are unchanged. No syntax is added to the grammar until the
ruling is recorded, and no corpus case is added by this document.
