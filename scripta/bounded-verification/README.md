# Bounded-value verification lane

This lane authorizes the three narrowly targeted crate tests below and, on an
appropriately equipped verification host, the bounded corpus commands below.
It does not authorize golden updates. Agent sessions must follow their own
execution restrictions: hand clif-jit corpus commands to after-merge CI, and
run other targets only on an authorized host. Record revision, commands, exit
statuses, counts, unavailable capabilities and golden drift with each run.

```sh
cargo test --locked -p radix-types aliasing_container_test
cargo test --locked -p radix-semantic --lib borrow_bounded_capture_test
cargo test --locked -p radix-semantic --lib bounded_value_inventory_test
```

## Corpus on an equipped host

Use a built `target/debug/faber-full`; run all three commands for each supported target,
substituting TARGET:

```sh
target/debug/faber-full corpus corpus/behavior --target TARGET --filter bounded-acquisition/
target/debug/faber-full corpus corpus/behavior --target TARGET --filter bounded-value
target/debug/faber-full corpus corpus/reference --target TARGET --filter bounded-value
```

`--filter` is a case-id substring (48 behavior cases carry the
`bounded-acquisition/` prefix; the reference filter matches the concept,
operator-group and reject bounded-value cases). The behavior suite root is
`corpus/behavior`; its `bounded-acquisition` subdirectory is not a suite root
and selecting it directly does not discover its cases. Every selector adds to
the union; nothing narrows it.

The default build supports clif-jit. The retired `runner` target is spelled
`interpreter`: the corpus leg spawns `faber run --device interpreter` children
from the same binary, so the build needs the separate `interpreter` feature
(opt-in, not in `default` and not in `full-targets`). That feature chain is why
the leg is host-only: `scripta/locked-release-build` builds
`full-targets,hir-c,prebuilt-clif-runtime`, so no release binary carries it, and
`corpus-target` accepts `clif` but has no `interpreter` target. `ts` and `go`
require `full-targets`; `rust` requires `hir-rust`, also included in
`full-targets`. The host also needs the relevant external target toolchains.
`llvm-host` was removed and has no supported replacement under that name. Report
missing binaries, features or toolchains rather than treating a skipped target
as a pass.

## Target coverage

| Target | Enabled by | Nightly owner | Notes |
| ------ | ---------- | ------------- | ----- |
| `clif-jit` | default build | `main-corpus` | Runs `reference`, `product` and `behavior` on cpu. The filtered commands above are also hub after-merge checks. |
| `interpreter` | `--features interpreter` | none | The retired `runner` leg. `corpus-target` accepts `clif`, not `interpreter`, and `locked-release-build` omits the feature, so only a host build can run it. |
| `ts`, `go` | `--features full-targets` | `corpus-target` | Behavior suite needs a dispatch with `target: ts` (or `go`), `faber: nightly` (or `edge`) and `suites: behavior`; `reference` is already in the `suites` default. |
| `rust` | `--features hir-rust` | `corpus-target` | Same dispatch shape as `ts`/`go`: `suites: behavior` to run the behavior suite, since the default is `reference product`. |
| `llvm-host` | removed | none | No supported spelling; do not report it as run. |

`main-corpus` and `corpus-target` never compile faber: they take a release or
prebuilt full binary. Check their results separately; a target no workflow
covers (`interpreter` here) is unavailable, not passing.

These commands verify existing goldens, not regenerate them. Check corpus and
Norma for changes before and after the run. For unfiltered full-suite runs,
`scripta/corpus-legs` and `scripta/corpus-legs-summary.py` provide per-target
logs and summaries; `corpus-legs` does not accept a filter.

## Proof status for bounded-value behavior

At `cd30168723d9f882290aae7556baae5196b12fad` (2026-12-05),
`cargo test --locked -p radix-types aliasing_container` passed 8 tests (exit 0).
`cargo test --locked -p radix-mir-lower record_copy_with_changes` passed 2
(exit 0), and `cargo test --locked -p radix-semantic --lib
borrow_bounded_capture_test` passed 80 (exit 0). The separate
`bounded_value_inventory_test` run failed (exit 101; 2 passed, 1 failed):
`corpus_and_norma_surface_has_no_unmarked_bounded_acquisition` reported E1664
in `corpus/reference/reject/ref-bounded-view-escape-closure-en/ref-bounded-view-escape-closure-reject-en.fab`.
No corpus goldens were updated.

| Target | Status | Follow-up |
| ------ | ------ | --------- |
| `clif-jit` | Pending suite-context CPU run; earlier cited cases were not run, not failures. | After-merge `main-corpus` / filtered behavior command above. |
| `interpreter` | Unavailable in the agent lane; no target-wide run recorded. | An equipped host owner must run the three commands above with the interpreter feature. |
| `ts` | Pending target-wide behavior proof; emission checks alone are not execution. | `corpus-target` owner dispatches behavior. |
| `go` | Pending target-wide behavior proof; individual executable cases are not suite proof. | `corpus-target` owner dispatches behavior. |
| `rust` | Pending target-wide behavior proof. | `corpus-target` owner dispatches behavior. |

No target-wide bounded-value behavior failure has been established by the cited
unrun cases. Nested and bidirectional fixtures and aggregate copy-with-changes
remain subject to each target's suite run. Text rebinding proves only slot
independence, not deep copying under element mutation.

## Migration ledger

- `aliasing_container_test`: TypeTable classification invariants; keep in Rust.
- `borrow_bounded_capture_test`: inline analyzer sources; candidate for
  `scripta/extract-test-cases`, subject to preserving its assertions.
- `bounded_value_inventory_test`: analyzer sweep of bounded-type sections in
  corpus and Norma, including declared SEM067 oracles. Assess migration of
  remaining cases and Norma coverage before removing it; the filtered
  corpus runs alone do not replace this inventory.

### Copy-consumer audit

| Consumer | Copy mechanism | Coverage |
| -------- | -------------- | -------- |
| MIR lowering `aggregate::field_needs_value_copy` | Duplicates inherited explicit-value fields on record updates. | `record-copy-with-changes`, `nested-copy-with-changes`, `record-copy-with-changes-queue-stack` |
| MIR lowering `conversion::lower_record_to_genus_conversio` / `lower_genus_to_record_conversio` | Record↔genus conversions wrap unmarked bounded explicit-value fields in `Duplicate`; marked view fields keep view semantics. | `record-copy-with-changes-queue-stack` (drains the source record after the converted copies mutate) |
| MIR interpreter `Duplicate` / `Value::deep_copy` | Recursively copies values. | Bounded-value behavior cases (host-only proof pending). |
| clif `runtime_duplicate` | Container handles use `DUPLICATE`; text passes through. | Bounded-value behavior cases (after-merge proof pending). |
| TS `field_needs_value_copy` / `write_record_genus_conversion` | Inherited explicit fields and record↔genus bounded fields are duplicated. | `record-copy-with-changes`, `record-genus-conversion-independence` |
| Go `copy_fields` / `copy_value` | Explicit fields use the copy recipe; record↔genus conversions reconstruct and copy bounded fields. | `record-copy-with-changes`, `record-genus-conversion-independence` (`record_genus_bounded_copy_runs` executes Go). |
| Rust `stmt` / `expr::ascription` | Copy bindings clone; own views move. | `copy-bidirectional-en`, `record-copy-with-changes` |
| Rust `convert::try_generate_record_genus_conversion` | Record↔genus conversions reconstruct field-by-field with `.clone()`. | `record-copy-with-changes-queue-stack` (nightly proof pending) |
| Python `field_needs_value_copy` | Inherited explicit fields use deep copy. | `record-copy-with-changes` (outside target ruling). |

A record↔genus conversion (`a ↦ Genus`) is an unmarked fresh-value read of a
named place, so its bounded fields must duplicate, never share, the source
carrier; the MIR conversion fix above enforces that for the runner and clif.
TypeScript reconstructs both conversion directions and duplicates unmarked
bounded fields. Go emission for both conversion directions is covered by
`record_genus_conversion_copies` tests; `record_genus_bounded_copy_runs` builds
and executes the list conversion behavior case.
Go record field append now uses the statement mutator capacity guard.
`record_queue_stack_bounded_copy_with_append_runs` executes bidirectional
queue/stack append and removal, including spare backing capacity, and
`record_queue_stack_append_capacity_runs` checks both overflow paths.
`record_queue_stack_bounded_copy_runs` checks field removal and empty removal.
`bounded_queue_stack_copy_iteration_runs` executes both the record-update and
bidirectional-copy queue/stack cases with Go; bounded stack `for from` walks top-first.
`bounded_nested_list_copy_runs` and `bounded_nested_record_update_copy_runs`
execute bidirectional nested-list writes through the Go copy-bind and inherited
field paths, respectively. `generic_bounded_class_copy_runs` and
`generic_bounded_queue_stack_class_copy_runs` execute generic bounded list,
queue and stack field copies after type-argument substitution. These are
individual cases, not a target-wide proof.
The full Go corpus proof remains pending.

Bounded text has no representable element store in MIR values. Field stores
replace the record slot, so rebinding cannot observe a shared text handle;
`record-copy-with-changes-text-rebind` proves slot independence only.
`string-copy` and `ascii-copy` cover copy bindings, not mutable text storage.
The clif text pass-through is therefore not an observable mutable alias.
Target proofs remain pending as assigned above; llvm-host is removed.
