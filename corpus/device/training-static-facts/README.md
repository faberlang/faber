# Training structural-contract proof

This is an initial compiler-facts spike, not an executable trainer. The existing
front end analyzes `model.fab`; the `training_contract` example reads its actual
HIR parameter identities and semantic record types, then invokes the new
`radix-types::record_projection` query.

From the repository root:

```sh
cargo test -p radix-types --lib record_projection
cargo run -p radix-module --no-default-features --example training_contract
```

An optional first argument replaces the fixture path. The executable returns
nonzero for failed assertions or source analysis. Its last JSON line must say
`status: pass` and `training_executed: false`; Cargo compilation is outside the
reported analysis/query timers.

## What it proves

- Differently shaped f16/f32/f64 leaves can be projected by complete field paths
  from a nested record without converting the state to a homogeneous list.
- A frozen subtree and scalar metadata can be omitted; the projection retains
  the selected nested structure and independent per-leaf types.
- An explicit dtype map creates wider moment types with the same logical
  shapes, checked against separately source-declared expected record types.
- Two equal-typed source parameters have distinct `(DefId, field path)` keys.
  Repeated/overlapping selectors are rejected; this is not tied-gradient or
  optimizer-update validation.
- Missing selectors, metadata selections, wrong shapes/dtypes and missing/extra
  counterpart fields fail with structured error variants.
- A source size parameter remains symbolic through projection and mapping.
  Symbolic is distinct from an omitted shape or unsolved inference hole; the
  focused tests reject the latter.
- Generated source with 128, 1,024 and 4,096 selected tensors, each in its own
  nested record, passes the same real analysis/query path. Reports include
  source bytes, analysis/query milliseconds and added semantic types. The arena
  bound permits one mapped tensor and enclosing record per source leaf plus
  constant outer structure: at most `2 * leaves + 8` new type entries.

## Boundaries

No new language syntax, record AD, optimizer update, `train` loop, resident
device state, physical alias proof, numerical gradient, random draw or public
framework benchmark runs here. Canonical ties, selected-zero versus omitted
runtime gradients, sparse cotangents and storage reuse remain later proofs.

The query accepts coherent same-analysis type/interner handles and resolved
shape terms in the same generic size-binding environment. It cannot elaborate
`Type::Applied` generic aliases or prove equality across unrelated generic
binders; declaration-aware elaboration/substitution is a later compiler seam.
Opaque containers, nominal classes/enums and unresolved types fail closed.
Tensor-of-record elements are also outside this query's scalar-element domain.
Floating selection is limited to plain binary floating element types; this
does not alter the language's existing numeric policy rules.

The backward companion ABI is unchanged. This opt-in query has a real example
consumer, but is not wired into production differentiation or device admission.
The next implementation phase must establish those connections deliberately.

Command receipts and measurements live with the training records.
