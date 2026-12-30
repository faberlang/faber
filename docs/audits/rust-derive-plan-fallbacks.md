# Rust emitter derive-plan fallback audit

Production Rust emission does not currently install a representation plan:
`RustCodegen` starts with `representation_plan: None` in `module/setup.rs`,
and the only callers of `set_representation_plan` are tests. Removing the
fallbacks before production rows are installed would therefore remove derives
from ordinary emitted declarations, rather than make those derives plan-led.
This audit records the remaining bypasses; it does not claim that unrowed
emission is plan-authoritative.

- `decl.rs`, `write_declaration_derives`: structural records, structs and enums
  without a matching row use their fields' carrier shapes to select `Clone`,
  `PartialEq`, `Eq` and `Hash`; they also emit derived or manual `Debug`
  without a plan proof. `type_supports_hash` recursively inspects carrier
  shapes for the `Eq`/`Hash` decision. Generic parameters receive conditional
  trait bounds. With a row, the emitter instead renders the row, subject to
  Rust carrier restrictions (including recursion and shared mutable fields).
- `types.rs`, `type_supports_partial_eq` / `partial_eq_support`: this
  recursive carrier predicate admits or refuses equality based on primitives,
  containers, declaration fields and imported field snapshots. It supplies
  the unrowed declaration and union decisions below, but is also used by the
  manual equality gate even when a row exists. Missing imported snapshots
  fail closed; generic parameters are conditionally admitted.
- `heritage.rs`, `generate_union_wrappers`: wrapper equality uses plan rows
  when every member has one. If any row is missing, an explicitly ineligible
  row still refuses equality; otherwise all member carrier shapes decide it.
  The wrapper's `Clone` and (except for function values) `Debug` derives are
  emitted independently of those rows.
- `decl.rs`, `generate_struct_body`: finite-policy structs with map or ledger
  fields may receive a handwritten `PartialEq` implementation when their
  fields pass the carrier predicate and other shape checks. This gate runs
  even for a rowed declaration; it suppresses the row's equality and hash
  derives and emits the manual implementation. It is not a plan proof.

Once production supplies complete declaration and union-member rows, the
fallbacks can be removed or replaced with explicit plan-backed decisions.
That follow-on must account for handwritten equality, generic bounds, imported
and synthetic carriers, and Rust-only restrictions rather than just deleting
the unrowed branch. The existing `planned_row_decides_shared_field_enum_derives`
and `partial_eq_support_matches_the_comparability_refuse_set` tests exercise,
respectively, row authority and the current carrier predicate; neither proves
production plan installation.
