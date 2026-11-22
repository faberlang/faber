//! Test-facing adapter for specialized device-call legality checks.
//!
//! `radix_mir_lower::fragment_instantiation` owns the read-only checks over concrete functions,
//! matching type/layout arenas, roles, effects, and monomorphization records. Its diagnostics
//! precede composition; an empty result is not a general MIR validation proof. This file only
//! exposes that API, with no additional checks, mutation, I/O, or diagnostic rendering. The
//! parent includes this adapter only for tests; production phase ordering belongs to the
//! lowerer in `radix-mir-lower`.
//!
//! Optional effect summaries may be absent without producing an error. Unresolved direct callees
//! do not receive signature checks, and constants/projected places defer type checks to general
//! validation. Thus tests must distinguish a clean pre-composition diagnostic vector from a
//! validated program or proof of target support. Invalid type IDs and cyclic aliases remain
//! caller-contract violations, not source diagnostics supplied by this adapter.

/// Forward the API owned by `radix_mir_lower::fragment_instantiation` without additional checks.
pub use radix_mir_lower::fragment_instantiation::*;

/// Effect summaries used by the companion tests; owned by `radix-semantic`.
pub use radix_semantic::passes::fragment_definition::FragmentEffectTable;

#[cfg(test)]
#[path = "fragment_instantiation_test.rs"]
mod tests;
