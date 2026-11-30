//! Semantic API forwarding for timestamp precision, owned by `radix-types`.
//!
//! `radix_types::instant_precision` defines marker parsing, lowering, effective
//! precision, and assignability; this module adds no alternate representation
//! or policy. Assignability accepts equality or coarse-to-fine widening, treats
//! aliases transparently, and returns false for non-timestamp carriers, including
//! unresolved marker holes and access wrappers. Bare `instans` has second
//! precision; absence of an effective precision is not a default to seconds.
//! Type IDs passed to those helpers must belong to their supplied `TypeTable`,
//! and alias chains must terminate. The helpers do not rescale runtime values.
//! Lowering reports rejected arguments through its caller's diagnostic callback;
//! this forwarding layer itself has no state, diagnostics, or I/O effects.
//! Resolution and HIR type lowering share these definitions; later consumers
//! remain responsible for value conversion and representation limits.

/// Forward the precision ranks, errors, lowering, and query API from its owner.
/// See `radix_types::instant_precision` for individual callback, error, and panic
/// contracts; these are the same items, not semantic-layer wrappers.
pub use radix_types::instant_precision::*;
/// Forward the explicit precision marker and arena-based assignability predicate.
/// The predicate compares settled precision only, not general type compatibility
/// or whether a runtime timestamp can be widened without overflow.
pub use radix_types::{InstansPrecision, is_instans_assignable};
