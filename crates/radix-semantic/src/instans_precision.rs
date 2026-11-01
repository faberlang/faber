//! Semantic API forwarding for timestamp precision, owned by `radix-types`.
//!
//! `radix_types::instans_precision` defines marker parsing, lowering, effective
//! precision, and assignability; this module adds no alternate representation
//! or policy. Assignability accepts equality or coarse-to-fine widening, treats
//! aliases transparently, and returns false for non-timestamp carriers. Type IDs
//! passed to those helpers must belong to their supplied `TypeTable`.
//! Lowering reports rejected arguments through its caller's diagnostic callback;
//! this forwarding layer itself has no state, diagnostics, or I/O effects.

/// Forward the precision ranks, errors, lowering, and query API from its owner.
pub use radix_types::instans_precision::*;
/// Forward the explicit precision marker and arena-based assignability predicate.
pub use radix_types::{InstansPrecision, is_instans_assignable};
