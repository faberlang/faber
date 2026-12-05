//! Target-neutral placement and execution plans above a single-device semantic program.
//!
//! `types` owns the logical vocabulary: value ownership/replication, partition membership,
//! launch and communication operations, and completion boundaries. Partition IDs are plan-local
//! locators, not physical device identities. Buffer, launch, result, and kernel references must
//! remain coherent with the accompanying `DeviceProgram`; the plan does not own that program
//! or its semantic type/value tables.
//!
//! `derive` constructs partitions and a graph from a program and declared placement facts;
//! `synthesize` instead wraps a single-device program in one partition without communication.
//! Neither constructor validates its input. `validate` checks plan-local consistency and returns
//! the first typed failure; correspondence with the underlying program and physical feasibility
//! are separate obligations. Public records remain mutable, so acceptance is not a proof token.
//!
//! `canonical` encodes all declared fields in stored order for the separate logical-plan hash
//! used by `radix-mir-fmir`. Construction, validation, and encoding allocate host memory only:
//! they emit no diagnostics, perform no I/O, and submit no device work. Broadcast is the only
//! represented collective and host staging is the only represented transfer path.

/// Field-ordered bytes for logical-plan identity, without sorting or validation.
pub mod canonical;
/// Deterministic partition and communication construction from declared placement facts.
pub mod derive;
/// Single-partition construction with launches only and no placement declarations.
pub mod synthesize;
/// Shared logical records and plan-local identities, independent of physical devices.
pub mod types;
/// Fallible plan-local consistency checks; does not establish device feasibility.
pub mod validate;

// Encoding and construction entry points; record contracts live in `types`.
pub use canonical::{CANONICAL_MAGIC, CANONICAL_REVISION, encode_logical_plan};
pub use derive::derive;
pub use synthesize::synthesize;
pub use types::*;

#[cfg(test)]
#[path = "distributed_test.rs"]
mod tests;
