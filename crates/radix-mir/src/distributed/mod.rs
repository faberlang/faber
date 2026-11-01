//! Target-neutral multi-device logical execution model.
//!
//! This module composes the logical distributed plan **above** the
//! single-device semantic leaf (`crate::device_program::DeviceProgram`, never
//! edited here): the declared placement of values across partitions, the
//! per-device partitions of one program, and the upper execution graph over
//! launch/transfer/collective/barrier operations.
//!
//! ```text
//! DistributedExecutionPlan { declared_placement, partitions, graph, version }
//! DeviceProgramPartition
//! DistributedExecutionGraph over ExecutionOperation::{Launch,Transfer,Collective,Barrier}
//! LogicalPlacement / PlacementConstraint / PlacementObjective
//! ```
//!
//! Standing facts of the vocabulary (owned by `types.rs`):
//!
//! - **Portable and target-neutral**: a plan never references a physical
//!   device id; `radix-mir` does not depend on the crate that owns them.
//! - **Stable ids only**: partitions reference the semantic program by
//!   launch/buffer ids, the program's own kernel index space, and
//!   `(buffer, version, producing launch)` result triples — never by name,
//!   order, or binding position.
//! - **Closed collective set**: [`CollectiveKind::Broadcast`] is the only
//!   admitted collective; the enum has no variant for any other kind, so no
//!   plan can name one.
//! - **Labeled transfers**: every transfer is labeled
//!   [`TransportPath::HostStaged`] and carries byte count, direction,
//!   dtype/layout, producer/consumer content versions, and a completion
//!   boundary.
//! - **Completion boundaries, not generations**: an
//!   [`ExecutionCommitBoundary`] names the barrier/launch set that commits a
//!   value; it is deliberately not a value-generation number.
//! - **Deterministic derivation**: [`derive`] is a pure function — identical
//!   input yields identical output, byte-for-byte.
//! - **N=1 synthesis**: [`synthesize`] is a pure constructor — a
//!   single-device program becomes a one-partition plan with an empty
//!   communication graph.
//! - **Canonical encoding**: [`encode_logical_plan`] is the stable
//!   field-ordered byte substrate behind the FMIR logical-plan identity
//!   hash.

pub mod canonical;
pub mod derive;
pub mod synthesize;
pub mod types;
pub mod validate;

pub use canonical::{CANONICAL_MAGIC, CANONICAL_REVISION, encode_logical_plan};
pub use derive::derive;
pub use synthesize::synthesize;
pub use types::*;

#[cfg(test)]
#[path = "distributed_test.rs"]
mod tests;
