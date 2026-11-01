//! Target-neutral device-program construction, schema, and consistency checks over MIR.
//!
//! [`build_device_program`] consumes a `ValidatedMir` view plus its matching interner, device
//! function metadata, companion relations, and optional training facts. It selects admitted device
//! entries, folds static shapes, derives ABI signatures and algorithmic plans, and decomposes
//! supported multi-operation bodies when necessary. It returns a [`DeviceProgram`], separate
//! `DeviceSemantics`, and an effective step count; it does not lower source syntax or emit code.
//!
//! [`DeviceProgram`] owns kernel declarations, launch references, the execution-lifetime regime,
//! and explicit result observations. [`BufferId`] and [`LaunchId`] are program-local identities;
//! launch kernel indices address the kernel vector, whereas kernel function IDs refer back to MIR.
//! Element types still require the matching type/layout tables. Semantic values, write generations,
//! dependencies, initialization, and observations accompany the program in
//! [`DeviceSemantics`](crate::device_semantics::DeviceSemantics), rather than being reconstructed
//! from emitted text. Buffer content versions and semantic write generations are distinct keys.
//!
//! Construction uses host call-site storage identities and call-order facts to connect buffers and
//! distinguish within-step dependencies from host-loop carries. Those analyses live in
//! `host_wiring.rs` and `loop_carry.rs`; `constructor.rs` owns unification and ordering. Data types
//! and ABI adapters live in `types.rs`, consistency checks in `program.rs`, and derived access
//! records in `registry.rs`. [`launch_geometry`] derives geometry from actual call-site shapes
//! when static dispatch facts are insufficient.
//!
//! Public schema records are mutable data, not a validation token. [`DeviceProgram::validate`]
//! checks structural consistency; [`DeviceProgram::validate_with_semantics`] additionally checks
//! carried facts and derived submission regions. Neither proves target capability or executes a
//! kernel. Construction returns typed failures for unsupported or contradictory facts, and returns
//! an empty program/semantics pair when no device entries are selected; that empty program does
//! not pass the nonempty-program validator. No file, process, or device I/O is performed here.
//!
//! Upstream MIR well-formedness is owned by [`crate::validate`]. Downstream emitters and host
//! dispatchers consume these shared facts, retaining responsibility for target admission, storage,
//! entry-point materialization, runtime shape checks, and actual submission.

mod constructor;
mod error;
mod helpers;
mod host_wiring;
/// Runtime-shape geometry and companion entry naming for supported kernel plans.
pub mod launch_geometry;
mod loop_carry;
mod program;
mod registry;
mod types;

/// Typed MIR materialization and the metadata supplied to its construction boundary.
pub use constructor::*;
/// Structured failures from schema and semantic consistency checks.
pub use error::*;
/// Derived buffer/version access records and candidate producer-consumer pairs.
pub use registry::*;
/// Shared device-program records, identity types, and ABI-to-schema adapters.
pub use types::*;

#[cfg(test)]
#[path = "constructor_test.rs"]
mod constructor_tests;

#[cfg(test)]
#[path = "device_program_test.rs"]
mod tests;
