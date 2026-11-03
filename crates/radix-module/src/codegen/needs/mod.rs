//! Feature-gated access to structural HIR emission requirements.
//!
//! Target collectors consume coherent HIR, type arenas, and any target-specific
//! context to record imports, helpers, runtime dependencies, and used definitions.
//! The target owns each carrier and collector; this module only re-exports them
//! for dispatch and package assembly. It neither emits source nor performs I/O.
//!
//! A collected requirement is not proof that emission will accept the program.
//! Collectors can conservatively include unused arena types; their traversal and
//! caller-supplied seed sets are target-specific, not a common reachability analysis.
//! Empty requirements mean no demand recorded by that collector, not a certificate
//! that every dependency is known. `crate::codegen` installs analyzed facts before
//! emission; product assembly consumes dependency facts when preparing target builds.
//!
//! Import policy must come from structural facts, never searches of generated text;
//! the companion test checks selected Rust requirements. This facade has no failure
//! channel of its own and does not strengthen the re-exported collectors' contracts.

#[cfg(feature = "hir-rust")]
/// Project resolved uses into definition IDs for the Rust collector.
///
/// This is the adapter `crate::codegen::rust::used_import_defs`, not a second
/// resolution pass; the set must accompany HIR in the same definition namespace.
pub use crate::codegen::rust::used_import_defs;
#[cfg(feature = "hir-go")]
/// Go-owned requirement carrier and structural collector used by its emitter.
pub use radix_hir_go::{GoNeeds, collect_go_needs};
#[cfg(feature = "hir-rust")]
/// Rust-owned requirement carrier and collector, including explicit resolved import uses.
/// The collector accepts caller-seeded import paths; `None` for resolved uses records
/// an empty used-definition set rather than deriving it from emitted Rust.
pub use radix_hir_rust::needs::{RustNeeds, collect_rust_needs};
#[cfg(feature = "hir-ts")]
/// TypeScript-owned requirement carrier, classification, and structural collector.
/// Forced helper kinds seed collection; the emitter context supplies the matching
/// type arena and interner for HIR-carried type and expression requirements.
pub use radix_hir_ts::needs::{TsNeeds, TsNeedsKind, collect_ts_needs};

// A spelling change in generated text must not change which imports are selected.
#[cfg(test)]
#[path = "../needs_test.rs"]
mod tests;
