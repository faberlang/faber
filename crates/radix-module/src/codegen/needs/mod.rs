//! Feature-gated access to structural HIR emission requirements.
//!
//! Target collectors consume coherent HIR, type arenas, and any target-specific
//! context to record imports, helpers, runtime dependencies, and used definitions.
//! The target owns each carrier and collector; this module only re-exports them
//! for dispatch and package assembly. It neither emits source nor performs I/O.
//!
//! A collected requirement is not proof that emission will accept the program.
//! Import policy must come from structural facts, never searches of generated text;
//! the companion test guards that distinction in production emission code.

#[cfg(feature = "hir-rust")]
/// Project resolved uses into definition IDs for the Rust collector; see `rust::used_import_defs`.
pub use crate::codegen::rust::used_import_defs;
#[cfg(feature = "hir-go")]
/// Go-owned requirement carrier and structural collector used by its emitter.
pub use radix_hir_go::{GoNeeds, collect_go_needs};
#[cfg(feature = "hir-rust")]
/// Rust-owned requirement carrier and collector, including explicit resolved import uses.
pub use radix_hir_rust::needs::{RustNeeds, collect_rust_needs};
#[cfg(feature = "hir-ts")]
/// TypeScript-owned requirement carrier, classification, and structural collector.
pub use radix_hir_ts::needs::{TsNeeds, TsNeedsKind, collect_ts_needs};

// A spelling change in generated text must not change which imports are selected.
#[cfg(test)]
#[path = "../needs_test.rs"]
mod tests;
