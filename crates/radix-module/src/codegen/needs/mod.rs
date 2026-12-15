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

// A spelling change in generated text must not change which imports are selected.
#[cfg(test)]
#[path = "../needs_test.rs"]
mod tests;
