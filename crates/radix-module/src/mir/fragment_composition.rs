//! Test-facing adapter for concrete device-call composition.
//!
//! The rewriting implementation and budget/error contracts live in
//! `radix_mir_lower::fragment_composition`. It consumes specialized functions with coherent
//! role and monomorphization metadata, expands device-to-device calls, and leaves validation
//! to its caller. A composition error can leave partial mutations; that output must be rejected.
//! This file adds no rewriting or validation: it forwards the API and hosts the
//! composition and corpus tests below. The parent `mir` module includes it only in test builds;
//! production orchestration reaches the implementation through `mir::lower`.
//!
//! Composition changes the function vector, not the borrowed role/metadata maps. Preserve those
//! maps in the same ID namespace and rebuild the validation boundary after rewriting. Explicit
//! budgets bound expansion per function; zero is a real limit, and exhaustion is not permission
//! to retain a device call. The re-export also exposes a thread-local budget override for tests;
//! no adapter code performs I/O, renders diagnostics, or executes a composed function.

/// Forward the API owned by `radix_mir_lower::fragment_composition` without additional checks.
pub use radix_mir_lower::fragment_composition::*;

#[cfg(test)]
#[path = "fragment_corpus_test.rs"]
mod corpus;
#[cfg(test)]
#[path = "fragment_composition_test.rs"]
mod tests;
